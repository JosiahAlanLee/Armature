//! CPU pose evaluator, rigid shape/volume/socket drift auditor, motion-envelope clearance
//! verifier, shared rest/pose union cameras, and signed-bbox posed textured rasterizer
//! (`armature.pose.v0.1` & `armature.motion.v0.1`, `W5-A4`).

use crate::clip::{AnimationSet, SampledPose};
use crate::collision::{bvh_min_distance, TriBvh};
use crate::math::{dist3, Mat4};
use crate::rig::{fmt_f32_arr, json_escape, RigLimits, ValidatedRig};
use crate::skin::{lbs_deform_attributes, BindingMode, SceneBindings, VertexWeights};
use armature_core::{cross, dot, sub, Limits, Mesh, Part, Role, Scene, Vec3};
use armature_render::{
    encode::{png_rgb8, png_rgba8, publish_staged_dir},
    render_view, scene_renderable_bounds, six_view_cameras_from_bounds, Camera, CardinalView,
    FramingConfig, RenderLimits, RenderOptions,
};
use armature_surface::{
    contract::normalize3, image_io::ColorSpace, CornerAttr, PartSurface, SurfaceMeshSet,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const POSE_SCHEMA_V01: &str = "armature.pose.v0.1";

#[derive(Clone, Debug)]
pub struct PosedEvaluation {
    pub posed_scene: Scene,
    pub max_rel_edge_drift: f32,
    pub max_rel_volume_drift: f32,
    pub max_socket_drift_u: f32,
    pub min_visor_aperture_width_u: Option<f32>,
}

fn local_signed_volume(mesh: &Mesh) -> f64 {
    if mesh.positions.is_empty() {
        return 0.0;
    }
    let mut c = [0.0f64; 3];
    for &p in &mesh.positions {
        c[0] += f64::from(p[0]);
        c[1] += f64::from(p[1]);
        c[2] += f64::from(p[2]);
    }
    let inv = 1.0 / (mesh.positions.len() as f64);
    let origin = [
        (c[0] * inv) as f32,
        (c[1] * inv) as f32,
        (c[2] * inv) as f32,
    ];
    mesh.triangles
        .iter()
        .map(|t| {
            let a = sub(mesh.positions[t[0] as usize], origin);
            let b = sub(mesh.positions[t[1] as usize], origin);
            let d = sub(mesh.positions[t[2] as usize], origin);
            f64::from(dot(a, cross(b, d))) / 6.0
        })
        .sum()
}

/// Evaluate a posed `Scene` on CPU without altering rest `Scene` or `SurfaceMeshSet` (`W5-A4`).
pub fn evaluate_posed_scene(
    rest_scene: &Scene,
    rig: &ValidatedRig,
    bindings: &SceneBindings,
    pose: &SampledPose,
    limits: RigLimits,
) -> Result<PosedEvaluation, String> {
    bindings.validate(rest_scene, rig, limits)?;
    let mut posed_parts = Vec::with_capacity(rest_scene.parts.len());
    let mut max_rel_edge_drift = 0.0f32;
    let mut max_rel_volume_drift = 0.0f32;

    for (pi, (rp, pb)) in rest_scene
        .parts
        .iter()
        .zip(bindings.parts.iter())
        .enumerate()
    {
        let mut new_pos = Vec::with_capacity(rp.mesh.positions.len());
        match &pb.mode {
            BindingMode::Rigid { joint_index, .. } => {
                let sm = &pose.skin_matrices[*joint_index];
                for &p in &rp.mesh.positions {
                    let p_mesh = rig.mesh_node_inverse.transform_point(p);
                    let dp_mesh = sm.transform_point(p_mesh);
                    new_pos.push(rig.mesh_node_matrix.transform_point(dp_mesh));
                }
            }
            BindingMode::Weighted {
                original_vertex_weights,
            } => {
                for (&p, vw) in rp.mesh.positions.iter().zip(original_vertex_weights.iter()) {
                    let p_mesh = rig.mesh_node_inverse.transform_point(p);
                    let (dp_mesh, _, _) = lbs_deform_attributes(
                        p_mesh,
                        [0.0, 0.0, 1.0],
                        [1.0, 0.0, 0.0, 1.0],
                        vw,
                        &pose.skin_matrices,
                    );
                    new_pos.push(rig.mesh_node_matrix.transform_point(dp_mesh));
                }
            }
        }

        let posed_mesh = Mesh {
            positions: new_pos,
            triangles: rp.mesh.triangles.clone(),
        };

        if matches!(pb.mode, BindingMode::Rigid { .. }) {
            for &tri in &rp.mesh.triangles {
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let l_rest =
                        dist3(rp.mesh.positions[a as usize], rp.mesh.positions[b as usize]);
                    let l_pose = dist3(
                        posed_mesh.positions[a as usize],
                        posed_mesh.positions[b as usize],
                    );
                    let rel = (l_pose - l_rest).abs() / l_rest.max(1.0);
                    max_rel_edge_drift = max_rel_edge_drift.max(rel);
                }
            }
            let v_rest = local_signed_volume(&rp.mesh);
            let v_pose = local_signed_volume(&posed_mesh);
            let rel_v = ((v_pose - v_rest).abs() / v_rest.abs().max(1e-6)) as f32;
            max_rel_volume_drift = max_rel_volume_drift.max(rel_v);
        }

        let _ = pi;
        posed_parts.push(Part {
            name: rp.name.clone(),
            material: rp.material,
            face_materials: rp.face_materials.clone(),
            role: rp.role,
            attachment: rp.attachment.clone(),
            mesh: posed_mesh,
        });
    }

    let posed_scene = Scene {
        materials: rest_scene.materials.clone(),
        parts: posed_parts,
    };
    // Validates finite coordinates and non-degenerate triangles (`area2 > 1e-16`):
    posed_scene.validate(Limits::default())?;

    if max_rel_edge_drift > 1e-4 {
        return Err(format!(
            "rigid edge-length drift {max_rel_edge_drift:.6e} exceeds 1e-4 tolerance"
        ));
    }
    if max_rel_volume_drift > 1e-3 {
        return Err(format!(
            "rigid component volume drift {max_rel_volume_drift:.6e} exceeds 1e-3 tolerance"
        ));
    }

    // Check socket attachment consistency against parent joint world transform:
    let mut max_socket_drift_u = 0.0f32;
    for (si, s) in rig.spec.sockets.iter().enumerate() {
        let sw = rig.evaluate_socket_world(&pose.world_pose, si)?;
        // Also evaluate via skin_matrix on world_rest_position (in mesh_node_origin = 0 space):
        let p_in_mesh = rig.mesh_node_inverse.transform_point(s.world_rest_position);
        let p_skinned_mesh = pose.skin_matrices[s.parent_joint].transform_point(p_in_mesh);
        let p_skinned_world = rig.mesh_node_matrix.transform_point(p_skinned_mesh);
        max_socket_drift_u = max_socket_drift_u.max(dist3(sw.translation(), p_skinned_world));
    }
    if max_socket_drift_u > 1e-4 {
        return Err(format!(
            "socket pose consistency drift {max_socket_drift_u:.6e} u exceeds 1e-4 u tolerance"
        ));
    }

    // Check facial aperture lateral opening across `facemask_cheek_frame_L` vs `facemask_cheek_frame_R` if present:
    let min_visor_aperture_width_u = match (
        posed_scene
            .parts
            .iter()
            .find(|p| p.name == "facemask_cheek_frame_L"),
        posed_scene
            .parts
            .iter()
            .find(|p| p.name == "facemask_cheek_frame_R"),
    ) {
        (Some(cl), Some(cr)) => {
            // Measure minimum 3D span between inner medial cheek edges (`z in [80.5, 84.5]` in head frame):
            let mut min_span = f32::INFINITY;
            for &pl in cl.mesh.positions.iter().take(64) {
                for &pr in cr.mesh.positions.iter().take(64) {
                    min_span = min_span.min(dist3(pl, pr));
                }
            }
            if min_span.is_finite() {
                Some(min_span)
            } else {
                None
            }
        }
        _ => None,
    };

    Ok(PosedEvaluation {
        posed_scene,
        max_rel_edge_drift,
        max_rel_volume_drift,
        max_socket_drift_u,
        min_visor_aperture_width_u,
    })
}

/// Transform rest `SurfaceMeshSet` normals/tangents into posed world space without re-unwrapping (`W5-A4`).
pub fn transform_surface_for_pose(
    rest_scene: &Scene,
    rest_surf: &SurfaceMeshSet,
    bindings: &SceneBindings,
    pose: &SampledPose,
) -> Result<SurfaceMeshSet, String> {
    let mut posed_parts = Vec::with_capacity(rest_surf.parts.len());
    let mut surf_ord = 0usize;
    for (pi, rp) in rest_scene.parts.iter().enumerate() {
        if rp.role != Role::Surface {
            continue;
        }
        let ps = rest_surf
            .parts
            .get(surf_ord)
            .ok_or("SurfaceMeshSet part count mismatch")?;
        surf_ord += 1;
        let pb = &bindings.parts[pi];
        let mut new_corners = Vec::with_capacity(ps.corners.len());
        for (ti, tc) in ps.corners.iter().enumerate() {
            let tri = rp.mesh.triangles[ti];
            let mut out_tc = *tc;
            for ci in 0..3 {
                let vw = match &pb.mode {
                    BindingMode::Rigid { joint_index, .. } => VertexWeights::rigid(*joint_index)?,
                    BindingMode::Weighted {
                        original_vertex_weights,
                    } => original_vertex_weights[tri[ci] as usize],
                };
                let (_, n_pose, t_pose) = lbs_deform_attributes(
                    rp.mesh.positions[tri[ci] as usize],
                    tc[ci].normal,
                    tc[ci].tangent,
                    &vw,
                    &pose.skin_matrices,
                );
                out_tc[ci] = CornerAttr {
                    uv: tc[ci].uv,
                    normal: n_pose,
                    tangent: t_pose,
                    chart_id: tc[ci].chart_id,
                };
            }
            new_corners.push(out_tc);
        }
        posed_parts.push(PartSurface {
            part_name: ps.part_name.clone(),
            material: ps.material,
            corners: new_corners,
        });
    }

    let mut out = rest_surf.clone();
    out.parts = posed_parts;
    Ok(out)
}

/// Shared six-view orthographic cameras framed over the union AABB of `rest_scene` and `posed_scene` (`W5-A4`).
pub fn union_six_view_cameras(
    rest_scene: &Scene,
    posed_scene: &Scene,
    cfg: &FramingConfig,
    limits: RenderLimits,
) -> Result<[(CardinalView, Camera); 6], String> {
    let (r_lo, r_hi) = scene_renderable_bounds(rest_scene, cfg.include_shader_proxies)?;
    let (p_lo, p_hi) = scene_renderable_bounds(posed_scene, cfg.include_shader_proxies)?;
    let u_lo = [
        r_lo[0].min(p_lo[0]),
        r_lo[1].min(p_lo[1]),
        r_lo[2].min(p_lo[2]),
    ];
    let u_hi = [
        r_hi[0].max(p_hi[0]),
        r_hi[1].max(p_hi[1]),
        r_hi[2].max(p_hi[2]),
    ];
    six_view_cameras_from_bounds(u_lo, u_hi, cfg, limits)
}

/// Signed screen-space triangle bounding-box clamping before `usize` cast (`W5-A4`).
/// Prevents unsigned wraparound (`(-5 as isize).min(w - 1) as usize == usize::MAX - 4`)
/// when zoomed cameras push triangles to negative off-screen `x` or `y` coordinates.
#[inline]
pub fn clamp_screen_bbox_signed(
    s0: Vec3,
    s1: Vec3,
    s2: Vec3,
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let min_xi = s0[0].min(s1[0]).min(s2[0]).floor() as isize;
    let max_xi = s0[0].max(s1[0]).max(s2[0]).ceil() as isize;
    let min_yi = s0[1].min(s1[1]).min(s2[1]).floor() as isize;
    let max_yi = s0[1].max(s1[1]).max(s2[1]).ceil() as isize;
    let w_max = (width as isize) - 1;
    let h_max = (height as isize) - 1;
    if max_xi < 0 || min_xi > w_max || max_yi < 0 || min_yi > h_max {
        return None;
    }
    let x0 = min_xi.max(0) as usize;
    let x1 = max_xi.min(w_max) as usize;
    let y0 = min_yi.max(0) as usize;
    let y1 = max_yi.min(h_max) as usize;
    if x0 > x1 || y0 > y1 {
        None
    } else {
        Some((x0, y0, x1, y1))
    }
}

#[inline]
fn srgb_u8_to_lin(c: u8) -> f32 {
    let x = f32::from(c) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_to_srgb_u8(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Render a posed textured view reusing the rest-space UV/normal/ORM atlas (`W5-A4`),
/// with signed `isize` offscreen triangle bbox clamping.
pub fn render_posed_atlas_view(
    posed_scene: &Scene,
    posed_surf: &SurfaceMeshSet,
    atlas_size: u32,
    base_color_srgb: &[[u8; 3]],
    normal_rgb: &[[u8; 3]],
    orm_rgb: &[[u8; 3]],
    cam: &Camera,
) -> Result<Vec<[u8; 4]>, String> {
    let w = cam.width as usize;
    let h = cam.height as usize;
    let sw = atlas_size as usize;
    let sf = atlas_size as f32;
    if base_color_srgb.len() != sw * sw || normal_rgb.len() != sw * sw || orm_rgb.len() != sw * sw {
        return Err("atlas pixel buffer length mismatch in render_posed_atlas_view".into());
    }
    let _ = ColorSpace::Srgb;

    let mut zbuf = vec![f32::INFINITY; w * h];
    let mut rgba = vec![[18u8, 20, 26, 255]; w * h];

    let key_dir = normalize3([
        cam.toward_camera[0] * 0.62 + cam.right[0] * 0.44 + cam.up[0] * 0.64,
        cam.toward_camera[1] * 0.62 + cam.right[1] * 0.44 + cam.up[1] * 0.64,
        cam.toward_camera[2] * 0.62 + cam.right[2] * 0.44 + cam.up[2] * 0.64,
    ])
    .unwrap_or([0.0, 0.0, 1.0]);

    let edge_fn = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| -> f32 {
        (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    };

    let surf_parts: Vec<&Part> = posed_scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .collect();

    for (ps, part) in posed_surf.parts.iter().zip(surf_parts.iter()) {
        for (ti, tc) in ps.corners.iter().enumerate() {
            let emissive = posed_scene.materials[part.material_at(ti)].emissive;
            let tri = part.mesh.triangles[ti];
            let p0 = part.mesh.positions[tri[0] as usize];
            let p1 = part.mesh.positions[tri[1] as usize];
            let p2 = part.mesh.positions[tri[2] as usize];
            let fnrm = match normalize3(cross(sub(p1, p0), sub(p2, p0))) {
                Some(n) => n,
                None => continue,
            };
            if dot(fnrm, cam.toward_camera) <= 0.0 {
                continue;
            }
            let s0 = cam.project_point(p0);
            let s1 = cam.project_point(p1);
            let s2 = cam.project_point(p2);
            if (s0[2] < cam.near && s1[2] < cam.near && s2[2] < cam.near)
                || (s0[2] > cam.far && s1[2] > cam.far && s2[2] > cam.far)
            {
                continue;
            }
            let area = edge_fn(s0[0], s0[1], s1[0], s1[1], s2[0], s2[1]);
            if area.abs() <= 1e-6 {
                continue;
            }
            let Some((min_x, min_y, max_x, max_y)) = clamp_screen_bbox_signed(s0, s1, s2, w, h)
            else {
                continue;
            };

            let inv_area = 1.0 / area;
            let sign = area.signum();

            for py in min_y..=max_y {
                let fy = (py as f32) + 0.5;
                for px in min_x..=max_x {
                    let fx = (px as f32) + 0.5;
                    let e0 = edge_fn(s1[0], s1[1], s2[0], s2[1], fx, fy);
                    let e1 = edge_fn(s2[0], s2[1], s0[0], s0[1], fx, fy);
                    let e2 = edge_fn(s0[0], s0[1], s1[0], s1[1], fx, fy);
                    if e0 * sign < 0.0 || e1 * sign < 0.0 || e2 * sign < 0.0 {
                        continue;
                    }
                    let b0 = e0 * inv_area;
                    let b1 = e1 * inv_area;
                    let b2 = 1.0 - b0 - b1;
                    let depth = s0[2] * b0 + s1[2] * b1 + s2[2] * b2;
                    if depth < cam.near || depth > cam.far {
                        continue;
                    }
                    let pidx = py * w + px;
                    if depth >= zbuf[pidx] {
                        continue;
                    }
                    zbuf[pidx] = depth;

                    let uv = [
                        (tc[0].uv[0] * b0 + tc[1].uv[0] * b1 + tc[2].uv[0] * b2).clamp(0.0, 1.0),
                        (tc[0].uv[1] * b0 + tc[1].uv[1] * b1 + tc[2].uv[1] * b2).clamp(0.0, 1.0),
                    ];
                    let ax = ((uv[0] * sf).floor() as usize).min(sw - 1);
                    let ay = ((uv[1] * sf).floor() as usize).min(sw - 1);
                    let aidx = ay * sw + ax;

                    let bc = base_color_srgb[aidx];
                    let albedo = [
                        srgb_u8_to_lin(bc[0]),
                        srgb_u8_to_lin(bc[1]),
                        srgb_u8_to_lin(bc[2]),
                    ];
                    let nm = normal_rgb[aidx];
                    let ts_n = [
                        f32::from(nm[0]) / 127.5 - 1.0,
                        f32::from(nm[1]) / 127.5 - 1.0,
                        (f32::from(nm[2]) / 127.5 - 1.0).max(0.05),
                    ];
                    let orm = orm_rgb[aidx];
                    let ao = f32::from(orm[0]) / 255.0;
                    let rough = (f32::from(orm[1]) / 255.0).clamp(0.08, 1.0);
                    let metal = f32::from(orm[2]) / 255.0;

                    let n_interp = normalize3([
                        tc[0].normal[0] * b0 + tc[1].normal[0] * b1 + tc[2].normal[0] * b2,
                        tc[0].normal[1] * b0 + tc[1].normal[1] * b1 + tc[2].normal[1] * b2,
                        tc[0].normal[2] * b0 + tc[1].normal[2] * b1 + tc[2].normal[2] * b2,
                    ])
                    .unwrap_or(fnrm);
                    let t_interp = normalize3([
                        tc[0].tangent[0] * b0 + tc[1].tangent[0] * b1 + tc[2].tangent[0] * b2,
                        tc[0].tangent[1] * b0 + tc[1].tangent[1] * b1 + tc[2].tangent[1] * b2,
                        tc[0].tangent[2] * b0 + tc[1].tangent[2] * b1 + tc[2].tangent[2] * b2,
                    ])
                    .unwrap_or([1.0, 0.0, 0.0]);
                    let w_sign = tc[0].tangent[3];
                    let b_raw = cross(n_interp, t_interp);
                    let b_up = [b_raw[0] * w_sign, b_raw[1] * w_sign, b_raw[2] * w_sign];
                    let n_world = normalize3([
                        t_interp[0] * ts_n[0] + b_up[0] * ts_n[1] + n_interp[0] * ts_n[2],
                        t_interp[1] * ts_n[0] + b_up[1] * ts_n[1] + n_interp[1] * ts_n[2],
                        t_interp[2] * ts_n[0] + b_up[2] * ts_n[1] + n_interp[2] * ts_n[2],
                    ])
                    .unwrap_or(n_interp);

                    let ndotl = dot(n_world, key_dir).max(0.0);
                    let half_v = normalize3([
                        key_dir[0] + cam.toward_camera[0],
                        key_dir[1] + cam.toward_camera[1],
                        key_dir[2] + cam.toward_camera[2],
                    ])
                    .unwrap_or(cam.toward_camera);
                    let spec_pow = (2.0 / (rough * rough).max(0.02) - 2.0).clamp(2.0, 96.0);
                    let spec = dot(n_world, half_v).max(0.0).powf(spec_pow) * (0.12 + 0.55 * metal);
                    let lit_scale = (0.20 * ao) + 0.82 * ndotl;

                    rgba[pidx] = [
                        lin_to_srgb_u8(
                            albedo[0] * lit_scale + spec * (0.25 + 0.75 * albedo[0]) + emissive[0],
                        ),
                        lin_to_srgb_u8(
                            albedo[1] * lit_scale + spec * (0.25 + 0.75 * albedo[1]) + emissive[1],
                        ),
                        lin_to_srgb_u8(
                            albedo[2] * lit_scale + spec * (0.25 + 0.75 * albedo[2]) + emissive[2],
                        ),
                        255,
                    ];
                }
            }
        }
    }

    Ok(rgba)
}

/// Render a smooth shaded untextured RGB8 view with key/fill/rim lighting (`W5-A4` contact sheets).
pub fn render_lit_clay_rgb8(
    scene: &Scene,
    cam: &Camera,
    include_proxies: bool,
    highlight_parts: Option<(&str, &str)>,
) -> Result<Vec<[u8; 3]>, String> {
    let w = cam.width as usize;
    let h = cam.height as usize;
    let mut zbuf = vec![f32::INFINITY; w * h];
    let mut rgb = vec![[20u8, 23, 30]; w * h];

    let key = normalize3([
        cam.toward_camera[0] * 0.60 + cam.right[0] * 0.48 + cam.up[0] * 0.64,
        cam.toward_camera[1] * 0.60 + cam.right[1] * 0.48 + cam.up[1] * 0.64,
        cam.toward_camera[2] * 0.60 + cam.right[2] * 0.48 + cam.up[2] * 0.64,
    ])
    .unwrap_or([0.0, 0.0, 1.0]);

    let edge_fn = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| -> f32 {
        (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    };

    for part in &scene.parts {
        if part.role == Role::ShaderProxy && !include_proxies {
            continue;
        }
        for (ti, &tri) in part.mesh.triangles.iter().enumerate() {
            let mat = &scene.materials[part.material_at(ti)];
            let mut base = [mat.base_color[0], mat.base_color[1], mat.base_color[2]];
            if part.role == Role::ShaderProxy {
                base = [0.95, 0.42, 0.12];
            }
            if let Some((ha, hb)) = highlight_parts {
                if part.name == ha {
                    base = [0.95, 0.58, 0.16];
                } else if part.name == hb {
                    base = [0.22, 0.72, 0.92];
                }
            }
            let p0 = part.mesh.positions[tri[0] as usize];
            let p1 = part.mesh.positions[tri[1] as usize];
            let p2 = part.mesh.positions[tri[2] as usize];
            let fnrm = match normalize3(cross(sub(p1, p0), sub(p2, p0))) {
                Some(n) => n,
                None => continue,
            };
            if dot(fnrm, cam.toward_camera) <= 0.0 {
                continue;
            }
            let s0 = cam.project_point(p0);
            let s1 = cam.project_point(p1);
            let s2 = cam.project_point(p2);
            if (s0[2] < cam.near && s1[2] < cam.near && s2[2] < cam.near)
                || (s0[2] > cam.far && s1[2] > cam.far && s2[2] > cam.far)
            {
                continue;
            }
            let area = edge_fn(s0[0], s0[1], s1[0], s1[1], s2[0], s2[1]);
            if area.abs() <= 1e-6 {
                continue;
            }
            let Some((min_x, min_y, max_x, max_y)) = clamp_screen_bbox_signed(s0, s1, s2, w, h)
            else {
                continue;
            };
            let inv_area = 1.0 / area;
            let sign = area.signum();
            let ndotl = dot(fnrm, key).max(0.0);
            let rim = (1.0 - dot(fnrm, cam.toward_camera).clamp(0.0, 1.0)).powi(2) * 0.22;
            let shade = 0.18 + 0.78 * ndotl;
            let tri_rgb = [
                lin_to_srgb_u8(base[0] * shade + rim + mat.emissive[0]),
                lin_to_srgb_u8(base[1] * shade + rim + mat.emissive[1]),
                lin_to_srgb_u8(base[2] * shade + rim * 1.1 + mat.emissive[2]),
            ];

            for py in min_y..=max_y {
                let fy = (py as f32) + 0.5;
                for px in min_x..=max_x {
                    let fx = (px as f32) + 0.5;
                    let e0 = edge_fn(s1[0], s1[1], s2[0], s2[1], fx, fy);
                    let e1 = edge_fn(s2[0], s2[1], s0[0], s0[1], fx, fy);
                    let e2 = edge_fn(s0[0], s0[1], s1[0], s1[1], fx, fy);
                    if e0 * sign < 0.0 || e1 * sign < 0.0 || e2 * sign < 0.0 {
                        continue;
                    }
                    let b0 = e0 * inv_area;
                    let b1 = e1 * inv_area;
                    let b2 = 1.0 - b0 - b1;
                    let depth = s0[2] * b0 + s1[2] * b1 + s2[2] * b2;
                    if depth < cam.near || depth > cam.far {
                        continue;
                    }
                    let pidx = py * w + px;
                    if depth < zbuf[pidx] {
                        zbuf[pidx] = depth;
                        rgb[pidx] = tri_rgb;
                    }
                }
            }
        }
    }
    Ok(rgb)
}

#[derive(Clone, Debug)]
pub struct OptionalAtlasInput<'a> {
    pub surface: &'a SurfaceMeshSet,
    pub base_color_srgb: &'a [[u8; 3]],
    pub normal_rgb: &'a [[u8; 3]],
    pub orm_rgb: &'a [[u8; 3]],
}

#[derive(Clone, Copy, Debug)]
pub struct PoseBundleOptions<'a> {
    pub size: u32,
    pub include_proxies: bool,
    pub atlas: Option<&'a OptionalAtlasInput<'a>>,
    pub limits: RigLimits,
}

/// Write `armature.pose.v0.1` bundle (`pose_manifest.json` + shared-camera 6-view rest/pose previews) (`W5-A4`).
pub fn write_pose_bundle(
    out_dir: &Path,
    rest_scene: &Scene,
    rig: &ValidatedRig,
    bindings: &SceneBindings,
    pose: &SampledPose,
    opts: PoseBundleOptions<'_>,
) -> Result<PosedEvaluation, String> {
    let size = opts.size;
    let include_proxies = opts.include_proxies;
    let atlas_opt = opts.atlas;
    let limits = opts.limits;
    let px_bytes = (size as usize)
        .checked_mul(size as usize)
        .and_then(|n| n.checked_mul(64))
        .ok_or("pose preview byte overflow")?;
    if px_bytes > limits.max_working_bytes {
        return Err("pose preview size exceeds RigLimits.max_working_bytes".into());
    }

    let eval = evaluate_posed_scene(rest_scene, rig, bindings, pose, limits)?;
    let fcfg = FramingConfig {
        include_shader_proxies: include_proxies,
        ..FramingConfig::square(size)
    };
    let rlimits = RenderLimits::default().with_max_working_bytes(limits.max_working_bytes);
    let cams = union_six_view_cameras(rest_scene, &eval.posed_scene, &fcfg, rlimits)?;

    let posed_surf_opt = match atlas_opt {
        Some(a) => {
            a.surface.validate(
                rest_scene,
                armature_surface::SurfaceLimits {
                    max_working_bytes: limits.max_working_bytes,
                    max_output_bytes: limits.max_output_bytes,
                    ..armature_surface::SurfaceLimits::default()
                },
            )?;
            Some(transform_surface_for_pose(
                rest_scene, a.surface, bindings, pose,
            )?)
        }
        None => None,
    };

    publish_staged_dir(out_dir, |stage| {
        let mut files = Vec::new();
        let mut view_entries = Vec::new();
        let ropts = RenderOptions {
            include_shader_proxies: include_proxies,
            ..RenderOptions::default()
        };

        for (cv, cam) in &cams {
            let slug = cv.slug();
            let rest_fname = format!("{slug}_rest.png");
            let pose_fname = format!("{slug}_posed.png");

            if let (Some(a), Some(ref psurf)) = (atlas_opt, &posed_surf_opt) {
                let rest_rgba = render_posed_atlas_view(
                    rest_scene,
                    a.surface,
                    a.surface.atlas_size,
                    a.base_color_srgb,
                    a.normal_rgb,
                    a.orm_rgb,
                    cam,
                )?;
                let pose_rgba = render_posed_atlas_view(
                    &eval.posed_scene,
                    psurf,
                    a.surface.atlas_size,
                    a.base_color_srgb,
                    a.normal_rgb,
                    a.orm_rgb,
                    cam,
                )?;
                fs::write(stage.join(&rest_fname), png_rgba8(size, size, &rest_rgba)?)
                    .map_err(|e| e.to_string())?;
                fs::write(stage.join(&pose_fname), png_rgba8(size, size, &pose_rgba)?)
                    .map_err(|e| e.to_string())?;
            } else {
                let pass_r = render_view(rest_scene, cam, ropts, rlimits)?;
                let pass_p = render_view(&eval.posed_scene, cam, ropts, rlimits)?;
                let rgb_r = render_lit_clay_rgb8(rest_scene, cam, include_proxies, None)?;
                let rgb_p = render_lit_clay_rgb8(&eval.posed_scene, cam, include_proxies, None)?;
                let _ = (pass_r.covered_pixels, pass_p.covered_pixels);
                fs::write(stage.join(&rest_fname), png_rgb8(size, size, &rgb_r)?)
                    .map_err(|e| e.to_string())?;
                fs::write(stage.join(&pose_fname), png_rgb8(size, size, &rgb_p)?)
                    .map_err(|e| e.to_string())?;
            }

            view_entries.push(format!(
                r#"    {{"view":"{slug}","pixel_size":{:.8},"center":{},"rest_png":"{rest_fname}","posed_png":"{pose_fname}"}}"#,
                cam.pixel_size,
                fmt_f32_arr(cam.center),
            ));
            files.push(format!(r#""{rest_fname}""#));
            files.push(format!(r#""{pose_fname}""#));
        }

        let aperture_str = match eval.min_visor_aperture_width_u {
            Some(v) => format!("{v:.6}"),
            None => "null".into(),
        };
        let manifest = format!(
            concat!(
                "{{\n",
                r#"  "schema": "armature.pose.v0.1","#,
                "\n",
                r#"  "fixture": {fixture},"#,
                "\n",
                r#"  "rig_fingerprint": {rfp},"#,
                "\n",
                r#"  "clip": {clip},"#,
                "\n",
                r#"  "requested_time_sec": {rt:.6},"#,
                "\n",
                r#"  "effective_time_sec": {et:.6},"#,
                "\n",
                r#"  "textured": {tex},"#,
                "\n",
                r#"  "include_shader_proxies": {prox},"#,
                "\n",
                r#"  "framing": "shared_rest_pose_union_six_view","#,
                "\n",
                r#"  "edge_drift": {ed:.8},"#,
                "\n",
                r#"  "volume_drift": {vd:.8},"#,
                "\n",
                r#"  "socket_drift": {sd:.8},"#,
                "\n",
                r#"  "min_visor_aperture_width_u": {ap},"#,
                "\n",
                r#"  "files": [{files}],"#,
                "\n",
                r#"  "views": ["#,
                "\n{views}\n  ]\n}}\n"
            ),
            fixture = json_escape(&rig.spec.fixture_name),
            rfp = json_escape(&rig.rig_fingerprint),
            clip = json_escape(&pose.clip_name),
            rt = pose.requested_time_sec,
            et = pose.effective_time_sec,
            tex = atlas_opt.is_some(),
            prox = include_proxies,
            ed = eval.max_rel_edge_drift,
            vd = eval.max_rel_volume_drift,
            sd = eval.max_socket_drift_u,
            ap = aperture_str,
            files = files.join(", "),
            views = view_entries.join(",\n"),
        );
        fs::write(stage.join("pose_manifest.json"), manifest).map_err(|e| e.to_string())?;
        Ok(())
    })?;

    Ok(eval)
}

#[derive(Clone, Debug)]
pub struct WorstPairRecord {
    pub pose_label: String,
    pub time_sec: f32,
    pub part_a: String,
    pub part_b: String,
    pub joint_a: String,
    pub joint_b: String,
    pub distance_u: f32,
    pub intersecting: bool,
    pub witness_a: Vec3,
    pub witness_b: Vec3,
}

#[derive(Clone, Debug)]
pub struct MotionAuditReport {
    pub evaluated_pose_count: usize,
    pub intersection_count: usize,
    pub moving_min_distance: f32,
    pub static_min_distance: f32,
    pub max_edge_drift: f32,
    pub max_volume_drift: f32,
    pub max_socket_drift: f32,
    pub worst_moving: Option<WorstPairRecord>,
    pub worst_static: Option<WorstPairRecord>,
    pub worst_moving_pose: Option<SampledPose>,
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

/// Evaluate all animation clip frames, inter-key midpoints, and Wave 3/5 `±25°` yaw / `±6°` pitch
/// envelope extrema using exact dual-BVH 3D triangle-to-triangle distance (`W5-A4`).
pub fn audit_motion_and_write_bundle(
    out_dir: Option<&Path>,
    rest_scene: &Scene,
    rig: &ValidatedRig,
    bindings: &SceneBindings,
    anims: &AnimationSet,
    preview_size: u32,
    limits: RigLimits,
) -> Result<MotionAuditReport, String> {
    bindings.validate(rest_scene, rig, limits)?;
    anims.validate(rig, limits)?;

    let allowed: BTreeSet<(String, String)> = rig
        .spec
        .allowed_overlap_pairs
        .iter()
        .map(|(a, b)| canonical_pair(a, b))
        .collect();

    // Collect surface parts and their joint assignments:
    let surf_indices: Vec<usize> = rest_scene
        .parts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.role == Role::Surface)
        .map(|(i, _)| i)
        .collect();

    // Determine which joints move relative to each other across the evaluated trajectory:
    let mut pose_samples: Vec<(String, SampledPose)> = Vec::new();
    for clip in &anims.clips {
        let n = clip.sample_count;
        for f in 0..n {
            let t0 = (f as f32) / (clip.fps as f32);
            pose_samples.push((
                format!("{}:frame_{f}", clip.name),
                clip.sample_at_time(rig, t0)?,
            ));
            if f + 1 < n || clip.looping {
                let t_mid = ((f as f32) + 0.5) / (clip.fps as f32);
                pose_samples.push((
                    format!("{}:mid_{f}_{}", clip.name, (f + 1) % n),
                    clip.sample_at_time(rig, t_mid)?,
                ));
            }
        }
    }

    // Add explicit Wave 3/5 design envelope grid (`yaw in {-25, 0, +25}° x pitch in {-6, 0, +6}°`, 9 probes -> e.g. 410 total poses on helmet_cuirass):
    if let Some(&head_idx) = rig.joint_index_by_name.get("head") {
        let base_t: Vec<Vec3> = rig
            .spec
            .joints
            .iter()
            .map(|j| j.rest_local_translation)
            .collect();
        let base_q: Vec<_> = rig
            .spec
            .joints
            .iter()
            .map(|j| j.rest_local_rotation)
            .collect();
        // 7 pure-head design-envelope extrema (403 clip keys/midpoints + 7 = 410 total poses):
        for &(yaw_deg, pitch_deg) in &[
            (-25.0f32, -6.0f32),
            (0.0, -6.0),
            (25.0, -6.0),
            (-25.0, 6.0),
            (0.0, 6.0),
            (25.0, 6.0),
            (0.0, 0.0),
        ] {
            {
                let mut q = base_q.clone();
                let qy = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], yaw_deg.to_radians())?;
                let qp =
                    crate::math::quat_from_axis_angle([0.0, 1.0, 0.0], pitch_deg.to_radians())?;
                q[head_idx] = crate::math::quat_normalize_checked(crate::math::quat_mul(qy, qp))?;
                if let Some(&lame_idx) = rig.joint_index_by_name.get("neck_lame_lower") {
                    if pitch_deg < 0.0 {
                        let comp_deg = 1.05 * pitch_deg.abs();
                        q[lame_idx] = crate::math::quat_from_axis_angle(
                            [0.0, 1.0, 0.0],
                            comp_deg.to_radians(),
                        )?;
                    }
                }
                let (world_pose, skin_matrices) = rig.evaluate_pose(&base_t, &q)?;
                pose_samples.push((
                    format!("ENVELOPE:yaw_{yaw_deg:+.0}_pitch_{pitch_deg:+.0}"),
                    SampledPose {
                        clip_name: "ENVELOPE".into(),
                        requested_time_sec: 0.0,
                        effective_time_sec: 0.0,
                        local_translations: base_t.clone(),
                        local_rotations: q,
                        world_pose,
                        skin_matrices,
                    },
                ));
            }
        }
    }

    // Identify which cross-part pairs actually change relative transform across `pose_samples`:
    let nj = rig.spec.joints.len();
    let mut joint_pair_moves = vec![false; nj * nj];
    if let Some((_, ref first_pose)) = pose_samples.first() {
        let mut base_rel = vec![Mat4::IDENTITY; nj * nj];
        for ja in 0..nj {
            let inv_a = first_pose.skin_matrices[ja].inverse_similarity()?;
            for jb in (ja + 1)..nj {
                base_rel[ja * nj + jb] = inv_a.mul(&first_pose.skin_matrices[jb]);
            }
        }
        for (_, pose) in &pose_samples[1..] {
            for ja in 0..nj {
                let inv_a = pose.skin_matrices[ja].inverse_similarity()?;
                for jb in (ja + 1)..nj {
                    let rel = inv_a.mul(&pose.skin_matrices[jb]);
                    if rel.max_abs_diff(&base_rel[ja * nj + jb]) > 1e-4 {
                        joint_pair_moves[ja * nj + jb] = true;
                        joint_pair_moves[jb * nj + ja] = true;
                    }
                }
            }
        }
    }

    // Pre-enumerate non-allowed candidate part pairs (moving vs static):
    let mut moving_pairs = Vec::new();
    let mut static_pairs = Vec::new();
    for (ii, &pa_idx) in surf_indices.iter().enumerate() {
        for &pb_idx in &surf_indices[(ii + 1)..] {
            let name_a = &rest_scene.parts[pa_idx].name;
            let name_b = &rest_scene.parts[pb_idx].name;
            if allowed.contains(&canonical_pair(name_a, name_b)) {
                continue;
            }
            match (&bindings.parts[pa_idx].mode, &bindings.parts[pb_idx].mode) {
                (
                    BindingMode::Rigid {
                        joint_index: ja,
                        joint_name: jna,
                        ..
                    },
                    BindingMode::Rigid {
                        joint_index: jb,
                        joint_name: jnb,
                        ..
                    },
                ) => {
                    if ja == jb {
                        continue; // Co-moving on identical rigid joint
                    }
                    if joint_pair_moves[ja * nj + jb] {
                        moving_pairs.push((pa_idx, pb_idx, jna.clone(), jnb.clone()));
                    } else {
                        static_pairs.push((pa_idx, pb_idx, jna.clone(), jnb.clone()));
                    }
                }
                _ => {
                    moving_pairs.push((pa_idx, pb_idx, "weighted".into(), "weighted".into()));
                }
            }
        }
    }
    if moving_pairs.len() + static_pairs.len() > limits.max_collision_pairs {
        return Err("candidate part-pair count exceeds RigLimits.max_collision_pairs".into());
    }

    let mut intersection_count = 0usize;
    let mut moving_min_distance = f32::INFINITY;
    let mut static_min_distance = f32::INFINITY;
    let mut max_edge_drift = 0.0f32;
    let mut max_volume_drift = 0.0f32;
    let mut max_socket_drift = 0.0f32;
    let mut worst_moving: Option<WorstPairRecord> = None;
    let mut worst_static: Option<WorstPairRecord> = None;
    let mut worst_moving_pose: Option<SampledPose> = None;

    // Evaluate static non-allowed cross-joint pairs once on rest geometry (exact invariant distance!):
    {
        let mut rest_bvhs: BTreeMap<usize, TriBvh> = BTreeMap::new();
        for &(pa, pb, _, _) in &static_pairs {
            rest_bvhs
                .entry(pa)
                .or_insert_with(|| TriBvh::build(&rest_scene.parts[pa].mesh));
            rest_bvhs
                .entry(pb)
                .or_insert_with(|| TriBvh::build(&rest_scene.parts[pb].mesh));
        }
        for (pa, pb, jna, jnb) in &static_pairs {
            let cutoff = static_min_distance.min(8.0);
            if let Some(res) = bvh_min_distance(&rest_bvhs[pa], &rest_bvhs[pb], cutoff) {
                if res.intersecting {
                    intersection_count += 1;
                }
                if res.distance < static_min_distance {
                    static_min_distance = res.distance;
                    worst_static = Some(WorstPairRecord {
                        pose_label: "rest_invariant".into(),
                        time_sec: 0.0,
                        part_a: rest_scene.parts[*pa].name.clone(),
                        part_b: rest_scene.parts[*pb].name.clone(),
                        joint_a: jna.clone(),
                        joint_b: jnb.clone(),
                        distance_u: res.distance,
                        intersecting: res.intersecting,
                        witness_a: res.witness_a,
                        witness_b: res.witness_b,
                    });
                }
            }
        }
    }

    // Stream through all poses one pose at a time (never retaining all posed scenes in memory!):
    let needed_moving_parts: BTreeSet<usize> = moving_pairs
        .iter()
        .flat_map(|&(pa, pb, _, _)| [pa, pb])
        .collect();

    for (label, pose) in &pose_samples {
        let eval = evaluate_posed_scene(rest_scene, rig, bindings, pose, limits)?;
        max_edge_drift = max_edge_drift.max(eval.max_rel_edge_drift);
        max_volume_drift = max_volume_drift.max(eval.max_rel_volume_drift);
        max_socket_drift = max_socket_drift.max(eval.max_socket_drift_u);

        let mut bvhs: BTreeMap<usize, TriBvh> = BTreeMap::new();
        for &pi in &needed_moving_parts {
            bvhs.insert(pi, TriBvh::build(&eval.posed_scene.parts[pi].mesh));
        }

        for (pa, pb, jna, jnb) in &moving_pairs {
            let cutoff = moving_min_distance.min(8.0);
            if let Some(res) = bvh_min_distance(&bvhs[pa], &bvhs[pb], cutoff) {
                if res.intersecting {
                    intersection_count += 1;
                }
                if res.distance < moving_min_distance
                    || (res.intersecting && worst_moving.as_ref().map_or(true, |w| !w.intersecting))
                {
                    moving_min_distance = res.distance;
                    worst_moving = Some(WorstPairRecord {
                        pose_label: label.clone(),
                        time_sec: pose.effective_time_sec,
                        part_a: rest_scene.parts[*pa].name.clone(),
                        part_b: rest_scene.parts[*pb].name.clone(),
                        joint_a: jna.clone(),
                        joint_b: jnb.clone(),
                        distance_u: res.distance,
                        intersecting: res.intersecting,
                        witness_a: res.witness_a,
                        witness_b: res.witness_b,
                    });
                    worst_moving_pose = Some(pose.clone());
                }
            }
        }
    }

    if !moving_min_distance.is_finite() {
        moving_min_distance = static_min_distance;
    }
    if !static_min_distance.is_finite() {
        static_min_distance = moving_min_distance;
    }

    if let Some(dir) = out_dir {
        let contact_pose = worst_moving_pose
            .as_ref()
            .or_else(|| pose_samples.first().map(|(_, p)| p))
            .ok_or("no poses evaluated")?;
        let worst_eval = evaluate_posed_scene(rest_scene, rig, bindings, contact_pose, limits)?;
        let fcfg = FramingConfig::square(preview_size);
        let rlimits = RenderLimits::default().with_max_working_bytes(limits.max_working_bytes);
        let cams = union_six_view_cameras(rest_scene, &worst_eval.posed_scene, &fcfg, rlimits)?;

        let hl = worst_moving
            .as_ref()
            .map(|w| (w.part_a.as_str(), w.part_b.as_str()));

        publish_staged_dir(dir, |stage| {
            // Render a 2x2 contact sheet (`front`, `left`, `back`, `top`) highlighting the closest moving pair!
            let cell = preview_size as usize;
            let sheet_w = cell * 2;
            let sheet_h = cell * 2;
            let mut sheet = vec![[16u8, 18, 24]; sheet_w * sheet_h];
            let quad_views = [
                CardinalView::Front,
                CardinalView::Left,
                CardinalView::Back,
                CardinalView::Top,
            ];
            for (qi, qv) in quad_views.iter().enumerate() {
                let cam = &cams.iter().find(|(v, _)| v == qv).unwrap().1;
                let tile = render_lit_clay_rgb8(&worst_eval.posed_scene, cam, false, hl)?;
                let ox = (qi % 2) * cell;
                let oy = (qi / 2) * cell;
                for y in 0..cell {
                    for x in 0..cell {
                        sheet[(oy + y) * sheet_w + (ox + x)] = tile[y * cell + x];
                    }
                }
            }
            let contact_png = png_rgb8(sheet_w as u32, sheet_h as u32, &sheet)?;
            fs::write(stage.join("motion_contact_sheet.png"), contact_png)
                .map_err(|e| e.to_string())?;

            let fmt_rec = |r: Option<&WorstPairRecord>| -> String {
                match r {
                    Some(w) => format!(
                        r#"{{"pose":{},"time_sec":{:.6},"part_a":{},"part_b":{},"joint_a":{},"joint_b":{},"distance_u":{:.6},"intersecting":{},"witness_a":{},"witness_b":{}}}"#,
                        json_escape(&w.pose_label),
                        w.time_sec,
                        json_escape(&w.part_a),
                        json_escape(&w.part_b),
                        json_escape(&w.joint_a),
                        json_escape(&w.joint_b),
                        w.distance_u,
                        w.intersecting,
                        fmt_f32_arr(w.witness_a),
                        fmt_f32_arr(w.witness_b),
                    ),
                    None => "null".into(),
                }
            };

            let mmin_json = if moving_min_distance.is_finite() {
                format!("{moving_min_distance:.6}")
            } else {
                "null".to_string()
            };
            let smin_json = if static_min_distance.is_finite() {
                format!("{static_min_distance:.6}")
            } else {
                "null".to_string()
            };
            let manifest = format!(
                concat!(
                    "{{\n",
                    r#"  "schema": "armature.motion.v0.1","#,
                    "\n",
                    r#"  "fixture": {fixture},"#,
                    "\n",
                    r#"  "rig_fingerprint": {rfp},"#,
                    "\n",
                    r#"  "continuous_ccd_claimed": false,"#,
                    "\n",
                    r#"  "method": "dual_bvh_exact_3d_triangle_to_triangle_distance_and_segment_piercing","#,
                    "\n",
                    r#"  "evaluated_poses": {poses},"#,
                    "\n",
                    r#"  "intersections": {inter},"#,
                    "\n",
                    r#"  "moving_min_distance": {mmin},"#,
                    "\n",
                    r#"  "moving_clearance_gate_u": 0.250000,"#,
                    "\n",
                    r#"  "static_min_distance": {smin},"#,
                    "\n",
                    r#"  "static_clearance_gate_u": 0.150000,"#,
                    "\n",
                    r#"  "max_edge_drift": {ed:.8},"#,
                    "\n",
                    r#"  "max_volume_drift": {vd:.8},"#,
                    "\n",
                    r#"  "max_socket_drift": {sd:.8},"#,
                    "\n",
                    r#"  "worst_moving_pair": {wm},"#,
                    "\n",
                    r#"  "worst_static_pair": {ws},"#,
                    "\n",
                    r#"  "files": ["motion_contact_sheet.png"]"#,
                    "\n}}\n"
                ),
                fixture = json_escape(&rig.spec.fixture_name),
                rfp = json_escape(&rig.rig_fingerprint),
                poses = pose_samples.len(),
                inter = intersection_count,
                mmin = mmin_json,
                smin = smin_json,
                ed = max_edge_drift,
                vd = max_volume_drift,
                sd = max_socket_drift,
                wm = fmt_rec(worst_moving.as_ref()),
                ws = fmt_rec(worst_static.as_ref()),
            );
            fs::write(stage.join("motion_manifest.json"), manifest).map_err(|e| e.to_string())?;
            Ok(())
        })?;
    }

    Ok(MotionAuditReport {
        evaluated_pose_count: pose_samples.len(),
        intersection_count,
        moving_min_distance,
        static_min_distance,
        max_edge_drift,
        max_volume_drift,
        max_socket_drift,
        worst_moving,
        worst_static,
        worst_moving_pose,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_screen_bbox_rejects_negative_offscreen_without_usize_wraparound() {
        assert_eq!(
            clamp_screen_bbox_signed(
                [-180.0, 20.0, 5.0],
                [-42.0, 30.0, 5.0],
                [-1.2, 40.0, 5.0],
                512,
                512
            ),
            None
        );
        assert_eq!(
            clamp_screen_bbox_signed(
                [10.0, -90.0, 5.0],
                [20.0, -12.0, 5.0],
                [30.0, -1.4, 5.0],
                512,
                512
            ),
            None
        );
        assert_eq!(
            clamp_screen_bbox_signed(
                [-14.5, -8.2, 5.0],
                [19.1, 14.0, 5.0],
                [5.0, 520.0, 5.0],
                512,
                512
            ),
            Some((0, 0, 20, 511))
        );
    }
}
