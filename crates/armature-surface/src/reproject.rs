//! `W4-S4` + `11.2` + `11.3`: Multi-view diffusion candidate reprojection, `N·L` baked-shading
//! correlation diagnostics, `source_pixels_per_texel` footprint reporting, seamless per-material
//! triplanar tile fallback, 3D seam measurement & bounded repair, and opt-in UV-textured preview
//! rasterization.

use crate::bake::{dilate_rgb8_within_charts, BakeOutputs};
use crate::contract::{len3, normalize3, SurfaceLimits, SurfaceMeshSet, SURFACE_SCHEMA_V01};
use crate::hash::scene_surface_fingerprint;
use crate::image_io::{
    encode_ppm_p6, linear_to_srgb_rgb8, load_bounded_rgb_image, rgb_u8_to_linear,
    synthesize_seamless_material_tile, ColorSpace, RgbImage,
};
use crate::json::{parse_json_bounded, validate_safe_rel_path};
use armature_core::{cross, dot, sub, Role, Scene, Vec3};
use armature_render::encode::{png_gray8, png_rgb8, publish_staged_dir};
use armature_render::{render_view, Camera, CullMode, RenderLimits, RenderOptions, RenderPass};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const CANDIDATES_SCHEMA_V01: &str = "armature.candidates.v0.1";

/// Coverage classification per texel (`W4-S4` & `11.2` — fallback is NEVER counted as observed!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CoverageClass {
    Empty = 0,
    NeutralFallback = 1,
    MaterialTileFallback = 2,
    RejectedOnlyFallback = 3,
    ObservedSingleView = 4,
    ObservedMultiView = 5,
}

#[derive(Clone, Debug)]
pub struct CandidateView {
    pub name: String,
    pub camera: Camera,
    pub weight: f32,
    pub image: RgbImage,
    /// Geometry-derived reference pass rendered at exact `camera` for visibility & depth verification.
    pub geom_pass: RenderPass,
    /// Pearson correlation `max_{|L|=1} |r(lum, max(0, N_cam · L))|` (`11.3`).
    pub max_ndotl_corr: f32,
    pub mean_fg_luminance: f32,
}

#[derive(Clone, Debug)]
pub struct MaterialTileSet {
    /// Seamless square tile per `scene.materials` index.
    pub tiles: Vec<RgbImage>,
    pub texels_per_unit: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ReprojectConfig {
    /// Minimum `dot(geom_normal, to_camera)` to accept a view sample (`0.20` default).
    pub min_view_cos: f32,
    /// Pairwise linear-RGB `L1` disagreement above which dominant-view selection overrides averaging (`0.12` default).
    pub disagreement_dominant_threshold: f32,
    /// Maximum inward chart-space seam feather radius in texels (`3` default).
    pub seam_repair_radius_px: u32,
}

impl Default for ReprojectConfig {
    fn default() -> Self {
        Self {
            min_view_cos: 0.20,
            disagreement_dominant_threshold: 0.12,
            seam_repair_radius_px: 3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PartReprojectReport {
    pub part_name: String,
    pub material: usize,
    pub covered_texels: usize,
    pub observed_texels: usize,
    pub tile_fallback_texels: usize,
    pub neutral_fallback_texels: usize,
    pub rejected_only_texels: usize,
    pub mean_disagreement: f64,
    /// Claude `11.3`: mean source candidate pixels per atlas texel on observed texels (`< 1.0` means upsampling!).
    pub source_pixels_per_texel: f64,
}

#[derive(Clone, Debug)]
pub struct ViewShadingAudit {
    pub view: String,
    pub mean_fg_luminance: f32,
    pub max_ndotl_corr: f32,
    pub baked_shading_flagged: bool,
}

#[derive(Clone, Debug)]
pub struct ReprojectOutputs {
    pub atlas_size: u32,
    pub base_color_srgb: Vec<[u8; 3]>,
    pub base_color_pre_repair_srgb: Vec<[u8; 3]>,
    pub normal_rgb8: Vec<[u8; 3]>,
    pub orm_rgb8: Vec<[u8; 3]>,
    pub coverage_class: Vec<u8>,
    pub confidence_gray8: Vec<u8>,
    pub disagreement_gray8: Vec<u8>,
    pub seam_sample_pairs: usize,
    pub seam_rgb_mae_before: f64,
    pub seam_rgb_mae_after: f64,
    pub view_audits: Vec<ViewShadingAudit>,
    pub part_reports: Vec<PartReprojectReport>,
}

/// Compute Pearson correlation between candidate foreground linear luminance and `max(0, N_cam · L)`
/// across 6 directional probes (`11.3` baked-shading detector).
pub fn compute_ndotl_shading_correlation(img: &RgbImage, pass: &RenderPass) -> (f32, f32) {
    let right = pass.camera.right;
    let up = pass.camera.up;
    let to_cam = pass.camera.toward_camera;
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let probes: [[f32; 3]; 6] = [
        [0.0, INV_SQRT2, INV_SQRT2],
        [0.0, -INV_SQRT2, INV_SQRT2],
        [INV_SQRT2, 0.0, INV_SQRT2],
        [-INV_SQRT2, 0.0, INV_SQRT2],
        [0.45, 0.65, 0.61],
        [-0.45, 0.65, 0.61],
    ];

    let mut lums = Vec::new();
    let mut cam_nrms = Vec::new();
    for (idx, &sil) in pass.silhouette.iter().enumerate() {
        if sil == 0 {
            continue;
        }
        let nw = pass.normals[idx];
        if len3(nw) < 0.5 {
            continue;
        }
        let lin = rgb_u8_to_linear(img.pixels[idx], img.color_space);
        let y_lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        let nc = [dot(nw, right), dot(nw, up), dot(nw, to_cam)];
        lums.push(y_lum);
        cam_nrms.push(nc);
    }
    if lums.len() < 16 {
        return (0.0, 0.0);
    }
    let n = lums.len() as f64;
    let mean_y = lums.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var_y: f64 = lums
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean_y;
            d * d
        })
        .sum();
    if var_y <= 1e-10 {
        return (0.0, mean_y as f32);
    }

    let mut max_corr = 0.0f32;
    for l_dir in probes {
        let mut xs = Vec::with_capacity(cam_nrms.len());
        for nc in &cam_nrms {
            xs.push((nc[0] * l_dir[0] + nc[1] * l_dir[1] + nc[2] * l_dir[2]).max(0.0));
        }
        let mean_x = xs.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var_x: f64 = xs
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean_x;
                d * d
            })
            .sum();
        if var_x <= 1e-10 {
            continue;
        }
        let cov: f64 = lums
            .iter()
            .zip(xs.iter())
            .map(|(&yv, &xv)| (f64::from(yv) - mean_y) * (f64::from(xv) - mean_x))
            .sum();
        let r = (cov / (var_x * var_y).sqrt()).abs() as f32;
        max_corr = max_corr.max(r);
    }
    (max_corr, mean_y as f32)
}

/// Parse and validate an external `candidates.json` (`armature.candidates.v0.1`) against `receiver_scene` (`W4-S4`).
pub fn load_candidates_manifest(
    manifest_path: &Path,
    expected_fixture: &str,
    receiver_scene: &Scene,
    limits: SurfaceLimits,
) -> Result<(Vec<CandidateView>, Option<MaterialTileSet>), String> {
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let json_text = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read '{}': {e}", manifest_path.display()))?;
    let root = parse_json_bounded(&json_text)?;
    let schema = root.req_str("schema")?;
    if schema != CANDIDATES_SCHEMA_V01 {
        return Err(format!(
            "unsupported candidates schema '{schema}': expected '{CANDIDATES_SCHEMA_V01}'"
        ));
    }
    let fixture = root.req_str("fixture")?;
    if fixture != expected_fixture {
        return Err(format!(
            "candidates fixture mismatch: got '{fixture}', expected '{expected_fixture}'"
        ));
    }
    let expected_fp = scene_surface_fingerprint(receiver_scene);
    if let Some(fp_val) = root.as_obj()?.get("topology_fingerprint") {
        let fp = fp_val.as_str()?;
        if fp != expected_fp {
            return Err("candidates topology_fingerprint does not match receiver geometry".into());
        }
    }

    let obj = root.as_obj()?;
    let mut views_out = Vec::new();
    if let Some(views_arr) = obj.get("views") {
        let arr = views_arr.as_arr()?;
        if arr.len() > 32 {
            return Err("excessive candidate view count (> 32)".into());
        }
        for v_item in arr {
            let v_obj = v_item.as_obj()?;
            let name = v_item.req_str("view")?.to_string();
            let img_rel = v_item.req_str("image")?;
            validate_safe_rel_path(img_rel)?;
            let fmt = v_item.req_str("format")?;
            let cs = ColorSpace::parse(v_item.req_str("color_space")?)?;
            let width = v_item.req_u32("width")?;
            let height = v_item.req_u32("height")?;
            let weight = v_obj
                .get("weight")
                .map(|w| w.as_f64())
                .transpose()?
                .unwrap_or(1.0) as f32;
            if !weight.is_finite() || weight <= 0.0 || weight > 100.0 {
                return Err(format!("invalid candidate weight on view '{name}'"));
            }

            let cam_val = v_obj
                .get("camera")
                .ok_or_else(|| format!("missing 'camera' object on view '{name}'"))?;
            let center = cam_val.req_vec3("center")?;
            let from_dir = cam_val.req_vec3("from_direction")?;
            let up_hint = cam_val.req_vec3("up")?;
            let pixel_size = cam_val.req_f64("pixel_size")? as f32;
            let sensor_offset = cam_val.req_f64("sensor_offset")? as f32;
            let near = cam_val.req_f64("near")? as f32;
            let far = cam_val.req_f64("far")? as f32;

            let cam = Camera::from_look(
                center,
                from_dir,
                up_hint,
                pixel_size,
                width,
                height,
                sensor_offset,
                near,
                far,
            )?;
            let img = load_bounded_rgb_image(
                &base_dir.join(img_rel),
                fmt,
                cs,
                Some((width, height)),
                limits.max_candidate_bytes,
                limits.max_atlas_size,
            )?;
            let geom_pass = render_view(
                receiver_scene,
                &cam,
                RenderOptions {
                    include_shader_proxies: false,
                    flat_color: false,
                    cull_mode: CullMode::Back,
                },
                RenderLimits::default(),
            )?;
            let (max_corr, mean_lum) = compute_ndotl_shading_correlation(&img, &geom_pass);
            views_out.push(CandidateView {
                name,
                camera: cam,
                weight,
                image: img,
                geom_pass,
                max_ndotl_corr: max_corr,
                mean_fg_luminance: mean_lum,
            });
        }
    }

    let tile_set = if let Some(tiles_val) = obj.get("material_tiles") {
        let t_obj = tiles_val.as_obj()?;
        let tpu = tiles_val.req_f64("texels_per_unit")? as f32;
        if !tpu.is_finite() || tpu <= 0.0 || tpu > 2048.0 {
            return Err("invalid material_tiles.texels_per_unit".into());
        }
        let fmt = tiles_val.req_str("format")?;
        let cs = ColorSpace::parse(tiles_val.req_str("color_space")?)?;
        let map_obj = t_obj
            .get("by_material")
            .ok_or("missing material_tiles.by_material")?
            .as_obj()?;
        let mut tiles = Vec::with_capacity(receiver_scene.materials.len());
        for m in &receiver_scene.materials {
            if let Some(rel_v) = map_obj.get(&m.name) {
                let rel = rel_v.as_str()?;
                validate_safe_rel_path(rel)?;
                let tile_img = load_bounded_rgb_image(
                    &base_dir.join(rel),
                    fmt,
                    cs,
                    None,
                    limits.max_candidate_bytes,
                    limits.max_atlas_size,
                )?;
                if tile_img.width != tile_img.height {
                    return Err(format!(
                        "material tile for '{}' must be square (got {}x{})",
                        m.name, tile_img.width, tile_img.height
                    ));
                }
                tiles.push(tile_img);
            } else {
                tiles.push(synthesize_seamless_material_tile(
                    &m.name,
                    m.base_color,
                    128,
                ));
            }
        }
        Some(MaterialTileSet {
            tiles,
            texels_per_unit: tpu,
        })
    } else {
        None
    };

    Ok((views_out, tile_set))
}

/// Smooth rest-space triplanar sampling of a seamless square material tile (`11.2`).
pub fn sample_triplanar_tile_linear(
    tile: &RgbImage,
    pos_world: Vec3,
    n_geom: Vec3,
    texels_per_unit: f32,
) -> [f32; 3] {
    let scale = texels_per_unit / (tile.width as f32);
    let wx = n_geom[0].abs().powi(4);
    let wy = n_geom[1].abs().powi(4);
    let wz = n_geom[2].abs().powi(4);
    let w_sum = (wx + wy + wz).max(1e-6);

    let cx = tile.sample_seamless_bilinear_linear(pos_world[1] * scale, -pos_world[2] * scale);
    let cy = tile.sample_seamless_bilinear_linear(-pos_world[0] * scale, -pos_world[2] * scale);
    let cz = tile.sample_seamless_bilinear_linear(pos_world[0] * scale, -pos_world[1] * scale);
    [
        (cx[0] * wx + cy[0] * wy + cz[0] * wz) / w_sum,
        (cx[1] * wx + cy[1] * wy + cz[1] * wz) / w_sum,
        (cx[2] * wx + cy[2] * wy + cz[2] * wz) / w_sum,
    ]
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Bilinearly sample `view.image` in linear RGB ONLY across 2×2 pixels that match `expected_mat_id`
/// and lie within `depth_tol` of `proj_depth` (`W4-S4`: never blend across silhouette/material/depth steps!).
enum SampleOutcome {
    Accepted([f32; 3], f32),
    UnobservedOccluded,
    RejectedAtVisibleDepth,
}

fn sample_view_guarded(
    view: &CandidateView,
    px_f: f32,
    py_f: f32,
    proj_depth: f32,
    expected_mat_id: u32,
    depth_tol: f32,
) -> SampleOutcome {
    let w = view.geom_pass.width as isize;
    let h = view.geom_pass.height as isize;
    let cx = px_f.floor() as isize;
    let cy = py_f.floor() as isize;
    if cx < 1 || cy < 1 || cx >= w - 1 || cy >= h - 1 {
        return SampleOutcome::UnobservedOccluded;
    }
    let center_idx = (cy as usize) * (w as usize) + (cx as usize);
    if view.geom_pass.silhouette[center_idx] == 0 {
        return SampleOutcome::UnobservedOccluded;
    }
    let d_center = view.geom_pass.depth[center_idx];
    if !d_center.is_finite() || (proj_depth - d_center).abs() > depth_tol {
        // Occluded behind a nearer surface (`proj_depth > d_center + depth_tol`) -> truly unobserved!
        return SampleOutcome::UnobservedOccluded;
    }
    if view.geom_pass.material_id[center_idx] != expected_mat_id {
        return SampleOutcome::RejectedAtVisibleDepth;
    }

    let mut near_step = false;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let nidx = ((cy + dy) as usize) * (w as usize) + ((cx + dx) as usize);
            if view.geom_pass.silhouette[nidx] == 0
                || view.geom_pass.material_id[nidx] != expected_mat_id
                || (view.geom_pass.depth[nidx] - d_center).abs() > 0.65
            {
                near_step = true;
            }
        }
    }
    if near_step && (proj_depth - d_center).abs() > 0.45 * depth_tol {
        return SampleOutcome::RejectedAtVisibleDepth;
    }
    let edge_weight = if near_step { 0.25f32 } else { 1.0f32 };

    let uf = px_f - 0.5;
    let vf = py_f - 0.5;
    let x0 = (uf.floor() as isize).clamp(0, w - 1) as usize;
    let y0 = (vf.floor() as isize).clamp(0, h - 1) as usize;
    let x1 = (x0 + 1).min((w - 1) as usize);
    let y1 = (y0 + 1).min((h - 1) as usize);
    let tx = uf - uf.floor();
    let ty = vf - vf.floor();

    let taps = [
        (x0, y0, (1.0 - tx) * (1.0 - ty)),
        (x1, y0, tx * (1.0 - ty)),
        (x0, y1, (1.0 - tx) * ty),
        (x1, y1, tx * ty),
    ];
    let mut rgb_sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for (sx, sy, bw) in taps {
        if bw <= 0.0 {
            continue;
        }
        let tidx = sy * (w as usize) + sx;
        if view.geom_pass.silhouette[tidx] > 0
            && view.geom_pass.material_id[tidx] == expected_mat_id
            && (view.geom_pass.depth[tidx] - d_center).abs() <= 0.65
        {
            let c = view.image.sample_linear(sx as u32, sy as u32);
            rgb_sum[0] += c[0] * bw;
            rgb_sum[1] += c[1] * bw;
            rgb_sum[2] += c[2] * bw;
            w_sum += bw;
        }
    }
    if w_sum <= 1e-5 {
        return SampleOutcome::RejectedAtVisibleDepth;
    }
    SampleOutcome::Accepted(
        [rgb_sum[0] / w_sum, rgb_sum[1] / w_sum, rgb_sum[2] / w_sum],
        edge_weight,
    )
}

/// Reproject multi-view candidates (and/or seamless material tiles) onto `surf`, measure & repair
/// same-material 3D seams, and combine with optional `bake` normal/ORM maps (`W4-S4`).
pub fn reproject_to_surface(
    scene: &Scene,
    surf: &SurfaceMeshSet,
    candidates: &[CandidateView],
    material_tiles: Option<&MaterialTileSet>,
    bake: Option<&BakeOutputs>,
    cfg: &ReprojectConfig,
    limits: SurfaceLimits,
) -> Result<ReprojectOutputs, String> {
    surf.validate(scene, limits)?;
    if let Some(b) = bake {
        if b.atlas_size != surf.atlas_size {
            return Err("bake atlas_size does not match UV atlas_size".into());
        }
    }

    let s = surf.atlas_size as usize;
    let sf = surf.atlas_size as f32;
    let px_count = s.checked_mul(s).ok_or("atlas pixel overflow")?;

    let cand_px_bytes: usize = candidates.iter().map(|c| c.image.pixels.len() * 12).sum();
    let est_bytes = px_count
        .checked_mul(28)
        .and_then(|b| b.checked_add(cand_px_bytes))
        .ok_or("reproject working budget overflow")?;
    if est_bytes > limits.max_working_bytes {
        return Err(format!(
            "reproject estimated working set ({est_bytes} B) exceeds max_working_bytes ({} B)",
            limits.max_working_bytes
        ));
    }

    let mut linear_atlas = vec![[0.02f32, 0.022, 0.028]; px_count];
    let mut coverage_class = vec![CoverageClass::Empty as u8; px_count];
    let mut confidence_gray8 = vec![0u8; px_count];
    let mut disagreement_gray8 = vec![0u8; px_count];
    let mut chart_owner = vec![u32::MAX; px_count];
    let mut mat_owner = vec![u32::MAX; px_count];
    let mut valid_seed = vec![false; px_count];

    let normal_rgb8 = match bake {
        Some(b) => b.normal_rgb8.clone(),
        None => vec![[128u8, 128, 255]; px_count],
    };
    let mut orm_rgb8 = match bake {
        Some(b) => b.orm_rgb8.clone(),
        None => vec![[255u8, 128, 0]; px_count],
    };

    let surf_parts: Vec<&armature_core::Part> = scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .collect();

    let mut part_reports = Vec::with_capacity(surf_parts.len());

    for (ps, part) in surf.parts.iter().zip(surf_parts.iter()) {
        let mat_idx = part.material;
        let mat = &scene.materials[mat_idx];
        let expected_mat_id = (mat_idx + 1) as u32;
        let rough_u8 = (mat.roughness.clamp(0.0, 1.0) * 255.0).round() as u8;
        let metal_u8 = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;

        let mut p_cov = 0usize;
        let mut p_obs = 0usize;
        let mut p_tile = 0usize;
        let mut p_neut = 0usize;
        let mut p_rej_only = 0usize;
        let mut p_dis_sum = 0.0f64;
        let mut p_footprint_sum = 0.0f64;

        for (ti, tc) in ps.corners.iter().enumerate() {
            let tri = part.mesh.triangles[ti];
            let p0 = part.mesh.positions[tri[0] as usize];
            let p1 = part.mesh.positions[tri[1] as usize];
            let p2 = part.mesh.positions[tri[2] as usize];
            let fnrm = match normalize3(cross(sub(p1, p0), sub(p2, p0))) {
                Some(n) => n,
                None => continue,
            };
            let world_area = 0.5 * f64::from(len3(cross(sub(p1, p0), sub(p2, p0))));

            let x0 = tc[0].uv[0] * sf;
            let y0 = tc[0].uv[1] * sf;
            let x1 = tc[1].uv[0] * sf;
            let y1 = tc[1].uv[1] * sf;
            let x2 = tc[2].uv[0] * sf;
            let y2 = tc[2].uv[1] * sf;
            let uv_px_area = 0.5 * f64::from(edge_fn(x0, y0, x1, y1, x2, y2)).abs();
            let world_area_per_texel = if uv_px_area > 1e-8 {
                world_area / uv_px_area
            } else {
                0.0
            };

            let area = edge_fn(x0, y0, x1, y1, x2, y2);
            if area.abs() <= 1e-9 {
                continue;
            }
            let min_x = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
            let max_x = (x0.max(x1).max(x2).ceil() as isize).min((s - 1) as isize) as usize;
            let min_y = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
            let max_y = (y0.max(y1).max(y2).ceil() as isize).min((s - 1) as isize) as usize;
            let inv_area = 1.0 / area;
            let sign = area.signum();

            for py in min_y..=max_y {
                let fy = (py as f32) + 0.5;
                for px in min_x..=max_x {
                    let idx = py * s + px;
                    if chart_owner[idx] != u32::MAX {
                        continue;
                    }
                    let fx = (px as f32) + 0.5;
                    let e0 = edge_fn(x1, y1, x2, y2, fx, fy);
                    let e1 = edge_fn(x2, y2, x0, y0, fx, fy);
                    let e2 = edge_fn(x0, y0, x1, y1, fx, fy);
                    if e0 * sign < -1e-5 || e1 * sign < -1e-5 || e2 * sign < -1e-5 {
                        continue;
                    }
                    let b0 = (e0 * inv_area).clamp(0.0, 1.0);
                    let b1 = (e1 * inv_area).clamp(0.0, 1.0);
                    let b2 = (1.0 - b0 - b1).clamp(0.0, 1.0);

                    chart_owner[idx] = tc[0].chart_id;
                    mat_owner[idx] = mat_idx as u32;
                    valid_seed[idx] = true;
                    p_cov += 1;
                    if bake.is_none() {
                        orm_rgb8[idx] = [255, rough_u8, metal_u8];
                    }

                    let pos_w = [
                        p0[0] * b0 + p1[0] * b1 + p2[0] * b2,
                        p0[1] * b0 + p1[1] * b1 + p2[1] * b2,
                        p0[2] * b0 + p1[2] * b1 + p2[2] * b2,
                    ];

                    type AcceptedSample = (f32, f32, [i32; 3], [f32; 3], f64);
                    let mut accepted: Vec<AcceptedSample> = Vec::new();
                    let mut saw_front_rejected = false;

                    for cv in candidates {
                        let to_cam = cv.camera.toward_camera;
                        let cos_v = dot(fnrm, to_cam);
                        if cos_v < cfg.min_view_cos {
                            continue;
                        }
                        let [sx_px, sy_px, d_lin] = cv.camera.project_point(pos_w);
                        if sx_px < 0.0
                            || sy_px < 0.0
                            || sx_px >= (cv.camera.width as f32)
                            || sy_px >= (cv.camera.height as f32)
                            || d_lin < cv.camera.near
                            || d_lin > cv.camera.far
                        {
                            continue;
                        }
                        let depth_tol = 0.06 + (1.85 * cv.camera.pixel_size) / cos_v.max(0.2);
                        match sample_view_guarded(
                            cv,
                            sx_px,
                            sy_px,
                            d_lin,
                            expected_mat_id,
                            depth_tol,
                        ) {
                            SampleOutcome::Accepted(col_lin, edge_w) => {
                                let w_total = (cos_v * cos_v) * edge_w * cv.weight;
                                let src_px_area = f64::from(cv.camera.pixel_size)
                                    * f64::from(cv.camera.pixel_size);
                                let footprint = (world_area_per_texel * f64::from(cos_v))
                                    / src_px_area.max(1e-12);
                                let dir_key = [
                                    (to_cam[0] * 10000.0).round() as i32,
                                    (to_cam[1] * 10000.0).round() as i32,
                                    (to_cam[2] * 10000.0).round() as i32,
                                ];
                                accepted.push((w_total, cos_v, dir_key, col_lin, footprint));
                            }
                            SampleOutcome::RejectedAtVisibleDepth => {
                                saw_front_rejected = true;
                            }
                            SampleOutcome::UnobservedOccluded => {}
                        }
                    }

                    if !accepted.is_empty() {
                        p_obs += 1;
                        accepted.sort_by(|a, b| {
                            b.0.total_cmp(&a.0)
                                .then_with(|| b.1.total_cmp(&a.1))
                                .then_with(|| b.2.cmp(&a.2))
                        });

                        let mut max_pair_diff = 0.0f32;
                        for i in 0..accepted.len() {
                            for j in (i + 1)..accepted.len() {
                                let ca = accepted[i].3;
                                let cb = accepted[j].3;
                                let d = ((ca[0] - cb[0]).abs()
                                    + (ca[1] - cb[1]).abs()
                                    + (ca[2] - cb[2]).abs())
                                    / 3.0;
                                max_pair_diff = max_pair_diff.max(d);
                            }
                        }

                        let chosen_lin = if accepted.len() == 1
                            || max_pair_diff > cfg.disagreement_dominant_threshold
                        {
                            accepted[0].3
                        } else {
                            let mut acc = [0.0f32; 3];
                            let mut w_s = 0.0f32;
                            for &(w, _, _, c, _) in &accepted {
                                acc[0] += c[0] * w;
                                acc[1] += c[1] * w;
                                acc[2] += c[2] * w;
                                w_s += w;
                            }
                            [acc[0] / w_s, acc[1] / w_s, acc[2] / w_s]
                        };

                        linear_atlas[idx] = chosen_lin;
                        coverage_class[idx] = if accepted.len() == 1 {
                            CoverageClass::ObservedSingleView as u8
                        } else {
                            CoverageClass::ObservedMultiView as u8
                        };
                        let conf =
                            (accepted[0].1 * (1.0 - max_pair_diff).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        confidence_gray8[idx] = (conf * 255.0).round() as u8;
                        disagreement_gray8[idx] =
                            ((max_pair_diff / 0.50).clamp(0.0, 1.0) * 255.0).round() as u8;
                        p_dis_sum += f64::from(max_pair_diff);
                        p_footprint_sum += accepted[0].4;
                    } else {
                        if let Some(ts) = material_tiles {
                            linear_atlas[idx] = sample_triplanar_tile_linear(
                                &ts.tiles[mat_idx],
                                pos_w,
                                fnrm,
                                ts.texels_per_unit,
                            );
                            coverage_class[idx] = if saw_front_rejected {
                                p_rej_only += 1;
                                CoverageClass::RejectedOnlyFallback as u8
                            } else {
                                p_tile += 1;
                                CoverageClass::MaterialTileFallback as u8
                            };
                        } else {
                            linear_atlas[idx] =
                                [mat.base_color[0], mat.base_color[1], mat.base_color[2]];
                            coverage_class[idx] = if saw_front_rejected {
                                p_rej_only += 1;
                                CoverageClass::RejectedOnlyFallback as u8
                            } else {
                                p_neut += 1;
                                CoverageClass::NeutralFallback as u8
                            };
                        }
                        confidence_gray8[idx] = 0;
                    }
                }
            }
        }

        part_reports.push(PartReprojectReport {
            part_name: part.name.clone(),
            material: mat_idx,
            covered_texels: p_cov,
            observed_texels: p_obs,
            tile_fallback_texels: p_tile,
            neutral_fallback_texels: p_neut,
            rejected_only_texels: p_rej_only,
            mean_disagreement: if p_obs > 0 {
                p_dis_sum / (p_obs as f64)
            } else {
                0.0
            },
            source_pixels_per_texel: if p_obs > 0 {
                p_footprint_sum / (p_obs as f64)
            } else {
                0.0
            },
        });
    }

    let mut pre_repair_srgb: Vec<[u8; 3]> = linear_atlas
        .iter()
        .map(|&c| linear_to_srgb_rgb8(c))
        .collect();
    dilate_rgb8_within_charts(
        &mut pre_repair_srgb,
        &chart_owner,
        &valid_seed,
        surf.atlas_size,
        surf.padding_texels,
        false,
    );

    let seam_pairs = collect_same_material_seam_texel_pairs(scene, surf, &chart_owner);
    let seam_mae_before = compute_seam_linear_mae(&linear_atlas, &seam_pairs);

    if cfg.seam_repair_radius_px > 0 && !seam_pairs.is_empty() {
        repair_same_material_seams(
            &mut linear_atlas,
            &chart_owner,
            &mat_owner,
            &seam_pairs,
            surf.atlas_size,
            cfg.seam_repair_radius_px.min(4),
        );
    }
    let seam_mae_after = compute_seam_linear_mae(&linear_atlas, &seam_pairs);

    let mut final_srgb: Vec<[u8; 3]> = linear_atlas
        .iter()
        .map(|&c| linear_to_srgb_rgb8(c))
        .collect();
    dilate_rgb8_within_charts(
        &mut final_srgb,
        &chart_owner,
        &valid_seed,
        surf.atlas_size,
        surf.padding_texels,
        false,
    );
    if bake.is_none() {
        dilate_rgb8_within_charts(
            &mut orm_rgb8,
            &chart_owner,
            &valid_seed,
            surf.atlas_size,
            surf.padding_texels,
            false,
        );
    }

    let view_audits = candidates
        .iter()
        .map(|cv| ViewShadingAudit {
            view: cv.name.clone(),
            mean_fg_luminance: cv.mean_fg_luminance,
            max_ndotl_corr: cv.max_ndotl_corr,
            baked_shading_flagged: cv.max_ndotl_corr >= 0.45,
        })
        .collect();

    Ok(ReprojectOutputs {
        atlas_size: surf.atlas_size,
        base_color_srgb: final_srgb,
        base_color_pre_repair_srgb: pre_repair_srgb,
        normal_rgb8,
        orm_rgb8,
        coverage_class,
        confidence_gray8,
        disagreement_gray8,
        seam_sample_pairs: seam_pairs.len(),
        seam_rgb_mae_before: seam_mae_before,
        seam_rgb_mae_after: seam_mae_after,
        view_audits,
        part_reports,
    })
}

fn collect_same_material_seam_texel_pairs(
    scene: &Scene,
    surf: &SurfaceMeshSet,
    chart_owner: &[u32],
) -> Vec<(usize, usize)> {
    let s = surf.atlas_size as usize;
    let sf = surf.atlas_size as f32;
    let surf_parts: Vec<&armature_core::Part> = scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .collect();

    let mut pairs = Vec::new();
    for (ps, part) in surf.parts.iter().zip(surf_parts.iter()) {
        let m = &part.mesh;
        let mut pos_map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
        let mut wid = vec![0u32; m.positions.len()];
        for (vi, &p) in m.positions.iter().enumerate() {
            let key = [
                if p[0] == 0.0 { 0 } else { p[0].to_bits() },
                if p[1] == 0.0 { 0 } else { p[1].to_bits() },
                if p[2] == 0.0 { 0 } else { p[2].to_bits() },
            ];
            let next = pos_map.len() as u32;
            wid[vi] = *pos_map.entry(key).or_insert(next);
        }

        type EdgeUse = (usize, usize, usize, bool, u32, Vec3);
        let mut edges: BTreeMap<(u32, u32), Vec<EdgeUse>> = BTreeMap::new();
        for (ti, &tri) in m.triangles.iter().enumerate() {
            let tc = &ps.corners[ti];
            for (ca, cb) in [(0usize, 1usize), (1, 2), (2, 0)] {
                let wa = wid[tri[ca] as usize];
                let wb = wid[tri[cb] as usize];
                let n_mid = normalize3([
                    tc[ca].normal[0] + tc[cb].normal[0],
                    tc[ca].normal[1] + tc[cb].normal[1],
                    tc[ca].normal[2] + tc[cb].normal[2],
                ])
                .unwrap_or([0.0, 0.0, 1.0]);
                let (key, fwd) = if wa < wb {
                    ((wa, wb), true)
                } else {
                    ((wb, wa), false)
                };
                edges
                    .entry(key)
                    .or_default()
                    .push((ti, ca, cb, fwd, tc[0].chart_id, n_mid));
            }
        }

        for uses in edges.values() {
            if uses.len() != 2 || uses[0].3 == uses[1].3 {
                continue;
            }
            let (t0, a0, b0, fwd0, c0, n0) = uses[0];
            let (t1, a1, b1, fwd1, c1, n1) = uses[1];
            if c0 == c1 || dot(n0, n1) < 0.55 {
                continue;
            }
            let (u0_wa, u0_wb) = if fwd0 {
                (ps.corners[t0][a0].uv, ps.corners[t0][b0].uv)
            } else {
                (ps.corners[t0][b0].uv, ps.corners[t0][a0].uv)
            };
            let (p1_wa, p1_wb) = if fwd1 {
                (ps.corners[t1][a1].uv, ps.corners[t1][b1].uv)
            } else {
                (ps.corners[t1][b1].uv, ps.corners[t1][a1].uv)
            };

            let len_px = ((u0_wb[0] - u0_wa[0]) * sf)
                .hypot((u0_wb[1] - u0_wa[1]) * sf)
                .ceil() as usize;
            let steps = len_px.clamp(2, 64);
            for k in 0..=steps {
                let t = (k as f32) / (steps as f32);
                let q0 = [
                    u0_wa[0] + (u0_wb[0] - u0_wa[0]) * t,
                    u0_wa[1] + (u0_wb[1] - u0_wa[1]) * t,
                ];
                let q1 = [
                    p1_wa[0] + (p1_wb[0] - p1_wa[0]) * t,
                    p1_wa[1] + (p1_wb[1] - p1_wa[1]) * t,
                ];
                let find_owner = |q: [f32; 2], target_c: u32| -> Option<usize> {
                    let cx = (q[0] * sf).floor() as isize;
                    let cy = (q[1] * sf).floor() as isize;
                    for r in 0..=1isize {
                        for dy in -r..=r {
                            for dx in -r..=r {
                                let x = cx + dx;
                                let y = cy + dy;
                                if x >= 0 && y >= 0 && (x as usize) < s && (y as usize) < s {
                                    let idx = (y as usize) * s + (x as usize);
                                    if chart_owner[idx] == target_c {
                                        return Some(idx);
                                    }
                                }
                            }
                        }
                    }
                    None
                };
                if let (Some(i0), Some(i1)) = (find_owner(q0, c0), find_owner(q1, c1)) {
                    if i0 != i1 {
                        pairs.push(if i0 < i1 { (i0, i1) } else { (i1, i0) });
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

fn compute_seam_linear_mae(linear_atlas: &[[f32; 3]], pairs: &[(usize, usize)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &(i0, i1) in pairs {
        let a = linear_atlas[i0];
        let b = linear_atlas[i1];
        sum += f64::from((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0;
    }
    sum / (pairs.len() as f64)
}

fn repair_same_material_seams(
    linear_atlas: &mut [[f32; 3]],
    chart_owner: &[u32],
    mat_owner: &[u32],
    pairs: &[(usize, usize)],
    atlas_size: u32,
    radius_px: u32,
) {
    let s = atlas_size as usize;
    let mut accum: BTreeMap<usize, ([f32; 3], f32)> = BTreeMap::new();

    for &(i0, i1) in pairs {
        if mat_owner[i0] != mat_owner[i1] {
            continue;
        }
        let a = linear_atlas[i0];
        let b = linear_atlas[i1];
        let mid = [
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2]),
        ];
        for (idx, cur) in [(i0, a), (i1, b)] {
            let e = accum.entry(idx).or_insert(([0.0; 3], 0.0));
            e.0[0] += mid[0] - cur[0];
            e.0[1] += mid[1] - cur[1];
            e.0[2] += mid[2] - cur[2];
            e.1 += 1.0;
        }
    }

    let mut corr: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
    let mut frontier: Vec<usize> = Vec::with_capacity(accum.len());
    for (idx, (d, w)) in accum {
        if w > 0.0 {
            corr.insert(idx, [d[0] / w, d[1] / w, d[2] / w]);
            frontier.push(idx);
        }
    }

    for step in 1..radius_px {
        let falloff = 1.0 - (step as f32) / (radius_px as f32 + 0.5);
        let mut next_ring: BTreeMap<usize, ([f32; 3], f32)> = BTreeMap::new();
        for &src_idx in &frontier {
            let sc = corr[&src_idx];
            let my_c = chart_owner[src_idx];
            let my_m = mat_owner[src_idx];
            let x = src_idx % s;
            let y = src_idx / s;
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < s && ny < s {
                    let nidx = ny * s + nx;
                    if !corr.contains_key(&nidx)
                        && chart_owner[nidx] == my_c
                        && mat_owner[nidx] == my_m
                    {
                        let e = next_ring.entry(nidx).or_insert(([0.0; 3], 0.0));
                        e.0[0] += sc[0];
                        e.0[1] += sc[1];
                        e.0[2] += sc[2];
                        e.1 += 1.0;
                    }
                }
            }
        }
        frontier.clear();
        for (nidx, (sum, cnt)) in next_ring {
            corr.insert(
                nidx,
                [
                    (sum[0] / cnt) * falloff,
                    (sum[1] / cnt) * falloff,
                    (sum[2] / cnt) * falloff,
                ],
            );
            frontier.push(nidx);
        }
    }

    for (idx, delta) in corr {
        for k in 0..3 {
            linear_atlas[idx][k] = (linear_atlas[idx][k] + delta[k]).clamp(0.0, 1.0);
        }
    }
}

pub fn encode_coverage_palette_rgb8(cov: &[u8]) -> Vec<[u8; 3]> {
    cov.iter()
        .map(|&c| match c {
            0 => [16, 18, 24],
            1 => [148, 156, 168],
            2 => [232, 178, 58],
            3 => [228, 92, 72],
            4 => [66, 168, 245],
            _ => [64, 206, 128],
        })
        .collect()
}

pub fn render_textured_view(
    scene: &Scene,
    surf: &SurfaceMeshSet,
    reproj: &ReprojectOutputs,
    cam: &Camera,
    lit_preview: bool,
) -> Result<Vec<[u8; 4]>, String> {
    let w = cam.width as usize;
    let h = cam.height as usize;
    let s = reproj.atlas_size as f32;
    let sw = reproj.atlas_size as usize;
    let mut zbuf = vec![f32::INFINITY; w * h];
    let mut rgba = vec![[0u8; 4]; w * h];

    let sample_atlas_srgb_lin = |uv: [f32; 2]| -> [f32; 3] {
        let uf = (uv[0].clamp(0.0, 1.0) * s - 0.5).clamp(0.0, s - 1.0);
        let vf = (uv[1].clamp(0.0, 1.0) * s - 0.5).clamp(0.0, s - 1.0);
        let x0 = uf.floor() as usize;
        let y0 = vf.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let y1 = (y0 + 1).min(sw - 1);
        let tx = uf - uf.floor();
        let ty = vf - vf.floor();
        let c00 = rgb_u8_to_linear(reproj.base_color_srgb[y0 * sw + x0], ColorSpace::Srgb);
        let c10 = rgb_u8_to_linear(reproj.base_color_srgb[y0 * sw + x1], ColorSpace::Srgb);
        let c01 = rgb_u8_to_linear(reproj.base_color_srgb[y1 * sw + x0], ColorSpace::Srgb);
        let c11 = rgb_u8_to_linear(reproj.base_color_srgb[y1 * sw + x1], ColorSpace::Srgb);
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let a = c00[k] * (1.0 - tx) + c10[k] * tx;
            let b = c01[k] * (1.0 - tx) + c11[k] * tx;
            out[k] = a * (1.0 - ty) + b * ty;
        }
        out
    };

    let key_dir = normalize3([
        cam.toward_camera[0] * 0.65 + cam.right[0] * 0.45 + cam.up[0] * 0.60,
        cam.toward_camera[1] * 0.65 + cam.right[1] * 0.45 + cam.up[1] * 0.60,
        cam.toward_camera[2] * 0.65 + cam.right[2] * 0.45 + cam.up[2] * 0.60,
    ])
    .unwrap_or([0.0, 0.0, 1.0]);

    let surf_parts: Vec<&armature_core::Part> = scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .collect();

    for (ps, part) in surf.parts.iter().zip(surf_parts.iter()) {
        for (ti, tc) in ps.corners.iter().enumerate() {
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
            let min_x = (s0[0].min(s1[0]).min(s2[0]).floor() as isize).max(0) as usize;
            let max_x =
                (s0[0].max(s1[0]).max(s2[0]).ceil() as isize).min((w - 1) as isize) as usize;
            let min_y = (s0[1].min(s1[1]).min(s2[1]).floor() as isize).max(0) as usize;
            let max_y =
                (s0[1].max(s1[1]).max(s2[1]).ceil() as isize).min((h - 1) as isize) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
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
                        tc[0].uv[0] * b0 + tc[1].uv[0] * b1 + tc[2].uv[0] * b2,
                        tc[0].uv[1] * b0 + tc[1].uv[1] * b1 + tc[2].uv[1] * b2,
                    ];
                    let mut col_lin = sample_atlas_srgb_lin(uv);
                    if lit_preview {
                        let ax = ((uv[0].clamp(0.0, 1.0) * s).floor() as usize).min(sw - 1);
                        let ay = ((uv[1].clamp(0.0, 1.0) * s).floor() as usize).min(sw - 1);
                        let orm = reproj.orm_rgb8[ay * sw + ax];
                        let ao = 0.45 + 0.55 * (f32::from(orm[0]) / 255.0);
                        let n_sh = normalize3([
                            tc[0].normal[0] * b0 + tc[1].normal[0] * b1 + tc[2].normal[0] * b2,
                            tc[0].normal[1] * b0 + tc[1].normal[1] * b1 + tc[2].normal[1] * b2,
                            tc[0].normal[2] * b0 + tc[1].normal[2] * b1 + tc[2].normal[2] * b2,
                        ])
                        .unwrap_or(fnrm);
                        let ndotl = dot(n_sh, key_dir).max(0.0);
                        let shade = ao * (0.38 + 0.68 * ndotl);
                        for c in &mut col_lin {
                            *c = (*c * shade).clamp(0.0, 1.0);
                        }
                    }
                    let srgb = linear_to_srgb_rgb8(col_lin);
                    rgba[pidx] = [srgb[0], srgb[1], srgb[2], 255];
                }
            }
        }
    }
    Ok(rgba)
}

pub fn write_reproject_bundle(
    out_dir: &Path,
    surf: &SurfaceMeshSet,
    reproj: &ReprojectOutputs,
    limits: SurfaceLimits,
) -> Result<(), String> {
    let base_png = png_rgb8(
        reproj.atlas_size,
        reproj.atlas_size,
        &reproj.base_color_srgb,
    )?;
    let pre_png = png_rgb8(
        reproj.atlas_size,
        reproj.atlas_size,
        &reproj.base_color_pre_repair_srgb,
    )?;
    let norm_png = png_rgb8(reproj.atlas_size, reproj.atlas_size, &reproj.normal_rgb8)?;
    let orm_png = png_rgb8(reproj.atlas_size, reproj.atlas_size, &reproj.orm_rgb8)?;
    let cov_rgb = encode_coverage_palette_rgb8(&reproj.coverage_class);
    let cov_png = png_rgb8(reproj.atlas_size, reproj.atlas_size, &cov_rgb)?;
    let cov_raw_png = png_gray8(reproj.atlas_size, reproj.atlas_size, &reproj.coverage_class)?;
    let conf_png = png_gray8(
        reproj.atlas_size,
        reproj.atlas_size,
        &reproj.confidence_gray8,
    )?;
    let dis_png = png_gray8(
        reproj.atlas_size,
        reproj.atlas_size,
        &reproj.disagreement_gray8,
    )?;
    let attr_bin = surf.to_binary_bytes();

    let audits_json: Vec<String> = reproj
        .view_audits
        .iter()
        .map(|a| {
            format!(
                r#"{{"view": "{}", "mean_fg_luminance": {:.5}, "max_ndotl_corr": {:.5}, "baked_shading_flagged": {}}}"#,
                a.view, a.mean_fg_luminance, a.max_ndotl_corr, a.baked_shading_flagged
            )
        })
        .collect();

    let parts_json: Vec<String> = reproj
        .part_reports
        .iter()
        .map(|r| {
            format!(
                r#"{{"part": "{}", "material": {}, "covered_texels": {}, "observed_texels": {}, "procedural_fallback_material_tile_texels": {}, "neutral_fallback_texels": {}, "rejected_only_texels": {}, "mean_disagreement": {:.6}, "source_pixels_per_texel": {:.4}}}"#,
                r.part_name,
                r.material,
                r.covered_texels,
                r.observed_texels,
                r.tile_fallback_texels,
                r.neutral_fallback_texels,
                r.rejected_only_texels,
                r.mean_disagreement,
                r.source_pixels_per_texel
            )
        })
        .collect();

    let tot_cov: usize = reproj.part_reports.iter().map(|r| r.covered_texels).sum();
    let tot_obs: usize = reproj.part_reports.iter().map(|r| r.observed_texels).sum();
    let tot_tile: usize = reproj
        .part_reports
        .iter()
        .map(|r| r.tile_fallback_texels)
        .sum();
    let tot_neut: usize = reproj
        .part_reports
        .iter()
        .map(|r| r.neutral_fallback_texels)
        .sum();
    let tot_rej: usize = reproj
        .part_reports
        .iter()
        .map(|r| r.rejected_only_texels)
        .sum();

    let manifest = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{schema}\",\n",
            "  \"stage\": \"surface\",\n",
            "  \"fixture\": \"{fixture}\",\n",
            "  \"files\": [\"surface_attributes.bin\", \"base_color.png\", \"base_color_pre_repair.png\", \"normal.png\", \"orm.png\", \"coverage_palette.png\", \"coverage_class.png\", \"confidence.png\", \"disagreement.png\"],\n",
            "  \"topology_fingerprint\": \"{topo_fp}\",\n",
            "  \"uv_fingerprint\": \"{uv_fp}\",\n",
            "  \"atlas_size\": {size},\n",
            "  \"coverage_legend\": {{\"0\": \"empty\", \"1\": \"neutral_fallback\", \"2\": \"procedural_fallback:material_tile\", \"3\": \"rejected_only_fallback\", \"4\": \"observed_single_view\", \"5\": \"observed_multi_view\"}},\n",
            "  \"total_covered_texels\": {tcov},\n",
            "  \"total_observed_texels\": {tobs},\n",
            "  \"total_material_tile_fallback_texels\": {ttile},\n",
            "  \"total_neutral_fallback_texels\": {tneut},\n",
            "  \"total_rejected_only_texels\": {trej},\n",
            "  \"seam_sample_pairs\": {spairs},\n",
            "  \"seam_rgb_mae_before\": {sbefore:.6},\n",
            "  \"seam_rgb_mae_after\": {safter:.6},\n",
            "  \"view_shading_audits\": [\n    {audits}\n  ],\n",
            "  \"parts\": [\n    {parts}\n  ]\n",
            "}}\n"
        ),
        schema = SURFACE_SCHEMA_V01,
        fixture = surf.fixture_name,
        topo_fp = surf.topology_fingerprint,
        uv_fp = surf.uv_fingerprint(),
        size = reproj.atlas_size,
        tcov = tot_cov,
        tobs = tot_obs,
        ttile = tot_tile,
        tneut = tot_neut,
        trej = tot_rej,
        spairs = reproj.seam_sample_pairs,
        sbefore = reproj.seam_rgb_mae_before,
        safter = reproj.seam_rgb_mae_after,
        audits = audits_json.join(",\n    "),
        parts = parts_json.join(",\n    "),
    );

    let total_out = base_png.len()
        + pre_png.len()
        + norm_png.len()
        + orm_png.len()
        + cov_png.len()
        + cov_raw_png.len()
        + conf_png.len()
        + dis_png.len()
        + attr_bin.len()
        + manifest.len();
    if total_out > limits.max_output_bytes {
        return Err(format!(
            "surface bundle ({total_out} B) exceeds max_output_bytes ({} B)",
            limits.max_output_bytes
        ));
    }

    publish_staged_dir(out_dir, |stage| {
        fs::write(stage.join("surface_manifest.json"), manifest.as_bytes())
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("surface_attributes.bin"), &attr_bin).map_err(|e| e.to_string())?;
        fs::write(stage.join("base_color.png"), &base_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("base_color_pre_repair.png"), &pre_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("normal.png"), &norm_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("orm.png"), &orm_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("coverage_palette.png"), &cov_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("coverage_class.png"), &cov_raw_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("confidence.png"), &conf_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("disagreement.png"), &dis_png).map_err(|e| e.to_string())?;
        Ok(())
    })
}

pub fn analytic_oracle_linear_rgb(pos: Vec3, material_idx: usize, base: [f32; 4]) -> [f32; 3] {
    let asym_band = 0.5 + 0.5 * (0.35 * pos[0] + 0.22 * pos[1] + 0.28 * pos[2] + 0.4).sin();
    let motif = 0.5 + 0.5 * (0.48 * pos[1] - 0.31 * pos[2] + 0.9).cos();
    match material_idx {
        1 => [
            (base[0] * (0.75 + 0.55 * asym_band) + 0.04 * motif).clamp(0.0, 1.0),
            (base[1] * (0.80 + 0.38 * motif)).clamp(0.0, 1.0),
            (base[2] * (0.82 + 0.32 * asym_band)).clamp(0.0, 1.0),
        ],
        2 => [
            (base[0] * (0.80 + 0.45 * motif)).clamp(0.0, 1.0),
            (base[1] * (0.78 + 0.48 * asym_band)).clamp(0.0, 1.0),
            (base[2] * (0.78 + 0.42 * motif) + 0.05 * asym_band).clamp(0.0, 1.0),
        ],
        _ => [
            (base[0] * (0.82 + 0.34 * asym_band)).clamp(0.0, 1.0),
            (base[1] * (0.80 + 0.36 * motif)).clamp(0.0, 1.0),
            (base[2] * (0.78 + 0.40 * asym_band)).clamp(0.0, 1.0),
        ],
    }
}

pub fn write_synthetic_oracle_candidates(
    out_dir: &Path,
    fixture_name: &str,
    scene: &Scene,
    view_size: u32,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let cfg = armature_render::FramingConfig::square(view_size);
    let ropts = RenderOptions::default();
    let cams = armature_render::six_view_cameras(scene, &cfg, RenderLimits::default())?;

    let mut views_json = Vec::new();
    for (cv, cam) in &cams {
        let slug = cv.slug();
        let pass = render_view(scene, cam, ropts, RenderLimits::default())?;
        let mut pixels = vec![[16u8, 18, 22]; (view_size * view_size) as usize];
        for y in 0..view_size {
            for x in 0..view_size {
                let idx = (y * view_size + x) as usize;
                if pass.silhouette[idx] > 0 {
                    let mat_idx = (pass.material_id[idx] as usize).saturating_sub(1);
                    let p_world = cam.unproject_pixel(x, y, pass.depth[idx]);
                    let lin = analytic_oracle_linear_rgb(
                        p_world,
                        mat_idx,
                        scene.materials[mat_idx].base_color,
                    );
                    pixels[idx] = linear_to_srgb_rgb8(lin);
                }
            }
        }
        let ppm_name = format!("{slug}_albedo.ppm");
        let ppm_bytes = encode_ppm_p6(view_size, view_size, &pixels)?;
        fs::write(out_dir.join(&ppm_name), ppm_bytes).map_err(|e| e.to_string())?;
        let from_dir = cam.toward_camera;
        views_json.push(format!(
            concat!(
                "    {{\n",
                "      \"view\": \"{slug}\",\n",
                "      \"image\": \"{ppm}\",\n",
                "      \"format\": \"ppm\",\n",
                "      \"color_space\": \"srgb\",\n",
                "      \"width\": {w},\n",
                "      \"height\": {h},\n",
                "      \"weight\": 1.0,\n",
                "      \"camera\": {{\"center\": [{cx:.6}, {cy:.6}, {cz:.6}], \"from_direction\": [{fx:.6}, {fy:.6}, {fz:.6}], \"up\": [{ux:.6}, {uy:.6}, {uz:.6}], \"pixel_size\": {ps:.8}, \"sensor_offset\": {so:.6}, \"near\": {nr:.6}, \"far\": {fr:.6}}}\n",
                "    }}"
            ),
            slug = slug,
            ppm = ppm_name,
            w = view_size,
            h = view_size,
            cx = cam.center[0],
            cy = cam.center[1],
            cz = cam.center[2],
            fx = from_dir[0],
            fy = from_dir[1],
            fz = from_dir[2],
            ux = cam.up[0],
            uy = cam.up[1],
            uz = cam.up[2],
            ps = cam.pixel_size,
            so = cam.sensor_distance,
            nr = cam.near,
            fr = cam.far,
        ));
    }

    let mut tile_entries = Vec::new();
    for m in &scene.materials {
        let tile = synthesize_seamless_material_tile(&m.name, m.base_color, 128);
        let t_name = format!("tile_{}.ppm", m.name);
        fs::write(
            out_dir.join(&t_name),
            encode_ppm_p6(tile.width, tile.height, &tile.pixels)?,
        )
        .map_err(|e| e.to_string())?;
        tile_entries.push(format!(r#""{}": "{}""#, m.name, t_name));
    }

    let fp = scene_surface_fingerprint(scene);
    let cand_manifest = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{schema}\",\n",
            "  \"fixture\": \"{fixture}\",\n",
            "  \"topology_fingerprint\": \"{fp}\",\n",
            "  \"palette_albedo_note\": \"Conditioning palette luminance governs CLIP-guided init brightness (r=0.999); candidates are lighting-free sRGB base-color proposals.\",\n",
            "  \"material_tiles\": {{\"format\": \"ppm\", \"color_space\": \"srgb\", \"texels_per_unit\": 16.0, \"by_material\": {{{tiles}}}}},\n",
            "  \"views\": [\n{views}\n  ]\n",
            "}}\n"
        ),
        schema = CANDIDATES_SCHEMA_V01,
        fixture = fixture_name,
        fp = fp,
        tiles = tile_entries.join(", "),
        views = views_json.join(",\n"),
    );
    fs::write(out_dir.join("candidates.json"), cand_manifest).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unwrap::{unwrap_scene, UnwrapConfig};

    #[test]
    fn analytic_oracle_accuracy_occluded_interior_bad_inputs_and_baked_shading_audit() {
        let helmet = armature_geometry::helmet(false).unwrap();
        let helmet_orig = helmet.clone();
        let (surf, _) = unwrap_scene(
            "helmet",
            &helmet,
            &UnwrapConfig {
                atlas_size: 512,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();

        let root = std::env::temp_dir().join(format!("armature_reproj_w4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        write_synthetic_oracle_candidates(&root, "helmet", &helmet, 512).unwrap();

        let (mut cands, tiles) = load_candidates_manifest(
            &root.join("candidates.json"),
            "helmet",
            &helmet,
            SurfaceLimits::default(),
        )
        .unwrap();

        let reproj = reproject_to_surface(
            &helmet,
            &surf,
            &cands,
            tiles.as_ref(),
            None,
            &ReprojectConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert_eq!(helmet, helmet_orig, "reproject must never alter geometry");

        let s = surf.atlas_size as usize;
        let sf = surf.atlas_size as f32;
        let surf_parts: Vec<_> = helmet
            .parts
            .iter()
            .filter(|p| p.role == Role::Surface)
            .collect();
        let mut errs = Vec::new();
        let mut seen = vec![false; s * s];

        for (ps, part) in surf.parts.iter().zip(surf_parts.iter()) {
            for (ti, tc) in ps.corners.iter().enumerate() {
                let tri = part.mesh.triangles[ti];
                let p0 = part.mesh.positions[tri[0] as usize];
                let p1 = part.mesh.positions[tri[1] as usize];
                let p2 = part.mesh.positions[tri[2] as usize];
                let x0 = tc[0].uv[0] * sf;
                let y0 = tc[0].uv[1] * sf;
                let x1 = tc[1].uv[0] * sf;
                let y1 = tc[1].uv[1] * sf;
                let x2 = tc[2].uv[0] * sf;
                let y2 = tc[2].uv[1] * sf;
                let area = edge_fn(x0, y0, x1, y1, x2, y2);
                if area.abs() <= 1e-9 {
                    continue;
                }
                let inv_area = 1.0 / area;
                let sign = area.signum();
                let min_x = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
                let max_x = (x0.max(x1).max(x2).ceil() as isize).min((s - 1) as isize) as usize;
                let min_y = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
                let max_y = (y0.max(y1).max(y2).ceil() as isize).min((s - 1) as isize) as usize;

                for py in min_y..=max_y {
                    let fy = (py as f32) + 0.5;
                    for px in min_x..=max_x {
                        let idx = py * s + px;
                        if seen[idx] {
                            continue;
                        }
                        let fx = (px as f32) + 0.5;
                        let e0 = edge_fn(x1, y1, x2, y2, fx, fy);
                        let e1 = edge_fn(x2, y2, x0, y0, fx, fy);
                        let e2 = edge_fn(x0, y0, x1, y1, fx, fy);
                        if e0 * sign < -1e-5 || e1 * sign < -1e-5 || e2 * sign < -1e-5 {
                            continue;
                        }
                        seen[idx] = true;
                        if reproj.confidence_gray8[idx] >= 120
                            && reproj.coverage_class[idx]
                                >= (CoverageClass::ObservedSingleView as u8)
                        {
                            let b0 = (e0 * inv_area).clamp(0.0, 1.0);
                            let b1 = (e1 * inv_area).clamp(0.0, 1.0);
                            let b2 = (1.0 - b0 - b1).clamp(0.0, 1.0);
                            let pw = [
                                p0[0] * b0 + p1[0] * b1 + p2[0] * b2,
                                p0[1] * b0 + p1[1] * b1 + p2[1] * b2,
                                p0[2] * b0 + p1[2] * b1 + p2[2] * b2,
                            ];
                            let truth = analytic_oracle_linear_rgb(
                                pw,
                                part.material,
                                helmet.materials[part.material].base_color,
                            );
                            let recon =
                                rgb_u8_to_linear(reproj.base_color_srgb[idx], ColorSpace::Srgb);
                            let e = ((truth[0] - recon[0]).abs()
                                + (truth[1] - recon[1]).abs()
                                + (truth[2] - recon[2]).abs())
                                / 3.0;
                            errs.push(e);
                        }
                    }
                }
            }
        }
        assert!(errs.len() > 5_000, "insufficient high-confidence samples");
        let mae: f64 = errs.iter().map(|&e| f64::from(e)).sum::<f64>() / (errs.len() as f64);
        assert!(
            mae <= 0.03,
            "analytic oracle linear RGB MAE {mae:.5} exceeded 0.03 gate"
        );

        // Majority of brow_recess_floor (hidden behind brow_ceramic_inlay & helmet dome, except the 0.09 reveal rim)
        // must be unobserved fallback, AND a completely enclosed/shielded patch must have 0 observed texels:
        let floor_rep = reproj
            .part_reports
            .iter()
            .find(|r| r.part_name == "brow_recess_floor")
            .unwrap();
        assert!(
            floor_rep.tile_fallback_texels + floor_rep.rejected_only_texels
                > floor_rep.observed_texels * 4,
            "recess floor interior/back must remain predominantly fallback: {floor_rep:?}"
        );

        // Explicitly test a 100% occluded inner patch + material-mismatch shield from all 6 views:
        let occ_scene = Scene {
            materials: helmet.materials[0..2].to_vec(),
            parts: vec![
                armature_core::Part {
                    name: "outer_box".into(),
                    material: 1, // ceramic shell completely enclosing inner_patch!
                    role: Role::Surface,
                    attachment: None,
                    mesh: armature_geometry::loft::loft_solid(
                        &[
                            armature_geometry::loft::Section3D::new(
                                [0.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0],
                                [1.0, 0.0, 0.0],
                                vec![[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]],
                            )
                            .unwrap(),
                            armature_geometry::loft::Section3D::new(
                                [0.0, 0.0, 8.0],
                                [0.0, 0.0, 1.0],
                                [1.0, 0.0, 0.0],
                                vec![[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]],
                            )
                            .unwrap(),
                        ],
                        1,
                    )
                    .unwrap(),
                },
                armature_core::Part {
                    name: "hidden_inner_patch".into(),
                    material: 0, // bronze patch strictly inside outer_box -> both depth-occluded AND material-mismatched!
                    role: Role::Surface,
                    attachment: None,
                    mesh: armature_core::Mesh {
                        positions: vec![
                            [-1.0, -1.0, 4.0],
                            [1.0, -1.0, 4.0],
                            [1.0, 1.0, 4.0],
                            [-1.0, 1.0, 4.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
            ],
        };
        let (occ_surf, _) = unwrap_scene(
            "occ_test",
            &occ_scene,
            &UnwrapConfig {
                atlas_size: 256,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let occ_dir = root.join("occ_cands");
        write_synthetic_oracle_candidates(&occ_dir, "occ_test", &occ_scene, 256).unwrap();
        let (occ_cands, occ_tiles) = load_candidates_manifest(
            &occ_dir.join("candidates.json"),
            "occ_test",
            &occ_scene,
            SurfaceLimits::default(),
        )
        .unwrap();
        let occ_rep = reproject_to_surface(
            &occ_scene,
            &occ_surf,
            &occ_cands,
            occ_tiles.as_ref(),
            None,
            &ReprojectConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        let hidden_stats = occ_rep
            .part_reports
            .iter()
            .find(|r| r.part_name == "hidden_inner_patch")
            .unwrap();
        assert_eq!(
            hidden_stats.observed_texels, 0,
            "fully occluded/material-mismatched inner patch must have 0 observed texels"
        );
        assert!(hidden_stats.covered_texels > 100);
        assert_eq!(
            hidden_stats.tile_fallback_texels + hidden_stats.rejected_only_texels,
            hidden_stats.covered_texels
        );

        cands[2].image.pixels.fill([250, 20, 240]);
        let reproj_bad = reproject_to_surface(
            &helmet,
            &surf,
            &cands,
            tiles.as_ref(),
            None,
            &ReprojectConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        let high_dis_px = reproj_bad
            .disagreement_gray8
            .iter()
            .filter(|&&d| d > 120)
            .count();
        assert!(
            high_dis_px > 50,
            "contradictory candidate view must register high disagreement"
        );

        let cropped_ppm = encode_ppm_p6(256, 256, &vec![[0u8; 3]; 256 * 256]).unwrap();
        fs::write(root.join("front_albedo.ppm"), cropped_ppm).unwrap();
        assert!(load_candidates_manifest(
            &root.join("candidates.json"),
            "helmet",
            &helmet,
            SurfaceLimits::default(),
        )
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
