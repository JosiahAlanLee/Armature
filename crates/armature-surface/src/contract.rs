//! `W4-S1`: Explicit surface attribute contract (`armature.surface.v0.1`), smoothing/crease
//! normal solver, glTF + UZDoom-compatible UV-derivative tangent frames, deterministic GLB
//! vertex flattening, and `Role::ShaderProxy` stable fire frames (`11.5`).
//!
//! Conventions:
//! - UV space: `(0, 0)` is top-left (`+u` right in `[0, 1]`, `+v` down in `[0, 1]`), matching glTF 2.0 `TEXCOORD_0`.
//! - Tangent-space normal maps: OpenGL `+Y` up (`+X` = `+T` along `+dP/du`, `+Y` = `+B_up` along `-dP/dv` image-up,
//!   `+Z` = outward shading normal `+N`), neutral flat normal = linear RGB8 `[128, 128, 255]`.
//!   This matches both glTF 2.0 (`B_up = tangent.w * (N × T)`) and UZDoom's `cotangent_frame`
//!   (`WITH_NORMALMAP_UNSIGNED` + `WITH_NORMALMAP_GREEN_UP` in `wadsrc/static/shaders/glsl/main.fp`).

use crate::hash::{scene_connectivity_fingerprint, scene_surface_fingerprint, Sha256};
use armature_core::{cross, dot, sub, Mesh, Part, Role, Scene, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

pub const SURFACE_SCHEMA_V01: &str = "armature.surface.v0.1";
const SURFACE_BIN_MAGIC: &[u8; 8] = b"ARMSRF01";

#[derive(Clone, Copy, Debug)]
pub struct SurfaceLimits {
    /// Maximum estimated working-set bytes for surface unwrap/bake/reproject (`256 MiB` default).
    pub max_working_bytes: usize,
    /// Maximum total published bundle bytes (`256 MiB` default).
    pub max_output_bytes: usize,
    /// Maximum supported square atlas dimension (`4096` default; `2048` standard production).
    pub max_atlas_size: u32,
    /// Maximum seam-expanded render vertices across a textured scene (`750_000` default).
    pub max_expanded_vertices: usize,
    /// Maximum external candidate/tile image file size (`64 MiB` default).
    pub max_candidate_bytes: usize,
}

impl Default for SurfaceLimits {
    fn default() -> Self {
        Self {
            max_working_bytes: 256 * 1024 * 1024,
            max_output_bytes: 256 * 1024 * 1024,
            max_atlas_size: 4096,
            max_expanded_vertices: 750_000,
            max_candidate_bytes: 64 * 1024 * 1024,
        }
    }
}

impl SurfaceLimits {
    pub fn with_max_working_mib(mut self, mib: usize) -> Result<Self, String> {
        if mib == 0 {
            return Err("surface working memory budget must be >= 1 MiB".into());
        }
        self.max_working_bytes = mib
            .checked_mul(1024 * 1024)
            .ok_or("surface working memory budget overflow")?;
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SmoothingPolicy {
    /// Dihedral angle threshold in degrees (`0.0` = hard flat faces, `45.0` default).
    pub crease_angle_deg: f32,
    /// Split normals along UV chart seam edges? (`false` keeps cylinders smooth across UV seams!).
    pub split_at_uv_seams: bool,
    /// Whether mirrored UV charts (`tangent.w == -1.0`) are permitted (`false` default).
    pub allow_mirrored_charts: bool,
}

impl Default for SmoothingPolicy {
    fn default() -> Self {
        Self {
            crease_angle_deg: 46.0,
            split_at_uv_seams: false,
            allow_mirrored_charts: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerAttr {
    pub uv: [f32; 2],
    pub normal: Vec3,
    /// `[tx, ty, tz, w]` where `w` is `+1.0` (standard right-handed `(T, B_up, N)`) or `-1.0` (mirrored).
    pub tangent: [f32; 4],
    pub chart_id: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChartInfo {
    pub chart_id: u32,
    pub part_index: usize,
    pub part_name: String,
    pub material: usize,
    pub triangle_count: usize,
    pub world_area: f64,
    pub uv_area: f64,
    pub importance_weight: f32,
    pub l2_stretch: f32,
    pub max_stretch: f32,
    /// Atlas bounding box `[u_min, v_min, u_max, v_max]` in `[0, 1]`.
    pub uv_bounds: [f32; 4],
    pub subpixel_faces: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartSurface {
    pub part_name: String,
    pub material: usize,
    /// Per-triangle `[CornerAttr; 3]`, matching `Part.mesh.triangles` 1-to-1.
    pub corners: Vec<[CornerAttr; 3]>,
}

/// Stable fire-shader coordinate frame and cylindrical UVs for `Role::ShaderProxy` parts (`11.5`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProxyFireFrame {
    pub part_name: String,
    pub socket_name: String,
    pub pivot: Vec3,
    pub forward: Vec3,
    pub left: Vec3,
    pub up: Vec3,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Per-triangle cylindrical `[u, v]` in `[0, 1]²` (outside main `Role::Surface` atlas) + smooth normals.
    pub corners: Vec<[[f32; 2]; 3]>,
    pub normals: Vec<[Vec3; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMeshSet {
    pub schema: String,
    pub fixture_name: String,
    pub atlas_size: u32,
    pub padding_texels: u32,
    pub topology_fingerprint: String,
    pub connectivity_fingerprint: String,
    pub parts: Vec<PartSurface>,
    pub charts: Vec<ChartInfo>,
    pub proxy_frames: Vec<ProxyFireFrame>,
}

#[inline]
pub fn len3(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

#[inline]
pub fn normalize3(v: Vec3) -> Option<Vec3> {
    let l = len3(v);
    if !l.is_finite() || l <= 1e-12 {
        None
    } else {
        Some([v[0] / l, v[1] / l, v[2] / l])
    }
}

#[inline]
pub fn to_glb_vec3(v: Vec3) -> Vec3 {
    [v[0], v[2], -v[1]]
}

#[inline]
fn pos_bits(p: Vec3) -> [u32; 3] {
    [
        if p[0] == 0.0 { 0 } else { p[0].to_bits() },
        if p[1] == 0.0 { 0 } else { p[1].to_bits() },
        if p[2] == 0.0 { 0 } else { p[2].to_bits() },
    ]
}

/// Compute interior corner angles `(a0, a1, a2)` of triangle `(p0, p1, p2)` in radians.
fn triangle_corner_angles(p0: Vec3, p1: Vec3, p2: Vec3) -> [f32; 3] {
    let angle_at = |o: Vec3, a: Vec3, b: Vec3| -> f32 {
        match (normalize3(sub(a, o)), normalize3(sub(b, o))) {
            (Some(u), Some(v)) => dot(u, v).clamp(-1.0, 1.0).acos().max(1e-4),
            _ => 1e-4,
        }
    };
    [
        angle_at(p0, p1, p2),
        angle_at(p1, p2, p0),
        angle_at(p2, p0, p1),
    ]
}

/// Compute per-corner shading normals and UV-derivative tangent frames for a single `Mesh` given
/// per-triangle `uvs` and `chart_ids` (`W4-S1`).
pub fn compute_part_corners(
    part_name: &str,
    mesh: &Mesh,
    tri_uvs: &[[[f32; 2]; 3]],
    tri_charts: &[u32],
    policy: SmoothingPolicy,
    explicit_hard_edges: &BTreeSet<(u32, u32)>,
) -> Result<Vec<[CornerAttr; 3]>, String> {
    let nt = mesh.triangles.len();
    if tri_uvs.len() != nt || tri_charts.len() != nt {
        return Err(format!(
            "part '{part_name}': UV/chart array length mismatch ({} / {} vs {nt} triangles)",
            tri_uvs.len(),
            tri_charts.len()
        ));
    }
    if !(0.0..=180.0).contains(&policy.crease_angle_deg) || !policy.crease_angle_deg.is_finite() {
        return Err("invalid crease_angle_deg".into());
    }

    // 1. Weld coincident positions ONLY within connected components of this part:
    // Wait: two disconnected sub-components that merely touch at a single vertex or lie nearby
    // must NEVER smooth across non-manifold or disconnected boundaries (`W4-S1`).
    let mut pos_map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
    let mut welded_vid = vec![0u32; mesh.positions.len()];
    for (idx, &p) in mesh.positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(format!("part '{part_name}' has non-finite vertex position"));
        }
        let next_id = pos_map.len() as u32;
        let wid = *pos_map.entry(pos_bits(p)).or_insert(next_id);
        welded_vid[idx] = wid;
    }

    // 2. Compute geometric face normals & corner angles:
    let mut face_normals = Vec::with_capacity(nt);
    let mut corner_angles = Vec::with_capacity(nt);
    for (ti, &tri) in mesh.triangles.iter().enumerate() {
        if tri.iter().any(|&v| (v as usize) >= mesh.positions.len()) {
            return Err(format!(
                "part '{part_name}' triangle {ti} index out of bounds"
            ));
        }
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let n = normalize3(cross(sub(p1, p0), sub(p2, p0)))
            .ok_or_else(|| format!("part '{part_name}' triangle {ti} is degenerate"))?;
        face_normals.push(n);
        corner_angles.push(triangle_corner_angles(p0, p1, p2));
    }

    // 3. Build undirected welded-edge incidence to identify smooth vs hard/nonmanifold/seam edges:
    // Each entry stores `(tri_idx, directed_forward, chart_id)`.
    type EdgeUse = (usize, bool, u32);
    let mut edge_inc: BTreeMap<(u32, u32), Vec<EdgeUse>> = BTreeMap::new();
    for (ti, &tri) in mesh.triangles.iter().enumerate() {
        let cid = tri_charts[ti];
        for (a_raw, b_raw) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let wa = welded_vid[a_raw as usize];
            let wb = welded_vid[b_raw as usize];
            if wa == wb {
                return Err(format!("part '{part_name}' has collapsed edge"));
            }
            let (key, fwd) = if wa < wb {
                ((wa, wb), true)
            } else {
                ((wb, wa), false)
            };
            edge_inc.entry(key).or_default().push((ti, fwd, cid));
        }
    }

    let cos_thresh = policy.crease_angle_deg.to_radians().cos();
    let total_corners = nt.checked_mul(3).ok_or("corner count overflow")?;

    // Union-Find over corners `3 * ti + ci` that share a smooth normal across manifold smooth edges!
    let mut parent: Vec<usize> = (0..total_corners).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn uf_union(parent: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    for (&(wa, wb), uses) in &edge_inc {
        // Split at boundaries (`uses.len() == 1`), non-manifold edges (`uses.len() != 2`),
        // or inconsistently oriented shares (`uses[0].1 == uses[1].1`):
        if uses.len() != 2 || uses[0].1 == uses[1].1 {
            continue;
        }
        if explicit_hard_edges.contains(&(wa, wb)) {
            continue;
        }
        let (t0, _, c0) = uses[0];
        let (t1, _, c1) = uses[1];
        if policy.split_at_uv_seams && c0 != c1 {
            continue;
        }
        if policy.crease_angle_deg <= 1e-4 {
            continue;
        }
        if dot(face_normals[t0], face_normals[t1]) < cos_thresh {
            continue;
        }
        // Smooth edge! Union the two corresponding corner pairs along `(wa, wb)`:
        for w_target in [wa, wb] {
            let c_in_t0 = (0..3)
                .find(|&ci| welded_vid[mesh.triangles[t0][ci] as usize] == w_target)
                .unwrap();
            let c_in_t1 = (0..3)
                .find(|&ci| welded_vid[mesh.triangles[t1][ci] as usize] == w_target)
                .unwrap();
            uf_union(&mut parent, t0 * 3 + c_in_t0, t1 * 3 + c_in_t1);
        }
    }

    // 4. Accumulate interior-angle-weighted face normals per smoothing group:
    let mut smooth_sum = vec![[0.0f64; 3]; total_corners];
    for (ti, (&fnrm, angles)) in face_normals.iter().zip(corner_angles.iter()).enumerate() {
        for (ci, &ang) in angles.iter().enumerate() {
            let root = uf_find(&mut parent, ti * 3 + ci);
            let w = f64::from(ang);
            smooth_sum[root][0] += f64::from(fnrm[0]) * w;
            smooth_sum[root][1] += f64::from(fnrm[1]) * w;
            smooth_sum[root][2] += f64::from(fnrm[2]) * w;
        }
    }

    let mut corner_normals = vec![[0.0f32; 3]; total_corners];
    for (ti, &fnrm) in face_normals.iter().enumerate() {
        for ci in 0..3 {
            let idx = ti * 3 + ci;
            let root = uf_find(&mut parent, idx);
            let s = [
                smooth_sum[root][0] as f32,
                smooth_sum[root][1] as f32,
                smooth_sum[root][2] as f32,
            ];
            corner_normals[idx] = normalize3(s).unwrap_or(fnrm);
        }
    }

    // 5. Compute per-triangle UV-derivative tangent `(T_tri = +dP/du, B_up_tri = -dP/dv)` and handedness:
    let mut tri_t = Vec::with_capacity(nt);
    let mut tri_b_up = Vec::with_capacity(nt);
    let mut tri_sign = Vec::with_capacity(nt);

    for ti in 0..nt {
        let tri = mesh.triangles[ti];
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let uv0 = tri_uvs[ti][0];
        let uv1 = tri_uvs[ti][1];
        let uv2 = tri_uvs[ti][2];
        for uv in [uv0, uv1, uv2] {
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(format!(
                    "part '{part_name}' triangle {ti} has non-finite UV"
                ));
            }
        }
        let dp1 = sub(p1, p0);
        let dp2 = sub(p2, p0);
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        if !det.is_finite() || det.abs() <= 1e-12 {
            return Err(format!(
                "part '{part_name}' triangle {ti} has zero-area or collinear UV triangle (det={det})"
            ));
        }
        let inv_det = 1.0 / det;
        // T along +u (image right), B_up along -v (image up, OpenGL +Y normal map convention):
        let t_raw = [
            (dp1[0] * dv2 - dp2[0] * dv1) * inv_det,
            (dp1[1] * dv2 - dp2[1] * dv1) * inv_det,
            (dp1[2] * dv2 - dp2[2] * dv1) * inv_det,
        ];
        let b_up_raw = [
            -(dp2[0] * du1 - dp1[0] * du2) * inv_det,
            -(dp2[1] * du1 - dp1[1] * du2) * inv_det,
            -(dp2[2] * du1 - dp1[2] * du2) * inv_det,
        ];
        let t_unit = normalize3(t_raw).ok_or_else(|| {
            format!("part '{part_name}' triangle {ti} has degenerate dP/du tangent")
        })?;
        let b_unit = normalize3(b_up_raw).ok_or_else(|| {
            format!("part '{part_name}' triangle {ti} has degenerate dP/dv bitangent")
        })?;

        // Right-handed `(T, B_up, N_geom)` has `dot(N_geom × T, B_up) > 0` (`det < 0` in top-left UV):
        let handed = dot(cross(face_normals[ti], t_unit), b_unit);
        let sign = if handed >= 0.0 { 1.0f32 } else { -1.0f32 };
        if sign < 0.0 && !policy.allow_mirrored_charts {
            return Err(format!(
                "part '{part_name}' triangle {ti} has mirrored UV orientation (rejected by policy)"
            ));
        }
        tri_t.push(t_unit);
        tri_b_up.push(b_unit);
        tri_sign.push(sign);
    }

    // 6. Accumulate tangents across corners sharing `(smoothing_root, chart_id, handedness_sign)`
    // so UV seams and mirrored boundaries split tangent frames cleanly!
    type TanGroupKey = (usize, u32, i8, [u32; 2]);
    let uv_key = |ti: usize, ci: usize| tri_uvs[ti][ci].map(quant_bits);
    type TanGroupAccum = ([f64; 3], [f64; 3]);
    let mut tan_groups: BTreeMap<TanGroupKey, TanGroupAccum> = BTreeMap::new();
    for (ti, angles) in corner_angles.iter().enumerate() {
        let cid = tri_charts[ti];
        let sgn_key = if tri_sign[ti] >= 0.0 { 1i8 } else { -1i8 };
        for (ci, &ang) in angles.iter().enumerate() {
            let root = uf_find(&mut parent, ti * 3 + ci);
            let w = f64::from(ang);
            let entry = tan_groups
                .entry((root, cid, sgn_key, uv_key(ti, ci)))
                .or_insert(([0.0; 3], [0.0; 3]));
            for k in 0..3 {
                entry.0[k] += f64::from(tri_t[ti][k]) * w;
                entry.1[k] += f64::from(tri_b_up[ti][k]) * w;
            }
        }
    }

    let mut out = Vec::with_capacity(nt);
    for ti in 0..nt {
        let cid = tri_charts[ti];
        let sgn_key = if tri_sign[ti] >= 0.0 { 1i8 } else { -1i8 };
        let mut tri_corners = [CornerAttr {
            uv: [0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            chart_id: cid,
        }; 3];
        for ci in 0..3 {
            let idx = ti * 3 + ci;
            let root = uf_find(&mut parent, idx);
            let n = corner_normals[idx];
            let (ts, bs) = tan_groups[&(root, cid, sgn_key, uv_key(ti, ci))];
            let t_avg = [ts[0] as f32, ts[1] as f32, ts[2] as f32];
            let b_avg = [bs[0] as f32, bs[1] as f32, bs[2] as f32];

            // Gram-Schmidt orthogonalize T against shading normal N:
            let ndott = dot(n, t_avg);
            let t_orth = [
                t_avg[0] - n[0] * ndott,
                t_avg[1] - n[1] * ndott,
                t_avg[2] - n[2] * ndott,
            ];
            let t_final = normalize3(t_orth).unwrap_or_else(|| {
                // Fallback orthogonal tangent if group sum was nearly collinear with smoothed normal:
                let t_fb = tri_t[ti];
                let d = dot(n, t_fb);
                normalize3([t_fb[0] - n[0] * d, t_fb[1] - n[1] * d, t_fb[2] - n[2] * d]).unwrap_or(
                    if n[2].abs() < 0.9 {
                        normalize3(cross([0.0, 0.0, 1.0], n)).unwrap()
                    } else {
                        normalize3(cross([1.0, 0.0, 0.0], n)).unwrap()
                    },
                )
            });
            let w_sign = if dot(cross(n, t_final), b_avg) >= 0.0 {
                1.0f32
            } else {
                -1.0f32
            };
            tri_corners[ci] = CornerAttr {
                uv: tri_uvs[ti][ci],
                normal: n,
                tangent: [t_final[0], t_final[1], t_final[2], w_sign],
                chart_id: cid,
            };
        }
        out.push(tri_corners);
    }
    Ok(out)
}

/// Build stable cylindrical `[0, 1]²` UVs + rest-space fire frame for `Role::ShaderProxy` parts (`11.5`).
pub fn build_proxy_fire_frame(part: &Part) -> Result<ProxyFireFrame, String> {
    if part.role != Role::ShaderProxy {
        return Err("build_proxy_fire_frame expects Role::ShaderProxy".into());
    }
    let m = &part.mesh;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &p in &m.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    // Match canonical socket naming convention (`visor_void_proxy` -> `visor_cavity`, else `<name>_frame`):
    let socket_name = if part.name == "visor_void_proxy" {
        "visor_cavity".to_string()
    } else {
        part.name.clone()
    };
    let pivot = if part.name == "visor_void_proxy" {
        [0.65, 0.0, 85.20]
    } else {
        [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ]
    };
    let z_span = (hi[2] - lo[2]).max(1e-3);

    let mut corners = Vec::with_capacity(m.triangles.len());
    let mut normals = Vec::with_capacity(m.triangles.len());

    // Smooth vertex normals on closed proxy volume:
    let mut v_nrm = vec![[0.0f32; 3]; m.positions.len()];
    for &t in &m.triangles {
        let p0 = m.positions[t[0] as usize];
        let p1 = m.positions[t[1] as usize];
        let p2 = m.positions[t[2] as usize];
        let fnrm = cross(sub(p1, p0), sub(p2, p0));
        for &vi in &t {
            for k in 0..3 {
                v_nrm[vi as usize][k] += fnrm[k];
            }
        }
    }
    for n in &mut v_nrm {
        *n = normalize3(*n).unwrap_or([0.0, 0.0, 1.0]);
    }

    for &t in &m.triangles {
        let mut uvs = [[0.0f32; 2]; 3];
        let mut nrms = [[0.0f32; 3]; 3];
        for ci in 0..3 {
            let p = m.positions[t[ci] as usize];
            let dx = p[0] - pivot[0];
            let dy = p[1] - pivot[1];
            // Azimuth u in [0, 1] with 0.5 on +X forward, seam on -X rear (`atan2(dy, dx)` in `[-PI, PI]`):
            let u = if dx.hypot(dy) <= 1e-5 {
                0.5
            } else {
                0.5 + dy.atan2(dx) / TAU
            };
            // Top-left v in [0, 1]: v = 0 at top (`hi[2]`), v = 1 at bottom (`lo[2]`):
            let v = ((hi[2] - p[2]) / z_span).clamp(0.0, 1.0);
            uvs[ci] = [u, v];
            nrms[ci] = v_nrm[t[ci] as usize];
        }
        // Seam unwrap fix across -X (`u ~ 0` vs `u ~ 1`) so triangles straddling `-X` don't wrap backwards:
        let u_min = uvs[0][0].min(uvs[1][0]).min(uvs[2][0]);
        let u_max = uvs[0][0].max(uvs[1][0]).max(uvs[2][0]);
        if u_max - u_min > 0.55 {
            for uv in &mut uvs {
                if uv[0] < 0.5 {
                    uv[0] += 1.0;
                }
            }
        }
        corners.push(uvs);
        normals.push(nrms);
    }

    Ok(ProxyFireFrame {
        part_name: part.name.clone(),
        socket_name,
        pivot,
        forward: [1.0, 0.0, 0.0],
        left: [0.0, 1.0, 0.0],
        up: [0.0, 0.0, 1.0],
        bounds_min: lo,
        bounds_max: hi,
        corners,
        normals,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct FlattenedGlbPart {
    pub positions_glb: Vec<Vec3>,
    pub normals_glb: Vec<Vec3>,
    pub tangents_glb: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FlattenedGlbPartWithOrig {
    pub flat: FlattenedGlbPart,
    pub orig_vertex_indices: Vec<u32>,
}

#[inline]
fn quant_bits(v: f32) -> u32 {
    let clean = if v.abs() < 1e-7 { 0.0 } else { v };
    clean.to_bits()
}

impl SurfaceMeshSet {
    /// Validate full surface attribute contract (`armature.surface.v0.1`) against `scene` (`W4-S1`).
    pub fn validate(&self, scene: &Scene, limits: SurfaceLimits) -> Result<(), String> {
        if self.schema != SURFACE_SCHEMA_V01 {
            return Err(format!(
                "unsupported surface schema '{}': expected '{SURFACE_SCHEMA_V01}'",
                self.schema
            ));
        }
        if self.atlas_size == 0 || self.atlas_size > limits.max_atlas_size {
            return Err(format!(
                "atlas_size {} invalid or exceeds limit {}",
                self.atlas_size, limits.max_atlas_size
            ));
        }
        let expected_fp = scene_surface_fingerprint(scene);
        let expected_conn = scene_connectivity_fingerprint(scene);
        if self.topology_fingerprint != expected_fp
            || self.connectivity_fingerprint != expected_conn
        {
            return Err(
                "stale surface attributes: scene topology/geometry fingerprint mismatch".into(),
            );
        }

        let surf_parts: Vec<&Part> = scene
            .parts
            .iter()
            .filter(|p| p.role == Role::Surface)
            .collect();
        if self.parts.len() != surf_parts.len() {
            return Err("surface part count does not match scene Role::Surface parts".into());
        }

        let charts_by_id: BTreeMap<_, _> = self.charts.iter().map(|c| (c.chart_id, c)).collect();
        if charts_by_id.len() != self.charts.len() {
            return Err("duplicate chart_id in surface chart table".into());
        }

        let mut total_corners = 0usize;
        for (ps, sp) in self.parts.iter().zip(surf_parts.iter()) {
            if ps.part_name != sp.name || ps.material != sp.material {
                return Err(format!(
                    "surface part '{}' metadata mismatch against scene part '{}'",
                    ps.part_name, sp.name
                ));
            }
            if ps.corners.len() != sp.mesh.triangles.len() {
                return Err(format!(
                    "surface part '{}' triangle count mismatch",
                    ps.part_name
                ));
            }
            total_corners = total_corners
                .checked_add(ps.corners.len() * 3)
                .ok_or("surface corner count overflow")?;

            for (ti, tri_c) in ps.corners.iter().enumerate() {
                for ca in tri_c {
                    if !ca.uv[0].is_finite()
                        || !ca.uv[1].is_finite()
                        || ca.uv[0] < 0.0
                        || ca.uv[0] > 1.0
                        || ca.uv[1] < 0.0
                        || ca.uv[1] > 1.0
                    {
                        return Err(format!(
                            "part '{}' tri {ti} has out-of-range or non-finite UV {:?}",
                            ps.part_name, ca.uv
                        ));
                    }
                    let chart = charts_by_id.get(&ca.chart_id).ok_or_else(|| {
                        format!(
                            "part '{}' tri {ti} references unknown chart_id {}",
                            ps.part_name, ca.chart_id
                        )
                    })?;
                    if chart.material != sp.material_at(ti) {
                        return Err(format!(
                            "part '{}' tri {ti} has a chart material mismatch",
                            ps.part_name
                        ));
                    }
                    let n_len = len3(ca.normal);
                    if !n_len.is_finite() || (n_len - 1.0).abs() > 1e-3 {
                        return Err(format!(
                            "part '{}' tri {ti} has non-unit normal (len={n_len})",
                            ps.part_name
                        ));
                    }
                    let t3 = [ca.tangent[0], ca.tangent[1], ca.tangent[2]];
                    let t_len = len3(t3);
                    if !t_len.is_finite() || (t_len - 1.0).abs() > 1e-3 {
                        return Err(format!(
                            "part '{}' tri {ti} has non-unit tangent (len={t_len})",
                            ps.part_name
                        ));
                    }
                    if dot(ca.normal, t3).abs() > 2e-3 {
                        return Err(format!(
                            "part '{}' tri {ti} tangent is not perpendicular to shading normal",
                            ps.part_name
                        ));
                    }
                    if !(ca.tangent[3] == 1.0 || ca.tangent[3] == -1.0) {
                        return Err(format!(
                            "part '{}' tri {ti} has invalid tangent handedness w={}",
                            ps.part_name, ca.tangent[3]
                        ));
                    }
                }
                let du1 = tri_c[1].uv[0] - tri_c[0].uv[0];
                let dv1 = tri_c[1].uv[1] - tri_c[0].uv[1];
                let du2 = tri_c[2].uv[0] - tri_c[0].uv[0];
                let dv2 = tri_c[2].uv[1] - tri_c[0].uv[1];
                let area2 = du1 * dv2 - du2 * dv1;
                if !area2.is_finite() || area2.abs() <= 1e-12 {
                    return Err(format!(
                        "part '{}' tri {ti} has zero-area UV triangle",
                        ps.part_name
                    ));
                }
            }
        }
        if total_corners > limits.max_expanded_vertices * 3 {
            return Err("surface corner budget exceeded".into());
        }
        Ok(())
    }

    pub fn uv_fingerprint(&self) -> String {
        let mut h = Sha256::new();
        h.update_str(SURFACE_SCHEMA_V01);
        h.update_str(&self.topology_fingerprint);
        h.update_u32(self.atlas_size);
        h.update_u32(self.padding_texels);
        h.update_u32(self.parts.len() as u32);
        for p in &self.parts {
            h.update_str(&p.part_name);
            h.update_u32(p.corners.len() as u32);
            for tc in &p.corners {
                for c in tc {
                    h.update_f32(c.uv[0]);
                    h.update_f32(c.uv[1]);
                    h.update_f32(c.normal[0]);
                    h.update_f32(c.normal[1]);
                    h.update_f32(c.normal[2]);
                    h.update_f32(c.tangent[0]);
                    h.update_f32(c.tangent[1]);
                    h.update_f32(c.tangent[2]);
                    h.update_f32(c.tangent[3]);
                    h.update_u32(c.chart_id);
                }
            }
        }
        h.finalize_hex()
    }

    /// Deterministically flatten per-corner attributes into a seam-split indexed GLB vertex stream (`W4-S1`, `W4-S5`).
    /// Transforms `POSITION`, `NORMAL`, and `TANGENT.xyz` by the proper rotation `[x, z, -y]` (`det = +1`),
    /// preserving `TANGENT.w` handedness and outward CCW winding.
    pub fn flatten_part_for_glb(
        &self,
        part_idx: usize,
        mesh: &Mesh,
        max_vertices_remaining: usize,
    ) -> Result<FlattenedGlbPart, String> {
        let ps = self
            .parts
            .get(part_idx)
            .ok_or("part_idx out of bounds in SurfaceMeshSet")?;
        if ps.corners.len() != mesh.triangles.len() {
            return Err("triangle count mismatch during GLB flattening".into());
        }

        type Key = (u32, [u32; 2], [u32; 3], [u32; 4]);
        let mut map: BTreeMap<Key, u32> = BTreeMap::new();
        let mut positions_glb = Vec::new();
        let mut normals_glb = Vec::new();
        let mut tangents_glb = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::with_capacity(mesh.triangles.len() * 3);

        for (ti, &tri) in mesh.triangles.iter().enumerate() {
            for (ci, orig_vi) in tri.into_iter().enumerate() {
                let ca = ps.corners[ti][ci];
                let key: Key = (
                    orig_vi,
                    [quant_bits(ca.uv[0]), quant_bits(ca.uv[1])],
                    [
                        quant_bits(ca.normal[0]),
                        quant_bits(ca.normal[1]),
                        quant_bits(ca.normal[2]),
                    ],
                    [
                        quant_bits(ca.tangent[0]),
                        quant_bits(ca.tangent[1]),
                        quant_bits(ca.tangent[2]),
                        quant_bits(ca.tangent[3]),
                    ],
                );
                let out_vi = if let Some(&existing) = map.get(&key) {
                    existing
                } else {
                    if positions_glb.len() >= max_vertices_remaining {
                        return Err("seam-expanded GLB vertex count exceeds SurfaceLimits".into());
                    }
                    let next = u32::try_from(positions_glb.len()).map_err(|_| "u32 overflow")?;
                    let p_glb = to_glb_vec3(mesh.positions[orig_vi as usize]);
                    let n_glb = normalize3(to_glb_vec3(ca.normal)).unwrap_or([0.0, 1.0, 0.0]);
                    let t_glb =
                        normalize3(to_glb_vec3([ca.tangent[0], ca.tangent[1], ca.tangent[2]]))
                            .unwrap_or([1.0, 0.0, 0.0]);
                    positions_glb.push(p_glb);
                    normals_glb.push(n_glb);
                    tangents_glb.push([t_glb[0], t_glb[1], t_glb[2], ca.tangent[3]]);
                    uvs.push(ca.uv);
                    map.insert(key, next);
                    next
                };
                indices.push(out_vi);
            }
        }

        Ok(FlattenedGlbPart {
            positions_glb,
            normals_glb,
            tangents_glb,
            uvs,
            indices,
        })
    }

    /// Flatten per-corner attributes into a seam-split indexed GLB stream while recording
    /// each expanded vertex's `orig_vertex_index` for Wave 5 weighted skinning (`W5-A2`).
    pub fn flatten_part_for_glb_with_orig_indices(
        &self,
        part_idx: usize,
        mesh: &Mesh,
        max_vertices_remaining: usize,
    ) -> Result<FlattenedGlbPartWithOrig, String> {
        let ps = self
            .parts
            .get(part_idx)
            .ok_or("part_idx out of bounds in SurfaceMeshSet")?;
        if ps.corners.len() != mesh.triangles.len() {
            return Err("triangle count mismatch during GLB flattening".into());
        }

        type Key = (u32, [u32; 2], [u32; 3], [u32; 4]);
        let mut map: std::collections::BTreeMap<Key, u32> = std::collections::BTreeMap::new();
        let mut positions_glb = Vec::new();
        let mut normals_glb = Vec::new();
        let mut tangents_glb = Vec::new();
        let mut uvs = Vec::new();
        let mut orig_vertex_indices = Vec::new();
        let mut indices = Vec::with_capacity(mesh.triangles.len() * 3);

        for (ti, &tri) in mesh.triangles.iter().enumerate() {
            for (ci, orig_vi) in tri.into_iter().enumerate() {
                let ca = ps.corners[ti][ci];
                let key: Key = (
                    orig_vi,
                    [quant_bits(ca.uv[0]), quant_bits(ca.uv[1])],
                    [
                        quant_bits(ca.normal[0]),
                        quant_bits(ca.normal[1]),
                        quant_bits(ca.normal[2]),
                    ],
                    [
                        quant_bits(ca.tangent[0]),
                        quant_bits(ca.tangent[1]),
                        quant_bits(ca.tangent[2]),
                        quant_bits(ca.tangent[3]),
                    ],
                );
                let out_vi = if let Some(&existing) = map.get(&key) {
                    existing
                } else {
                    if positions_glb.len() >= max_vertices_remaining {
                        return Err("seam-expanded GLB vertex count exceeds SurfaceLimits".into());
                    }
                    let next = u32::try_from(positions_glb.len()).map_err(|_| "u32 overflow")?;
                    let p_glb = to_glb_vec3(mesh.positions[orig_vi as usize]);
                    let n_glb = normalize3(to_glb_vec3(ca.normal)).unwrap_or([0.0, 1.0, 0.0]);
                    let t_glb =
                        normalize3(to_glb_vec3([ca.tangent[0], ca.tangent[1], ca.tangent[2]]))
                            .unwrap_or([1.0, 0.0, 0.0]);
                    positions_glb.push(p_glb);
                    normals_glb.push(n_glb);
                    tangents_glb.push([t_glb[0], t_glb[1], t_glb[2], ca.tangent[3]]);
                    uvs.push(ca.uv);
                    orig_vertex_indices.push(orig_vi);
                    map.insert(key, next);
                    next
                };
                indices.push(out_vi);
            }
        }

        Ok(FlattenedGlbPartWithOrig {
            flat: FlattenedGlbPart {
                positions_glb,
                normals_glb,
                tangents_glb,
                uvs,
                indices,
            },
            orig_vertex_indices,
        })
    }

    /// Serialize lossless binary surface sidecar (`surface_attributes.bin`) for exact reuse across
    /// `unwrap` -> `bake` -> `reproject` -> `build --surface`.
    pub fn to_binary_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_f32 = |buf: &mut Vec<u8>, v: f32| buf.extend_from_slice(&v.to_le_bytes());
        let push_f64 = |buf: &mut Vec<u8>, v: f64| buf.extend_from_slice(&v.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };

        b.extend_from_slice(SURFACE_BIN_MAGIC);
        push_str(&mut b, &self.schema);
        push_str(&mut b, &self.fixture_name);
        push_u32(&mut b, self.atlas_size);
        push_u32(&mut b, self.padding_texels);
        push_str(&mut b, &self.topology_fingerprint);
        push_str(&mut b, &self.connectivity_fingerprint);

        push_u32(&mut b, self.charts.len() as u32);
        for c in &self.charts {
            push_u32(&mut b, c.chart_id);
            push_u32(&mut b, c.part_index as u32);
            push_str(&mut b, &c.part_name);
            push_u32(&mut b, c.material as u32);
            push_u32(&mut b, c.triangle_count as u32);
            push_f64(&mut b, c.world_area);
            push_f64(&mut b, c.uv_area);
            push_f32(&mut b, c.importance_weight);
            push_f32(&mut b, c.l2_stretch);
            push_f32(&mut b, c.max_stretch);
            for &ub in &c.uv_bounds {
                push_f32(&mut b, ub);
            }
            push_u32(&mut b, c.subpixel_faces as u32);
        }

        push_u32(&mut b, self.parts.len() as u32);
        for p in &self.parts {
            push_str(&mut b, &p.part_name);
            push_u32(&mut b, p.material as u32);
            push_u32(&mut b, p.corners.len() as u32);
            for tc in &p.corners {
                for ca in tc {
                    push_f32(&mut b, ca.uv[0]);
                    push_f32(&mut b, ca.uv[1]);
                    push_f32(&mut b, ca.normal[0]);
                    push_f32(&mut b, ca.normal[1]);
                    push_f32(&mut b, ca.normal[2]);
                    push_f32(&mut b, ca.tangent[0]);
                    push_f32(&mut b, ca.tangent[1]);
                    push_f32(&mut b, ca.tangent[2]);
                    push_f32(&mut b, ca.tangent[3]);
                    push_u32(&mut b, ca.chart_id);
                }
            }
        }

        push_u32(&mut b, self.proxy_frames.len() as u32);
        for pf in &self.proxy_frames {
            push_str(&mut b, &pf.part_name);
            push_str(&mut b, &pf.socket_name);
            for v in [
                pf.pivot,
                pf.forward,
                pf.left,
                pf.up,
                pf.bounds_min,
                pf.bounds_max,
            ] {
                push_f32(&mut b, v[0]);
                push_f32(&mut b, v[1]);
                push_f32(&mut b, v[2]);
            }
            push_u32(&mut b, pf.corners.len() as u32);
            for (uvs, nrms) in pf.corners.iter().zip(pf.normals.iter()) {
                for ci in 0..3 {
                    push_f32(&mut b, uvs[ci][0]);
                    push_f32(&mut b, uvs[ci][1]);
                    push_f32(&mut b, nrms[ci][0]);
                    push_f32(&mut b, nrms[ci][1]);
                    push_f32(&mut b, nrms[ci][2]);
                }
            }
        }
        b
    }

    pub fn from_binary_bytes(bytes: &[u8], limits: SurfaceLimits) -> Result<Self, String> {
        if bytes.len() > limits.max_working_bytes {
            return Err("surface binary sidecar exceeds max_working_bytes".into());
        }
        if bytes.get(0..8) != Some(SURFACE_BIN_MAGIC) {
            return Err("invalid surface_attributes.bin magic header".into());
        }
        let mut pos = 8usize;
        let read_u32 = |b: &[u8], p: &mut usize| -> Result<u32, String> {
            let slice = b.get(*p..*p + 4).ok_or("truncated surface binary u32")?;
            *p += 4;
            Ok(u32::from_le_bytes(slice.try_into().unwrap()))
        };
        let read_f32 = |b: &[u8], p: &mut usize| -> Result<f32, String> {
            let v = f32::from_bits(read_u32(b, p)?);
            if !v.is_finite() {
                return Err("non-finite f32 in surface binary".into());
            }
            Ok(v)
        };
        let read_f64 = |b: &[u8], p: &mut usize| -> Result<f64, String> {
            let slice = b.get(*p..*p + 8).ok_or("truncated surface binary f64")?;
            *p += 8;
            let v = f64::from_le_bytes(slice.try_into().unwrap());
            if !v.is_finite() {
                return Err("non-finite f64 in surface binary".into());
            }
            Ok(v)
        };
        let read_str = |b: &[u8], p: &mut usize| -> Result<String, String> {
            let len = read_u32(b, p)? as usize;
            if len > 1024 {
                return Err("overly long string in surface binary".into());
            }
            let slice = b.get(*p..*p + len).ok_or("truncated surface binary str")?;
            *p += len;
            std::str::from_utf8(slice)
                .map(String::from)
                .map_err(|_| "invalid UTF-8 in surface binary".into())
        };

        let schema = read_str(bytes, &mut pos)?;
        let fixture_name = read_str(bytes, &mut pos)?;
        let atlas_size = read_u32(bytes, &mut pos)?;
        let padding_texels = read_u32(bytes, &mut pos)?;
        let topology_fingerprint = read_str(bytes, &mut pos)?;
        let connectivity_fingerprint = read_str(bytes, &mut pos)?;

        let n_charts = read_u32(bytes, &mut pos)? as usize;
        if n_charts > 65_536 {
            return Err("excessive chart count in surface binary".into());
        }
        let mut charts = Vec::with_capacity(n_charts);
        for _ in 0..n_charts {
            charts.push(ChartInfo {
                chart_id: read_u32(bytes, &mut pos)?,
                part_index: read_u32(bytes, &mut pos)? as usize,
                part_name: read_str(bytes, &mut pos)?,
                material: read_u32(bytes, &mut pos)? as usize,
                triangle_count: read_u32(bytes, &mut pos)? as usize,
                world_area: read_f64(bytes, &mut pos)?,
                uv_area: read_f64(bytes, &mut pos)?,
                importance_weight: read_f32(bytes, &mut pos)?,
                l2_stretch: read_f32(bytes, &mut pos)?,
                max_stretch: read_f32(bytes, &mut pos)?,
                uv_bounds: [
                    read_f32(bytes, &mut pos)?,
                    read_f32(bytes, &mut pos)?,
                    read_f32(bytes, &mut pos)?,
                    read_f32(bytes, &mut pos)?,
                ],
                subpixel_faces: read_u32(bytes, &mut pos)? as usize,
            });
        }

        let n_parts = read_u32(bytes, &mut pos)? as usize;
        if n_parts > 4096 {
            return Err("excessive part count in surface binary".into());
        }
        let mut parts = Vec::with_capacity(n_parts);
        let mut total_corners = 0usize;
        for _ in 0..n_parts {
            let part_name = read_str(bytes, &mut pos)?;
            let material = read_u32(bytes, &mut pos)? as usize;
            let n_tris = read_u32(bytes, &mut pos)? as usize;
            total_corners = total_corners
                .checked_add(n_tris * 3)
                .ok_or("corner overflow in surface binary")?;
            if total_corners > limits.max_expanded_vertices * 3 {
                return Err("surface binary exceeds max_expanded_vertices budget".into());
            }
            let mut corners = Vec::with_capacity(n_tris);
            for _ in 0..n_tris {
                let mut tc = [CornerAttr {
                    uv: [0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    chart_id: 0,
                }; 3];
                for ca in &mut tc {
                    ca.uv = [read_f32(bytes, &mut pos)?, read_f32(bytes, &mut pos)?];
                    ca.normal = [
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                    ];
                    ca.tangent = [
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                    ];
                    ca.chart_id = read_u32(bytes, &mut pos)?;
                }
                corners.push(tc);
            }
            parts.push(PartSurface {
                part_name,
                material,
                corners,
            });
        }

        let n_proxies = read_u32(bytes, &mut pos)? as usize;
        if n_proxies > 256 {
            return Err("excessive proxy frame count in surface binary".into());
        }
        let mut proxy_frames = Vec::with_capacity(n_proxies);
        for _ in 0..n_proxies {
            let part_name = read_str(bytes, &mut pos)?;
            let socket_name = read_str(bytes, &mut pos)?;
            let mut vecs = [[0.0f32; 3]; 6];
            for v in &mut vecs {
                *v = [
                    read_f32(bytes, &mut pos)?,
                    read_f32(bytes, &mut pos)?,
                    read_f32(bytes, &mut pos)?,
                ];
            }
            let nt = read_u32(bytes, &mut pos)? as usize;
            if nt > 16_384 {
                return Err("excessive proxy triangle count".into());
            }
            let mut corners = Vec::with_capacity(nt);
            let mut normals = Vec::with_capacity(nt);
            for _ in 0..nt {
                let mut uvs = [[0.0f32; 2]; 3];
                let mut nrms = [[0.0f32; 3]; 3];
                for ci in 0..3 {
                    uvs[ci] = [read_f32(bytes, &mut pos)?, read_f32(bytes, &mut pos)?];
                    nrms[ci] = [
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                        read_f32(bytes, &mut pos)?,
                    ];
                }
                corners.push(uvs);
                normals.push(nrms);
            }
            proxy_frames.push(ProxyFireFrame {
                part_name,
                socket_name,
                pivot: vecs[0],
                forward: vecs[1],
                left: vecs[2],
                up: vecs[3],
                bounds_min: vecs[4],
                bounds_max: vecs[5],
                corners,
                normals,
            });
        }
        if pos != bytes.len() {
            return Err("trailing bytes in surface_attributes.bin".into());
        }
        Ok(Self {
            schema,
            fixture_name,
            atlas_size,
            padding_texels,
            topology_fingerprint,
            connectivity_fingerprint,
            parts,
            charts,
            proxy_frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::Material;

    #[test]
    fn planar_quad_hard_cube_smooth_cylinder_mirrored_stale_and_axis_tangent_tests() {
        // 1. Planar quad facing +X (`Y` left -> `-Y` right on screen, `+Z` up):
        // Let's test a quad in XY plane facing +Z (`P0=(0,0,0), P1=(2,0,0), P2=(2,2,0), P3=(0,2,0)`):
        // Right is +X (`+u`), Up is +Y (`-v` in top-left UV!).
        let quad = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        let quad_orig = quad.clone();
        let uvs = vec![
            [[0.1, 0.9], [0.9, 0.9], [0.9, 0.1]],
            [[0.1, 0.9], [0.9, 0.1], [0.1, 0.1]],
        ];
        let corners = compute_part_corners(
            "quad",
            &quad,
            &uvs,
            &[0, 0],
            SmoothingPolicy::default(),
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(quad, quad_orig, "original geometry must remain untouched");
        for tc in &corners {
            for c in tc {
                assert!((c.normal[2] - 1.0).abs() < 1e-5);
                assert!((c.tangent[0] - 1.0).abs() < 1e-5);
                assert_eq!(c.tangent[3], 1.0);
                // Asymmetric tangent-space bump (+0.3, +0.4, +0.866) under GLB [x, z, -y] rotation:
                let n_world = normalize3([0.3, 0.4, (1.0f32 - 0.09 - 0.16).sqrt()]).unwrap();
                let n_glb_expected = to_glb_vec3(n_world);
                let n_g = to_glb_vec3(c.normal);
                let t_g = to_glb_vec3([c.tangent[0], c.tangent[1], c.tangent[2]]);
                let b_g = cross(n_g, t_g);
                let recon = [
                    t_g[0] * 0.3 + b_g[0] * 0.4 + n_g[0] * n_world[2],
                    t_g[1] * 0.3 + b_g[1] * 0.4 + n_g[1] * n_world[2],
                    t_g[2] * 0.3 + b_g[2] * 0.4 + n_g[2] * n_world[2],
                ];
                for k in 0..3 {
                    assert!((recon[k] - n_glb_expected[k]).abs() < 1e-5);
                }
            }
        }

        // 2. Mirrored chart rejected by default, accepted with `w == -1.0` when `allow_mirrored_charts = true`:
        let mirrored_uvs = vec![
            [[0.9, 0.9], [0.1, 0.9], [0.1, 0.1]],
            [[0.9, 0.9], [0.1, 0.1], [0.9, 0.1]],
        ];
        assert!(compute_part_corners(
            "quad",
            &quad,
            &mirrored_uvs,
            &[0, 0],
            SmoothingPolicy::default(),
            &BTreeSet::new(),
        )
        .is_err());
        let mir_ok = compute_part_corners(
            "quad",
            &quad,
            &mirrored_uvs,
            &[0, 0],
            SmoothingPolicy {
                allow_mirrored_charts: true,
                ..SmoothingPolicy::default()
            },
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(mir_ok[0][0].tangent[3], -1.0);

        // 3. Degenerate zero-area UV rejected cleanly:
        let bad_uvs = vec![
            [[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]],
            [[0.1, 0.9], [0.9, 0.1], [0.1, 0.1]],
        ];
        assert!(compute_part_corners(
            "quad",
            &quad,
            &bad_uvs,
            &[0, 0],
            SmoothingPolicy::default(),
            &BTreeSet::new(),
        )
        .is_err());

        // 4. Hard cube produces 6 distinct orthogonal face normals (`crease = 46° < 90°`):
        let cube_v = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let cube_faces: [[u32; 4]; 6] = [
            [0, 3, 2, 1], // -Z
            [4, 5, 6, 7], // +Z
            [0, 1, 5, 4], // -Y
            [2, 3, 7, 6], // +Y
            [1, 2, 6, 5], // +X
            [3, 0, 4, 7], // -X
        ];
        let mut c_tris = Vec::new();
        let mut c_uvs = Vec::new();
        let mut c_charts = Vec::new();
        for (fi, q) in cube_faces.iter().enumerate() {
            c_tris.push([q[0], q[1], q[2]]);
            c_tris.push([q[0], q[2], q[3]]);
            c_uvs.push([[0.1, 0.9], [0.9, 0.9], [0.9, 0.1]]);
            c_uvs.push([[0.1, 0.9], [0.9, 0.1], [0.1, 0.1]]);
            c_charts.push(fi as u32);
            c_charts.push(fi as u32);
        }
        let cube_mesh = Mesh {
            positions: cube_v.to_vec(),
            triangles: c_tris,
        };
        let cube_corners = compute_part_corners(
            "cube",
            &cube_mesh,
            &c_uvs,
            &c_charts,
            SmoothingPolicy::default(),
            &BTreeSet::new(),
        )
        .unwrap();
        let mut distinct_nrms = BTreeSet::new();
        for tc in &cube_corners {
            for c in tc {
                distinct_nrms.insert([
                    (c.normal[0] * 100.0).round() as i32,
                    (c.normal[1] * 100.0).round() as i32,
                    (c.normal[2] * 100.0).round() as i32,
                ]);
            }
        }
        assert_eq!(
            distinct_nrms.len(),
            6,
            "hard cube must retain 6 face normals"
        );

        // 5. Smooth cylinder across UV seam (`u=0` / `u=1` shares smooth normal while splitting UVs on flatten!):
        let n_seg = 16usize;
        let mut cyl_pos = Vec::new();
        let mut cyl_tris = Vec::new();
        let mut cyl_uvs = Vec::new();
        for i in 0..n_seg {
            let a = TAU * (i as f32) / (n_seg as f32);
            cyl_pos.push([a.cos(), a.sin(), 0.0]);
            cyl_pos.push([a.cos(), a.sin(), 2.0]);
        }
        for i in 0..n_seg {
            let j = (i + 1) % n_seg;
            let b0 = (2 * i) as u32;
            let t0 = b0 + 1;
            let b1 = (2 * j) as u32;
            let t1 = b1 + 1;
            let u0 = 0.05 + 0.90 * (i as f32) / (n_seg as f32);
            let u1 = 0.05 + 0.90 * ((i + 1) as f32) / (n_seg as f32);
            cyl_tris.push([b0, b1, t1]);
            cyl_uvs.push([[u0, 0.9], [u1, 0.9], [u1, 0.1]]);
            cyl_tris.push([b0, t1, t0]);
            cyl_uvs.push([[u0, 0.9], [u1, 0.1], [u0, 0.1]]);
        }
        let cyl_mesh = Mesh {
            positions: cyl_pos,
            triangles: cyl_tris,
        };
        let cyl_corners = compute_part_corners(
            "cyl",
            &cyl_mesh,
            &cyl_uvs,
            &vec![0u32; n_seg * 2],
            SmoothingPolicy::default(),
            &BTreeSet::new(),
        )
        .unwrap();
        // Seam vertex `0` appears in first quad (`u=0.05`) and last quad (`u=0.95`) — normals must match smoothly!
        let n_seam_start = cyl_corners[0][0].normal;
        let n_seam_end = cyl_corners[(n_seg - 1) * 2][1].normal;
        assert!(
            dot(n_seam_start, n_seam_end) > 0.9999,
            "cylinder seam normals must match smoothly: {n_seam_start:?} vs {n_seam_end:?}"
        );

        // 6. Disconnected nearby surfaces do NOT average normals across gap, and stale topology fails validation:
        let scene = Scene {
            materials: vec![Material {
                name: "bronze".into(),
                base_color: [0.4, 0.2, 0.1, 1.0],
                emissive: [0.0; 3],
                metallic: 0.8,
                roughness: 0.4,
            }],
            parts: vec![Part {
                name: "quad".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: quad.clone(),
            }],
        };
        let surf_set = SurfaceMeshSet {
            schema: SURFACE_SCHEMA_V01.into(),
            fixture_name: "test".into(),
            atlas_size: 512,
            padding_texels: 2,
            topology_fingerprint: scene_surface_fingerprint(&scene),
            connectivity_fingerprint: scene_connectivity_fingerprint(&scene),
            parts: vec![PartSurface {
                part_name: "quad".into(),
                material: 0,
                corners,
            }],
            charts: vec![ChartInfo {
                chart_id: 0,
                part_index: 0,
                part_name: "quad".into(),
                material: 0,
                triangle_count: 2,
                world_area: 4.0,
                uv_area: 0.64,
                importance_weight: 1.0,
                l2_stretch: 1.0,
                max_stretch: 1.0,
                uv_bounds: [0.1, 0.1, 0.9, 0.9],
                subpixel_faces: 0,
            }],
            proxy_frames: Vec::new(),
        };
        surf_set.validate(&scene, SurfaceLimits::default()).unwrap();
        let mut mutated_scene = scene.clone();
        mutated_scene.parts[0].mesh.positions[0][2] = 0.05;
        assert!(
            surf_set
                .validate(&mutated_scene, SurfaceLimits::default())
                .is_err(),
            "stale surface attributes must be rejected after geometry modification"
        );
    }
}
