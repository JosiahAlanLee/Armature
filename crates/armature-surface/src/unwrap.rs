//! `W4-S2`: Deterministic UV chart segmentation, injection-verified metric parameterization,
//! importance-weighted atlas packing, exact 2D polygon-clipping overlap validation, and
//! diagnostic UV/chart/coverage map generation.

use crate::contract::{
    build_proxy_fire_frame, compute_part_corners, len3, normalize3, ChartInfo, PartSurface,
    SmoothingPolicy, SurfaceLimits, SurfaceMeshSet, SURFACE_SCHEMA_V01,
};
use crate::hash::{scene_connectivity_fingerprint, scene_surface_fingerprint};
use crate::pack;
use crate::trim_charts::{self, orient_for_packing, unfold_trim, UvTri, MAX_TRIM_FACES};
use armature_core::{cross, dot, sub, Mesh, Part, Role, Scene, Vec3};
use armature_render::encode::{png_gray8, png_rgb8, publish_staged_dir};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct UnwrapConfig {
    pub atlas_size: u32,
    /// Optional explicit per-side padding in texels (`None` => `max(2, atlas_size * 8 / 2048)`).
    pub padding_texels: Option<u32>,
    pub smoothing: SmoothingPolicy,
    /// Maximum angle between face normals across a chart edge. Absent keeps legacy unwrap.
    pub chart_merge_angle_deg: Option<f32>,
    /// Minimum `dot(tri_normal, chart_mean_normal)` before splitting a curved patch (`0.46` default).
    pub min_chart_normal_cos: f32,
    /// Pack chart shapes instead of their bounding boxes. Off keeps the original layout, so
    /// textures painted for it still fit.
    pub tight_pack: bool,
}

impl Default for UnwrapConfig {
    fn default() -> Self {
        Self {
            atlas_size: 2048,
            padding_texels: None,
            smoothing: SmoothingPolicy::default(),
            chart_merge_angle_deg: None,
            min_chart_normal_cos: 0.46,
            tight_pack: false,
        }
    }
}

impl UnwrapConfig {
    pub fn resolved_padding(&self) -> Result<u32, String> {
        if !matches!(self.atlas_size, 256 | 512 | 1024 | 2048 | 4096) {
            return Err(format!(
                "unsupported atlas_size {}: expected power-of-two in {{256, 512, 1024, 2048, 4096}}",
                self.atlas_size
            ));
        }
        if self
            .chart_merge_angle_deg
            .is_some_and(|a| !(0.0..180.0).contains(&a))
        {
            return Err("chart merge angle must be in [0, 180) degrees".into());
        }
        let default_pad = ((self.atlas_size * 8) / 2048).max(2);
        let pad = self.padding_texels.unwrap_or(default_pad);
        if pad < 1 || pad >= self.atlas_size / 4 {
            return Err(format!(
                "invalid padding_texels {pad} for atlas_size {}",
                self.atlas_size
            ));
        }
        Ok(pad)
    }
}

#[derive(Clone, Debug)]
pub struct UnwrapStats {
    pub atlas_size: u32,
    pub padding_texels: u32,
    pub effective_safe_mip_levels: u32,
    pub chart_count: usize,
    pub total_surface_triangles: usize,
    pub total_world_area: f64,
    pub occupied_uv_fraction: f64,
    pub mean_texels_per_unit: f64,
    pub min_texels_per_unit: f64,
    pub max_texels_per_unit: f64,
    pub mean_l2_stretch: f32,
    pub max_l2_stretch: f32,
    pub positive_area_overlaps: usize,
    pub subpixel_faces: usize,
    pub raster_chart_texels: usize,
    pub raster_gutter_texels: usize,
    pub chart_merge_angle_deg: Option<f32>,
    pub small_island_count: usize,
    pub small_island_occupied_uv_fraction: f64,
    pub part_density: Vec<PartDensity>,
    pub worst_stretch_charts: Vec<(u32, String, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct PartDensity {
    pub name: String,
    pub chart_count: usize,
    pub mean_texels_per_unit: f64,
    pub small_island_count: usize,
    pub small_island_occupied_uv_fraction: f64,
}

/// Semantic visual importance multiplier by part naming convention (`W4-S2`: higher texel density
/// on prominent facial/brow/chest inlays and moldings vs recessed backing pocket floors).
pub fn semantic_part_importance(part_name: &str) -> f32 {
    if part_name.contains("floor") {
        0.72
    } else if part_name.contains("inlay")
        || part_name.contains("brow")
        || part_name.contains("portal")
        || part_name.contains("sternum")
    {
        1.22
    } else {
        1.0
    }
}

#[derive(Clone)]
struct RawChart {
    part_index: usize,
    part_name: String,
    material: usize,
    importance: f32,
    tri_indices: Vec<usize>,
    /// Metric-space `[u_m, v_m]` per triangle corner (`1.0` unit == `1.0` map unit on tangent plane).
    metric_uvs: Vec<[[f32; 2]; 3]>,
    max_uv: [f32; 2],
    world_area: f64,
    l2_stretch: f32,
    max_stretch: f32,
}

#[inline]
fn pos_bits(p: Vec3) -> [u32; 3] {
    [
        if p[0] == 0.0 { 0 } else { p[0].to_bits() },
        if p[1] == 0.0 { 0 } else { p[1].to_bits() },
        if p[2] == 0.0 { 0 } else { p[2].to_bits() },
    ]
}

/// Project `tris` of `mesh` onto the right-handed tangent plane of `mean_normal` (`u` right, `v` down).
/// Returns `None` if any triangle projects with non-positive right-handed area (`det >= -1e-10`).
fn project_patch_planar(
    mesh: &Mesh,
    tri_indices: &[usize],
    face_normals: &[Vec3],
) -> Option<Vec<[[f32; 2]; 3]>> {
    let mut n_sum = [0.0f64; 3];
    for &ti in tri_indices {
        let tri = mesh.triangles[ti];
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let w = f64::from(0.5 * len3(cross(sub(p1, p0), sub(p2, p0)))).max(1e-8);
        n_sum[0] += f64::from(face_normals[ti][0]) * w;
        n_sum[1] += f64::from(face_normals[ti][1]) * w;
        n_sum[2] += f64::from(face_normals[ti][2]) * w;
    }
    let n_patch = normalize3([n_sum[0] as f32, n_sum[1] as f32, n_sum[2] as f32])?;
    let up_ref = if n_patch[2].abs() < 0.92 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_right = normalize3(cross(up_ref, n_patch))?;
    let b_up = normalize3(cross(n_patch, u_right))?;

    let mut out = Vec::with_capacity(tri_indices.len());
    for &ti in tri_indices {
        let tri = mesh.triangles[ti];
        let mut uv = [[0.0f32; 2]; 3];
        for ci in 0..3 {
            let p = mesh.positions[tri[ci] as usize];
            uv[ci] = [dot(p, u_right), -dot(p, b_up)];
        }
        let du1 = f64::from(uv[1][0] - uv[0][0]);
        let dv1 = f64::from(uv[1][1] - uv[0][1]);
        let du2 = f64::from(uv[2][0] - uv[0][0]);
        let dv2 = f64::from(uv[2][1] - uv[0][1]);
        // Right-handed in `(u, -v)` requires `du1 * dv2 - du2 * dv1 < 0`:
        if du1 * dv2 - du2 * dv1 >= -1e-9 {
            return None;
        }
        out.push(uv);
    }
    Some(out)
}

/// Exact 2D Sutherland-Hodgman polygon intersection area between two 2D triangles.
/// Shared edges or vertices yield `0.0`; only positive-area interior overlaps return `> 0.0`.
pub fn triangle_overlap_area_2d(a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]) -> f64 {
    let signed_area = |pts: &[[f64; 2]]| -> f64 {
        if pts.len() < 3 {
            return 0.0;
        }
        let mut s = 0.0;
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            s += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
        }
        0.5 * s
    };

    // Orient both clip and subject polygons CCW in standard 2D math coordinates (`signed_area > 0`):
    let to_ccw = |t: &[[f64; 2]; 3]| -> Vec<[f64; 2]> {
        let v = vec![t[0], t[1], t[2]];
        if signed_area(&v) < 0.0 {
            vec![t[0], t[2], t[1]]
        } else {
            v
        }
    };
    let mut poly = to_ccw(a);
    let clip = to_ccw(b);
    if signed_area(&poly) <= 1e-15 || signed_area(&clip) <= 1e-15 {
        return 0.0;
    }

    let eps = 1e-12;
    for i in 0..3 {
        let c0 = clip[i];
        let c1 = clip[(i + 1) % 3];
        let ex = c1[0] - c0[0];
        let ey = c1[1] - c0[1];
        let inside = |p: [f64; 2]| -> f64 { ex * (p[1] - c0[1]) - ey * (p[0] - c0[0]) };

        let mut next_poly = Vec::with_capacity(poly.len() + 1);
        for k in 0..poly.len() {
            let p_curr = poly[k];
            let p_prev = poly[(k + poly.len() - 1) % poly.len()];
            let d_curr = inside(p_curr);
            let d_prev = inside(p_prev);
            if d_curr >= -eps {
                if d_prev < -eps {
                    let t = d_prev / (d_prev - d_curr);
                    next_poly.push([
                        p_prev[0] + t * (p_curr[0] - p_prev[0]),
                        p_prev[1] + t * (p_curr[1] - p_prev[1]),
                    ]);
                }
                next_poly.push(p_curr);
            } else if d_prev >= -eps {
                let t = d_prev / (d_prev - d_curr);
                next_poly.push([
                    p_prev[0] + t * (p_curr[0] - p_prev[0]),
                    p_prev[1] + t * (p_curr[1] - p_prev[1]),
                ]);
            }
        }
        poly = next_poly;
        if poly.len() < 3 {
            return 0.0;
        }
    }
    signed_area(&poly).max(0.0)
}

/// Fast grid-accelerated 2D overlap detector over a slice of UV triangles.
/// Returns the count of triangle pairs with positive intersection area (`> min_overlap_area`).
pub fn count_positive_area_uv_overlaps(
    uv_tris: &[[[f32; 2]; 3]],
    grid_res: usize,
    min_overlap_area: f64,
) -> usize {
    if uv_tris.len() < 2 {
        return 0;
    }
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for t in uv_tris {
        for p in t {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
    }
    let span_u = (hi[0] - lo[0]).max(1e-6);
    let span_v = (hi[1] - lo[1]).max(1e-6);
    let g = grid_res.max(4);
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); g * g];
    let mut aabbs = Vec::with_capacity(uv_tris.len());

    for (ti, t) in uv_tris.iter().enumerate() {
        let u0 = t[0][0].min(t[1][0]).min(t[2][0]);
        let v0 = t[0][1].min(t[1][1]).min(t[2][1]);
        let u1 = t[0][0].max(t[1][0]).max(t[2][0]);
        let v1 = t[0][1].max(t[1][1]).max(t[2][1]);
        aabbs.push([u0, v0, u1, v1]);
        let gx0 = (((u0 - lo[0]) / span_u * (g as f32)).floor() as isize).clamp(0, (g - 1) as isize)
            as usize;
        let gx1 = (((u1 - lo[0]) / span_u * (g as f32)).floor() as isize).clamp(0, (g - 1) as isize)
            as usize;
        let gy0 = (((v0 - lo[1]) / span_v * (g as f32)).floor() as isize).clamp(0, (g - 1) as isize)
            as usize;
        let gy1 = (((v1 - lo[1]) / span_v * (g as f32)).floor() as isize).clamp(0, (g - 1) as isize)
            as usize;
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                cells[gy * g + gx].push(ti);
            }
        }
    }

    let mut tested: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut overlaps = 0usize;
    for bucket in &cells {
        for i in 0..bucket.len() {
            let ta = bucket[i];
            let ba = aabbs[ta];
            for &tb in &bucket[i + 1..] {
                let pair = if ta < tb { (ta, tb) } else { (tb, ta) };
                let bb = aabbs[tb];
                if ba[2] <= bb[0] + 1e-7
                    || bb[2] <= ba[0] + 1e-7
                    || ba[3] <= bb[1] + 1e-7
                    || bb[3] <= ba[1] + 1e-7
                {
                    continue;
                }
                if !tested.insert(pair) {
                    continue;
                }
                let qa = [
                    [f64::from(uv_tris[ta][0][0]), f64::from(uv_tris[ta][0][1])],
                    [f64::from(uv_tris[ta][1][0]), f64::from(uv_tris[ta][1][1])],
                    [f64::from(uv_tris[ta][2][0]), f64::from(uv_tris[ta][2][1])],
                ];
                let qb = [
                    [f64::from(uv_tris[tb][0][0]), f64::from(uv_tris[tb][0][1])],
                    [f64::from(uv_tris[tb][1][0]), f64::from(uv_tris[tb][1][1])],
                    [f64::from(uv_tris[tb][2][0]), f64::from(uv_tris[tb][2][1])],
                ];
                if triangle_overlap_area_2d(&qa, &qb) > min_overlap_area {
                    overlaps += 1;
                }
            }
        }
    }
    overlaps
}

/// Sander et al. (2001) `L2` singular-value stretch of mapping 2D UV `(s, t)` -> 3D `(P0, P1, P2)`,
/// normalized by a unit scale factor (`1.0` == isometric zero-stretch projection).
fn compute_chart_stretch_metrics(
    mesh: &Mesh,
    tri_indices: &[usize],
    metric_uvs: &[[[f32; 2]; 3]],
) -> (f64, f64, f32, f32) {
    let mut world_area_sum = 0.0f64;
    let mut uv_area_sum = 0.0f64;
    let mut stretch_sq_weighted = 0.0f64;
    let mut max_s = 1.0f32;

    for (&ti, uv) in tri_indices.iter().zip(metric_uvs.iter()) {
        let tri = mesh.triangles[ti];
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let w_area = 0.5 * f64::from(len3(cross(sub(p1, p0), sub(p2, p0))));

        let s1 = f64::from(uv[1][0] - uv[0][0]);
        let t1 = f64::from(-(uv[1][1] - uv[0][1]));
        let s2 = f64::from(uv[2][0] - uv[0][0]);
        let t2 = f64::from(-(uv[2][1] - uv[0][1]));
        let uv_area = (0.5 * (s1 * t2 - s2 * t1)).abs().max(1e-14);

        let q1 = sub(p1, p0);
        let q2 = sub(p2, p0);
        let inv_2a = 1.0 / (2.0 * uv_area);
        let ss = [
            (f64::from(q1[0]) * t2 - f64::from(q2[0]) * t1) * inv_2a,
            (f64::from(q1[1]) * t2 - f64::from(q2[1]) * t1) * inv_2a,
            (f64::from(q1[2]) * t2 - f64::from(q2[2]) * t1) * inv_2a,
        ];
        let st = [
            (f64::from(q2[0]) * s1 - f64::from(q1[0]) * s2) * inv_2a,
            (f64::from(q2[1]) * s1 - f64::from(q1[1]) * s2) * inv_2a,
            (f64::from(q2[2]) * s1 - f64::from(q1[2]) * s2) * inv_2a,
        ];
        let a = ss[0] * ss[0] + ss[1] * ss[1] + ss[2] * ss[2];
        let c = st[0] * st[0] + st[1] * st[1] + st[2] * st[2];
        let l2_sq = 0.5 * (a + c);
        let l2 = l2_sq.sqrt().max(1.0) as f32;
        max_s = max_s.max(l2);
        world_area_sum += w_area;
        uv_area_sum += uv_area;
        stretch_sq_weighted += w_area * l2_sq;
    }
    let mean_l2 = if world_area_sum > 1e-12 {
        (stretch_sq_weighted / world_area_sum).sqrt().max(1.0) as f32
    } else {
        1.0
    };
    (world_area_sum, uv_area_sum, mean_l2, max_s)
}

/// Partition `part` into overlap-free, flip-free metric charts (`W4-S2`).
fn build_part_raw_charts(
    part_index: usize,
    part: &Part,
    cfg: &UnwrapConfig,
) -> Result<Vec<RawChart>, String> {
    let mesh = &part.mesh;
    let nt = mesh.triangles.len();
    if nt == 0 {
        return Err(format!("part '{}' has zero triangles", part.name));
    }

    let mut pos_map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
    let mut welded = vec![0u32; mesh.positions.len()];
    for (vi, &p) in mesh.positions.iter().enumerate() {
        let next = pos_map.len() as u32;
        welded[vi] = *pos_map.entry(pos_bits(p)).or_insert(next);
    }

    let mut face_normals = Vec::with_capacity(nt);
    let mut centroids = Vec::with_capacity(nt);
    for &tri in &mesh.triangles {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let fnrm = normalize3(cross(sub(p1, p0), sub(p2, p0)))
            .ok_or_else(|| format!("degenerate triangle in part '{}'", part.name))?;
        face_normals.push(fnrm);
        centroids.push([
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ]);
    }

    // Build smooth manifold dual adjacency graph:
    let crease_cos = cfg
        .chart_merge_angle_deg
        .unwrap_or(cfg.smoothing.crease_angle_deg)
        .to_radians()
        .cos()
        - if cfg.chart_merge_angle_deg.is_some() {
            1e-6
        } else {
            0.0
        };
    let mut edge_uses: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    for (ti, &tri) in mesh.triangles.iter().enumerate() {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let wa = welded[a as usize];
            let wb = welded[b as usize];
            let (key, fwd) = if wa < wb {
                ((wa, wb), true)
            } else {
                ((wb, wa), false)
            };
            edge_uses.entry(key).or_default().push((ti, fwd));
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nt];
    for uses in edge_uses.values() {
        if uses.len() == 2 && uses[0].1 != uses[1].1 {
            let t0 = uses[0].0;
            let t1 = uses[1].0;
            if part.material_at(t0) == part.material_at(t1)
                && dot(face_normals[t0], face_normals[t1]) >= crease_cos
            {
                adj[t0].push(t1);
                adj[t1].push(t0);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    // Initial greedy normal-cone BFS segmentation:
    let importance = semantic_part_importance(&part.name);
    let mut out_charts = Vec::new();
    let mut assigned = vec![false; nt];
    if cfg.chart_merge_angle_deg.is_some() {
        let mut seen = vec![false; nt];
        for seed in 0..nt {
            if seen[seed] {
                continue;
            }
            let mut component = vec![seed];
            seen[seed] = true;
            let mut i = 0;
            while i < component.len() {
                for &nb in &adj[component[i]] {
                    if !seen[nb] {
                        component.push(nb);
                        seen[nb] = true;
                    }
                }
                i += 1;
            }
            if !(2..=MAX_TRIM_FACES).contains(&component.len()) {
                continue;
            }
            component.sort_unstable();
            if let Some((patch, uvs)) = unfold_trim(mesh, &face_normals, &welded, &adj, &component)
            {
                for &tri in &patch {
                    assigned[tri] = true;
                }
                out_charts.push(make_raw_chart(part, part_index, importance, patch, uvs));
            }
        }
    }
    let mut candidate_patches: Vec<Vec<usize>> = Vec::new();
    for seed in 0..nt {
        if assigned[seed] {
            continue;
        }
        assigned[seed] = true;
        let seed_n = face_normals[seed];
        let mut patch = vec![seed];
        let mut queue = VecDeque::new();
        queue.push_back(seed);
        while let Some(curr) = queue.pop_front() {
            for &nb in &adj[curr] {
                if !assigned[nb] && dot(face_normals[nb], seed_n) >= cfg.min_chart_normal_cos {
                    assigned[nb] = true;
                    patch.push(nb);
                    queue.push_back(nb);
                }
            }
        }
        patch.sort_unstable();
        candidate_patches.push(patch);
    }

    // Verify every patch projects with ZERO flips and ZERO 2D overlaps; bisect recursively if needed!
    let mut work_queue: VecDeque<Vec<usize>> = candidate_patches.into();

    while let Some(patch) = work_queue.pop_front() {
        let valid_uvs = project_patch_planar(mesh, &patch, &face_normals)
            .filter(|uvs| patch.len() == 1 || count_positive_area_uv_overlaps(uvs, 16, 1e-11) == 0);

        if let Some(mut uvs) = valid_uvs {
            if cfg.tight_pack || cfg.chart_merge_angle_deg.is_some() {
                orient_for_packing(&mut uvs);
            }
            out_charts.push(make_raw_chart(part, part_index, importance, patch, uvs));
        } else {
            // Deterministic spatial bisection along dominant centroid spread axis (guaranteed `1 <= a < patch.len()`):
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for &ti in &patch {
                let c = centroids[ti];
                for k in 0..3 {
                    lo[k] = lo[k].min(c[k]);
                    hi[k] = hi[k].max(c[k]);
                }
            }
            let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
                0
            } else if spans[1] >= spans[2] {
                1
            } else {
                2
            };
            let mut sorted = patch;
            sorted.sort_by(|&a, &b| {
                centroids[a][axis]
                    .total_cmp(&centroids[b][axis])
                    .then_with(|| a.cmp(&b))
            });
            let mid = sorted.len() / 2;
            let right = sorted.split_off(mid);
            let left = sorted;
            // Re-extract connected components within `left` and `right` so charts stay contiguous:
            for half in [left, right] {
                let set: BTreeSet<usize> = half.iter().copied().collect();
                let mut vis = BTreeSet::new();
                for &s in &half {
                    if !vis.insert(s) {
                        continue;
                    }
                    let mut comp = vec![s];
                    let mut q = VecDeque::new();
                    q.push_back(s);
                    while let Some(u) = q.pop_front() {
                        for &nb in &adj[u] {
                            if set.contains(&nb) && vis.insert(nb) {
                                comp.push(nb);
                                q.push_back(nb);
                            }
                        }
                    }
                    comp.sort_unstable();
                    work_queue.push_back(comp);
                }
            }
        }
    }
    Ok(out_charts)
}

fn make_raw_chart(
    part: &Part,
    part_index: usize,
    importance: f32,
    patch: Vec<usize>,
    mut uvs: Vec<UvTri>,
) -> RawChart {
    let (lo, hi) = trim_charts::bounds(&uvs);
    for p in uvs.iter_mut().flatten() {
        p[0] -= lo[0];
        p[1] -= lo[1];
    }
    let (world_area, _, l2_stretch, max_stretch) =
        compute_chart_stretch_metrics(&part.mesh, &patch, &uvs);
    RawChart {
        part_index,
        part_name: part.name.clone(),
        material: part.material_at(patch[0]),
        importance,
        tri_indices: patch,
        metric_uvs: uvs,
        max_uv: [(hi[0] - lo[0]).max(1e-5), (hi[1] - lo[1]).max(1e-5)],
        world_area,
        l2_stretch,
        max_stretch,
    }
}

#[derive(Clone, Copy)]
struct PlacedRect {
    x_px: u32,
    y_px: u32,
    inner_w_px: f32,
    inner_h_px: f32,
}

/// Deterministic Skyline Bottom-Left-Best-Fit packer with exact `pad_px` border around every island (`W4-S2`).
fn try_pack_skyline(
    charts: &[RawChart],
    order: &[usize],
    atlas_size: u32,
    pad_px: u32,
    base_texels_per_unit: f32,
) -> Option<Vec<PlacedRect>> {
    // Skyline segments `(x_start, y_top, width)`
    let mut skyline: Vec<(u32, u32, u32)> = vec![(0, 0, atlas_size)];
    let mut placed = vec![
        PlacedRect {
            x_px: 0,
            y_px: 0,
            inner_w_px: 0.0,
            inner_h_px: 0.0,
        };
        charts.len()
    ];

    for &ci in order {
        let ch = &charts[ci];
        let scale = base_texels_per_unit * ch.importance;
        // Minimum inner chart box of 1.5 texels so narrow bevel strips stay addressable without collapsing:
        let inner_w = (ch.max_uv[0] * scale).max(1.5);
        let inner_h = (ch.max_uv[1] * scale).max(1.5);
        let box_w = (inner_w.ceil() as u32).checked_add(2 * pad_px)?;
        let box_h = (inner_h.ceil() as u32).checked_add(2 * pad_px)?;
        if box_w > atlas_size || box_h > atlas_size {
            return None;
        }

        // Find lowest `y` (tie-broken by leftmost `x`) where `box_w` fits across contiguous skyline segments:
        let mut best: Option<(u32, u32, usize)> = None;
        for idx in 0..skyline.len() {
            let x = skyline[idx].0;
            if x + box_w > atlas_size {
                continue;
            }
            let mut width_rem = box_w;
            let mut max_y = skyline[idx].1;
            let mut j = idx;
            while width_rem > 0 && j < skyline.len() {
                max_y = max_y.max(skyline[j].1);
                if max_y + box_h > atlas_size {
                    break;
                }
                width_rem = width_rem.saturating_sub(skyline[j].2);
                j += 1;
            }
            if width_rem == 0 && max_y + box_h <= atlas_size {
                match best {
                    None => best = Some((max_y, x, idx)),
                    Some((by, bx, _)) if (max_y, x) < (by, bx) => best = Some((max_y, x, idx)),
                    _ => {}
                }
            }
        }

        let (best_y, best_x, seg_idx) = best?;
        placed[ci] = PlacedRect {
            x_px: best_x + pad_px,
            y_px: best_y + pad_px,
            inner_w_px: inner_w,
            inner_h_px: inner_h,
        };

        // Insert new skyline segment `(best_x, best_y + box_h, box_w)` and trim covered segments:
        skyline.insert(seg_idx, (best_x, best_y + box_h, box_w));
        let new_end = best_x + box_w;
        let k = seg_idx + 1;
        while k < skyline.len() {
            let (sx, sy, sw) = skyline[k];
            if sx < new_end {
                let s_end = sx + sw;
                if s_end <= new_end {
                    skyline.remove(k);
                    continue;
                } else {
                    skyline[k] = (new_end, sy, s_end - new_end);
                    break;
                }
            } else {
                break;
            }
        }
        // Merge adjacent skyline segments at equal height:
        let mut m = 0usize;
        while m + 1 < skyline.len() {
            if skyline[m].1 == skyline[m + 1].1 {
                skyline[m].2 += skyline[m + 1].2;
                skyline.remove(m + 1);
            } else {
                m += 1;
            }
        }
    }
    Some(placed)
}

/// Repacks charts by shape at the largest scale that fits, turning them in place. Falls back to
/// the box layout it is given, so the result is never smaller.
fn pack_tight(
    charts: &mut [RawChart],
    boxes: Vec<PlacedRect>,
    box_tpu: f32,
    atlas_size: u32,
    pad_px: u32,
) -> (Vec<PlacedRect>, f32) {
    let shapes: Vec<_> = charts
        .iter()
        .map(|c| pack::Shape {
            tris: &c.metric_uvs,
            size: c.max_uv,
            importance: c.importance,
        })
        .collect();
    // No layout can exceed the scale at which the charts' own area fills the atlas.
    let area: f64 = charts
        .iter()
        .flat_map(|c| {
            c.metric_uvs
                .iter()
                .map(move |t| (t, f64::from(c.importance)))
        })
        .map(|(t, w)| {
            let [a, b, c] = t.map(|p| p.map(f64::from));
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * w * w
        })
        .sum();
    let mut lo = box_tpu;
    let mut hi = (f64::from(atlas_size) / area.max(1e-9).sqrt()) as f32;
    let mut best = None;
    while hi - lo > 0.004 * lo {
        let mid = 0.5 * (lo + hi);
        match pack::try_pack(&shapes, atlas_size, pad_px, mid) {
            Some(found) => {
                best = Some(found);
                lo = mid;
            }
            None => hi = mid,
        }
    }
    let Some(best) = best else {
        return (boxes, box_tpu);
    };
    let placed = charts
        .iter_mut()
        .zip(best)
        .map(|(c, at)| {
            let texels = pack::turned_size(
                pack::texel_size(c.max_uv, lo * c.importance),
                at.quarter_turns,
            );
            for p in c.metric_uvs.iter_mut().flatten() {
                *p = pack::turn(*p, c.max_uv, at.quarter_turns);
            }
            c.max_uv = pack::turned_size(c.max_uv, at.quarter_turns);
            PlacedRect {
                x_px: at.x_px,
                y_px: at.y_px,
                inner_w_px: texels[0],
                inner_h_px: texels[1],
            }
        })
        .collect();
    (placed, lo)
}

/// Unwrap all `Role::Surface` parts of `scene` into a shared padded atlas (`W4-S2`).
pub fn unwrap_scene(
    fixture_name: &str,
    scene: &Scene,
    cfg: &UnwrapConfig,
    limits: SurfaceLimits,
) -> Result<(SurfaceMeshSet, UnwrapStats), String> {
    scene.validate(armature_core::Limits::default())?;
    let pad_px = cfg.resolved_padding()?;
    if cfg.atlas_size > limits.max_atlas_size {
        return Err(format!(
            "atlas_size {} exceeds SurfaceLimits.max_atlas_size {}",
            cfg.atlas_size, limits.max_atlas_size
        ));
    }

    // Pre-flight working memory check (`atlas_size^2 * 16 bytes` diagnostic maps + corner tables):
    let px_count = (cfg.atlas_size as usize)
        .checked_mul(cfg.atlas_size as usize)
        .ok_or("atlas pixel overflow")?;
    let est_bytes = px_count
        .checked_mul(20)
        .and_then(|b| b.checked_add(scene.parts.len() * 4096))
        .ok_or("unwrap working bytes overflow")?;
    if est_bytes > limits.max_working_bytes {
        return Err(format!(
            "unwrap estimated working set ({est_bytes} B) exceeds max_working_bytes ({} B)",
            limits.max_working_bytes
        ));
    }

    let surf_parts: Vec<(usize, &Part)> = scene
        .parts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.role == Role::Surface)
        .collect();
    if surf_parts.is_empty() {
        return Err("scene has no Role::Surface parts to unwrap".into());
    }

    let mut raw_charts: Vec<RawChart> = Vec::new();
    for (surf_idx, (_, part)) in surf_parts.iter().enumerate() {
        let mut p_charts = build_part_raw_charts(surf_idx, part, cfg)?;
        raw_charts.append(&mut p_charts);
    }

    let max_possible_charts = ((cfg.atlas_size / (2 * pad_px + 2)) as usize).pow(2);
    if raw_charts.len() > max_possible_charts {
        return Err(format!(
            "impossible atlas pack: {} charts cannot fit in {}x{} with {pad_px}px padding per side",
            raw_charts.len(),
            cfg.atlas_size,
            cfg.atlas_size
        ));
    }

    // Sort charts deterministically by descending weighted bounding height, then width, then `(part_index, first_tri)`:
    let mut order: Vec<usize> = (0..raw_charts.len()).collect();
    order.sort_by(|&a, &b| {
        let ha = raw_charts[a].max_uv[1] * raw_charts[a].importance;
        let hb = raw_charts[b].max_uv[1] * raw_charts[b].importance;
        let wa = raw_charts[a].max_uv[0] * raw_charts[a].importance;
        let wb = raw_charts[b].max_uv[0] * raw_charts[b].importance;
        hb.total_cmp(&ha)
            .then_with(|| wb.total_cmp(&wa))
            .then_with(|| raw_charts[a].part_index.cmp(&raw_charts[b].part_index))
            .then_with(|| raw_charts[a].tri_indices[0].cmp(&raw_charts[b].tri_indices[0]))
    });

    // Upper bound on `base_texels_per_unit` from total weighted bounding area:
    let total_bbox_area: f64 = raw_charts
        .iter()
        .map(|c| {
            f64::from(c.max_uv[0] * c.importance).max(0.05)
                * f64::from(c.max_uv[1] * c.importance).max(0.05)
        })
        .sum();
    let max_tpu = ((px_count as f64 / total_bbox_area.max(1e-6)).sqrt() as f32 * 1.15).max(0.25);

    // Verify minimum feasible scale fits at all (`tpu = 0.01`):
    if try_pack_skyline(&raw_charts, &order, cfg.atlas_size, pad_px, 0.01).is_none() {
        return Err(format!(
            "impossible atlas pack at {}x{} with {pad_px}px padding for {} charts",
            cfg.atlas_size,
            cfg.atlas_size,
            raw_charts.len()
        ));
    }

    let mut lo_tpu = 0.01f32;
    let mut hi_tpu = max_tpu;
    for _ in 0..26 {
        let mid = 0.5 * (lo_tpu + hi_tpu);
        if try_pack_skyline(&raw_charts, &order, cfg.atlas_size, pad_px, mid).is_some() {
            lo_tpu = mid;
        } else {
            hi_tpu = mid;
        }
    }
    let placed = try_pack_skyline(&raw_charts, &order, cfg.atlas_size, pad_px, lo_tpu)
        .ok_or("unexpected skyline pack failure at converged scale")?;
    let (placed, lo_tpu) = if cfg.tight_pack {
        pack_tight(&mut raw_charts, placed, lo_tpu, cfg.atlas_size, pad_px)
    } else {
        (placed, lo_tpu)
    };

    // Map metric UVs into normalized `[0, 1]²` atlas coordinates and assemble `PartSurface`s:
    let inv_atlas = 1.0 / (cfg.atlas_size as f32);
    let mut part_tri_uvs: Vec<Vec<[[f32; 2]; 3]>> = surf_parts
        .iter()
        .map(|(_, p)| vec![[[0.0; 2]; 3]; p.mesh.triangles.len()])
        .collect();
    let mut part_tri_charts: Vec<Vec<u32>> = surf_parts
        .iter()
        .map(|(_, p)| vec![0u32; p.mesh.triangles.len()])
        .collect();

    let mut chart_infos = Vec::with_capacity(raw_charts.len());
    let mut all_atlas_tris: Vec<[[f32; 2]; 3]> = Vec::new();
    let mut total_world_area = 0.0f64;
    let mut total_uv_area = 0.0f64;
    let mut total_subpixel_faces = 0usize;
    let mut stretch_w_sum = 0.0f64;
    let mut max_l2_stretch = 1.0f32;
    let mut tpu_min = f64::INFINITY;
    let mut tpu_max = 0.0f64;
    let mut tpu_area_sum = 0.0f64;

    let mut part_density: Vec<_> = surf_parts
        .iter()
        .map(|(_, part)| PartDensity {
            name: part.name.clone(),
            ..PartDensity::default()
        })
        .collect();
    let mut part_area = vec![0.0; part_density.len()];
    let mut small_island_count = 0;
    let mut small_island_occupied_uv_fraction = 0.0;

    for (cid, (rc, rect)) in raw_charts.iter().zip(placed.iter()).enumerate() {
        let chart_id = cid as u32;
        let sx = rect.inner_w_px / rc.max_uv[0];
        let sy = rect.inner_h_px / rc.max_uv[1];
        let u0_norm = (rect.x_px as f32) * inv_atlas;
        let v0_norm = (rect.y_px as f32) * inv_atlas;
        let u1_norm = ((rect.x_px as f32) + rect.inner_w_px) * inv_atlas;
        let v1_norm = ((rect.y_px as f32) + rect.inner_h_px) * inv_atlas;

        let mut chart_uv_area = 0.0f64;
        let mut subpixel = 0usize;
        for (&ti, m_uv) in rc.tri_indices.iter().zip(rc.metric_uvs.iter()) {
            let mut a_uv = [[0.0f32; 2]; 3];
            for ci in 0..3 {
                a_uv[ci] = [
                    (u0_norm + (m_uv[ci][0] * sx) * inv_atlas).clamp(0.0, 1.0),
                    (v0_norm + (m_uv[ci][1] * sy) * inv_atlas).clamp(0.0, 1.0),
                ];
            }
            let du1 = f64::from(a_uv[1][0] - a_uv[0][0]);
            let dv1 = f64::from(a_uv[1][1] - a_uv[0][1]);
            let du2 = f64::from(a_uv[2][0] - a_uv[0][0]);
            let dv2 = f64::from(a_uv[2][1] - a_uv[0][1]);
            let tri_uv_a = (0.5 * (du1 * dv2 - du2 * dv1)).abs();
            if tri_uv_a * (px_count as f64) < 0.5 {
                subpixel += 1;
            }
            chart_uv_area += tri_uv_a;
            part_tri_uvs[rc.part_index][ti] = a_uv;
            part_tri_charts[rc.part_index][ti] = chart_id;
            all_atlas_tris.push(a_uv);
        }

        let chart_tpu = if rc.world_area > 1e-12 {
            ((chart_uv_area * (px_count as f64)) / rc.world_area).sqrt()
        } else {
            f64::from(lo_tpu)
        };
        let density = &mut part_density[rc.part_index];
        density.chart_count += 1;
        density.mean_texels_per_unit += chart_tpu * rc.world_area;
        part_area[rc.part_index] += rc.world_area;
        if rect.inner_w_px * rect.inner_h_px <= 64.0 {
            density.small_island_count += 1;
            density.small_island_occupied_uv_fraction += chart_uv_area;
            small_island_count += 1;
            small_island_occupied_uv_fraction += chart_uv_area;
        }
        tpu_min = tpu_min.min(chart_tpu);
        tpu_max = tpu_max.max(chart_tpu);
        tpu_area_sum += chart_tpu * rc.world_area;
        total_world_area += rc.world_area;
        total_uv_area += chart_uv_area;
        total_subpixel_faces += subpixel;
        stretch_w_sum += f64::from(rc.l2_stretch) * rc.world_area;
        max_l2_stretch = max_l2_stretch.max(rc.max_stretch);

        chart_infos.push(ChartInfo {
            chart_id,
            part_index: rc.part_index,
            part_name: rc.part_name.clone(),
            material: rc.material,
            triangle_count: rc.tri_indices.len(),
            world_area: rc.world_area,
            uv_area: chart_uv_area,
            importance_weight: rc.importance,
            l2_stretch: rc.l2_stretch,
            max_stretch: rc.max_stretch,
            uv_bounds: [u0_norm, v0_norm, u1_norm, v1_norm],
            subpixel_faces: subpixel,
        });
    }

    // Global atlas positive-area overlap check across ALL parts and charts (`W4-S2`):
    let overlaps = count_positive_area_uv_overlaps(&all_atlas_tris, 64, 1e-12);
    if overlaps > 0 {
        return Err(format!(
            "atlas validation failed: detected {overlaps} positive-area overlapping UV triangle pairs"
        ));
    }

    let mut part_surfaces = Vec::with_capacity(surf_parts.len());
    for (surf_idx, (_, part)) in surf_parts.iter().enumerate() {
        let corners = compute_part_corners(
            &part.name,
            &part.mesh,
            &part_tri_uvs[surf_idx],
            &part_tri_charts[surf_idx],
            cfg.smoothing,
            &BTreeSet::new(),
        )?;
        part_surfaces.push(PartSurface {
            part_name: part.name.clone(),
            material: part.material,
            corners,
        });
    }

    let mut proxy_frames = Vec::new();
    for part in scene.parts.iter().filter(|p| p.role == Role::ShaderProxy) {
        proxy_frames.push(build_proxy_fire_frame(part)?);
    }

    let surf_set = SurfaceMeshSet {
        schema: SURFACE_SCHEMA_V01.into(),
        fixture_name: fixture_name.to_string(),
        atlas_size: cfg.atlas_size,
        padding_texels: pad_px,
        topology_fingerprint: scene_surface_fingerprint(scene),
        connectivity_fingerprint: scene_connectivity_fingerprint(scene),
        parts: part_surfaces,
        charts: chart_infos,
        proxy_frames,
    };
    surf_set.validate(scene, limits)?;

    // Compute raster coverage vs dilated gutter stats:
    let (raster_chart_texels, raster_gutter_texels) =
        measure_raster_and_gutter_texels(&surf_set, pad_px);

    let mut worst: Vec<(u32, String, f32)> = surf_set
        .charts
        .iter()
        .map(|c| (c.chart_id, c.part_name.clone(), c.l2_stretch))
        .collect();
    worst.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    worst.truncate(5);

    for (density, area) in part_density.iter_mut().zip(part_area) {
        if area > 1e-12 {
            density.mean_texels_per_unit /= area;
        }
    }
    let safe_mips = (2 * pad_px).ilog2();
    let stats = UnwrapStats {
        atlas_size: cfg.atlas_size,
        padding_texels: pad_px,
        effective_safe_mip_levels: safe_mips,
        chart_count: surf_set.charts.len(),
        total_surface_triangles: all_atlas_tris.len(),
        total_world_area,
        occupied_uv_fraction: total_uv_area,
        mean_texels_per_unit: if total_world_area > 1e-12 {
            tpu_area_sum / total_world_area
        } else {
            0.0
        },
        min_texels_per_unit: if tpu_min.is_finite() { tpu_min } else { 0.0 },
        max_texels_per_unit: tpu_max,
        mean_l2_stretch: if total_world_area > 1e-12 {
            (stretch_w_sum / total_world_area) as f32
        } else {
            1.0
        },
        max_l2_stretch,
        positive_area_overlaps: overlaps,
        subpixel_faces: total_subpixel_faces,
        raster_chart_texels,
        raster_gutter_texels,
        chart_merge_angle_deg: cfg.chart_merge_angle_deg,
        small_island_count,
        small_island_occupied_uv_fraction,
        part_density,
        worst_stretch_charts: worst,
    };

    Ok((surf_set, stats))
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Rasterize chart coverage (`255`) and `pad_px` dilated gutter (`110`) for diagnostics (`W4-S2`).
type UvDiagMaps = (Vec<u8>, Vec<[u8; 3]>, Vec<[u8; 3]>, Vec<[u8; 3]>);

fn build_uv_diagnostic_maps(surf: &SurfaceMeshSet, pad_px: u32) -> UvDiagMaps {
    let s = surf.atlas_size as usize;
    let sf = surf.atlas_size as f32;
    let mut coverage = vec![0u8; s * s];
    let chart_materials: BTreeMap<_, _> = surf
        .charts
        .iter()
        .map(|c| (c.chart_id, c.material))
        .collect();
    let mut chart_owner = vec![u32::MAX; s * s];
    let mut part_owner = vec![u32::MAX; s * s];
    let mut mat_owner = vec![u32::MAX; s * s];

    for (pi, ps) in surf.parts.iter().enumerate() {
        for tc in &ps.corners {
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
            let min_x = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
            let max_x = (x0.max(x1).max(x2).ceil() as isize).min((s - 1) as isize) as usize;
            let min_y = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
            let max_y = (y0.max(y1).max(y2).ceil() as isize).min((s - 1) as isize) as usize;
            let sign = area.signum();

            for py in min_y..=max_y {
                let fy = (py as f32) + 0.5;
                for px in min_x..=max_x {
                    let fx = (px as f32) + 0.5;
                    let w0 = edge_fn(x1, y1, x2, y2, fx, fy) * sign;
                    let w1 = edge_fn(x2, y2, x0, y0, fx, fy) * sign;
                    let w2 = edge_fn(x0, y0, x1, y1, fx, fy) * sign;
                    if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                        let idx = py * s + px;
                        coverage[idx] = 255;
                        chart_owner[idx] = tc[0].chart_id;
                        part_owner[idx] = pi as u32;
                        mat_owner[idx] = chart_materials[&tc[0].chart_id] as u32;
                    }
                }
            }
        }
    }

    // Dilate outward up to `pad_px` iterative 4-neighbor steps to distinguish gutter (`110`) from chart (`255`):
    let mut dist_owner = chart_owner.clone();
    for _ in 0..pad_px {
        let prev = dist_owner.clone();
        for y in 0..s {
            for x in 0..s {
                let idx = y * s + x;
                if prev[idx] != u32::MAX {
                    continue;
                }
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < s && ny < s {
                        let nidx = ny * s + nx;
                        if prev[nidx] != u32::MAX {
                            dist_owner[idx] = prev[nidx];
                            if coverage[idx] == 0 {
                                coverage[idx] = 110;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    let hash_color = |id: u32, salt: u32| -> [u8; 3] {
        if id == u32::MAX {
            return [16, 18, 24];
        }
        let mut x = id.wrapping_add(1).wrapping_mul(0x9E37_79B9) ^ salt;
        x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
        let r = 64 + ((x & 0xFF) as u8 / 2) + 32;
        let g = 64 + (((x >> 8) & 0xFF) as u8 / 2) + 32;
        let b = 64 + (((x >> 16) & 0xFF) as u8 / 2) + 32;
        [r, g, b]
    };

    let chart_rgb: Vec<[u8; 3]> = chart_owner.iter().map(|&c| hash_color(c, 0x11)).collect();
    let part_rgb: Vec<[u8; 3]> = part_owner.iter().map(|&p| hash_color(p, 0x77)).collect();
    let mat_palette: [[u8; 3]; 4] = [
        [218, 152, 68], // bronze
        [44, 198, 192], // ceramic
        [72, 128, 242], // cobalt
        [96, 224, 148], // extra
    ];
    let mat_rgb: Vec<[u8; 3]> = mat_owner
        .iter()
        .map(|&m| {
            if m == u32::MAX {
                [16, 18, 24]
            } else {
                mat_palette[(m as usize) % mat_palette.len()]
            }
        })
        .collect();

    (coverage, chart_rgb, part_rgb, mat_rgb)
}

fn measure_raster_and_gutter_texels(surf: &SurfaceMeshSet, pad_px: u32) -> (usize, usize) {
    let (cov, _, _, _) = build_uv_diagnostic_maps(surf, pad_px);
    let chart_px = cov.iter().filter(|&&v| v == 255).count();
    let gutter_px = cov.iter().filter(|&&v| v == 110).count();
    (chart_px, gutter_px)
}

/// Asymmetric orientation-indicating UV checkerboard (`+U` warm->gold ramp, `+V` cool->teal ramp,
/// corner orientation pips in top-left of every 8×8 macro cell to reveal flips or stretching!).
pub fn build_uv_checker_rgb8(size: u32) -> Vec<[u8; 3]> {
    let s = size as usize;
    let cells = 32usize;
    let mut out = Vec::with_capacity(s * s);
    for y in 0..s {
        let v = (y as f32 + 0.5) / (s as f32);
        let cy = ((v * cells as f32).floor() as usize).min(cells - 1);
        let ly = (v * cells as f32).fract();
        for x in 0..s {
            let u = (x as f32 + 0.5) / (s as f32);
            let cx = ((u * cells as f32).floor() as usize).min(cells - 1);
            let lx = (u * cells as f32).fract();
            let parity = (cx + cy) & 1;
            // Asymmetric L-marker in top-left corner of every even cell (`lx < 0.28 && ly < 0.14` or `lx < 0.14 && ly < 0.42`):
            let l_mark = parity == 0 && ((lx < 0.34 && ly < 0.14) || (lx < 0.14 && ly < 0.46));
            if l_mark {
                out.push([245, 224, 92]);
            } else {
                let base = if parity == 0 { 0.72f32 } else { 0.28f32 };
                let r = ((base * (0.55 + 0.45 * u)) * 255.0).round() as u8;
                let g = ((base * (0.65 + 0.25 * (1.0 - v))) * 255.0).round() as u8;
                let b = ((base * (0.55 + 0.45 * v)) * 255.0).round() as u8;
                out.push([r, g, b]);
            }
        }
    }
    out
}

/// Write a staged, structurally allowlisted `unwrap` bundle (`W4-S2`, `W4-S6`).
pub fn write_unwrap_bundle(
    out_dir: &Path,
    surf: &SurfaceMeshSet,
    stats: &UnwrapStats,
    limits: SurfaceLimits,
) -> Result<(), String> {
    let (cov, chart_rgb, part_rgb, mat_rgb) = build_uv_diagnostic_maps(surf, surf.padding_texels);
    let checker_rgb = build_uv_checker_rgb8(surf.atlas_size);

    let cov_png = png_gray8(surf.atlas_size, surf.atlas_size, &cov)?;
    let chart_png = png_rgb8(surf.atlas_size, surf.atlas_size, &chart_rgb)?;
    let part_png = png_rgb8(surf.atlas_size, surf.atlas_size, &part_rgb)?;
    let mat_png = png_rgb8(surf.atlas_size, surf.atlas_size, &mat_rgb)?;
    let checker_png = png_rgb8(surf.atlas_size, surf.atlas_size, &checker_rgb)?;
    let attr_bin = surf.to_binary_bytes();

    let files_list = [
        "surface_attributes.bin",
        "uv_coverage.png",
        "chart_id_palette.png",
        "part_id_palette.png",
        "material_id_palette.png",
        "uv_checker.png",
    ];
    let worst_json: Vec<String> = stats
        .worst_stretch_charts
        .iter()
        .map(|(cid, pname, s)| {
            format!(
                r#"{{"chart_id": {cid}, "part": "{pname}", "l2_stretch": {:.4}}}"#,
                s
            )
        })
        .collect();
    let density_json = stats.part_density.iter().map(|d| format!(
        r#"{{"part": "{}", "chart_count": {}, "mean_texels_per_unit": {:.6}, "small_island_count": {}, "small_island_occupied_uv_fraction": {:.8}}}"#,
        d.name, d.chart_count, d.mean_texels_per_unit, d.small_island_count, d.small_island_occupied_uv_fraction,
    )).collect::<Vec<_>>().join(",\n    ");
    let proxy_json: Vec<String> = surf
        .proxy_frames
        .iter()
        .map(|pf| {
            format!(
                r#"{{"part": "{}", "socket": "{}", "pivot": [{:.4}, {:.4}, {:.4}], "uv_mode": "cylindrical_azimuth_x_elevation_z"}}"#,
                pf.part_name, pf.socket_name, pf.pivot[0], pf.pivot[1], pf.pivot[2]
            )
        })
        .collect();

    let manifest = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{schema}\",\n",
            "  \"stage\": \"unwrap\",\n",
            "  \"fixture\": \"{fixture}\",\n",
            "  \"files\": [\"surface_attributes.bin\", \"uv_coverage.png\", \"chart_id_palette.png\", \"part_id_palette.png\", \"material_id_palette.png\", \"uv_checker.png\"],\n",
            "  \"topology_fingerprint\": \"{topo_fp}\",\n",
            "  \"connectivity_fingerprint\": \"{conn_fp}\",\n",
            "  \"uv_fingerprint\": \"{uv_fp}\",\n",
            "  \"uv_conventions\": {{\"origin\": \"top_left_u_right_v_down\", \"normal_map_y\": \"opengl_plus_y_up\", \"tangent_basis\": \"uv_derivative_gram_schmidt_uzdoom_compatible\"}},\n",
            "  \"atlas_size\": {size},\n",
            "  \"padding_texels\": {pad},\n",
            "  \"effective_safe_mip_levels\": {mips},\n",
            "  \"chart_count\": {charts},\n",
            "  \"total_surface_triangles\": {tris},\n",
            "  \"total_world_area\": {warea:.6},\n",
            "  \"occupied_uv_fraction\": {occ:.6},\n",
            "  \"mean_texels_per_unit\": {tpu_mean:.4},\n",
            "  \"min_texels_per_unit\": {tpu_min:.4},\n",
            "  \"max_texels_per_unit\": {tpu_max:.4},\n",
            "  \"mean_l2_stretch\": {l2_mean:.4},\n",
            "  \"max_l2_stretch\": {l2_max:.4},\n",
            "  \"positive_area_overlaps\": {overlaps},\n",
            "  \"subpixel_faces\": {subpx},\n",
            "  \"raster_chart_texels\": {rcov},\n",
            "  \"raster_gutter_texels\": {rgut},\n",
            "  \"chart_merge_angle_deg\": {merge},\n",
            "  \"small_island_bbox_texels_threshold\": 64,\n",
            "  \"small_island_count\": {small_count},\n",
            "  \"small_island_occupied_uv_fraction\": {small_occupancy:.8},\n",
            "  \"part_density\": [\n    {density}\n  ],\n",
            "  \"worst_stretch_charts\": [{worst}],\n",
            "  \"proxy_fire_frames\": [{proxies}]\n",
            "}}\n"
        ),
        schema = SURFACE_SCHEMA_V01,
        fixture = surf.fixture_name,
        topo_fp = surf.topology_fingerprint,
        conn_fp = surf.connectivity_fingerprint,
        uv_fp = surf.uv_fingerprint(),
        size = stats.atlas_size,
        pad = stats.padding_texels,
        mips = stats.effective_safe_mip_levels,
        charts = stats.chart_count,
        tris = stats.total_surface_triangles,
        warea = stats.total_world_area,
        occ = stats.occupied_uv_fraction,
        tpu_mean = stats.mean_texels_per_unit,
        tpu_min = stats.min_texels_per_unit,
        tpu_max = stats.max_texels_per_unit,
        l2_mean = stats.mean_l2_stretch,
        l2_max = stats.max_l2_stretch,
        overlaps = stats.positive_area_overlaps,
        subpx = stats.subpixel_faces,
        rcov = stats.raster_chart_texels,
        rgut = stats.raster_gutter_texels,
        merge = stats.chart_merge_angle_deg.map_or_else(|| "null".into(), |a| a.to_string()),
        small_count = stats.small_island_count,
        small_occupancy = stats.small_island_occupied_uv_fraction,
        density = density_json,
        worst = worst_json.join(", "),
        proxies = proxy_json.join(", "),
    );

    let total_out_bytes = cov_png.len()
        + chart_png.len()
        + part_png.len()
        + mat_png.len()
        + checker_png.len()
        + attr_bin.len()
        + manifest.len();
    if total_out_bytes > limits.max_output_bytes {
        return Err(format!(
            "unwrap bundle size ({total_out_bytes} B) exceeds max_output_bytes ({} B)",
            limits.max_output_bytes
        ));
    }

    let _ = files_list;
    publish_staged_dir(out_dir, |stage| {
        fs::write(stage.join("surface_manifest.json"), manifest.as_bytes())
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("surface_attributes.bin"), &attr_bin).map_err(|e| e.to_string())?;
        fs::write(stage.join("uv_coverage.png"), &cov_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("chart_id_palette.png"), &chart_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("part_id_palette.png"), &part_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("material_id_palette.png"), &mat_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("uv_checker.png"), &checker_png).map_err(|e| e.to_string())?;
        Ok(())
    })
}

pub fn load_surface_mesh_set(dir: &Path, limits: SurfaceLimits) -> Result<SurfaceMeshSet, String> {
    let bin_path = dir.join("surface_attributes.bin");
    let meta = fs::metadata(&bin_path)
        .map_err(|e| format!("missing surface_attributes.bin in '{}': {e}", dir.display()))?;
    if usize::try_from(meta.len()).map_or(true, |n| n > limits.max_working_bytes) {
        return Err("surface_attributes.bin exceeds max_working_bytes".into());
    }
    let bytes = fs::read(&bin_path).map_err(|e| e.to_string())?;
    SurfaceMeshSet::from_binary_bytes(&bytes, limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_detector_accepts_shared_edges_and_rejects_positive_area_overlap() {
        let adjacent = [
            [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]],
            [[0.1, 0.1], [0.5, 0.5], [0.1, 0.5]],
        ];
        assert_eq!(count_positive_area_uv_overlaps(&adjacent, 8, 1e-12), 0);

        let overlapping = [
            [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6]],
            [[0.3, 0.2], [0.8, 0.2], [0.5, 0.7]],
        ];
        assert_eq!(count_positive_area_uv_overlaps(&overlapping, 8, 1e-12), 1);
    }

    #[test]
    fn opt_in_chart_merge_keeps_closed_trim_in_one_metric_net() {
        use armature_geometry::panel::{panel_shell, PanelShell};
        let mut scene = armature_geometry::helmet(false).unwrap();
        scene.parts.truncate(1);
        scene.parts[0].mesh = panel_shell(&PanelShell {
            boundary: vec![[0., 0., 0.], [8., 0., 0.], [8., 5., 0.], [0., 5., 0.]],
            thickness: 0.4,
            bevel: 0.0,
            relief: 0.0,
            midline: None,
            chips: None,
        })
        .unwrap();
        let mut cfg = UnwrapConfig {
            atlas_size: 256,
            padding_texels: Some(2),
            ..UnwrapConfig::default()
        };
        let (_, baseline) = unwrap_scene("trim", &scene, &cfg, SurfaceLimits::default()).unwrap();
        cfg.chart_merge_angle_deg = Some(100.0);
        let (merged, stats) = unwrap_scene("trim", &scene, &cfg, SurfaceLimits::default()).unwrap();
        assert!(baseline.chart_count > 1);
        assert_eq!(stats.chart_count, 1);
        assert_eq!(stats.positive_area_overlaps, 0);
        assert!((stats.mean_l2_stretch - 1.0).abs() < 1e-4);
        assert_eq!(stats.part_density[0].chart_count, 1);
        assert_eq!(
            stats.part_density[0].mean_texels_per_unit,
            stats.mean_texels_per_unit
        );
        let (again, _) = unwrap_scene("trim", &scene, &cfg, SurfaceLimits::default()).unwrap();
        assert_eq!(merged, again);
        cfg.chart_merge_angle_deg = Some(180.0);
        assert!(unwrap_scene("trim", &scene, &cfg, SurfaceLimits::default()).is_err());
    }

    #[test]
    fn cuirass_and_helmet_unwrap_deterministically_with_zero_overlaps_and_padding() {
        let cu = armature_geometry::cuirass(false).unwrap();
        let he = armature_geometry::helmet(false).unwrap();
        let he_orig = he.clone();

        for size in [512u32, 1024, 2048] {
            let cfg = UnwrapConfig {
                atlas_size: size,
                ..UnwrapConfig::default()
            };
            let (s_he, st_he) =
                unwrap_scene("helmet", &he, &cfg, SurfaceLimits::default()).unwrap();
            assert_eq!(he, he_orig, "unwrap must never modify fixture geometry");
            assert_eq!(st_he.positive_area_overlaps, 0);
            assert_eq!(s_he.proxy_frames.len(), 1);
            assert_eq!(s_he.proxy_frames[0].socket_name, "visor_cavity");
            assert!(st_he.occupied_uv_fraction > 0.15 && st_he.occupied_uv_fraction < 0.95);
            assert!(st_he.mean_l2_stretch >= 1.0 && st_he.mean_l2_stretch < 1.35);

            // Repeatability check at 512:
            if size == 512 {
                let (s_he2, _) =
                    unwrap_scene("helmet", &he, &cfg, SurfaceLimits::default()).unwrap();
                assert_eq!(s_he, s_he2);
                let roundtrip = SurfaceMeshSet::from_binary_bytes(
                    &s_he.to_binary_bytes(),
                    SurfaceLimits::default(),
                )
                .unwrap();
                assert_eq!(s_he, roundtrip);
            }
        }

        let (s_cu, st_cu) = unwrap_scene(
            "cuirass",
            &cu,
            &UnwrapConfig {
                atlas_size: 1024,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        assert_eq!(st_cu.positive_area_overlaps, 0);
        assert_eq!(s_cu.parts.len(), 22);

        // Impossible padding rejected cleanly:
        let bad_cfg = UnwrapConfig {
            atlas_size: 256,
            padding_texels: Some(60),
            ..UnwrapConfig::default()
        };
        assert!(unwrap_scene("helmet", &he, &bad_cfg, SurfaceLimits::default()).is_err());
    }

    /// Charts whose texels come closer than `2 * pad`, or closer than `pad` to the edge,
    /// measured on the finished UVs rather than on the packer's own grid.
    fn spacing_violations(surf: &SurfaceMeshSet) -> usize {
        let s = surf.atlas_size as usize;
        let pad = surf.padding_texels as usize;
        let mut owner = vec![u32::MAX; s * s];
        for tc in surf.parts.iter().flat_map(|p| &p.corners) {
            let p = [0, 1, 2].map(|i| tc[i].uv.map(|v| v * s as f32));
            let span = |axis: usize| {
                let lo = p.iter().fold(f32::INFINITY, |m, c| m.min(c[axis]));
                let hi = p.iter().fold(0.0f32, |m, c| m.max(c[axis]));
                lo as usize..=(hi as usize).min(s - 1)
            };
            let sign = edge_fn(p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1]).signum();
            for y in span(1) {
                for x in span(0) {
                    let inside = (0..3).all(|i| {
                        let (a, b) = (p[i], p[(i + 1) % 3]);
                        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                        edge_fn(a[0], a[1], b[0], b[1], cx, cy) * sign >= 0.0
                    });
                    if inside {
                        owner[y * s + x] = tc[0].chart_id;
                    }
                }
            }
        }
        let mut bad = 0;
        for y in 0..s {
            for x in 0..s {
                let id = owner[y * s + x];
                if id == u32::MAX {
                    continue;
                }
                let near_edge = [x, y].iter().any(|&v| v < pad || v >= s - pad);
                // Looking down and right covers every pair once per direction.
                let crowded = (y..=(y + 2 * pad - 1).min(s - 1)).any(|ny| {
                    (x.saturating_sub(2 * pad - 1)..=(x + 2 * pad - 1).min(s - 1)).any(|nx| {
                        let other = owner[ny * s + nx];
                        other != u32::MAX && other != id
                    })
                });
                bad += usize::from(near_edge || crowded);
            }
        }
        bad
    }

    #[test]
    fn tight_packing_is_denser_and_keeps_the_padding() {
        let helmet = armature_geometry::helmet(false).unwrap();
        for (atlas_size, padding_texels) in [(256, None), (512, None), (1024, None), (512, Some(3))]
        {
            let boxes = UnwrapConfig {
                atlas_size,
                padding_texels,
                ..UnwrapConfig::default()
            };
            let tight = UnwrapConfig {
                tight_pack: true,
                ..boxes
            };
            let limits = SurfaceLimits::default();
            let (_, before) = unwrap_scene("helmet", &helmet, &boxes, limits).unwrap();
            let (surf, after) = unwrap_scene("helmet", &helmet, &tight, limits).unwrap();
            assert_eq!(after.positive_area_overlaps, 0);
            assert_eq!(after.chart_count, before.chart_count);
            assert!((after.mean_l2_stretch - before.mean_l2_stretch).abs() < 1e-3);
            assert!(
                after.mean_texels_per_unit > 1.2 * before.mean_texels_per_unit,
                "{atlas_size}: {} texels per unit, was {}",
                after.mean_texels_per_unit,
                before.mean_texels_per_unit
            );
            assert_eq!(
                spacing_violations(&surf),
                0,
                "{atlas_size} {padding_texels:?}"
            );
            let (again, _) = unwrap_scene("helmet", &helmet, &tight, limits).unwrap();
            assert_eq!(surf, again, "tight packing must be deterministic");
        }
    }
}
