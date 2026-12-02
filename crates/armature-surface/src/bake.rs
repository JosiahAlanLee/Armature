//! `W4-S3`: Deterministic AABB BVH and CPU-only master-to-game UV-space normal, displacement,
//! and local Ambient Occlusion baker with part/material/normal compatibility filtering and
//! island-aware Voronoi gutter dilation.

use crate::contract::{normalize3, SurfaceLimits, SurfaceMeshSet, SURFACE_SCHEMA_V01};
use armature_core::{cross, dot, sub, Role, Scene, Vec3};
use armature_render::encode::{png_gray16, png_gray8, png_rgb8, publish_staged_dir};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct BakeConfig {
    /// Maximum bidirectional ray search distance in map units (`0.50 u` default).
    pub max_ray_distance: f32,
    /// Minimum cosine agreement between low-poly geometric normal and master geometric normal (`0.35` default).
    pub min_normal_cos: f32,
    /// Require exact `part.name` match when master contains matching part names (`true` default).
    pub enforce_part_correspondence: bool,
    /// Bake deterministic 12-ray local hemisphere Ambient Occlusion (`true` default).
    pub bake_ao: bool,
    /// Maximum AO ray radius in map units (`2.4 u` default).
    pub ao_radius: f32,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            max_ray_distance: 0.50,
            min_normal_cos: 0.35,
            enforce_part_correspondence: true,
            bake_ao: true,
            ao_radius: 2.40,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PartBakeReport {
    pub part_name: String,
    pub material: usize,
    pub covered_texels: usize,
    pub valid_hits: usize,
    pub rejected_incompatible: usize,
    pub ray_misses: usize,
    pub valid_fraction: f64,
    pub mean_abs_distance: f64,
}

#[derive(Clone, Debug)]
pub struct BakeOutputs {
    pub atlas_size: u32,
    pub max_ray_distance: f32,
    pub min_normal_cos: f32,
    /// Linear RGB8 tangent-space normal map (`[128, 128, 255]` neutral, OpenGL `+Y` up).
    pub normal_rgb8: Vec<[u8; 3]>,
    /// Linear RGB8 ORM map (`R = AO`, `G = Roughness`, `B = Metallic`).
    pub orm_rgb8: Vec<[u8; 3]>,
    /// Signed displacement in map units (`0.0` outside valid hits).
    pub height_f32: Vec<f32>,
    /// Pre-dilation validity mask (`255` valid master hit, `96` covered miss/rejected, `0` background).
    pub validity_gray8: Vec<u8>,
    /// Pre-dilation incompatibility diagnostic (`255` rejected due to wrong part/material/thin-wall normal).
    pub incompatible_gray8: Vec<u8>,
    pub total_covered_texels: usize,
    pub total_valid_hits: usize,
    pub total_rejected_incompatible: usize,
    pub total_ray_misses: usize,
    pub part_reports: Vec<PartBakeReport>,
}

#[derive(Clone)]
struct MasterTri {
    part_id: u32,
    material: usize,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    geom_normal: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
    centroid: Vec3,
}

#[derive(Clone)]
enum BvhNode {
    Leaf {
        aabb_min: Vec3,
        aabb_max: Vec3,
        start: usize,
        count: usize,
    },
    Inner {
        aabb_min: Vec3,
        aabb_max: Vec3,
        left: usize,
        right: usize,
    },
}

pub struct SurfaceBvh {
    tris: Vec<MasterTri>,
    tri_order: Vec<usize>,
    nodes: Vec<BvhNode>,
    part_name_to_id: BTreeMap<String, u32>,
}

impl SurfaceBvh {
    /// Build a deterministic median-split AABB BVH over `Role::Surface` parts (`Role::ShaderProxy` excluded!).
    pub fn build(master_scene: &Scene, crease_deg: f32) -> Result<Self, String> {
        let mut part_name_to_id = BTreeMap::new();
        let mut tris = Vec::new();
        let cos_crease = crease_deg.to_radians().cos();

        for (p_ord, part) in master_scene
            .parts
            .iter()
            .filter(|p| p.role == Role::Surface)
            .enumerate()
        {
            let pid = p_ord as u32;
            part_name_to_id.insert(part.name.clone(), pid);
            let m = &part.mesh;
            let nt = m.triangles.len();

            // Compute smooth shading normals on master part respecting `crease_deg`:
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
            let mut fnrms = Vec::with_capacity(nt);
            for &t in &m.triangles {
                let p0 = m.positions[t[0] as usize];
                let p1 = m.positions[t[1] as usize];
                let p2 = m.positions[t[2] as usize];
                let n = normalize3(cross(sub(p1, p0), sub(p2, p0)))
                    .ok_or_else(|| format!("degenerate master triangle in '{}'", part.name))?;
                fnrms.push(n);
            }
            // Accumulate incident face normals per `(welded_vertex, face_bucket)` via simple crease-checked sum:
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); pos_map.len()];
            for (ti, &t) in m.triangles.iter().enumerate() {
                for &vi in &t {
                    vert_faces[wid[vi as usize] as usize].push(ti);
                }
            }

            for (ti, &t) in m.triangles.iter().enumerate() {
                let p0 = m.positions[t[0] as usize];
                let p1 = m.positions[t[1] as usize];
                let p2 = m.positions[t[2] as usize];
                let gn = fnrms[ti];
                let smooth_at = |vi: u32| -> Vec3 {
                    let mut sum = [0.0f32; 3];
                    for &other_ti in &vert_faces[wid[vi as usize] as usize] {
                        if dot(gn, fnrms[other_ti]) >= cos_crease {
                            sum[0] += fnrms[other_ti][0];
                            sum[1] += fnrms[other_ti][1];
                            sum[2] += fnrms[other_ti][2];
                        }
                    }
                    normalize3(sum).unwrap_or(gn)
                };
                let lo = [
                    p0[0].min(p1[0]).min(p2[0]),
                    p0[1].min(p1[1]).min(p2[1]),
                    p0[2].min(p1[2]).min(p2[2]),
                ];
                let hi = [
                    p0[0].max(p1[0]).max(p2[0]),
                    p0[1].max(p1[1]).max(p2[1]),
                    p0[2].max(p1[2]).max(p2[2]),
                ];
                tris.push(MasterTri {
                    part_id: pid,
                    material: part.material_at(ti),
                    p0,
                    p1,
                    p2,
                    geom_normal: gn,
                    n0: smooth_at(t[0]),
                    n1: smooth_at(t[1]),
                    n2: smooth_at(t[2]),
                    aabb_min: lo,
                    aabb_max: hi,
                    centroid: [
                        (p0[0] + p1[0] + p2[0]) / 3.0,
                        (p0[1] + p1[1] + p2[1]) / 3.0,
                        (p0[2] + p1[2] + p2[2]) / 3.0,
                    ],
                });
            }
        }

        if tris.is_empty() {
            return Err("master scene has no Role::Surface triangles for BVH".into());
        }
        let mut tri_order: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        let total = tris.len();
        Self::build_recursive(&tris, &mut tri_order, &mut nodes, 0, total);
        Ok(Self {
            tris,
            tri_order,
            nodes,
            part_name_to_id,
        })
    }

    fn build_recursive(
        tris: &[MasterTri],
        order: &mut [usize],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> usize {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut clo = [f32::INFINITY; 3];
        let mut chi = [f32::NEG_INFINITY; 3];
        for &ti in &order[start..end] {
            let t = &tris[ti];
            for k in 0..3 {
                lo[k] = lo[k].min(t.aabb_min[k]);
                hi[k] = hi[k].max(t.aabb_max[k]);
                clo[k] = clo[k].min(t.centroid[k]);
                chi[k] = chi[k].max(t.centroid[k]);
            }
        }
        let count = end - start;
        let node_idx = nodes.len();
        if count <= 6 {
            nodes.push(BvhNode::Leaf {
                aabb_min: lo,
                aabb_max: hi,
                start,
                count,
            });
            return node_idx;
        }
        nodes.push(BvhNode::Leaf {
            aabb_min: lo,
            aabb_max: hi,
            start: 0,
            count: 0,
        });
        let spans = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
        let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
            0
        } else if spans[1] >= spans[2] {
            1
        } else {
            2
        };
        order[start..end].sort_by(|&a, &b| {
            tris[a].centroid[axis]
                .total_cmp(&tris[b].centroid[axis])
                .then_with(|| a.cmp(&b))
        });
        let mid = start + count / 2;
        let left = Self::build_recursive(tris, order, nodes, start, mid);
        let right = Self::build_recursive(tris, order, nodes, mid, end);
        nodes[node_idx] = BvhNode::Inner {
            aabb_min: lo,
            aabb_max: hi,
            left,
            right,
        };
        node_idx
    }

    #[inline]
    fn aabb_overlaps_segment(
        lo: Vec3,
        hi: Vec3,
        orig: Vec3,
        inv_dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> bool {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for k in 0..3 {
            let a = (lo[k] - orig[k]) * inv_dir[k];
            let b = (hi[k] - orig[k]) * inv_dir[k];
            let (near, far) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return false;
            }
        }
        true
    }

    /// Bidirectional signed ray query `orig + t * unit_dir` for `t in [-max_dist, +max_dist]`.
    /// Returns `(best_signed_t, interpolated_shade_normal, had_incompatible_hit)`.
    #[allow(clippy::too_many_arguments)]
    fn trace_compatible(
        &self,
        orig: Vec3,
        unit_dir: Vec3,
        max_dist: f32,
        low_geom_normal: Vec3,
        expected_part_id: Option<u32>,
        expected_material: usize,
        min_normal_cos: f32,
    ) -> (Option<(f32, Vec3, usize)>, bool) {
        let inv_dir = [
            1.0 / (if unit_dir[0].abs() < 1e-12 {
                unit_dir[0].signum() * 1e-12
            } else {
                unit_dir[0]
            }),
            1.0 / (if unit_dir[1].abs() < 1e-12 {
                unit_dir[1].signum() * 1e-12
            } else {
                unit_dir[1]
            }),
            1.0 / (if unit_dir[2].abs() < 1e-12 {
                unit_dir[2].signum() * 1e-12
            } else {
                unit_dir[2]
            }),
        ];

        let mut best: Option<(f32, Vec3, usize)> = None;
        let mut saw_incompatible = false;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(ni) = stack.pop() {
            let cur_bound = best.map_or(max_dist, |(t, _, _)| t.abs() + 1e-6);
            match self.nodes[ni] {
                BvhNode::Leaf {
                    aabb_min,
                    aabb_max,
                    start,
                    count,
                } => {
                    if !Self::aabb_overlaps_segment(
                        aabb_min, aabb_max, orig, inv_dir, -cur_bound, cur_bound,
                    ) {
                        continue;
                    }
                    for &ti in &self.tri_order[start..start + count] {
                        let tri = &self.tris[ti];
                        // Moller-Trumbore signed intersection:
                        let e1 = sub(tri.p1, tri.p0);
                        let e2 = sub(tri.p2, tri.p0);
                        let h = cross(unit_dir, e2);
                        let det = dot(e1, h);
                        if det.abs() <= 1e-9 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let s = sub(orig, tri.p0);
                        let u = inv_det * dot(s, h);
                        if !(-1e-5..=1.00001).contains(&u) {
                            continue;
                        }
                        let q = cross(s, e1);
                        let v = inv_det * dot(unit_dir, q);
                        if v < -1e-5 || u + v > 1.00001 {
                            continue;
                        }
                        let t = inv_det * dot(e2, q);
                        if t.abs() > max_dist {
                            continue;
                        }

                        // Semantic part, material, and thin-wall orientation filter (`W4-S3`):
                        let part_ok = expected_part_id.map_or(true, |pid| tri.part_id == pid)
                            && tri.material == expected_material;
                        let nrm_ok = dot(tri.geom_normal, low_geom_normal) >= min_normal_cos;
                        if !part_ok || !nrm_ok {
                            saw_incompatible = true;
                            continue;
                        }

                        let better = match best {
                            None => true,
                            Some((bt, _, bti)) => {
                                let da = t.abs();
                                let db = bt.abs();
                                if (da - db).abs() <= 1e-6 {
                                    ti < bti
                                } else {
                                    da < db
                                }
                            }
                        };
                        if better {
                            let w0 = (1.0 - u - v).max(0.0);
                            let w1 = u.max(0.0);
                            let w2 = v.max(0.0);
                            let n_interp = normalize3([
                                tri.n0[0] * w0 + tri.n1[0] * w1 + tri.n2[0] * w2,
                                tri.n0[1] * w0 + tri.n1[1] * w1 + tri.n2[1] * w2,
                                tri.n0[2] * w0 + tri.n1[2] * w1 + tri.n2[2] * w2,
                            ])
                            .unwrap_or(tri.geom_normal);
                            best = Some((t, n_interp, ti));
                        }
                    }
                }
                BvhNode::Inner {
                    aabb_min,
                    aabb_max,
                    left,
                    right,
                } => {
                    if Self::aabb_overlaps_segment(
                        aabb_min, aabb_max, orig, inv_dir, -cur_bound, cur_bound,
                    ) {
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
        }
        (best, saw_incompatible)
    }

    /// Forward occlusion ray `orig + t * unit_dir` for `t in [t_min, t_max]` (for local AO).
    fn occluded_forward(&self, orig: Vec3, unit_dir: Vec3, t_min: f32, t_max: f32) -> bool {
        let inv_dir = [
            1.0 / (if unit_dir[0].abs() < 1e-12 {
                unit_dir[0].signum() * 1e-12
            } else {
                unit_dir[0]
            }),
            1.0 / (if unit_dir[1].abs() < 1e-12 {
                unit_dir[1].signum() * 1e-12
            } else {
                unit_dir[1]
            }),
            1.0 / (if unit_dir[2].abs() < 1e-12 {
                unit_dir[2].signum() * 1e-12
            } else {
                unit_dir[2]
            }),
        ];
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(ni) = stack.pop() {
            match self.nodes[ni] {
                BvhNode::Leaf {
                    aabb_min,
                    aabb_max,
                    start,
                    count,
                } => {
                    if !Self::aabb_overlaps_segment(aabb_min, aabb_max, orig, inv_dir, t_min, t_max)
                    {
                        continue;
                    }
                    for &ti in &self.tri_order[start..start + count] {
                        let tri = &self.tris[ti];
                        let e1 = sub(tri.p1, tri.p0);
                        let e2 = sub(tri.p2, tri.p0);
                        let h = cross(unit_dir, e2);
                        let det = dot(e1, h);
                        if det.abs() <= 1e-9 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let s = sub(orig, tri.p0);
                        let u = inv_det * dot(s, h);
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let q = cross(s, e1);
                        let v = inv_det * dot(unit_dir, q);
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        let t = inv_det * dot(e2, q);
                        if t >= t_min && t <= t_max {
                            return true;
                        }
                    }
                }
                BvhNode::Inner {
                    aabb_min,
                    aabb_max,
                    left,
                    right,
                } => {
                    if Self::aabb_overlaps_segment(aabb_min, aabb_max, orig, inv_dir, t_min, t_max)
                    {
                        stack.push(right);
                        stack.push(left);
                    }
                }
            }
        }
        false
    }
}

/// Deterministic 12-direction Fibonacci cosine hemisphere in local `(T, B_up, N)` coordinates.
fn sample_hemisphere_ao(
    bvh: &SurfaceBvh,
    origin: Vec3,
    t_axis: Vec3,
    b_axis: Vec3,
    n_axis: Vec3,
    radius: f32,
) -> f32 {
    const N_DIRS: usize = 12;
    const GOLDEN_ANGLE: f32 = 2.399_963_1;
    let bias_orig = [
        origin[0] + n_axis[0] * 0.015,
        origin[1] + n_axis[1] * 0.015,
        origin[2] + n_axis[2] * 0.015,
    ];
    let mut unoccluded = 0usize;
    for i in 0..N_DIRS {
        let u = (i as f32 + 0.5) / (N_DIRS as f32);
        let r = (u * 0.88).sqrt(); // stay >= ~28° above horizon to avoid low-poly self-shadowing artifacts
        let z = (1.0 - r * r).sqrt();
        let phi = (i as f32) * GOLDEN_ANGLE;
        let lx = r * phi.cos();
        let ly = r * phi.sin();
        let dir = [
            t_axis[0] * lx + b_axis[0] * ly + n_axis[0] * z,
            t_axis[1] * lx + b_axis[1] * ly + n_axis[1] * z,
            t_axis[2] * lx + b_axis[2] * ly + n_axis[2] * z,
        ];
        if let Some(d_unit) = normalize3(dir) {
            if !bvh.occluded_forward(bias_orig, d_unit, 0.02, radius) {
                unoccluded += 1;
            }
        }
    }
    (unoccluded as f32) / (N_DIRS as f32)
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Island-aware Voronoi gutter dilation (`W4-S3`, `W4-S4`): expands valid texels outward up to `pad_px`
/// steps without ever crossing into another chart's territory!
pub fn dilate_rgb8_within_charts(
    pixels: &mut [[u8; 3]],
    chart_owner: &[u32],
    valid_seed: &[bool],
    atlas_size: u32,
    pad_px: u32,
    renormalize_normal_map: bool,
) {
    let s = atlas_size as usize;
    let mut owner = vec![u32::MAX; s * s];
    for idx in 0..s * s {
        if valid_seed[idx] {
            owner[idx] = chart_owner[idx];
        }
    }
    for _ in 0..pad_px {
        let prev_owner = owner.clone();
        let prev_px = pixels.to_vec();
        for y in 0..s {
            for x in 0..s {
                let idx = y * s + x;
                if prev_owner[idx] != u32::MAX {
                    continue;
                }
                // Only dilate into empty background (`chart_owner == u32::MAX`) OR missed texels of the SAME chart:
                let mut sum = [0u32; 3];
                let mut cnt = 0u32;
                let mut picked_chart = u32::MAX;
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < s && ny < s {
                        let nidx = ny * s + nx;
                        let nc = prev_owner[nidx];
                        if nc != u32::MAX
                            && (chart_owner[idx] == u32::MAX || chart_owner[idx] == nc)
                            && (picked_chart == u32::MAX || picked_chart == nc)
                        {
                            picked_chart = nc;
                            sum[0] += u32::from(prev_px[nidx][0]);
                            sum[1] += u32::from(prev_px[nidx][1]);
                            sum[2] += u32::from(prev_px[nidx][2]);
                            cnt += 1;
                        }
                    }
                }
                if let Some(r_avg) = sum[0].checked_div(cnt) {
                    owner[idx] = picked_chart;
                    let mut avg = [r_avg as u8, (sum[1] / cnt) as u8, (sum[2] / cnt) as u8];
                    if renormalize_normal_map {
                        let nx = (f32::from(avg[0]) - 128.0) / 127.0;
                        let ny = (f32::from(avg[1]) - 128.0) / 127.0;
                        let nz = ((f32::from(avg[2]) - 128.0) / 127.0).max(0.05);
                        if let Some(u) = normalize3([nx, ny, nz]) {
                            avg = [
                                (u[0] * 127.0 + 128.0).round().clamp(1.0, 255.0) as u8,
                                (u[1] * 127.0 + 128.0).round().clamp(1.0, 255.0) as u8,
                                (u[2] * 127.0 + 128.0).round().clamp(128.0, 255.0) as u8,
                            ];
                        }
                    }
                    pixels[idx] = avg;
                }
            }
        }
    }
}

/// Bake master geometry details onto `game_scene`'s UV atlas (`W4-S3`).
pub fn bake_master_to_game(
    game_scene: &Scene,
    master_scene: &Scene,
    surf: &SurfaceMeshSet,
    cfg: &BakeConfig,
    limits: SurfaceLimits,
) -> Result<BakeOutputs, String> {
    if !cfg.max_ray_distance.is_finite()
        || cfg.max_ray_distance <= 0.0
        || cfg.max_ray_distance > 16.0
    {
        return Err("invalid BakeConfig.max_ray_distance (expected in (0, 16])".into());
    }
    if !cfg.min_normal_cos.is_finite() || !(-1.0..=1.0).contains(&cfg.min_normal_cos) {
        return Err("invalid BakeConfig.min_normal_cos".into());
    }
    surf.validate(game_scene, limits)?;

    let s = surf.atlas_size as usize;
    let sf = surf.atlas_size as f32;
    let px_count = s.checked_mul(s).ok_or("bake pixel overflow")?;
    let est_bytes = px_count
        .checked_mul(24)
        .and_then(|b| b.checked_add(master_scene.parts.len() * 8192))
        .ok_or("bake working budget overflow")?;
    if est_bytes > limits.max_working_bytes {
        return Err(format!(
            "bake estimated working set ({est_bytes} B) exceeds max_working_bytes ({} B)",
            limits.max_working_bytes
        ));
    }

    let bvh = SurfaceBvh::build(master_scene, 46.0)?;

    let mut normal_rgb8 = vec![[128u8, 128, 255]; px_count];
    let mut orm_rgb8 = vec![[255u8, 128, 0]; px_count];
    let mut height_f32 = vec![0.0f32; px_count];
    let mut validity_gray8 = vec![0u8; px_count];
    let mut incompatible_gray8 = vec![0u8; px_count];
    let mut chart_owner = vec![u32::MAX; px_count];
    let mut valid_seed = vec![false; px_count];

    let surf_parts: Vec<&armature_core::Part> = game_scene
        .parts
        .iter()
        .filter(|p| p.role == Role::Surface)
        .collect();

    // Match semantic material identity when the tables have different orders.
    let master_materials: Vec<_> = game_scene
        .materials
        .iter()
        .map(|mat| {
            master_scene
                .materials
                .iter()
                .position(|m| m.name == mat.name)
                .unwrap_or(usize::MAX)
        })
        .collect();
    let mut part_reports = Vec::with_capacity(surf_parts.len());
    let mut total_cov = 0usize;
    let mut total_valid = 0usize;
    let mut total_rej = 0usize;
    let mut total_miss = 0usize;

    for (pi, (ps, low_part)) in surf.parts.iter().zip(surf_parts.iter()).enumerate() {
        let _ = pi;
        let expected_pid = if cfg.enforce_part_correspondence {
            Some(
                bvh.part_name_to_id
                    .get(&low_part.name)
                    .copied()
                    .unwrap_or(u32::MAX),
            )
        } else {
            None
        };

        let mut p_cov = 0usize;
        let mut p_valid = 0usize;
        let mut p_rej = 0usize;
        let mut p_miss = 0usize;
        let mut p_dist_sum = 0.0f64;

        for (ti, tc) in ps.corners.iter().enumerate() {
            let material = low_part.material_at(ti);
            let mat = &game_scene.materials[material];
            let expected_material = master_materials[material];
            let rough_u8 = (mat.roughness.clamp(0.0, 1.0) * 255.0).round() as u8;
            let metal_u8 = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
            let tri = low_part.mesh.triangles[ti];
            let p0 = low_part.mesh.positions[tri[0] as usize];
            let p1 = low_part.mesh.positions[tri[1] as usize];
            let p2 = low_part.mesh.positions[tri[2] as usize];
            let low_gn = match normalize3(cross(sub(p1, p0), sub(p2, p0))) {
                Some(n) => n,
                None => continue,
            };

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
                    p_cov += 1;

                    let pos_low = [
                        p0[0] * b0 + p1[0] * b1 + p2[0] * b2,
                        p0[1] * b0 + p1[1] * b1 + p2[1] * b2,
                        p0[2] * b0 + p1[2] * b1 + p2[2] * b2,
                    ];
                    let n_low = normalize3([
                        tc[0].normal[0] * b0 + tc[1].normal[0] * b1 + tc[2].normal[0] * b2,
                        tc[0].normal[1] * b0 + tc[1].normal[1] * b1 + tc[2].normal[1] * b2,
                        tc[0].normal[2] * b0 + tc[1].normal[2] * b1 + tc[2].normal[2] * b2,
                    ])
                    .unwrap_or(low_gn);
                    let t_interp = [
                        tc[0].tangent[0] * b0 + tc[1].tangent[0] * b1 + tc[2].tangent[0] * b2,
                        tc[0].tangent[1] * b0 + tc[1].tangent[1] * b1 + tc[2].tangent[1] * b2,
                        tc[0].tangent[2] * b0 + tc[1].tangent[2] * b1 + tc[2].tangent[2] * b2,
                    ];
                    let ndott = dot(n_low, t_interp);
                    let t_low = normalize3([
                        t_interp[0] - n_low[0] * ndott,
                        t_interp[1] - n_low[1] * ndott,
                        t_interp[2] - n_low[2] * ndott,
                    ])
                    .unwrap_or([
                        tc[0].tangent[0],
                        tc[0].tangent[1],
                        tc[0].tangent[2],
                    ]);
                    let w_sign = tc[0].tangent[3];
                    let b_raw = cross(n_low, t_low);
                    let b_low = [b_raw[0] * w_sign, b_raw[1] * w_sign, b_raw[2] * w_sign];

                    let (hit, saw_incomp) = bvh.trace_compatible(
                        pos_low,
                        n_low,
                        cfg.max_ray_distance,
                        low_gn,
                        expected_pid,
                        expected_material,
                        cfg.min_normal_cos,
                    );

                    if let Some((signed_t, n_master, _)) = hit {
                        p_valid += 1;
                        p_dist_sum += f64::from(signed_t.abs());
                        validity_gray8[idx] = 255;
                        valid_seed[idx] = true;
                        height_f32[idx] = signed_t;

                        let ts_x = dot(n_master, t_low);
                        let ts_y = dot(n_master, b_low);
                        let ts_z = dot(n_master, n_low).max(0.05);
                        if let Some(ts_u) = normalize3([ts_x, ts_y, ts_z]) {
                            // UZDoom & glTF unsigned encoding: `128 + 127 * v` so `(0, 0, +1)` -> `(128, 128, 255)`:
                            normal_rgb8[idx] = [
                                (ts_u[0] * 127.0 + 128.0).round().clamp(1.0, 255.0) as u8,
                                (ts_u[1] * 127.0 + 128.0).round().clamp(1.0, 255.0) as u8,
                                (ts_u[2] * 127.0 + 128.0).round().clamp(128.0, 255.0) as u8,
                            ];
                        }

                        let hit_pos = [
                            pos_low[0] + n_low[0] * signed_t,
                            pos_low[1] + n_low[1] * signed_t,
                            pos_low[2] + n_low[2] * signed_t,
                        ];
                        let ao_u8 = if cfg.bake_ao {
                            let ao = sample_hemisphere_ao(
                                &bvh,
                                hit_pos,
                                t_low,
                                b_low,
                                n_master,
                                cfg.ao_radius,
                            );
                            (ao.clamp(0.0, 1.0) * 255.0).round() as u8
                        } else {
                            255
                        };
                        orm_rgb8[idx] = [ao_u8, rough_u8, metal_u8];
                    } else {
                        validity_gray8[idx] = 96;
                        orm_rgb8[idx] = [255, rough_u8, metal_u8];
                        if saw_incomp {
                            p_rej += 1;
                            incompatible_gray8[idx] = 255;
                        } else {
                            p_miss += 1;
                        }
                    }
                }
            }
        }

        total_cov += p_cov;
        total_valid += p_valid;
        total_rej += p_rej;
        total_miss += p_miss;
        part_reports.push(PartBakeReport {
            part_name: low_part.name.clone(),
            material: low_part.material,
            covered_texels: p_cov,
            valid_hits: p_valid,
            rejected_incompatible: p_rej,
            ray_misses: p_miss,
            valid_fraction: if p_cov > 0 {
                (p_valid as f64) / (p_cov as f64)
            } else {
                0.0
            },
            mean_abs_distance: if p_valid > 0 {
                p_dist_sum / (p_valid as f64)
            } else {
                0.0
            },
        });
    }

    // Dilate normal and ORM maps strictly within island ownership AFTER recording pre-dilation coverage!
    dilate_rgb8_within_charts(
        &mut normal_rgb8,
        &chart_owner,
        &valid_seed,
        surf.atlas_size,
        surf.padding_texels,
        true,
    );
    dilate_rgb8_within_charts(
        &mut orm_rgb8,
        &chart_owner,
        &valid_seed,
        surf.atlas_size,
        surf.padding_texels,
        false,
    );

    Ok(BakeOutputs {
        atlas_size: surf.atlas_size,
        max_ray_distance: cfg.max_ray_distance,
        min_normal_cos: cfg.min_normal_cos,
        normal_rgb8,
        orm_rgb8,
        height_f32,
        validity_gray8,
        incompatible_gray8,
        total_covered_texels: total_cov,
        total_valid_hits: total_valid,
        total_rejected_incompatible: total_rej,
        total_ray_misses: total_miss,
        part_reports,
    })
}

pub fn write_bake_bundle(
    out_dir: &Path,
    surf: &SurfaceMeshSet,
    bake: &BakeOutputs,
    limits: SurfaceLimits,
) -> Result<(), String> {
    let normal_png = png_rgb8(bake.atlas_size, bake.atlas_size, &bake.normal_rgb8)?;
    let orm_png = png_rgb8(bake.atlas_size, bake.atlas_size, &bake.orm_rgb8)?;
    let val_png = png_gray8(bake.atlas_size, bake.atlas_size, &bake.validity_gray8)?;
    let inc_png = png_gray8(bake.atlas_size, bake.atlas_size, &bake.incompatible_gray8)?;

    // Scaled 16-bit diagnostic height map (`[-max_ray_distance, +max_ray_distance]` -> `[0, 65535]`, `32768 == 0.0 u`)
    // plus raw little-endian `height.f32`:
    let scale = bake.max_ray_distance.max(1e-4);
    let height_u16: Vec<u16> = bake
        .height_f32
        .iter()
        .map(|&h| {
            let norm = ((h / scale) * 0.5 + 0.5).clamp(0.0, 1.0);
            (norm * 65535.0).round() as u16
        })
        .collect();
    let height_png = png_gray16(bake.atlas_size, bake.atlas_size, &height_u16)?;
    let mut height_bytes = Vec::with_capacity(bake.height_f32.len() * 4);
    for &h in &bake.height_f32 {
        height_bytes.extend_from_slice(&h.to_le_bytes());
    }
    let attr_bin = surf.to_binary_bytes();

    let parts_json: Vec<String> = bake
        .part_reports
        .iter()
        .map(|r| {
            format!(
                r#"{{"part": "{}", "material": {}, "covered_texels": {}, "valid_hits": {}, "rejected_incompatible": {}, "ray_misses": {}, "valid_fraction": {:.6}, "mean_abs_distance": {:.6}}}"#,
                r.part_name,
                r.material,
                r.covered_texels,
                r.valid_hits,
                r.rejected_incompatible,
                r.ray_misses,
                r.valid_fraction,
                r.mean_abs_distance
            )
        })
        .collect();

    let valid_frac = if bake.total_covered_texels > 0 {
        (bake.total_valid_hits as f64) / (bake.total_covered_texels as f64)
    } else {
        0.0
    };

    let manifest = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{schema}\",\n",
            "  \"stage\": \"bake\",\n",
            "  \"fixture\": \"{fixture}\",\n",
            "  \"files\": [\"surface_attributes.bin\", \"bake_maps.bin\", \"normal.png\", \"orm.png\", \"height.f32\", \"height_gray16.png\", \"bake_validity.png\", \"bake_incompatible.png\"],\n",
            "  \"topology_fingerprint\": \"{topo_fp}\",\n",
            "  \"uv_fingerprint\": \"{uv_fp}\",\n",
            "  \"atlas_size\": {size},\n",
            "  \"max_ray_distance\": {rdist:.4},\n",
            "  \"min_normal_cos\": {ncos:.4},\n",
            "  \"height_gray16_scale_u\": {rdist:.4},\n",
            "  \"normal_encoding\": \"rgb8_linear_opengl_plus_y_up_neutral_128_128_255\",\n",
            "  \"orm_channels\": \"R_ao_G_roughness_B_metallic\",\n",
            "  \"total_covered_texels\": {cov},\n",
            "  \"total_valid_hits\": {val},\n",
            "  \"total_rejected_incompatible\": {rej},\n",
            "  \"total_ray_misses\": {miss},\n",
            "  \"global_valid_fraction\": {vfrac:.6},\n",
            "  \"parts\": [\n    {parts}\n  ]\n",
            "}}\n"
        ),
        schema = SURFACE_SCHEMA_V01,
        fixture = surf.fixture_name,
        topo_fp = surf.topology_fingerprint,
        uv_fp = surf.uv_fingerprint(),
        size = bake.atlas_size,
        rdist = bake.max_ray_distance,
        ncos = bake.min_normal_cos,
        cov = bake.total_covered_texels,
        val = bake.total_valid_hits,
        rej = bake.total_rejected_incompatible,
        miss = bake.total_ray_misses,
        vfrac = valid_frac,
        parts = parts_json.join(",\n    "),
    );

    let total_bytes = normal_png.len()
        + orm_png.len()
        + val_png.len()
        + inc_png.len()
        + height_png.len()
        + height_bytes.len()
        + attr_bin.len()
        + manifest.len();
    if total_bytes > limits.max_output_bytes {
        return Err(format!(
            "bake bundle ({total_bytes} B) exceeds max_output_bytes ({} B)",
            limits.max_output_bytes
        ));
    }

    let mut bake_bin = Vec::with_capacity(12 + bake.normal_rgb8.len() * 6);
    bake_bin.extend_from_slice(b"ARMBAK01");
    bake_bin.extend_from_slice(&bake.atlas_size.to_le_bytes());
    for px in &bake.normal_rgb8 {
        bake_bin.extend_from_slice(px);
    }
    for px in &bake.orm_rgb8 {
        bake_bin.extend_from_slice(px);
    }
    if total_bytes.saturating_add(bake_bin.len()) > limits.max_output_bytes {
        return Err("bake bundle with bake_maps.bin exceeds max_output_bytes".into());
    }

    publish_staged_dir(out_dir, |stage| {
        fs::write(stage.join("surface_manifest.json"), manifest.as_bytes())
            .map_err(|e| e.to_string())?;
        fs::write(stage.join("surface_attributes.bin"), &attr_bin).map_err(|e| e.to_string())?;
        fs::write(stage.join("bake_maps.bin"), &bake_bin).map_err(|e| e.to_string())?;
        fs::write(stage.join("normal.png"), &normal_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("orm.png"), &orm_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("height.f32"), &height_bytes).map_err(|e| e.to_string())?;
        fs::write(stage.join("height_gray16.png"), &height_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("bake_validity.png"), &val_png).map_err(|e| e.to_string())?;
        fs::write(stage.join("bake_incompatible.png"), &inc_png).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Load baked `normal` and `orm` maps from a validated `bake` bundle directory, checking
/// exact `topology_fingerprint` and `uv_fingerprint` compatibility (`W4-S6`).
pub fn load_bake_bundle(
    dir: &Path,
    expected_surf: &SurfaceMeshSet,
    limits: SurfaceLimits,
) -> Result<BakeOutputs, String> {
    let man_str = fs::read_to_string(dir.join("surface_manifest.json")).map_err(|e| {
        format!(
            "failed to read bake surface_manifest.json in '{}': {e}",
            dir.display()
        )
    })?;
    let man = crate::json::parse_json_bounded(&man_str)?;
    if man.req_str("schema")? != SURFACE_SCHEMA_V01 || man.req_str("stage")? != "bake" {
        return Err(format!(
            "'{}' is not a valid armature.surface.v0.1 bake bundle",
            dir.display()
        ));
    }
    if man.req_str("topology_fingerprint")? != expected_surf.topology_fingerprint {
        return Err("bake bundle topology_fingerprint does not match receiver geometry".into());
    }
    if man.req_str("uv_fingerprint")? != expected_surf.uv_fingerprint() {
        return Err("bake bundle uv_fingerprint does not match supplied UV layout".into());
    }
    let bin_path = dir.join("bake_maps.bin");
    let meta = fs::metadata(&bin_path)
        .map_err(|e| format!("missing bake_maps.bin in '{}': {e}", dir.display()))?;
    if usize::try_from(meta.len()).map_or(true, |n| n > limits.max_working_bytes) {
        return Err("bake_maps.bin exceeds max_working_bytes".into());
    }
    let raw = fs::read(&bin_path).map_err(|e| e.to_string())?;
    if raw.get(0..8) != Some(b"ARMBAK01".as_slice()) || raw.len() < 12 {
        return Err("invalid bake_maps.bin magic header".into());
    }
    let size = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    if size != expected_surf.atlas_size {
        return Err("bake_maps.bin atlas_size mismatch".into());
    }
    let px_count = (size as usize) * (size as usize);
    let expected_len = 12 + px_count * 6;
    if raw.len() != expected_len {
        return Err("bake_maps.bin payload byte length mismatch".into());
    }
    let mut normal_rgb8 = Vec::with_capacity(px_count);
    for chunk in raw[12..12 + px_count * 3].chunks_exact(3) {
        normal_rgb8.push([chunk[0], chunk[1], chunk[2]]);
    }
    let mut orm_rgb8 = Vec::with_capacity(px_count);
    for chunk in raw[12 + px_count * 3..expected_len].chunks_exact(3) {
        orm_rgb8.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(BakeOutputs {
        atlas_size: size,
        max_ray_distance: man.req_f64("max_ray_distance")? as f32,
        min_normal_cos: man.req_f64("min_normal_cos")? as f32,
        normal_rgb8,
        orm_rgb8,
        height_f32: Vec::new(),
        validity_gray8: Vec::new(),
        incompatible_gray8: Vec::new(),
        total_covered_texels: man.req_u32("total_covered_texels")? as usize,
        total_valid_hits: man.req_u32("total_valid_hits")? as usize,
        total_rejected_incompatible: man.req_u32("total_rejected_incompatible")? as usize,
        total_ray_misses: man.req_u32("total_ray_misses")? as usize,
        part_reports: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unwrap::{unwrap_scene, UnwrapConfig};
    use armature_core::{Material, Mesh, Part};

    fn single_quad_scene(part_name: &str, mat_name: &str, z_fn: impl Fn(f32, f32) -> f32) -> Scene {
        Scene {
            materials: vec![Material {
                name: mat_name.into(),
                base_color: [0.4, 0.2, 0.1, 1.0],
                emissive: [0.0; 3],
                metallic: 0.8,
                roughness: 0.4,
            }],
            parts: vec![Part {
                name: part_name.into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![
                        [0.0, 0.0, z_fn(0.0, 0.0)],
                        [4.0, 0.0, z_fn(4.0, 0.0)],
                        [4.0, 4.0, z_fn(4.0, 4.0)],
                        [0.0, 4.0, z_fn(0.0, 4.0)],
                    ],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                },
            }],
        }
    }

    #[test]
    fn analytic_flat_slope_thin_wall_part_mismatch_proxy_and_helmet_hit_rate() {
        // 1. Identical flat plane -> neutral normal `[128, 128, 255]` (`0°` error):
        let low = single_quad_scene("panel", "bronze", |_, _| 0.0);
        let (surf, _) = unwrap_scene(
            "flat",
            &low,
            &UnwrapConfig {
                atlas_size: 256,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let flat_bake = bake_master_to_game(
            &low,
            &low,
            &surf,
            &BakeConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert!(flat_bake.total_valid_hits > 10_000);
        for (idx, &v) in flat_bake.validity_gray8.iter().enumerate() {
            if v == 255 {
                assert_eq!(flat_bake.normal_rgb8[idx], [128, 128, 255]);
            }
        }

        // 2. Analytic tilted slope (`z = 0.08 * x + 0.05 * y`, max |z| = 0.52 -> shift center so |t| <= 0.30 u):
        // True outward unit normal is `normalize([-0.08, -0.05, 1.0])`!
        let master_slope = single_quad_scene("panel", "bronze", |x, y| {
            0.08 * (x - 2.0) + 0.05 * (y - 2.0)
        });
        let slope_bake = bake_master_to_game(
            &low,
            &master_slope,
            &surf,
            &BakeConfig {
                bake_ao: false,
                ..BakeConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        // Verify decoded normal angle <= 2.0 degrees against analytic `normalize([-0.08, -0.05, 1.0])`!
        let expected_w = normalize3([-0.08, -0.05, 1.0]).unwrap();
        // Note: on `low` facing `+Z`, `up_ref = [0, 1, 0]` (`n_z = 1.0 >= 0.92`), so `u_right = [0,1,0]×[0,0,1] = [1,0,0]`
        // and `b_up = [0,0,1]×[1,0,0] = [0,1,0]` => tangent space matches world `(X, Y, Z)`!
        for (idx, &v) in slope_bake.validity_gray8.iter().enumerate() {
            if v == 255 {
                let px = slope_bake.normal_rgb8[idx];
                let dec = normalize3([
                    (f32::from(px[0]) - 128.0) / 127.0,
                    (f32::from(px[1]) - 128.0) / 127.0,
                    (f32::from(px[2]) - 128.0) / 127.0,
                ])
                .unwrap();
                let deg = dot(dec, expected_w).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(deg <= 2.0, "decoded normal error {deg}° > 2.0°");
            }
        }

        // 3. Opposite thin wall (`-Z` normal at `z = -0.20 u`) + ShaderProxy at `z = +0.05 u` MUST NOT pollute bake!
        let mut thin_and_proxy = Scene {
            materials: low.materials.clone(),
            parts: vec![
                Part {
                    name: "panel".into(),
                    material: 0,
                    face_materials: Vec::new(),
                    role: Role::Surface,
                    attachment: None,
                    // Reversed winding (`-Z` normal) 0.20 u behind `low`:
                    mesh: Mesh {
                        positions: vec![
                            [0.0, 0.0, -0.20],
                            [0.0, 4.0, -0.20],
                            [4.0, 4.0, -0.20],
                            [4.0, 0.0, -0.20],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
                Part {
                    name: "panel_proxy".into(),
                    material: 0,
                    face_materials: Vec::new(),
                    role: Role::ShaderProxy,
                    attachment: None,
                    mesh: low.parts[0].mesh.clone(),
                },
            ],
        };
        let opp_bake = bake_master_to_game(
            &low,
            &thin_and_proxy,
            &surf,
            &BakeConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert_eq!(
            opp_bake.total_valid_hits, 0,
            "opposite thin wall & ShaderProxy must yield zero valid hits"
        );
        assert!(opp_bake.total_rejected_incompatible > 0);

        // 4. Different part name (`other_part`) rejected when `enforce_part_correspondence == true`:
        thin_and_proxy.parts = vec![Part {
            name: "other_part".into(),
            material: 0,
            face_materials: Vec::new(),
            role: Role::Surface,
            attachment: None,
            mesh: low.parts[0].mesh.clone(),
        }];
        let mismatch_bake = bake_master_to_game(
            &low,
            &thin_and_proxy,
            &surf,
            &BakeConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert_eq!(mismatch_bake.total_valid_hits, 0);

        // Matching part with a different material must also be rejected, even at
        // the same material-table index; reordering alone must not change a match.
        let mut wrong_material = low.clone();
        wrong_material.materials[0].name = "ceramic".into();
        let wrong_bake = bake_master_to_game(
            &low,
            &wrong_material,
            &surf,
            &BakeConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert_eq!(wrong_bake.total_valid_hits, 0);
        assert!(wrong_bake.total_rejected_incompatible > 0);
        let mut reordered = low.clone();
        reordered
            .materials
            .insert(0, wrong_material.materials[0].clone());
        reordered.parts[0].material = 1;
        let reordered_bake = bake_master_to_game(
            &low,
            &reordered,
            &surf,
            &BakeConfig::default(),
            SurfaceLimits::default(),
        )
        .unwrap();
        assert!(reordered_bake.total_valid_hits > 0);

        // 5. Production `helmet` master-to-game bake achieves >= 95% valid hit rate!
        let h_game = armature_geometry::helmet(false).unwrap();
        let h_master = armature_geometry::helmet(true).unwrap();
        let (h_surf, _) = unwrap_scene(
            "helmet",
            &h_game,
            &UnwrapConfig {
                atlas_size: 512,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let h_bake = bake_master_to_game(
            &h_game,
            &h_master,
            &h_surf,
            &BakeConfig {
                bake_ao: false,
                ..BakeConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let hit_rate = (h_bake.total_valid_hits as f64) / (h_bake.total_covered_texels as f64);
        assert!(
            hit_rate >= 0.95,
            "helmet valid bake hit rate {hit_rate:.4} < 0.95"
        );
    }
}
