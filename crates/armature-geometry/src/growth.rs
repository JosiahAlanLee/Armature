//! Deterministic biological growth, tensioned fascicle musculature, and host-surface colony
//! scatter primitives (`Wave 6`).
//!
//! Invariants:
//! - Zero external dependencies, deterministic `SplitMix64` integer seeding (`u64`), `MSRV 1.75.0`,
//!   and `#![forbid(unsafe_code)]` clean-room geometry math.
//! - Every emitted `Mesh` passes `validate_closed_solid` (closed opposite-directed edges,
//!   2-manifold vertex link cycles, and positive signed volume on every connected component).
//! - Dual-LOD design for `armature-surface` BVH baking:
//!   - `fascicle_bundle(..., master = false)` emits a single closed fluted envelope hull (`1`
//!     connected component -> minimal UV charts) enclosing the muscle/cord volume.
//!   - `fascicle_bundle(..., master = true)` emits `strands` individual helically twisted closed
//!     hyphal strands plus a recessed central core inside that exact envelope so `armature bake`
//!     transfers deep inter-strand crevices, twist normals, and ambient occlusion onto the game hull.
//! - `surface_scatter` samples candidate locations on host `Mesh` triangles weighted by triangle
//!   area, filters by surface-normal `up_bias` and 3D Poisson `min_spacing`, and seats closed
//!   `polypore_shelf` or `lichen_nodule` solids flush into the host triangle (`embed_depth > 0`).

use crate::loft::{loft_solid, Section3D};
use crate::sweep::{build_open_sweep_frames, profile_circle, profile_ellipse, sweep_capped};
use crate::validate::{
    merge_meshes, validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES,
};
use crate::vec::{add, dist, finite3, frame_from_normal_and_up, length, lerp3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Vec3};
use std::f32::consts::{PI, TAU};

/// Deterministic 64-bit `SplitMix64` PRNG (portable across all architectures and toolchains).
#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Configuration for `fascicle_bundle` (tensioned anatomical/mycelial cord & muscle belly).
#[derive(Clone, Debug, PartialEq)]
pub struct FascicleSpec {
    pub origin: Vec3,
    pub insertion: Vec3,
    /// Optional intermediate guide points between `origin` and `insertion`.
    pub via: Vec<Vec3>,
    /// Base tendon radius at attachment ends (`> 0`).
    pub radius: f32,
    /// Mid-span fusiform muscle-belly swell fraction (`>= 0`, e.g. `0.35` = `+35%` mid-belly radius).
    pub belly_bulge: f32,
    /// Parabolic catenary droop along `-Z` (`map units`, finite; negative bows `+Z`).
    pub sag: f32,
    /// Number of twisted hyphal strands synthesized in `master` LOD (`2..=16`).
    pub strands: usize,
    /// Helical revolutions from `origin` to `insertion` (`-16.0..=16.0`).
    pub twist_turns: f32,
    /// Longitudinal longitudinal steps along the span (`>= 4`).
    pub steps: usize,
    /// Radial ring segments (`game`: envelope ring; `master`: per-strand ring, `>= 6`).
    pub ring_segments: usize,
    /// Orientation hint for initial frame.
    pub up_hint: Vec3,
}

/// Evaluate piecewise Catmull-Rom / polyline centerline with smooth parabolic sag.
fn sample_fascicle_centerline(spec: &FascicleSpec) -> Result<Vec<Vec3>, String> {
    if !finite3(spec.origin) || !finite3(spec.insertion) || !finite3(spec.up_hint) {
        return Err("fascicle_bundle: non-finite origin, insertion, or up_hint".into());
    }
    if spec.via.len() > 64 || !spec.via.iter().copied().all(finite3) {
        return Err("fascicle_bundle: invalid or excessive 'via' waypoints".into());
    }
    if !spec.radius.is_finite() || !(0.05..=64.0).contains(&spec.radius) {
        return Err("fascicle_bundle: 'radius' must be in 0.05..=64.0".into());
    }
    if !spec.belly_bulge.is_finite() || !(-0.5..=4.0).contains(&spec.belly_bulge) {
        return Err("fascicle_bundle: 'belly_bulge' must be in -0.5..=4.0".into());
    }
    if !spec.sag.is_finite() || spec.sag.abs() > 128.0 {
        return Err("fascicle_bundle: 'sag' must be in -128.0..=128.0".into());
    }
    if !(2..=16).contains(&spec.strands) {
        return Err("fascicle_bundle: 'strands' must be in 2..=16".into());
    }
    if !spec.twist_turns.is_finite() || spec.twist_turns.abs() > 16.0 {
        return Err("fascicle_bundle: 'twist_turns' must be in -16.0..=16.0".into());
    }
    if !(4..=256).contains(&spec.steps) {
        return Err("fascicle_bundle: 'steps' must be in 4..=256".into());
    }
    if !(6..=128).contains(&spec.ring_segments) {
        return Err("fascicle_bundle: 'segments' must be in 6..=128".into());
    }

    let mut ctrl = Vec::with_capacity(spec.via.len() + 2);
    ctrl.push(spec.origin);
    ctrl.extend_from_slice(&spec.via);
    ctrl.push(spec.insertion);

    let mut cum = Vec::with_capacity(ctrl.len());
    cum.push(0.0f32);
    for i in 0..(ctrl.len() - 1) {
        let seg_l = dist(ctrl[i], ctrl[i + 1]);
        if seg_l <= 1e-3 {
            return Err("fascicle_bundle: consecutive control points are too close".into());
        }
        cum.push(cum[i] + seg_l);
    }
    let total_len = *cum.last().unwrap();
    if total_len <= 4.0 * spec.radius * 0.25 {
        return Err("fascicle_bundle: span length is too short for radius".into());
    }

    // Smooth Catmull-Rom evaluation across control polyline + parabolic Z sag `4 t (1 - t)`:
    let eval_catmull = |s_target: f32| -> Vec3 {
        if ctrl.len() == 2 {
            return lerp3(ctrl[0], ctrl[1], (s_target / total_len).clamp(0.0, 1.0));
        }
        let mut idx = 0usize;
        while idx + 2 < ctrl.len() && cum[idx + 1] < s_target {
            idx += 1;
        }
        let seg_len = (cum[idx + 1] - cum[idx]).max(1e-6);
        let u = ((s_target - cum[idx]) / seg_len).clamp(0.0, 1.0);
        let p1 = ctrl[idx];
        let p2 = ctrl[idx + 1];
        let p0 = if idx == 0 {
            sub(scale(p1, 2.0), p2)
        } else {
            ctrl[idx - 1]
        };
        let p3 = if idx + 2 >= ctrl.len() {
            sub(scale(p2, 2.0), p1)
        } else {
            ctrl[idx + 2]
        };
        let u2 = u * u;
        let u3 = u2 * u;
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            out[k] = 0.5
                * ((2.0 * p1[k])
                    + (-p0[k] + p2[k]) * u
                    + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * u2
                    + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * u3);
        }
        out
    };

    let mut pts = Vec::with_capacity(spec.steps + 1);
    for i in 0..=spec.steps {
        let t = (i as f32) / (spec.steps as f32);
        let mut p = eval_catmull(t * total_len);
        let parabola = 4.0 * t * (1.0 - t);
        p[2] -= spec.sag * parabola;
        pts.push(p);
    }
    Ok(pts)
}

/// Build a tensioned anatomical/mycelial `fascicle_bundle` solid at `game` (`master = false`) or
/// `master` (`master = true`) LOD.
///
/// - `game` (`master = false`): single smooth convex-capped fusiform envelope tube (`1` solid shell,
///   minimal UV chart count) matched to the outer radius of the master strand bundle.
/// - `master` (`master = true`): `spec.strands` helically wound individual hyphal tubes + an inner
///   supporting core strand so `armature bake` captures realistic strand grooves, helical normal
///   twist, and deep inter-fiber `AO` within `max_ray_distance`.
pub fn fascicle_bundle(spec: &FascicleSpec, master: bool) -> Result<Mesh, String> {
    let center_pts = sample_fascicle_centerline(spec)?;
    let hint = if normalize(spec.up_hint).is_some() {
        let d0 = normalize(sub(center_pts[1], center_pts[0])).ok_or("degenerate fascicle start")?;
        if dot(d0, normalize(spec.up_hint).unwrap()).abs() > 0.92 {
            if d0[2].abs() > 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            }
        } else {
            spec.up_hint
        }
    } else {
        return Err("fascicle_bundle: zero up_hint".into());
    };
    let frames = build_open_sweep_frames(&center_pts, hint, 0.0)?;
    let n_pts = frames.len();

    // Fusiform muscle-belly profile factor `env(t)`: tapered tendon ends (`0.72`) swelling smoothly
    // to `1.0 + belly_bulge` at mid-belly (`sin^2(pi * t)`):
    let belly_scale = |t: f32| -> f32 {
        let s = (PI * t).sin();
        0.74 + (0.26 + spec.belly_bulge) * (s * s)
    };

    if !master {
        // Single closed convex-section game hull matched to the outer crest of the master strands
        // (`r_outer(t) = spec.radius * belly_scale(t)`), slightly elliptical/rotated with twist
        // so silhouette & bake ray distances (`<= 0.38 * radius`) stay tightly coupled!
        let ring_n = spec.ring_segments.max(8);
        let mut sections = Vec::with_capacity(n_pts);
        for (i, fr) in frames.iter().enumerate() {
            let t = (i as f32) / ((n_pts - 1) as f32);
            let r_env = (spec.radius * belly_scale(t)).max(0.03);
            let twist_ang = TAU * spec.twist_turns * t;
            let base_ring = profile_ellipse(r_env, r_env * 0.94, ring_n)?;
            let (cs, sn) = twist_ang.cos().pipe_sin(twist_ang);
            let rotated_ring: Vec<[f32; 2]> = base_ring
                .into_iter()
                .map(|[u, v]| [u * cs - v * sn, u * sn + v * cs])
                .collect();
            sections.push(Section3D {
                origin: fr.origin,
                u_axis: fr.u_axis,
                v_axis: fr.v_axis,
                normal: fr.tangent,
                points_2d: rotated_ring,
            });
        }
        let mesh = loft_solid(&sections, 1)?;
        validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
        return Ok(mesh);
    }

    // Master LOD: `N` individual twisted strands + recessed central core inside the exact `r_env` envelope!
    // Geometry math: if strand centers sit at `r_ring = 0.54 * r_env` and each strand has radius
    // `r_strand = 0.46 * r_env`, their outer crest reaches `0.54 + 0.46 = 1.00 * r_env` (matching
    // the game hull to `0.00 u` at crests and `~0.28 * r_env` in inter-strand crevices!).
    let strand_seg = spec.ring_segments.max(8);
    let mut meshes = Vec::with_capacity(spec.strands + 1);

    // Central core fiber sealing deep crevices cleanly:
    {
        let mut core_secs = Vec::with_capacity(n_pts);
        for (i, fr) in frames.iter().enumerate() {
            let t = (i as f32) / ((n_pts - 1) as f32);
            let r_core = (spec.radius * belly_scale(t) * 0.48).max(0.02);
            core_secs.push(Section3D {
                origin: fr.origin,
                u_axis: fr.u_axis,
                v_axis: fr.v_axis,
                normal: fr.tangent,
                points_2d: profile_circle(r_core, strand_seg)?,
            });
        }
        meshes.push(loft_solid(&core_secs, 1)?);
    }

    let strand_ratio = match spec.strands {
        2 => (0.48f32, 0.52f32),
        3 => (0.52, 0.48),
        4 => (0.56, 0.44),
        _ => {
            let s_f = spec.strands as f32;
            let sin_pi_n = (PI / s_f).sin();
            let r_s = (sin_pi_n / (1.0 + sin_pi_n) * 1.08).clamp(0.22, 0.46);
            (1.0 - r_s, r_s)
        }
    };

    for s_idx in 0..spec.strands {
        let phase0 = TAU * (s_idx as f32) / (spec.strands as f32);
        let mut s_pts = Vec::with_capacity(n_pts);
        let mut s_radii = Vec::with_capacity(n_pts);
        for (i, fr) in frames.iter().enumerate() {
            let t = (i as f32) / ((n_pts - 1) as f32);
            let r_env = (spec.radius * belly_scale(t)).max(0.03);
            // Pinch radial offset slightly near attachment ends so tendon insertions converge cleanly
            let end_pinch = 0.72 + 0.28 * (PI * t).sin();
            let r_orbit = r_env * strand_ratio.0 * end_pinch;
            let r_tube = (r_env * strand_ratio.1).max(0.018);
            let ang = phase0 + TAU * spec.twist_turns * t;
            let offset = add(
                scale(fr.u_axis, r_orbit * ang.cos()),
                scale(fr.v_axis, r_orbit * ang.sin()),
            );
            s_pts.push(add(fr.origin, offset));
            s_radii.push(r_tube);
        }
        let s_frames = build_open_sweep_frames(&s_pts, hint, 0.0)?;
        let mut s_secs = Vec::with_capacity(n_pts);
        for (fr, r_tube) in s_frames.into_iter().zip(s_radii) {
            s_secs.push(Section3D {
                origin: fr.origin,
                u_axis: fr.u_axis,
                v_axis: fr.v_axis,
                normal: fr.tangent,
                points_2d: profile_circle(r_tube, strand_seg)?,
            });
        }
        meshes.push(loft_solid(&s_secs, 1)?);
    }

    let merged = merge_meshes(&meshes)?;
    validate_closed_solid(&merged, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(merged)
}

trait CosSinHelper {
    fn pipe_sin(self, angle: f32) -> (f32, f32);
}
impl CosSinHelper for f32 {
    #[inline]
    fn pipe_sin(self, angle: f32) -> (f32, f32) {
        (self, angle.sin())
    }
}

/// Organic motif synthesized at each `surface_scatter` sample site.
#[derive(Clone, Debug, PartialEq)]
pub enum ScatterMotif {
    /// Horizontal/tilted D-fan polypore shelf fungus conk (`width_range`, `reach_range`, `thickness`).
    PolyporeShelf {
        width: [f32; 2],
        reach: [f32; 2],
        thickness: f32,
    },
    /// Domed crusty lichen/spore nodule (`radius_range`, `height_scale`).
    LichenNodule { radius: [f32; 2], height_scale: f32 },
}

/// Configuration for deterministic host-surface colony scatter (`surface_scatter`).
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceScatterSpec {
    pub seed: u64,
    /// Target number of placed motifs (`1..=512`).
    pub count: usize,
    /// Minimum 3D Poisson spacing between placed motif anchors (`>= 0.05 u`).
    pub min_spacing: f32,
    /// Minimum `dot(tri_normal, growth_up)` in `-1.0..=1.0` (`-1.0` allows any orientation).
    pub min_normal_up: f32,
    /// Optional world-space AABB filter `[min_xyz, max_xyz]` restricting where colonies grow.
    pub bounds: Option<[Vec3; 2]>,
    /// World "+up" direction guiding shelf cap orientation (`[0, 0, 1]` default).
    pub growth_up: Vec3,
    /// Radial tessellation segments (`>= 6`).
    pub segments: usize,
    pub motif: ScatterMotif,
}

fn build_polypore_conk(
    anchor: Vec3,
    host_normal: Vec3,
    growth_up: Vec3,
    dims_wrt: [f32; 3],
    segments: usize,
    master: bool,
) -> Result<Mesh, String> {
    let [width, reach, thickness] = dims_wrt;
    let g_up = normalize(growth_up).ok_or("surface_scatter: zero growth_up")?;
    // Project host_normal perpendicular to growth_up to get horizontal shelf outward direction;
    // fallback if host_normal is nearly parallel to growth_up.
    let horiz_raw = sub(host_normal, scale(g_up, dot(host_normal, g_up)));
    let out_dir = normalize(horiz_raw).unwrap_or_else(|| {
        if g_up[0].abs() < 0.85 {
            normalize(sub([1.0, 0.0, 0.0], scale(g_up, g_up[0]))).unwrap()
        } else {
            normalize(sub([0.0, 1.0, 0.0], scale(g_up, g_up[1]))).unwrap()
        }
    });
    // Slight upward-back tilt on shelf normal so dorsal cap catches top light cleanly:
    let shelf_n = normalize(sub(g_up, scale(out_dir, 0.18))).ok_or("degenerate shelf normal")?;
    let (u_lat, v_out, n_unit) = frame_from_normal_and_up(shelf_n, out_dir)?;

    let ring_n = segments.max(8);
    let fan_ring = |lat_w: f32, back_embed: f32, front_reach: f32| -> Vec<[f32; 2]> {
        let mut pts = Vec::with_capacity(ring_n);
        let hw = lat_w * 0.5;
        for k in 0..ring_n {
            let theta = TAU * (k as f32) / (ring_n as f32);
            let u = hw * theta.cos();
            let s = theta.sin();
            let v = if s >= 0.0 {
                front_reach * s
            } else {
                back_embed * s
            };
            pts.push([u, v]);
        }
        pts
    };

    let embed = (reach * 0.24).max(0.18);
    // Named arrays (not `&[..]` temporaries inside the if/else): Rust 1.75 (MSRV) does not
    // extend temporary lifetimes through if/else branches (E0716).
    let master_stations = [
        (-thickness * 0.62, 0.36, 0.28),
        (-thickness * 0.32, 0.72, 0.68),
        (-thickness * 0.06, 0.94, 0.92),
        (thickness * 0.18, 1.02, 1.02),
        (thickness * 0.34, 0.88, 0.88),
        (thickness * 0.44, 0.58, 0.58),
    ];
    let game_stations = [
        (-thickness * 0.60, 0.38, 0.30),
        (-thickness * 0.08, 0.92, 0.90),
        (thickness * 0.20, 1.00, 1.00),
        (thickness * 0.42, 0.64, 0.64),
    ];
    let stations: &[(f32, f32, f32)] = if master {
        &master_stations
    } else {
        &game_stations
    };

    let mut sections = Vec::with_capacity(stations.len());
    for &(z_off, w_sc, r_sc) in stations {
        sections.push(Section3D {
            origin: add(anchor, scale(n_unit, z_off)),
            u_axis: u_lat,
            v_axis: v_out,
            normal: n_unit,
            points_2d: fan_ring(width * w_sc, embed * w_sc, reach * r_sc),
        });
    }
    loft_solid(&sections, 1)
}

fn build_lichen_nodule(
    anchor: Vec3,
    host_normal: Vec3,
    growth_up: Vec3,
    radius: f32,
    height_scale: f32,
    segments: usize,
    master: bool,
) -> Result<Mesh, String> {
    let n_unit = normalize(host_normal).ok_or("degenerate host normal")?;
    let up_ref = if dot(n_unit, normalize(growth_up).unwrap_or([0.0, 0.0, 1.0])).abs() > 0.92 {
        if n_unit[0].abs() < 0.85 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        }
    } else {
        growth_up
    };
    let (u_ax, v_ax, n_ax) = frame_from_normal_and_up(n_unit, up_ref)?;
    let h = (radius * height_scale).max(0.08);
    let ring_n = segments.max(6);

    // Named arrays (not `&[..]` temporaries inside the if/else): Rust 1.75 (MSRV) does not
    // extend temporary lifetimes through if/else branches (E0716).
    let master_stations = [
        (-h * 0.35, 0.72, 0.68),
        (h * 0.05, 1.02, 0.94),
        (h * 0.45, 0.96, 0.88),
        (h * 0.80, 0.68, 0.62),
        (h * 1.04, 0.28, 0.26),
    ];
    let game_stations = [
        (-h * 0.32, 0.75, 0.70),
        (h * 0.20, 1.00, 0.92),
        (h * 0.72, 0.74, 0.68),
        (h * 1.02, 0.30, 0.28),
    ];
    let stations: &[(f32, f32, f32)] = if master {
        &master_stations
    } else {
        &game_stations
    };

    let mut sections = Vec::with_capacity(stations.len());
    for &(s_off, rx, ry) in stations {
        sections.push(Section3D {
            origin: add(anchor, scale(n_ax, s_off)),
            u_axis: u_ax,
            v_axis: v_ax,
            normal: n_ax,
            points_2d: profile_ellipse(radius * rx, radius * ry, ring_n)?,
        });
    }
    loft_solid(&sections, 1)
}

/// Deterministically scatter closed organic motifs (`PolyporeShelf` or `LichenNodule`) onto
/// `host_meshes` using area-weighted triangle sampling and 3D Poisson-disk spacing.
///
/// Crucially, sample site coordinates, normals, and random scale draws are generated **identically**
/// regardless of `master`, so `game` and `master` LODs place every conk/nodule at the exact same
/// 3D coordinates (differing only in tessellation density for clean Wave 4 BVH baking!).
pub fn surface_scatter(
    host_meshes: &[&Mesh],
    spec: &SurfaceScatterSpec,
    master: bool,
) -> Result<Mesh, String> {
    if host_meshes.is_empty() {
        return Err("surface_scatter: requires at least one host part mesh".into());
    }
    if !(1..=512).contains(&spec.count) {
        return Err("surface_scatter: 'count' must be in 1..=512".into());
    }
    if !spec.min_spacing.is_finite() || !(0.05..=256.0).contains(&spec.min_spacing) {
        return Err("surface_scatter: 'min_spacing' must be in 0.05..=256.0".into());
    }
    if !spec.min_normal_up.is_finite() || !(-1.0..=1.0).contains(&spec.min_normal_up) {
        return Err("surface_scatter: 'min_normal_up' must be in -1.0..=1.0".into());
    }
    if !(6..=128).contains(&spec.segments) {
        return Err("surface_scatter: 'segments' must be in 6..=128".into());
    }
    let g_up = normalize(spec.growth_up).ok_or("surface_scatter: zero 'growth_up' vector")?;
    if let Some([lo, hi]) = spec.bounds {
        if !finite3(lo) || !finite3(hi) || lo[0] >= hi[0] || lo[1] >= hi[1] || lo[2] >= hi[2] {
            return Err("surface_scatter: invalid 'bounds' [min_xyz, max_xyz]".into());
        }
    }

    match &spec.motif {
        ScatterMotif::PolyporeShelf {
            width: [w0, w1],
            reach: [r0, r1],
            thickness,
        } => {
            if !w0.is_finite()
                || !w1.is_finite()
                || *w0 <= 0.05
                || *w1 < *w0
                || *w1 > 64.0
                || !r0.is_finite()
                || !r1.is_finite()
                || *r0 <= 0.05
                || *r1 < *r0
                || *r1 > 64.0
                || !thickness.is_finite()
                || !(0.05..=32.0).contains(thickness)
            {
                return Err("surface_scatter: invalid polypore_shelf dimensions".into());
            }
        }
        ScatterMotif::LichenNodule {
            radius: [r0, r1],
            height_scale,
        } => {
            if !r0.is_finite()
                || !r1.is_finite()
                || *r0 <= 0.03
                || *r1 < *r0
                || *r1 > 32.0
                || !height_scale.is_finite()
                || !(0.15..=4.0).contains(height_scale)
            {
                return Err("surface_scatter: invalid lichen_nodule dimensions".into());
            }
        }
    }

    // Collect eligible host triangles & build cumulative area table for LOD-invariant sampling:
    struct CandTri {
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        normal: Vec3,
        cum_area: f64,
    }
    let mut cands = Vec::new();
    let mut running_area = 0.0f64;
    for hm in host_meshes {
        for &t in &hm.triangles {
            let p0 = hm.positions[t[0] as usize];
            let p1 = hm.positions[t[1] as usize];
            let p2 = hm.positions[t[2] as usize];
            let c_raw = cross(sub(p1, p0), sub(p2, p0));
            let dbl_area = length(c_raw);
            if dbl_area <= 1e-6 {
                continue;
            }
            let n = scale(c_raw, 1.0 / dbl_area);
            if dot(n, g_up) < spec.min_normal_up {
                continue;
            }
            if let Some([lo, hi]) = spec.bounds {
                let cent = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                if cent[0] < lo[0]
                    || cent[0] > hi[0]
                    || cent[1] < lo[1]
                    || cent[1] > hi[1]
                    || cent[2] < lo[2]
                    || cent[2] > hi[2]
                {
                    continue;
                }
            }
            running_area += 0.5 * f64::from(dbl_area);
            cands.push(CandTri {
                p0,
                p1,
                p2,
                normal: n,
                cum_area: running_area,
            });
        }
    }
    if cands.is_empty() || running_area <= 1e-9 {
        return Err(
            "surface_scatter: no host triangles matched bounds and min_normal_up filter".into(),
        );
    }

    let mut rng = SplitMix64::new(spec.seed);
    let min_d2 = spec.min_spacing * spec.min_spacing;
    let max_attempts = (spec.count * 48).max(128);
    let mut placed_anchors: Vec<Vec3> = Vec::with_capacity(spec.count);
    let mut meshes: Vec<Mesh> = Vec::with_capacity(spec.count);

    for _ in 0..max_attempts {
        if placed_anchors.len() >= spec.count {
            break;
        }
        let target_a = f64::from(rng.next_f32()) * running_area;
        let tri_idx = match cands.binary_search_by(|ct| {
            ct.cum_area
                .partial_cmp(&target_a)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            Ok(i) => i,
            Err(i) => i.min(cands.len() - 1),
        };
        let ct = &cands[tri_idx];
        // Uniform triangle barycentric draw (`sqrt(r1)` warp) + draw motif randoms up front so PRNG stream stays synchronized!
        let r1_sqrt = rng.next_f32().sqrt();
        let r2 = rng.next_f32();
        let u0 = 1.0 - r1_sqrt;
        let u1 = r1_sqrt * (1.0 - r2);
        let u2 = r1_sqrt * r2;
        let pt = [
            ct.p0[0] * u0 + ct.p1[0] * u1 + ct.p2[0] * u2,
            ct.p0[1] * u0 + ct.p1[1] * u1 + ct.p2[1] * u2,
            ct.p0[2] * u0 + ct.p1[2] * u1 + ct.p2[2] * u2,
        ];
        let rand_a = rng.next_f32();
        let rand_b = rng.next_f32();

        if let Some([lo, hi]) = spec.bounds {
            if pt[0] < lo[0]
                || pt[0] > hi[0]
                || pt[1] < lo[1]
                || pt[1] > hi[1]
                || pt[2] < lo[2]
                || pt[2] > hi[2]
            {
                continue;
            }
        }
        if placed_anchors.iter().any(|&q| {
            let d = sub(pt, q);
            dot(d, d) < min_d2
        }) {
            continue;
        }

        let m = match &spec.motif {
            ScatterMotif::PolyporeShelf {
                width: [w0, w1],
                reach: [r0, r1],
                thickness,
            } => {
                let w = w0 + (w1 - w0) * rand_a;
                let r = r0 + (r1 - r0) * rand_b;
                build_polypore_conk(
                    pt,
                    ct.normal,
                    g_up,
                    [w, r, *thickness * (0.85 + 0.30 * rand_a)],
                    spec.segments,
                    master,
                )?
            }
            ScatterMotif::LichenNodule {
                radius: [r0, r1],
                height_scale,
            } => {
                let r = r0 + (r1 - r0) * rand_a;
                let hs = height_scale * (0.82 + 0.36 * rand_b);
                build_lichen_nodule(pt, ct.normal, g_up, r, hs, spec.segments, master)?
            }
        };
        placed_anchors.push(pt);
        meshes.push(m);
    }

    if meshes.is_empty() {
        return Err("surface_scatter: placed 0 motifs (relax min_spacing or bounds)".into());
    }
    let merged = if meshes.len() == 1 {
        meshes.pop().unwrap()
    } else {
        merge_meshes(&meshes)?
    };
    validate_closed_solid(&merged, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(merged)
}

#[allow(dead_code)]
fn _keep_sweep_capped_linked() {
    let _ = sweep_capped;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lathe::lathe_solid;

    #[test]
    fn fascicle_bundle_builds_closed_single_hull_game_and_multistrand_master() {
        let spec = FascicleSpec {
            origin: [0.0, 0.0, 2.0],
            insertion: [0.0, 3.0, 22.0],
            via: vec![[1.2, 1.4, 12.0]],
            radius: 1.4,
            belly_bulge: 0.35,
            sag: 0.6,
            strands: 4,
            twist_turns: 1.75,
            steps: 18,
            ring_segments: 10,
            up_hint: [1.0, 0.0, 0.0],
        };
        let game = fascicle_bundle(&spec, false).unwrap();
        let master = fascicle_bundle(&spec, true).unwrap();
        let rep_g = validate_closed_solid(&game, 100_000, 200_000).unwrap();
        let rep_m = validate_closed_solid(&master, 100_000, 200_000).unwrap();
        assert_eq!(rep_g.component_count, 1, "game LOD must be 1 unified hull");
        assert_eq!(
            rep_m.component_count, 5,
            "master LOD must have 4 strands + 1 central core"
        );
        // Bounds must match closely for clean Wave 4 BVH baking:
        for k in 0..3 {
            assert!(
                (rep_g.bounds_min[k] - rep_m.bounds_min[k]).abs() < 0.35,
                "min[{k}] mismatch: {:?} vs {:?}",
                rep_g.bounds_min,
                rep_m.bounds_min
            );
            assert!(
                (rep_g.bounds_max[k] - rep_m.bounds_max[k]).abs() < 0.35,
                "max[{k}] mismatch: {:?} vs {:?}",
                rep_g.bounds_max,
                rep_m.bounds_max
            );
        }
        // Determinism:
        assert_eq!(game, fascicle_bundle(&spec, false).unwrap());
        assert_eq!(master, fascicle_bundle(&spec, true).unwrap());
    }

    #[test]
    fn surface_scatter_places_closed_deterministic_colonies_on_host_mesh() {
        let host = lathe_solid(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            &[[0.0, 3.0], [16.0, 3.0]],
            16,
            4,
        )
        .unwrap();
        let shelf_spec = SurfaceScatterSpec {
            seed: 42,
            count: 7,
            min_spacing: 2.2,
            min_normal_up: -0.2,
            bounds: Some([[-4.0, -4.0, 2.0], [4.0, 4.0, 14.0]]),
            growth_up: [0.0, 0.0, 1.0],
            segments: 8,
            motif: ScatterMotif::PolyporeShelf {
                width: [1.6, 2.6],
                reach: [1.4, 2.2],
                thickness: 0.9,
            },
        };
        let g = surface_scatter(&[&host], &shelf_spec, false).unwrap();
        let m = surface_scatter(&[&host], &shelf_spec, true).unwrap();
        let rg = validate_closed_solid(&g, 100_000, 200_000).unwrap();
        let rm = validate_closed_solid(&m, 100_000, 200_000).unwrap();
        assert_eq!(rg.component_count, 7);
        assert_eq!(rm.component_count, 7);
        assert!(m.triangles.len() > g.triangles.len());
        assert_eq!(g, surface_scatter(&[&host], &shelf_spec, false).unwrap());
    }
}
