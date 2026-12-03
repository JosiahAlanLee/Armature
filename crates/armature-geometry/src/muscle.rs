//! Anatomical mob musculature primitives: asymmetric multi-head/inscribed `muscle_belly` solids
//! and convergent multipennate `muscle_sheet` shells (`Wave 8`).
//!
//! Invariants:
//! - Zero external dependencies, `#![forbid(unsafe_code)]`, deterministic `f32`/`f64` math,
//!   and `MSRV 1.75.0` compatibility.
//! - Every emitted `Mesh` passes `validate_closed_solid` with `component_count == 1` (single
//!   closed 2-manifold shell at both `game` and `master` LODs for minimal UV island fragmentation).
//! - Dual-LOD bake correspondence:
//!   - `game` (`master = false`) builds a clean low-chart-count anatomical hull matched to the
//!     outer crest of `master`.
//!   - `master` (`master = true`) carves anatomical inter-head sulci (`heads >= 2`), transverse
//!     tendinous intersections (`inscriptions >= 1`), inter-lobe digitations (`lobes >= 2`), and
//!     longitudinal myofibril striations inside `max_ray_distance` so `armature bake` transfers
//!     crisp fiber normals and crevice AO onto the `game` hull.

use crate::loft::{loft_solid, Section3D};
use crate::shell::{
    assemble_sealed_shell, ShellGridSpec, MAX_SHELL_THICKNESS, MIN_SHELL_THICKNESS,
};
use crate::sweep::build_open_sweep_frames;
use crate::validate::{validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES};
use crate::vec::{add, dist, finite3, length, lerp3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Vec3};
use std::f32::consts::{PI, TAU};

/// Configuration for `muscle_belly` (sculpted fusiform, strap, multi-head, or segmented muscle).
#[derive(Clone, Debug, PartialEq)]
pub struct MuscleBellySpec {
    pub origin: Vec3,
    pub insertion: Vec3,
    /// Optional intermediate 3D guide points routing the muscle over bones or joint capsules.
    pub via: Vec<Vec3>,
    /// Base `[width_u, thickness_v]` cross-section radii in map units (`0.05..=64.0`).
    pub radii: [f32; 2],
    /// Normalized longitudinal coordinate `t in 0.15..=0.85` where the belly reaches peak mass.
    pub peak_at: f32,
    /// Normalized `[origin_tendon, insertion_tendon]` aponeurotic neck fractions (`0.0..=0.45`).
    pub tendon_ends: [f32; 2],
    /// Radial scale factors `[origin_taper, insertion_taper]` at the attachment caps (`0.15..=1.0`).
    pub tendon_taper: [f32; 2],
    /// Peak belly swell fraction relative to `radii` (`-0.4..=4.0`, e.g. `0.45` = `+45%` swell).
    pub belly_bulge: f32,
    /// Outward bow in map units along the mid-span `+v_axis` (`-64.0..=64.0`).
    pub arch: f32,
    /// Parallel anatomical muscle heads (`1..=4`, e.g. `2` = biceps/gastrocnemius, `3` = triceps).
    pub heads: usize,
    /// Fraction `[origin_split, insertion_split]` (`0.0..=0.95`) along which inter-head clefts run.
    pub head_split: [f32; 2],
    /// Count of transverse tendinous intersections (`0..=8`, e.g. rectus abdominis / myomeres).
    pub inscriptions: usize,
    /// Radial depth fraction of tendinous intersections (`0.0..=0.65`).
    pub inscription_depth: f32,
    /// Longitudinal span steps (`4..=256`).
    pub steps: usize,
    /// Circumferential ring segments (`8..=192`).
    pub ring_segments: usize,
    /// Initial frame orientation hint (`v_axis` aligns toward the projected `up_hint`).
    pub up_hint: Vec3,
}

impl Default for MuscleBellySpec {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            insertion: [0.0, 0.0, 16.0],
            via: Vec::new(),
            radii: [1.4, 1.1],
            peak_at: 0.50,
            tendon_ends: [0.12, 0.12],
            tendon_taper: [0.42, 0.38],
            belly_bulge: 0.45,
            arch: 0.0,
            heads: 1,
            head_split: [0.0, 0.0],
            inscriptions: 0,
            inscription_depth: 0.24,
            steps: 20,
            ring_segments: 16,
            up_hint: [1.0, 0.0, 0.0],
        }
    }
}

/// Configuration for `muscle_sheet` (broad convergent/fan/multipennate/intercostal muscle sheet).
#[derive(Clone, Debug, PartialEq)]
pub struct MuscleSheetSpec {
    /// Broad skeletal origin polyline (`2..=64` points, e.g. sternum/clavicle or iliac crest).
    pub origin_line: Vec<Vec3>,
    /// Skeletal insertion polyline (`2..=64` points, authored in matching lateral direction).
    pub insertion_line: Vec<Vec3>,
    /// `[edge_tendon_thickness, peak_belly_thickness]` in map units (`0.02..=32.0`).
    pub thickness: [f32; 2],
    /// Normalized fiber-direction coordinate `v in 0.15..=0.85` of maximum belly thickness.
    pub peak_at: f32,
    /// Signed outward normal bow in map units across mid-span (`-64.0..=64.0`).
    pub arch: f32,
    /// Radiating anatomical compartments / digitations (`1..=24`, e.g. pectoral or deltoid heads).
    pub lobes: usize,
    /// Inter-lobe sulcus depth fraction (`0.0..=0.80`).
    pub groove_depth: f32,
    /// Subdivisions along fibers from `origin_line` to `insertion_line` (`3..=128`).
    pub steps: usize,
    /// Subdivisions across the sheet width (`4..=160`).
    pub across: usize,
    /// Optional outward direction hint orienting superficial lobes & positive `arch` regardless of line order.
    pub outward_hint: Option<Vec3>,
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Remap `u in [0, 1]` smoothly so `u == peak_at` maps to `0.5` (peak of `sin(pi * remapped)`).
#[inline]
fn asymmetric_dome(u: f32, peak_at: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    let p = peak_at.clamp(0.15, 0.85);
    let warped = if u <= p {
        0.5 * (u / p)
    } else {
        0.5 + 0.5 * ((u - p) / (1.0 - p))
    };
    let s = (PI * warped).sin();
    s * s
}

fn sample_catmull_polyline(ctrl: &[Vec3], steps: usize) -> Result<Vec<Vec3>, String> {
    let mut cum = Vec::with_capacity(ctrl.len());
    cum.push(0.0f32);
    for i in 0..(ctrl.len() - 1) {
        let seg_l = dist(ctrl[i], ctrl[i + 1]);
        if !seg_l.is_finite() || seg_l <= 1e-3 {
            return Err("consecutive muscle control points are too close".into());
        }
        cum.push(cum[i] + seg_l);
    }
    let total_len = *cum.last().unwrap();
    let eval = |s_target: f32| -> Vec3 {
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

    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        pts.push(eval(t * total_len));
    }
    Ok(pts)
}

/// Build a closed single-component anatomical `muscle_belly` solid at `game` or `master` LOD.
pub fn muscle_belly(spec: &MuscleBellySpec, master: bool) -> Result<Mesh, String> {
    if !finite3(spec.origin) || !finite3(spec.insertion) || !finite3(spec.up_hint) {
        return Err("muscle_belly: non-finite origin, insertion, or up_hint".into());
    }
    if spec.via.len() > 64 || !spec.via.iter().copied().all(finite3) {
        return Err("muscle_belly: invalid or excessive 'via' waypoints".into());
    }
    let [ru, rv] = spec.radii;
    if !ru.is_finite()
        || !rv.is_finite()
        || !(0.05..=64.0).contains(&ru)
        || !(0.05..=64.0).contains(&rv)
    {
        return Err("muscle_belly: 'radius' components must be in 0.05..=64.0".into());
    }
    if !spec.peak_at.is_finite() || !(0.15..=0.85).contains(&spec.peak_at) {
        return Err("muscle_belly: 'peak_at' must be in 0.15..=0.85".into());
    }
    let [te0, te1] = spec.tendon_ends;
    if !te0.is_finite()
        || !te1.is_finite()
        || !(0.0..=0.45).contains(&te0)
        || !(0.0..=0.45).contains(&te1)
        || te0 + te1 > 0.82
    {
        return Err("muscle_belly: 'tendon_ends' must be in 0.0..=0.45 with sum <= 0.82".into());
    }
    let [tt0, tt1] = spec.tendon_taper;
    if !tt0.is_finite()
        || !tt1.is_finite()
        || !(0.15..=1.0).contains(&tt0)
        || !(0.15..=1.0).contains(&tt1)
    {
        return Err("muscle_belly: 'tendon_taper' must be in 0.15..=1.0".into());
    }
    if !spec.belly_bulge.is_finite() || !(-0.4..=4.0).contains(&spec.belly_bulge) {
        return Err("muscle_belly: 'belly_bulge' must be in -0.4..=4.0".into());
    }
    if !spec.arch.is_finite() || spec.arch.abs() > 64.0 {
        return Err("muscle_belly: 'arch' must be in -64.0..=64.0".into());
    }
    if !(1..=4).contains(&spec.heads) {
        return Err("muscle_belly: 'heads' must be in 1..=4".into());
    }
    let [hs0, hs1] = spec.head_split;
    if !hs0.is_finite()
        || !hs1.is_finite()
        || !(0.0..=0.95).contains(&hs0)
        || !(0.0..=0.95).contains(&hs1)
    {
        return Err("muscle_belly: 'head_split' entries must be in 0.0..=0.95".into());
    }
    if spec.inscriptions > 8 {
        return Err("muscle_belly: 'inscriptions' must be in 0..=8".into());
    }
    if !spec.inscription_depth.is_finite() || !(0.0..=0.65).contains(&spec.inscription_depth) {
        return Err("muscle_belly: 'inscription_depth' must be in 0.0..=0.65".into());
    }
    if !(4..=256).contains(&spec.steps) {
        return Err("muscle_belly: 'steps' must be in 4..=256".into());
    }
    if !(8..=192).contains(&spec.ring_segments) {
        return Err("muscle_belly: 'segments' must be in 8..=192".into());
    }

    let mut ctrl = Vec::with_capacity(spec.via.len() + 2);
    ctrl.push(spec.origin);
    ctrl.extend_from_slice(&spec.via);
    ctrl.push(spec.insertion);

    // Ensure denser longitudinal sampling in master when tendinous inscriptions are present:
    let min_master_steps = if master && spec.inscriptions > 0 {
        (spec.inscriptions * 8 + 12).min(256)
    } else {
        spec.steps
    };
    let n_steps = spec.steps.max(min_master_steps);
    let base_pts = sample_catmull_polyline(&ctrl, n_steps)?;
    let span_chord = dist(spec.origin, spec.insertion);
    if span_chord <= 0.5 * ru.max(rv) {
        return Err("muscle_belly: span length is too short relative to radius".into());
    }

    let up_unit = normalize(spec.up_hint).ok_or("muscle_belly: zero up_hint")?;
    let d0 = normalize(sub(base_pts[1], base_pts[0])).ok_or("muscle_belly: degenerate start")?;
    let safe_hint = if dot(d0, up_unit).abs() > 0.92 {
        if d0[2].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        }
    } else {
        up_unit
    };

    let base_frames = build_open_sweep_frames(&base_pts, safe_hint, 0.0)?;
    // Apply smooth outward arch along `+v_axis` if requested, then recompute tangent-aligned frames:
    let frames = if spec.arch.abs() > 1e-5 {
        let mut arched_pts = Vec::with_capacity(base_frames.len());
        for (i, fr) in base_frames.iter().enumerate() {
            let t = (i as f32) / ((base_frames.len() - 1) as f32);
            let bow = spec.arch * asymmetric_dome(t, spec.peak_at);
            arched_pts.push(add(fr.origin, scale(fr.v_axis, bow)));
        }
        build_open_sweep_frames(&arched_pts, safe_hint, 0.0)?
    } else {
        base_frames
    };

    let ring_n = if master {
        spec.ring_segments.max(spec.heads * 12).clamp(12, 192)
    } else {
        spec.ring_segments.max(8)
    };

    // Envelope helper: transitions smoothly out of proximal/distal tendons into asymmetric belly peak.
    let eval_scales = |t: f32| -> (f32, f32, f32) {
        let belly_phase = if t <= te0 {
            0.0
        } else if t >= 1.0 - te1 {
            1.0
        } else {
            (t - te0) / (1.0 - te0 - te1).max(1e-4)
        };
        let proximal_gate = if te0 > 1e-4 {
            smoothstep01(t / (te0 + 0.08))
        } else {
            smoothstep01(t / 0.08)
        };
        let distal_gate = if te1 > 1e-4 {
            smoothstep01((1.0 - t) / (te1 + 0.08))
        } else {
            smoothstep01((1.0 - t) / 0.08)
        };
        let tendon_blend = lerp_scalar(tt0, tt1, t);
        let fleshy = proximal_gate * distal_gate;
        let dome = asymmetric_dome(belly_phase, spec.peak_at);
        let width_scale =
            tendon_blend + (1.0 - tendon_blend) * fleshy + spec.belly_bulge * dome * fleshy;
        // Tendons are anatomically flatter (aponeurotic ribbon) than fleshy muscle bellies:
        let flat_tendon = tendon_blend * 0.78;
        let thick_scale =
            flat_tendon + (1.0 - flat_tendon) * fleshy + spec.belly_bulge * 0.92 * dome * fleshy;
        (width_scale.max(0.08), thick_scale.max(0.08), fleshy)
    };

    let n_pts = frames.len();
    let mut sections = Vec::with_capacity(n_pts);

    for (i, fr) in frames.iter().enumerate() {
        let is_cap = i == 0 || i + 1 == n_pts;
        let t = (i as f32) / ((n_pts - 1) as f32);
        let (ws, ts, fleshy) = eval_scales(t);
        let mut cur_ru = (ru * ws).max(0.025);
        let mut cur_rv = (rv * ts).max(0.025);

        // Transverse tendinous intersections (inscriptions) on interior fleshy stations:
        if !is_cap && spec.inscriptions > 0 && spec.inscription_depth > 0.0 {
            let belly_lo = te0 + 0.10 * (1.0 - te0 - te1);
            let belly_hi = 1.0 - te1 - 0.10 * (1.0 - te0 - te1);
            let mut insc_indent = 0.0f32;
            for k in 1..=spec.inscriptions {
                let tk = belly_lo
                    + (belly_hi - belly_lo) * (k as f32) / ((spec.inscriptions + 1) as f32);
                let dist_norm = (t - tk) / 0.042;
                let notch = (-dist_norm * dist_norm).exp();
                insc_indent = insc_indent.max(notch);
            }
            // Game hull takes a subtle silhouette waist; master carves the crisp tendinous crease
            // within bake ray distance.
            let depth_gain = if master {
                spec.inscription_depth
            } else {
                spec.inscription_depth * 0.35
            };
            let factor = (1.0 - depth_gain * fleshy * insc_indent).max(0.35);
            cur_ru *= factor * 0.35 + 0.65;
            cur_rv *= factor;
        }

        // Compute multi-head cleft strength at station `t`:
        let head_cleft = if !is_cap && spec.heads > 1 {
            let split_origin = if hs0 > 1e-4 {
                1.0 - smoothstep01((t - hs0 * 0.65) / (hs0 * 0.45 + 0.08))
            } else {
                0.0
            };
            let split_insert = if hs1 > 1e-4 {
                smoothstep01((t - (1.0 - hs1)) / (hs1 * 0.45 + 0.08))
            } else {
                0.0
            };
            if hs0 <= 1e-4 && hs1 <= 1e-4 {
                // Default when `heads > 1` without explicit split: full belly septum tapering at ends
                fleshy
            } else {
                split_origin.max(split_insert)
                    * smoothstep01(t / 0.05)
                    * smoothstep01((1.0 - t) / 0.05)
            }
        } else {
            0.0
        };

        let mut pts_2d = Vec::with_capacity(ring_n);
        let fiber_waves = (ring_n / 2).clamp(6, 20) as f32;
        for k in 0..ring_n {
            let theta = TAU * (k as f32) / (ring_n as f32);
            let cu = theta.cos();
            let sv = theta.sin();

            let mut rad_mod = 1.0f32;
            if !is_cap {
                // Multi-head dorsal/ventral longitudinal septa (`u` divisions across width):
                if head_cleft > 1e-4 {
                    let mut min_plane_d = 1.0f32;
                    for h in 1..spec.heads {
                        let u_sep = -1.0 + 2.0 * (h as f32) / (spec.heads as f32);
                        min_plane_d = min_plane_d.min((cu - u_sep).abs());
                    }
                    let groove = (-((min_plane_d / 0.24).powi(2))).exp();
                    // Stronger sulcus on outward/superficial face (`sv >= 0`), gentler on deep bed (`sv < 0`)
                    let face_bias = 0.65 + 0.35 * sv.max(0.0);
                    let cleft_amp = if master { 0.34 } else { 0.08 };
                    rad_mod -= cleft_amp * head_cleft * groove * face_bias;
                }
                // Master-only longitudinal myofibril striations for normal/AO baking:
                if master {
                    let striation = 0.5 - 0.5 * (fiber_waves * theta).cos();
                    rad_mod -= 0.045 * fleshy * striation;
                }
            }
            let r_scale = rad_mod.max(0.28);
            pts_2d.push([cur_ru * r_scale * cu, cur_rv * r_scale * sv]);
        }

        sections.push(Section3D {
            origin: fr.origin,
            u_axis: fr.u_axis,
            v_axis: fr.v_axis,
            normal: fr.tangent,
            points_2d: pts_2d,
        });
    }

    let mesh = loft_solid(&sections, 1)?;
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

#[inline]
fn lerp_scalar(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

struct ArcGuide<'a> {
    points: &'a [Vec3],
    stations: Vec<f32>,
}

impl<'a> ArcGuide<'a> {
    fn new(points: &'a [Vec3], label: &str) -> Result<Self, String> {
        if !(2..=64).contains(&points.len()) || !points.iter().copied().all(finite3) {
            return Err(format!(
                "muscle_sheet: '{label}' requires 2..=64 finite 3D points"
            ));
        }
        let mut stations = Vec::with_capacity(points.len());
        stations.push(0.0f32);
        let mut total = 0.0f32;
        for w in points.windows(2) {
            let d = dist(w[0], w[1]);
            if !d.is_finite() || d <= 1e-4 {
                return Err(format!("muscle_sheet: '{label}' has a collapsed segment"));
            }
            total += d;
            stations.push(total);
        }
        if total <= 1e-3 {
            return Err(format!("muscle_sheet: '{label}' total length is too small"));
        }
        for s in &mut stations {
            *s /= total;
        }
        Ok(Self { points, stations })
    }

    fn eval(&self, u: f32) -> Vec3 {
        let u = u.clamp(0.0, 1.0);
        if self.points.len() == 2 {
            return lerp3(self.points[0], self.points[1], u);
        }
        let idx = self
            .stations
            .partition_point(|&s| s < u)
            .clamp(1, self.stations.len() - 1);
        let s0 = self.stations[idx - 1];
        let s1 = self.stations[idx];
        let t = ((u - s0) / (s1 - s0).max(1e-6)).clamp(0.0, 1.0);
        let k = idx - 1;
        let p1 = self.points[k];
        let p2 = self.points[k + 1];
        let p0 = if k == 0 {
            sub(scale(p1, 2.0), p2)
        } else {
            self.points[k - 1]
        };
        let p3 = if k + 2 >= self.points.len() {
            sub(scale(p2, 2.0), p1)
        } else {
            self.points[k + 2]
        };
        let t2 = t * t;
        let t3 = t2 * t;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            out[c] = 0.5
                * ((2.0 * p1[c])
                    + (-p0[c] + p2[c]) * t
                    + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                    + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3);
        }
        out
    }
}

fn grid_normal(
    grid: &[Vec3],
    cols: usize,
    rows: usize,
    i: usize,
    j: usize,
) -> Result<Vec3, String> {
    let du = sub(
        grid[j * cols + (i + 1).min(cols - 1)],
        grid[j * cols + i.saturating_sub(1)],
    );
    let dv = sub(
        grid[(j + 1).min(rows - 1) * cols + i],
        grid[j.saturating_sub(1) * cols + i],
    );
    normalize(cross(du, dv)).ok_or_else(|| "muscle_sheet: singular surface tangent frame".into())
}

/// Build a closed single-component convergent/fan/multipennate `muscle_sheet` solid at `game` or `master` LOD.
pub fn muscle_sheet(spec: &MuscleSheetSpec, master: bool) -> Result<Mesh, String> {
    let orig = ArcGuide::new(&spec.origin_line, "origin_line")?;
    let ins = ArcGuide::new(&spec.insertion_line, "insertion_line")?;
    let [t_edge, t_belly] = spec.thickness;
    if !t_edge.is_finite()
        || !t_belly.is_finite()
        || !(MIN_SHELL_THICKNESS.max(0.02)..=MAX_SHELL_THICKNESS.min(32.0)).contains(&t_edge)
        || !(MIN_SHELL_THICKNESS.max(0.02)..=MAX_SHELL_THICKNESS.min(32.0)).contains(&t_belly)
        || t_belly < t_edge * 0.5
    {
        return Err(
            "muscle_sheet: 'thickness' [edge, belly] must be in 0.02..=32.0 with belly >= 0.5 * edge"
                .into(),
        );
    }
    if !spec.peak_at.is_finite() || !(0.15..=0.85).contains(&spec.peak_at) {
        return Err("muscle_sheet: 'peak_at' must be in 0.15..=0.85".into());
    }
    if !spec.arch.is_finite() || spec.arch.abs() > 64.0 {
        return Err("muscle_sheet: 'arch' must be in -64.0..=64.0".into());
    }
    if !(1..=24).contains(&spec.lobes) {
        return Err("muscle_sheet: 'lobes' must be in 1..=24".into());
    }
    if !spec.groove_depth.is_finite() || !(0.0..=0.80).contains(&spec.groove_depth) {
        return Err("muscle_sheet: 'groove_depth' must be in 0.0..=0.80".into());
    }
    if !(3..=128).contains(&spec.steps) {
        return Err("muscle_sheet: 'steps' must be in 3..=128".into());
    }
    if !(4..=160).contains(&spec.across) {
        return Err("muscle_sheet: 'across' must be in 4..=160".into());
    }

    let nu = if master {
        spec.across.max(spec.lobes * 6).clamp(8, 160)
    } else {
        spec.across.max(4)
    };
    let nv = if master {
        (spec.steps * 2).clamp(8, 128)
    } else {
        spec.steps.max(3)
    };
    let cols = nu + 1;
    let rows = nv + 1;

    // 1. Sample ruled fiber base sheet `B(u, v)` from `origin_line(u)` (`v = 0`) to `insertion_line(u)` (`v = 1`):
    let mut base_grid = Vec::with_capacity(cols * rows);
    for j in 0..rows {
        let v = (j as f32) / (nv as f32);
        for i in 0..cols {
            let u = (i as f32) / (nu as f32);
            let p0 = orig.eval(u);
            let p1 = ins.eval(u);
            if j == 0 && length(sub(p1, p0)) <= t_belly * 0.35 {
                return Err(
                    "muscle_sheet: origin_line and insertion_line are too close relative to thickness"
                        .into(),
                );
            }
            base_grid.push(lerp3(p0, p1, v));
        }
    }

    let normal_sign = if let Some(hint) = spec.outward_hint {
        let h_unit = normalize(hint).ok_or("muscle_sheet: zero 'outward' hint vector")?;
        let mut mean_n = [0.0f32; 3];
        for j in 0..rows {
            for i in 0..cols {
                mean_n = add(mean_n, grid_normal(&base_grid, cols, rows, i, j)?);
            }
        }
        if dot(mean_n, h_unit) < 0.0 {
            -1.0f32
        } else {
            1.0f32
        }
    } else {
        1.0f32
    };

    // 2. Apply smooth anatomical mid-sheet arch along the oriented normal field if `arch != 0`:
    let mid_grid = if spec.arch.abs() > 1e-5 {
        let mut arched = Vec::with_capacity(cols * rows);
        for j in 0..rows {
            let v = (j as f32) / (nv as f32);
            let v_dome = asymmetric_dome(v, spec.peak_at);
            for i in 0..cols {
                let u = (i as f32) / (nu as f32);
                let u_dome = 0.65 + 0.35 * (PI * u).sin();
                let n = scale(grid_normal(&base_grid, cols, rows, i, j)?, normal_sign);
                arched.push(add(
                    base_grid[j * cols + i],
                    scale(n, spec.arch * v_dome * u_dome),
                ));
            }
        }
        arched
    } else {
        base_grid
    };

    // 3. Displace outer (superficial `+N`) and inner (deep `-N`) fascia surfaces:
    //    Superficial face carries anatomical lobe convexity & myofibril striations (`0.72` of thickness),
    //    while deep bed (`0.28` of thickness) glides smoothly over underlying ribs/bone!
    let mut d_out_vec = Vec::with_capacity(cols * rows);
    let mut d_in_vec = Vec::with_capacity(cols * rows);
    let lobes_f = spec.lobes as f32;
    let fibers_f = (spec.lobes * 5).clamp(8, 48) as f32;

    let mut raw_normals = Vec::with_capacity(cols * rows);
    for j in 0..rows {
        for i in 0..cols {
            raw_normals.push(scale(
                grid_normal(&mid_grid, cols, rows, i, j)?,
                normal_sign,
            ));
        }
    }
    let mut smooth_normals = Vec::with_capacity(cols * rows);
    for j in 0..rows {
        for i in 0..cols {
            let mut acc = [0.0f32; 3];
            for dj in -1isize..=1 {
                let jj = (j as isize + dj).clamp(0, rows as isize - 1) as usize;
                for di in -1isize..=1 {
                    let ii = (i as isize + di).clamp(0, cols as isize - 1) as usize;
                    let w = if di == 0 && dj == 0 { 4.0 } else { 1.0 };
                    acc = add(acc, scale(raw_normals[jj * cols + ii], w));
                }
            }
            smooth_normals.push(normalize(acc).unwrap_or(raw_normals[j * cols + i]));
        }
    }

    for j in 0..rows {
        let v = (j as f32) / (nv as f32);
        let along_dome = asymmetric_dome(v, spec.peak_at);
        let end_fade = smoothstep01(v / 0.12) * smoothstep01((1.0 - v) / 0.14);
        let row_width = dist(mid_grid[j * cols], mid_grid[j * cols + cols - 1]);
        let orig_width = dist(mid_grid[0], mid_grid[cols - 1]).max(1e-3);
        let conv_scale = (row_width / orig_width).clamp(0.35, 1.25);

        for i in 0..cols {
            let u = (i as f32) / (nu as f32);
            // Taper thickness gently at lateral free borders (`u = 0` and `u = 1`) for clean sealed rims:
            let lat_taper = 0.48 + 0.52 * smoothstep01(u / 0.12) * smoothstep01((1.0 - u) / 0.12);
            let base_thick =
                lerp_scalar(t_edge, t_belly * conv_scale.sqrt(), along_dome * lat_taper);

            // Smooth C-infinity lobe / digitation contour (`sin^2(pi * lobes * u)` peaks inside each
            // compartment; `cos^4` carves bounded-slope inter-lobe septa without cusp inversions):
            let lobe_arch = if spec.lobes > 1 {
                let c = (PI * lobes_f * u).cos();
                let cleft = c * c * c * c;
                // Attenuate groove amplitude when converging into a narrow tendon (`conv_scale < 1`)
                let g_amp = if master {
                    spec.groove_depth * conv_scale
                } else {
                    spec.groove_depth * 0.30 * conv_scale
                };
                1.0 - g_amp * end_fade * cleft
            } else {
                1.0
            };

            let striation_mod = if master {
                let s = 0.5 - 0.5 * (TAU * fibers_f * u).cos();
                1.0 - 0.055 * conv_scale * end_fade * s
            } else {
                1.0
            };

            // Focal-radius cap: prevent positive/negative normal offsets from folding past tight curvature:
            let mut max_pos_off = f32::INFINITY;
            let mut max_neg_off = f32::INFINITY;
            for (i_a, i_b) in [(i.saturating_sub(1), i), (i, (i + 1).min(cols - 1))] {
                if i_a == i_b {
                    continue;
                }
                let dp = sub(mid_grid[j * cols + i_b], mid_grid[j * cols + i_a]);
                let dn = sub(
                    smooth_normals[j * cols + i_b],
                    smooth_normals[j * cols + i_a],
                );
                let dp2 = dot(dp, dp);
                let dp_dn = dot(dp, dn);
                if dp2 > 1e-8 {
                    if dp_dn < -1e-6 {
                        max_pos_off = max_pos_off.min(0.65 * dp2 / (-dp_dn));
                    } else if dp_dn > 1e-6 {
                        max_neg_off = max_neg_off.min(0.65 * dp2 / dp_dn);
                    }
                }
            }

            let d_out = (base_thick * 0.72 * lobe_arch * striation_mod)
                .max(t_edge * 0.35)
                .min(max_pos_off);
            let d_in = (base_thick * 0.28 * (0.88 + 0.12 * lobe_arch))
                .max(t_edge * 0.22)
                .min(max_neg_off);
            d_out_vec.push(d_out);
            d_in_vec.push(d_in);
        }
    }

    // 2D quad-cell focal safety relaxation: if any cell on a sharply curved convergent tendon
    // still folds on `outer` or `inner`, gently attenuate offsets on its 4 corners before sealing.
    let eval_sheets = |dout: &[f32], din: &[f32]| -> (Vec<Vec3>, Vec<Vec3>) {
        let mut o = Vec::with_capacity(cols * rows);
        let mut inn = Vec::with_capacity(cols * rows);
        for k in 0..(cols * rows) {
            o.push(add(mid_grid[k], scale(smooth_normals[k], dout[k])));
            inn.push(sub(mid_grid[k], scale(smooth_normals[k], din[k])));
        }
        (o, inn)
    };
    let cell_area_n = |g: &[Vec3], i: usize, j: usize| -> Vec3 {
        let ia = j * cols + i;
        let ib = ia + 1;
        let ic = ia + cols + 1;
        let id = ia + cols;
        add(
            cross(sub(g[ib], g[ia]), sub(g[ic], g[ia])),
            cross(sub(g[ic], g[ia]), sub(g[id], g[ia])),
        )
    };

    for _pass in 0..6 {
        let (o_try, i_try) = eval_sheets(&d_out_vec, &d_in_vec);
        let mut any_bad = false;
        for j in 0..nv {
            for i in 0..nu {
                let mn = scale(cell_area_n(&mid_grid, i, j), normal_sign);
                let on = scale(cell_area_n(&o_try, i, j), normal_sign);
                let in_n = scale(cell_area_n(&i_try, i, j), normal_sign);
                let bad_out = dot(mn, on) <= 0.0;
                let bad_in = dot(mn, in_n) <= 0.0 || dot(on, in_n) <= 0.0;
                if bad_out || bad_in {
                    any_bad = true;
                    for (ci, cj) in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                        let k = cj * cols + ci;
                        if bad_out {
                            d_out_vec[k] = (d_out_vec[k] * 0.72).max(MIN_SHELL_THICKNESS);
                        }
                        if bad_in {
                            d_in_vec[k] = (d_in_vec[k] * 0.72).max(MIN_SHELL_THICKNESS);
                        }
                    }
                }
            }
        }
        if !any_bad {
            break;
        }
    }
    let (outer, inner) = eval_sheets(&d_out_vec, &d_in_vec);

    assemble_sealed_shell(
        ShellGridSpec {
            nu,
            nv,
            periodic_u: false,
        },
        cols,
        &outer,
        &inner,
        |_, _| true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muscle_belly_asymmetric_bicipital_and_inscribed_builds_single_closed_solid_both_lods() {
        let spec = MuscleBellySpec {
            origin: [1.5, 0.0, 28.0],
            insertion: [1.2, 0.0, 6.0],
            via: vec![[3.1, 0.2, 18.0]],
            radii: [1.85, 1.35],
            peak_at: 0.36,
            tendon_ends: [0.10, 0.22],
            tendon_taper: [0.45, 0.34],
            belly_bulge: 0.48,
            arch: 0.65,
            heads: 2,
            head_split: [0.68, 0.18],
            inscriptions: 2,
            inscription_depth: 0.22,
            steps: 20,
            ring_segments: 14,
            up_hint: [1.0, 0.0, 0.0],
        };
        let game = muscle_belly(&spec, false).unwrap();
        let master = muscle_belly(&spec, true).unwrap();
        let rg = validate_closed_solid(&game, 100_000, 200_000).unwrap();
        let rm = validate_closed_solid(&master, 100_000, 200_000).unwrap();
        assert_eq!(rg.component_count, 1);
        assert_eq!(rm.component_count, 1);
        assert!(master.triangles.len() > game.triangles.len());
        for k in 0..3 {
            assert!(
                (rg.bounds_min[k] - rm.bounds_min[k]).abs() < 0.35,
                "min[{k}] drift: {:?} vs {:?}",
                rg.bounds_min,
                rm.bounds_min
            );
            assert!(
                (rg.bounds_max[k] - rm.bounds_max[k]).abs() < 0.35,
                "max[{k}] drift: {:?} vs {:?}",
                rg.bounds_max,
                rm.bounds_max
            );
        }
        assert_eq!(game, muscle_belly(&spec, false).unwrap());
        assert_eq!(master, muscle_belly(&spec, true).unwrap());
    }

    #[test]
    fn muscle_sheet_pectoral_fan_builds_single_closed_solid_with_dual_lod_correspondence() {
        let spec = MuscleSheetSpec {
            origin_line: vec![
                [3.4, 0.8, 72.0],
                [4.0, 0.6, 66.5],
                [4.2, 0.7, 61.0],
                [3.8, 1.1, 56.5],
            ],
            insertion_line: vec![[1.8, 9.6, 67.5], [1.6, 9.8, 63.8]],
            thickness: [0.28, 1.45],
            peak_at: 0.42,
            arch: 1.15,
            lobes: 4,
            groove_depth: 0.36,
            steps: 10,
            across: 12,
            outward_hint: None,
        };
        let game = muscle_sheet(&spec, false).unwrap();
        let master = muscle_sheet(&spec, true).unwrap();
        let rg = validate_closed_solid(&game, 100_000, 200_000).unwrap();
        let rm = validate_closed_solid(&master, 100_000, 200_000).unwrap();
        assert_eq!(rg.component_count, 1);
        assert_eq!(rm.component_count, 1);
        assert!(master.triangles.len() > game.triangles.len() * 2);
        for k in 0..3 {
            assert!((rg.bounds_min[k] - rm.bounds_min[k]).abs() < 0.40);
            assert!((rg.bounds_max[k] - rm.bounds_max[k]).abs() < 0.40);
        }
    }

    #[test]
    fn muscle_primitives_reject_invalid_parameters() {
        let bad_heads = MuscleBellySpec {
            heads: 0,
            ..MuscleBellySpec::default()
        };
        assert!(muscle_belly(&bad_heads, false).is_err());

        let bad_tendons = MuscleBellySpec {
            tendon_ends: [0.45, 0.45],
            ..MuscleBellySpec::default()
        };
        assert!(muscle_belly(&bad_tendons, false).is_err());

        let bad_sheet = MuscleSheetSpec {
            origin_line: vec![[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
            insertion_line: vec![[0.0, 0.0, 0.1], [0.0, 4.0, 0.1]],
            thickness: [0.4, 1.8],
            peak_at: 0.5,
            arch: 0.0,
            lobes: 3,
            groove_depth: 0.3,
            steps: 6,
            across: 8,
            outward_hint: None,
        };
        assert!(muscle_sheet(&bad_sheet, false).is_err());
    }
}
