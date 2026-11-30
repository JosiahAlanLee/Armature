//! Profile sweeps and architectural moldings (`W3-G2`).
//!
//! Frame & profile conventions:
//! - Sweeps a strictly convex, duplicate-free `CCW` 2D profile `(u, v)` along an ordered 3D path
//!   `waypoints` (`N >= 2`) using rotation-minimizing parallel transport:
//!   - At waypoint `0`, `tangent_0 = normalize(p_1 - p_0)`, `v_axis_0 = normalize(up_hint - (up_hint·t_0) t_0)`
//!     rotated around `t_0` by `roll_radians`, and `u_axis_0 = v_axis_0 × t_0` (`u × v = tangent`).
//!   - Across subsequent waypoints, `(u_axis, v_axis)` is parallel-transported along minimal rotation
//!     from `t_{i-1}` to `t_i` and Gram-Schmidt re-orthonormalized, avoiding Frenet-Serret flips across
//!     straight runs and S-bend inflection points.
//! - Open paths are capped at both ends via `loft_solid`.
//! - Closed ring paths (`sweep_closed_loop`, where `waypoints` lists the `N >= 3` unique loop vertices
//!   without repeating `waypoints[0]`) distribute any smooth planar/symmetric holonomy residual evenly
//!   and weld the wrap-around seam (`N - 1 -> 0`) into a closed torus-topology solid (`closed_edges() == true`).
//! - Zero-length segments (`<= 1e-4 u`), sharp turns / near reversals (`dot(seg_prev, seg_next) < -0.25`),
//!   and concave or self-intersecting profiles are rejected as `Err`.

use crate::loft::{loft_solid, validate_strictly_convex_ccw_ring, Section3D};
use crate::validate::{validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES};
use crate::vec::{add, finite3, normalize, rotate_around_axis, scale};
use armature_core::{cross, dot, sub, Mesh, Vec3};
use std::f32::consts::{PI, TAU};

const MIN_SEG_LEN: f32 = 1e-4;
const MIN_TURN_COS: f32 = -0.25;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepFrame {
    pub origin: Vec3,
    pub u_axis: Vec3,
    pub v_axis: Vec3,
    pub tangent: Vec3,
}

fn transport_step(
    prev: SweepFrame,
    next_origin: Vec3,
    next_tangent: Vec3,
) -> Result<SweepFrame, String> {
    let t1 = normalize(next_tangent).ok_or("invalid next tangent")?;
    let c = dot(prev.tangent, t1).clamp(-1.0, 1.0);
    let raw_v = if c > 0.999_999 {
        prev.v_axis
    } else if c < -0.999 {
        return Err("path tangent reversal detected during parallel transport".into());
    } else {
        let axis = normalize(cross(prev.tangent, t1))
            .ok_or("degenerate parallel-transport rotation axis")?;
        let angle = c.acos();
        rotate_around_axis(prev.v_axis, axis, angle)
    };
    let v_proj = sub(raw_v, scale(t1, dot(raw_v, t1)));
    let v1 = normalize(v_proj).ok_or("failed to re-orthonormalize transported v_axis")?;
    let u1 = normalize(cross(v1, t1)).ok_or("failed to re-orthonormalize transported u_axis")?;
    let v1_ortho = normalize(cross(t1, u1)).ok_or("failed to finalize transported v_axis")?;
    Ok(SweepFrame {
        origin: next_origin,
        u_axis: u1,
        v_axis: v1_ortho,
        tangent: t1,
    })
}

/// Compute rotation-minimizing frames along an open 3D polyline `waypoints`.
pub fn build_open_sweep_frames(
    waypoints: &[Vec3],
    initial_up_hint: Vec3,
    roll_radians: f32,
) -> Result<Vec<SweepFrame>, String> {
    if waypoints.len() < 2 {
        return Err("open sweep path requires at least 2 waypoints".into());
    }
    if waypoints.len() > 4096 {
        return Err("sweep path exceeds 4096 waypoint limit".into());
    }
    if !waypoints.iter().copied().all(finite3)
        || !finite3(initial_up_hint)
        || !roll_radians.is_finite()
    {
        return Err("non-finite sweep waypoint, up_hint, or roll".into());
    }

    let n_seg = waypoints.len() - 1;
    let mut seg_dirs = Vec::with_capacity(n_seg);
    for i in 0..n_seg {
        let d = sub(waypoints[i + 1], waypoints[i]);
        let len = crate::vec::length(d);
        if !len.is_finite() || len <= MIN_SEG_LEN {
            return Err(format!(
                "zero-length or degenerate sweep segment at index {i}"
            ));
        }
        seg_dirs.push(scale(d, 1.0 / len));
    }
    for i in 0..(n_seg - 1) {
        if dot(seg_dirs[i], seg_dirs[i + 1]) < MIN_TURN_COS {
            return Err(format!(
                "sharp turn or path reversal between segments {i} and {}",
                i + 1
            ));
        }
    }

    let mut tangents = Vec::with_capacity(waypoints.len());
    tangents.push(seg_dirs[0]);
    for i in 1..n_seg {
        let avg = add(seg_dirs[i - 1], seg_dirs[i]);
        tangents.push(normalize(avg).ok_or("reversal at interior sweep vertex")?);
    }
    tangents.push(seg_dirs[n_seg - 1]);

    let hint = normalize(initial_up_hint).ok_or("invalid initial_up_hint")?;
    let t0 = tangents[0];
    let v0_base = normalize(sub(hint, scale(t0, dot(hint, t0))))
        .ok_or("initial_up_hint is collinear with initial sweep tangent")?;
    let v0 = if roll_radians.abs() > 1e-8 {
        rotate_around_axis(v0_base, t0, roll_radians)
    } else {
        v0_base
    };
    let u0 = normalize(cross(v0, t0)).ok_or("failed to build initial u_axis")?;
    let v0_ortho = normalize(cross(t0, u0)).ok_or("failed to build initial v_axis")?;

    let mut frames = Vec::with_capacity(waypoints.len());
    frames.push(SweepFrame {
        origin: waypoints[0],
        u_axis: u0,
        v_axis: v0_ortho,
        tangent: t0,
    });
    for i in 1..waypoints.len() {
        let next = transport_step(frames[i - 1], waypoints[i], tangents[i])?;
        frames.push(next);
    }
    Ok(frames)
}

/// Sweep a strictly convex `CCW` 2D profile along an open path with capped solid ends
/// and optional per-waypoint `(scale_u, scale_v)` taper.
pub fn sweep_capped_tapered(
    waypoints: &[Vec3],
    profile_2d: &[[f32; 2]],
    scales: Option<&[[f32; 2]]>,
    initial_up_hint: Vec3,
    roll_radians: f32,
) -> Result<Mesh, String> {
    validate_strictly_convex_ccw_ring(profile_2d)?;
    if let Some(sc) = scales {
        if sc.len() != waypoints.len() {
            return Err("sweep scale array length must match waypoint count".into());
        }
        if !sc
            .iter()
            .all(|s| s[0].is_finite() && s[1].is_finite() && s[0] > 1e-4 && s[1] > 1e-4)
        {
            return Err("sweep scales must be finite and positive".into());
        }
    }
    let frames = build_open_sweep_frames(waypoints, initial_up_hint, roll_radians)?;
    let mut sections = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let [su, sv] = scales.map_or([1.0, 1.0], |s| s[i]);
        let pts: Vec<[f32; 2]> = profile_2d.iter().map(|p| [p[0] * su, p[1] * sv]).collect();
        sections.push(Section3D {
            origin: f.origin,
            u_axis: f.u_axis,
            v_axis: f.v_axis,
            normal: f.tangent,
            points_2d: pts,
        });
    }
    loft_solid(&sections, 1)
}

/// Sweep a constant strictly convex `CCW` 2D profile along an open path with capped ends.
pub fn sweep_capped(
    waypoints: &[Vec3],
    profile_2d: &[[f32; 2]],
    initial_up_hint: Vec3,
    roll_radians: f32,
) -> Result<Mesh, String> {
    sweep_capped_tapered(waypoints, profile_2d, None, initial_up_hint, roll_radians)
}

/// Sweep a strictly convex `CCW` 2D profile around a closed loop `loop_points` (`N >= 3` unique points,
/// omitting repeated start point) with smooth holonomy closure and welded seam continuity.
pub fn sweep_closed_loop(
    loop_points: &[Vec3],
    profile_2d: &[[f32; 2]],
    initial_up_hint: Vec3,
    roll_radians: f32,
) -> Result<Mesh, String> {
    validate_strictly_convex_ccw_ring(profile_2d)?;
    let n = loop_points.len();
    if n < 3 {
        return Err("closed sweep loop requires at least 3 unique waypoints".into());
    }
    if n > 2048 {
        return Err("closed sweep loop exceeds 2048 waypoint limit".into());
    }
    if !loop_points.iter().copied().all(finite3) {
        return Err("closed sweep loop contains non-finite coordinates".into());
    }

    let mut seg_dirs = Vec::with_capacity(n);
    let mut cum_len = Vec::with_capacity(n + 1);
    cum_len.push(0.0f32);
    for i in 0..n {
        let d = sub(loop_points[(i + 1) % n], loop_points[i]);
        let len = crate::vec::length(d);
        if !len.is_finite() || len <= MIN_SEG_LEN {
            return Err(format!("zero-length segment in closed sweep loop at {i}"));
        }
        seg_dirs.push(scale(d, 1.0 / len));
        cum_len.push(cum_len[i] + len);
    }
    for i in 0..n {
        if dot(seg_dirs[i], seg_dirs[(i + 1) % n]) < MIN_TURN_COS {
            return Err(format!(
                "sharp turn or reversal in closed sweep loop at {i}"
            ));
        }
    }

    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let prev_d = seg_dirs[(i + n - 1) % n];
        let curr_d = seg_dirs[i];
        tangents.push(normalize(add(prev_d, curr_d)).ok_or("reversal in closed loop tangent")?);
    }

    let hint = normalize(initial_up_hint).ok_or("invalid initial_up_hint")?;
    let t0 = tangents[0];
    let v0_base = normalize(sub(hint, scale(t0, dot(hint, t0))))
        .ok_or("initial_up_hint collinear with closed loop tangent")?;
    let v0 = if roll_radians.abs() > 1e-8 {
        rotate_around_axis(v0_base, t0, roll_radians)
    } else {
        v0_base
    };
    let u0 = normalize(cross(v0, t0)).ok_or("failed to build loop u0")?;
    let v0_ortho = normalize(cross(t0, u0)).ok_or("failed to build loop v0")?;

    let mut frames = Vec::with_capacity(n);
    frames.push(SweepFrame {
        origin: loop_points[0],
        u_axis: u0,
        v_axis: v0_ortho,
        tangent: t0,
    });
    for i in 1..n {
        frames.push(transport_step(frames[i - 1], loop_points[i], tangents[i])?);
    }
    let wrapped = transport_step(frames[n - 1], loop_points[0], tangents[0])?;
    let sin_h = dot(cross(wrapped.v_axis, frames[0].v_axis), t0);
    let cos_h = dot(wrapped.v_axis, frames[0].v_axis);
    let holonomy = sin_h.atan2(cos_h);
    if holonomy.abs() > 0.75 * PI {
        return Err(
            "closed sweep path has excessive torsion holonomy; split or untwist path".into(),
        );
    }

    let total_len = cum_len[n].max(1e-5);
    let m = profile_2d.len();
    let n_verts = n.checked_mul(m).ok_or("closed sweep vertex overflow")?;
    let n_tris = n
        .checked_mul(m)
        .and_then(|q| q.checked_mul(2))
        .ok_or("closed sweep triangle overflow")?;
    if n_verts > MAX_PRIMITIVE_VERTICES || n_tris > MAX_PRIMITIVE_TRIANGLES {
        return Err("closed sweep exceeds primitive budget".into());
    }

    let mut positions = Vec::with_capacity(n_verts);
    for i in 0..n {
        let f = frames[i];
        let twist = holonomy * (cum_len[i] / total_len);
        let u_adj = rotate_around_axis(f.u_axis, f.tangent, twist);
        let v_adj = rotate_around_axis(f.v_axis, f.tangent, twist);
        for &[pu, pv] in profile_2d {
            positions.push(add(f.origin, add(scale(u_adj, pu), scale(v_adj, pv))));
        }
    }

    let m32 = m as u32;
    let mut triangles = Vec::with_capacity(n_tris);
    for r in 0..n {
        let r_next = (r + 1) % n;
        let base0 = (r * m) as u32;
        let base1 = (r_next * m) as u32;
        for i in 0..m32 {
            let inext = (i + 1) % m32;
            let a = base0 + i;
            let b = base0 + inext;
            let c = base1 + inext;
            let d = base1 + i;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }

    let mesh = Mesh {
        positions,
        triangles,
    };
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

/// Points of a regular `n`-gon ellipse ring, counter-clockwise from `+u` (no validation).
pub(crate) fn ellipse_ring_points(rx: f32, ry: f32, n: usize) -> Vec<[f32; 2]> {
    (0..n)
        .map(|i| {
            let a = TAU * (i as f32) / (n as f32);
            [rx * a.cos(), ry * a.sin()]
        })
        .collect()
}

/// Counter-clockwise ellipse profile with `segments` points (`3..=512`), centred on the origin.
pub fn profile_ellipse(rx: f32, ry: f32, segments: usize) -> Result<Vec<[f32; 2]>, String> {
    if !rx.is_finite() || !ry.is_finite() || rx <= 1e-4 || ry <= 1e-4 {
        return Err("profile_ellipse radii must be finite and positive".into());
    }
    if !(3..=512).contains(&segments) {
        return Err("profile_ellipse segments must be in 3..=512".into());
    }
    Ok(ellipse_ring_points(rx, ry, segments))
}

/// Counter-clockwise circle profile with `segments` points (`3..=512`), centred on the origin.
pub fn profile_circle(radius: f32, segments: usize) -> Result<Vec<[f32; 2]>, String> {
    profile_ellipse(radius, radius, segments)
}

pub fn profile_rect(width: f32, height: f32) -> Result<Vec<[f32; 2]>, String> {
    if !width.is_finite() || !height.is_finite() || width <= 1e-4 || height <= 1e-4 {
        return Err("profile_rect dimensions must be finite and positive".into());
    }
    let hw = 0.5 * width;
    let hh = 0.5 * height;
    Ok(vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
}

pub fn profile_beveled_rect(
    width: f32,
    height: f32,
    chamfer: f32,
) -> Result<Vec<[f32; 2]>, String> {
    if !width.is_finite()
        || !height.is_finite()
        || !chamfer.is_finite()
        || width <= 1e-4
        || height <= 1e-4
        || chamfer <= 1e-5
    {
        return Err("profile_beveled_rect requires positive width, height, and chamfer".into());
    }
    let hw = 0.5 * width;
    let hh = 0.5 * height;
    if chamfer >= hw * 0.95 || chamfer >= hh * 0.95 {
        return Err("chamfer must be strictly smaller than half-width and half-height".into());
    }
    let pts = vec![
        [-hw + chamfer, -hh],
        [hw - chamfer, -hh],
        [hw, -hh + chamfer],
        [hw, hh - chamfer],
        [hw - chamfer, hh],
        [-hw + chamfer, hh],
        [-hw, hh - chamfer],
        [-hw, -hh + chamfer],
    ];
    validate_strictly_convex_ccw_ring(&pts)?;
    Ok(pts)
}

pub fn profile_rounded_rect(
    width: f32,
    height: f32,
    radius: f32,
    corner_segments: usize,
) -> Result<Vec<[f32; 2]>, String> {
    if !width.is_finite()
        || !height.is_finite()
        || !radius.is_finite()
        || width <= 1e-4
        || height <= 1e-4
        || radius <= 1e-4
        || !(2..=32).contains(&corner_segments)
    {
        return Err("invalid profile_rounded_rect parameters".into());
    }
    let hw = 0.5 * width;
    let hh = 0.5 * height;
    if radius >= hw * 0.95 || radius >= hh * 0.95 {
        return Err("rounded_rect corner radius must be smaller than half-extents".into());
    }
    let centers = [
        (hw - radius, -hh + radius, -0.5 * PI),
        (hw - radius, hh - radius, 0.0),
        (-hw + radius, hh - radius, 0.5 * PI),
        (-hw + radius, -hh + radius, PI),
    ];
    let mut pts = Vec::with_capacity(4 * (corner_segments + 1));
    for &(cx, cy, a_start) in &centers {
        for s in 0..=corner_segments {
            let a = a_start + (0.5 * PI) * (s as f32 / corner_segments as f32);
            pts.push([cx + radius * a.cos(), cy + radius * a.sin()]);
        }
    }
    validate_strictly_convex_ccw_ring(&pts)?;
    Ok(pts)
}

pub fn profile_pointed_crest(
    width: f32,
    base_depth: f32,
    shoulder_height: f32,
    peak_height: f32,
) -> Result<Vec<[f32; 2]>, String> {
    if !width.is_finite()
        || !base_depth.is_finite()
        || !shoulder_height.is_finite()
        || !peak_height.is_finite()
        || width <= 1e-4
        || base_depth <= 0.0
        || shoulder_height <= -base_depth + 1e-4
        || peak_height <= shoulder_height + 1e-4
    {
        return Err("invalid profile_pointed_crest dimensions".into());
    }
    let hw = 0.5 * width;
    let pts = vec![
        [-hw, -base_depth],
        [hw, -base_depth],
        [hw * 0.82, shoulder_height],
        [0.0, peak_height],
        [-hw * 0.82, shoulder_height],
    ];
    validate_strictly_convex_ccw_ring(&pts)?;
    Ok(pts)
}

#[allow(clippy::too_many_arguments)]
pub fn path_pointed_arch(
    base_center: Vec3,
    right_axis: Vec3,
    up_axis: Vec3,
    half_span: f32,
    spring_height: f32,
    apex_height: f32,
    arc_segments_per_side: usize,
) -> Result<Vec<Vec3>, String> {
    if !finite3(base_center)
        || half_span <= 1e-3
        || spring_height < 0.0
        || apex_height <= spring_height + 1e-3
        || !(3..=128).contains(&arc_segments_per_side)
    {
        return Err("invalid pointed-arch path parameters".into());
    }
    let r_ax = normalize(right_axis).ok_or("invalid arch right_axis")?;
    let u_ax = normalize(up_axis).ok_or("invalid arch up_axis")?;
    if dot(r_ax, u_ax).abs() > 1e-4 {
        return Err("arch right_axis and up_axis must be orthogonal".into());
    }

    let mk = |rx: f32, uz: f32| -> Vec3 { add(base_center, add(scale(r_ax, rx), scale(u_ax, uz))) };

    let mut pts = Vec::with_capacity(2 * arc_segments_per_side + 4);
    if spring_height > 1e-3 {
        pts.push(mk(-half_span, 0.0));
    }
    let arch_h = apex_height - spring_height;
    for i in 0..arc_segments_per_side {
        let t = (i as f32) / (arc_segments_per_side as f32);
        let rx = -half_span * (1.0 - t.powf(1.25));
        let uz = spring_height + arch_h * (0.5 * PI * t).sin().powf(0.78);
        if rx < -1e-3 {
            pts.push(mk(rx, uz));
        }
    }
    pts.push(mk(0.0, apex_height));
    for i in 1..=arc_segments_per_side {
        let t = 1.0 - (i as f32) / (arc_segments_per_side as f32);
        let rx = half_span * (1.0 - t.powf(1.25));
        let uz = spring_height + arch_h * (0.5 * PI * t).sin().powf(0.78);
        if rx > 1e-3 {
            pts.push(mk(rx, uz));
        }
    }
    if spring_height > 1e-3 {
        pts.push(mk(half_span, 0.0));
    }
    Ok(pts)
}

pub fn path_elliptical_rib(
    a0: f32,
    a1: f32,
    rx: f32,
    ry: f32,
    segments: usize,
    z_fn: impl Fn(f32) -> f32,
) -> Result<Vec<Vec3>, String> {
    if !a0.is_finite()
        || !a1.is_finite()
        || (a1 - a0).abs() <= 1e-4
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 1e-3
        || ry <= 1e-3
        || !(2..=512).contains(&segments)
    {
        return Err("invalid elliptical rib path parameters".into());
    }
    let mut pts = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let u = (i as f32) / (segments as f32);
        let a = a0 + (a1 - a0) * u;
        let z = z_fn(u);
        if !z.is_finite() {
            return Err("non-finite z along elliptical rib path".into());
        }
        pts.push([rx * a.cos(), ry * a.sin(), z]);
    }
    Ok(pts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_quarter_arc_sbend_inflection_mirrored_and_closed_loop_sweeps() {
        let prof = profile_rect(2.0, 3.0).unwrap();
        let straight = sweep_capped(
            &[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            &prof,
            [0.0, 0.0, 1.0],
            0.0,
        )
        .unwrap();
        let s_rep = validate_closed_solid(&straight, 10_000, 10_000).unwrap();
        assert!((s_rep.total_volume - 48.0).abs() < 1e-4);

        let bev = profile_beveled_rect(1.0, 1.2, 0.18).unwrap();
        let r_maj = 10.0f32;
        let q_pts: Vec<Vec3> = (0..=32)
            .map(|i| {
                let a = (0.5 * PI) * (i as f32 / 32.0);
                [r_maj * a.cos(), r_maj * a.sin(), 0.0]
            })
            .collect();
        let frames = build_open_sweep_frames(&q_pts, [0.0, 0.0, 1.0], 0.0).unwrap();
        for f in &frames {
            assert!((dot(f.u_axis, f.v_axis)).abs() < 1e-5);
            assert!((dot(f.u_axis, f.tangent)).abs() < 1e-5);
            assert!((dot(cross(f.u_axis, f.v_axis), f.tangent) - 1.0).abs() < 1e-4);
        }
        let q_mesh = sweep_capped(&q_pts, &bev, [0.0, 0.0, 1.0], 0.0).unwrap();
        let q_rep = validate_closed_solid(&q_mesh, 20_000, 40_000).unwrap();
        let expected_vol = crate::loft::polygon_signed_area_2d(&bev)
            * (0.5 * std::f64::consts::PI * f64::from(r_maj));
        assert!((q_rep.total_volume - expected_vol).abs() / expected_vol < 0.005);

        let sbend_pts: Vec<Vec3> = (0..=24)
            .map(|i| {
                let u = i as f32 / 24.0;
                [10.0 * u, 1.8 * (2.0 * PI * u).sin(), 0.6 * (PI * u).cos()]
            })
            .collect();
        let sb_frames = build_open_sweep_frames(&sbend_pts, [0.0, 0.0, 1.0], 0.0).unwrap();
        for w in sb_frames.windows(2) {
            assert!(
                dot(w[0].v_axis, w[1].v_axis) > 0.85,
                "frame flipped across S-bend inflection!"
            );
        }
        let rnd = profile_rounded_rect(0.8, 0.6, 0.15, 3).unwrap();
        let sb_mesh = sweep_capped(&sbend_pts, &rnd, [0.0, 0.0, 1.0], 0.0).unwrap();
        validate_closed_solid(&sb_mesh, 20_000, 40_000).unwrap();

        let path_l = path_elliptical_rib(0.1, 1.4, 7.0, 9.0, 12, |u| 60.0 + 2.0 * u).unwrap();
        let path_r = path_elliptical_rib(-0.1, -1.4, 7.0, 9.0, 12, |u| 60.0 + 2.0 * u).unwrap();
        let m_l = sweep_capped(&path_l, &bev, [0.0, 0.0, 1.0], 0.0).unwrap();
        let m_r = sweep_capped(&path_r, &bev, [0.0, 0.0, 1.0], 0.0).unwrap();
        assert!((m_l.signed_volume() - m_r.signed_volume()).abs() < 1e-3);

        let arch_pts = path_pointed_arch(
            [0.0, 0.0, 80.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            4.5,
            3.0,
            9.0,
            8,
        )
        .unwrap();
        let arch_mesh = sweep_capped(&arch_pts, &bev, [1.0, 0.0, 0.0], 0.0).unwrap();
        validate_closed_solid(&arch_mesh, 20_000, 40_000).unwrap();

        let loop_pts: Vec<Vec3> = (0..24)
            .map(|i| {
                let a = 2.0 * PI * (i as f32 / 24.0);
                [6.0 * a.cos(), 6.0 * a.sin(), 76.0]
            })
            .collect();
        let torus = sweep_closed_loop(&loop_pts, &bev, [0.0, 0.0, 1.0], 0.0).unwrap();
        validate_closed_solid(&torus, 20_000, 40_000).unwrap();
    }

    #[test]
    fn rejects_zero_segments_reversals_and_invalid_profiles() {
        let prof = profile_rect(1.0, 1.0).unwrap();
        assert!(sweep_capped(
            &[[0., 0., 0.], [0., 0., 0.], [2., 0., 0.]],
            &prof,
            [0., 0., 1.],
            0.
        )
        .is_err());
        assert!(sweep_capped(
            &[[0., 0., 0.], [4., 0., 0.], [1., 0.1, 0.]],
            &prof,
            [0., 0., 1.],
            0.
        )
        .is_err());
        assert!(sweep_capped(&[[0., 0., 0.], [0., 0., 5.]], &prof, [0., 0., 1.], 0.).is_err());
        assert!(profile_beveled_rect(1.0, 1.0, 0.6).is_err());
    }
}
