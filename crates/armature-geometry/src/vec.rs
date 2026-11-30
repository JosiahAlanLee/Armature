//! Internal finite vector and local frame helpers for `armature-geometry`.

use armature_core::{cross, dot, sub, Vec3};

#[inline]
pub fn finite3(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
pub fn finite2(v: [f32; 2]) -> bool {
    v[0].is_finite() && v[1].is_finite()
}

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale(v: Vec3, s: f32) -> Vec3 {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub fn length(v: Vec3) -> f32 {
    (f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]))
    .sqrt() as f32
}

#[inline]
pub fn dist(a: Vec3, b: Vec3) -> f32 {
    length(sub(a, b))
}

#[inline]
pub fn normalize(v: Vec3) -> Option<Vec3> {
    if !finite3(v) {
        return None;
    }
    let len2 = f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]);
    if !len2.is_finite() || len2 <= 1e-20 {
        return None;
    }
    let inv = 1.0 / len2.sqrt();
    Some([
        (f64::from(v[0]) * inv) as f32,
        (f64::from(v[1]) * inv) as f32,
        (f64::from(v[2]) * inv) as f32,
    ])
}

/// Rotate vector `v` around unit `axis` by `angle_rad` (Rodrigues' formula).
pub fn rotate_around_axis(v: Vec3, axis: Vec3, angle_rad: f32) -> Vec3 {
    let (s, c) = angle_rad.sin_cos();
    let k_dot_v = dot(axis, v);
    let k_cross_v = cross(axis, v);
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

/// Construct a right-handed orthonormal planar basis `(u_axis, v_axis, normal)` from a target
/// normal and non-collinear `up_hint` (`u_axis × v_axis = normal`, with `v_axis` aligned to `up_hint`).
pub fn frame_from_normal_and_up(normal: Vec3, up_hint: Vec3) -> Result<(Vec3, Vec3, Vec3), String> {
    let n = normalize(normal).ok_or("invalid or zero section normal")?;
    let hint = normalize(up_hint).ok_or("invalid or zero up_hint")?;
    // v is the hint projected off the normal; u = v × n so that u × v = n (right-handed).
    // Example: n = +Z, hint = +Y gives v = +Y and u = +X.
    let proj_v = sub(hint, scale(n, dot(hint, n)));
    let v = normalize(proj_v).ok_or("up_hint is collinear with section normal")?;
    let u = normalize(cross(v, n)).ok_or("failed to orthonormalize section u_axis")?;
    let v_ortho = normalize(cross(n, u)).ok_or("failed to orthonormalize section v_axis")?;
    Ok((u, v_ortho, n))
}
