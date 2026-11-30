//! Pure-Rust transform, quaternion (`[x, y, z, w]`), column-major `Mat4`, scale policy,
//! and GLB `[x, z, -y]` proper-rotation similarity algebra (`W5-A1`, `W5-A5`).

use armature_core::{cross, dot, sub, Vec3};

pub const MAX_JOINTS_U8_LIMIT: usize = 255;

/// Scalar-last quaternion `[qx, qy, qz, qw]`.
pub type Quat = [f32; 4];

/// Explicit joint/rig scale policy (`UnitOnly` default for Wave 5 rigid armor + weighted limbs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScalePolicy {
    #[default]
    UnitOnly,
    PositiveUniform,
}

impl ScalePolicy {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::UnitOnly => "unit_only",
            Self::PositiveUniform => "positive_uniform",
        }
    }

    pub fn from_slug(s: &str) -> Result<Self, String> {
        match s {
            "unit_only" => Ok(Self::UnitOnly),
            "positive_uniform" => Ok(Self::PositiveUniform),
            other => Err(format!("unsupported scale_policy '{other}'")),
        }
    }

    pub fn validate_scale(self, s: f32) -> Result<(), String> {
        if !s.is_finite() || s <= 0.0 {
            return Err(format!("non-positive or non-finite scale {s}"));
        }
        if self == Self::UnitOnly && (s - 1.0).abs() > 1e-5 {
            return Err(format!(
                "scale {s} rejected under ScalePolicy::UnitOnly (expected 1.0)"
            ));
        }
        Ok(())
    }
}

#[inline]
pub const fn quat_identity() -> Quat {
    [0.0, 0.0, 0.0, 1.0]
}

#[inline]
pub fn finite_vec3(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
pub fn finite_quat(q: Quat) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[2].is_finite() && q[3].is_finite()
}

/// Normalize a quaternion, rejecting zero-norm or non-finite inputs before evaluation.
pub fn quat_normalize_checked(q: Quat) -> Result<Quat, String> {
    if !finite_quat(q) {
        return Err("non-finite quaternion component".into());
    }
    let len2 = f64::from(q[0]) * f64::from(q[0])
        + f64::from(q[1]) * f64::from(q[1])
        + f64::from(q[2]) * f64::from(q[2])
        + f64::from(q[3]) * f64::from(q[3]);
    if !len2.is_finite() || len2 <= 1e-16 {
        return Err("zero-norm quaternion".into());
    }
    let inv = 1.0 / len2.sqrt();
    Ok([
        (f64::from(q[0]) * inv) as f32,
        (f64::from(q[1]) * inv) as f32,
        (f64::from(q[2]) * inv) as f32,
        (f64::from(q[3]) * inv) as f32,
    ])
}

/// Require a quaternion to already be normalized within tolerance (`1e-3`), then return exact unit norm.
pub fn quat_require_unit(q: Quat) -> Result<Quat, String> {
    if !finite_quat(q) {
        return Err("non-finite quaternion component".into());
    }
    let len = (f64::from(q[0]) * f64::from(q[0])
        + f64::from(q[1]) * f64::from(q[1])
        + f64::from(q[2]) * f64::from(q[2])
        + f64::from(q[3]) * f64::from(q[3]))
    .sqrt();
    if (len - 1.0).abs() > 2e-3 {
        return Err(format!("unnormalized quaternion (norm = {len:.6})"));
    }
    quat_normalize_checked(q)
}

#[inline]
pub fn quat_conjugate(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Hamilton product `a * b` (applies rotation `b` first, then `a`: `(a * b) v = a (b v)`).
#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

#[inline]
pub fn quat_from_axis_angle(axis: Vec3, radians: f32) -> Result<Quat, String> {
    if !finite_vec3(axis) || !radians.is_finite() {
        return Err("non-finite axis or angle".into());
    }
    let len = dot(axis, axis).sqrt();
    if len <= 1e-12 {
        return Err("zero-length rotation axis".into());
    }
    let u = [axis[0] / len, axis[1] / len, axis[2] / len];
    let half = 0.5 * radians;
    let (s, c) = half.sin_cos();
    quat_normalize_checked([u[0] * s, u[1] * s, u[2] * s, c])
}

/// Rotate `v` by unit quaternion `q` (`q * v * q^*`).
#[inline]
pub fn quat_rotate_vec3(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    let t = cross(u, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let ut = cross(u, t2);
    [
        v[0] + w * t2[0] + ut[0],
        v[1] + w * t2[1] + ut[1],
        v[2] + w * t2[2] + ut[2],
    ]
}

/// Extract unit quaternion from right-handed orthonormal basis columns `(x_col, y_col, z_col)`.
pub fn quat_from_orthonormal_cols(x_col: Vec3, y_col: Vec3, z_col: Vec3) -> Result<Quat, String> {
    let trace = x_col[0] + y_col[1] + z_col[2];
    let raw = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (y_col[2] - z_col[1]) / s,
            (z_col[0] - x_col[2]) / s,
            (x_col[1] - y_col[0]) / s,
            0.25 * s,
        ]
    } else if x_col[0] > y_col[1] && x_col[0] > z_col[2] {
        let s = (1.0 + x_col[0] - y_col[1] - z_col[2]).sqrt() * 2.0;
        [
            0.25 * s,
            (y_col[0] + x_col[1]) / s,
            (z_col[0] + x_col[2]) / s,
            (y_col[2] - z_col[1]) / s,
        ]
    } else if y_col[1] > z_col[2] {
        let s = (1.0 + y_col[1] - x_col[0] - z_col[2]).sqrt() * 2.0;
        [
            (y_col[0] + x_col[1]) / s,
            0.25 * s,
            (z_col[1] + y_col[2]) / s,
            (z_col[0] - x_col[2]) / s,
        ]
    } else {
        let s = (1.0 + z_col[2] - x_col[0] - y_col[1]).sqrt() * 2.0;
        [
            (z_col[0] + x_col[2]) / s,
            (z_col[1] + y_col[2]) / s,
            0.25 * s,
            (x_col[1] - y_col[0]) / s,
        ]
    };
    quat_normalize_checked(raw)
}

/// Shortest-arc, sign-continuous quaternion spherical linear interpolation (`slerp`):
/// - Flips target hemisphere when `dot(a, b) < 0.0` (never interpolates the long way or collapses on antipodes).
/// - Uses normalized linear interpolation fallback when `dot > 0.9995`.
pub fn quat_slerp_shortest(a: Quat, mut b: Quat, t: f32) -> Result<Quat, String> {
    let a = quat_normalize_checked(a)?;
    b = quat_normalize_checked(b)?;
    let t = t.clamp(0.0, 1.0);
    let mut d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if d < 0.0 {
        d = -d;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if d > 0.9995 {
        let s = 1.0 - t;
        return quat_normalize_checked([
            s * a[0] + t * b[0],
            s * a[1] + t * b[1],
            s * a[2] + t * b[2],
            s * a[3] + t * b[3],
        ]);
    }
    let theta_0 = d.clamp(-1.0, 1.0).acos();
    let theta = theta_0 * t;
    let sin_theta = theta.sin();
    let sin_theta_0 = theta_0.sin();
    let s0 = theta.cos() - d * sin_theta / sin_theta_0;
    let s1 = sin_theta / sin_theta_0;
    quat_normalize_checked([
        s0 * a[0] + s1 * b[0],
        s0 * a[1] + s1 * b[1],
        s0 * a[2] + s1 * b[2],
        s0 * a[3] + s1 * b[3],
    ])
}

/// Proper rotation `C([x, y, z]) = [x, z, -y]` (`det(C) = +1`, `-90°` around `+X`) mapping
/// Armature world coordinates (`+X` forward, `+Y` left, `+Z` up) to GLB 2.0 (`+X` forward, `+Y` up, `+Z` right).
#[inline]
pub fn pos_to_glb(v: Vec3) -> Vec3 {
    [v[0], v[2], -v[1]]
}

/// Inverse mapping `C^-1([gx, gy, gz]) = [gx, -gz, gy]` from GLB 2.0 back to Armature world space.
#[inline]
pub fn pos_from_glb(g: Vec3) -> Vec3 {
    [g[0], -g[2], g[1]]
}

/// Proper-rotation similarity transform `R_glb = C * R_world * C^-1` on scalar-last quaternions:
/// since `C` maps `(e_x, e_y, e_z) -> (e_x, -e_z, e_y)` (`[x, y, z] -> [x, z, -y]`), any rotation axis
/// `(ax, ay, az)` maps to `(ax, az, -ay)` with identical rotation angle (`det(C) = +1`).
#[inline]
pub fn quat_to_glb(q: Quat) -> Quat {
    [q[0], q[2], -q[1], q[3]]
}

/// Column-major 4x4 affine matrix (`m[col * 4 + row]`), matching glTF 2.0 `MAT4` accessor layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4(pub [f32; 16]);

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        0.0, 0.0, 0.0, 1.0, // col 3
    ]);

    pub fn from_trs(t: Vec3, q: Quat, scale: f32) -> Result<Self, String> {
        if !finite_vec3(t) || !scale.is_finite() || scale <= 0.0 {
            return Err("invalid TRS translation or scale".into());
        }
        let [x, y, z, w] = quat_normalize_checked(q)?;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        Ok(Self([
            (1.0 - 2.0 * (yy + zz)) * scale,
            (2.0 * (xy + wz)) * scale,
            (2.0 * (xz - wy)) * scale,
            0.0,
            (2.0 * (xy - wz)) * scale,
            (1.0 - 2.0 * (xx + zz)) * scale,
            (2.0 * (yz + wx)) * scale,
            0.0,
            (2.0 * (xz + wy)) * scale,
            (2.0 * (yz - wx)) * scale,
            (1.0 - 2.0 * (xx + yy)) * scale,
            0.0,
            t[0],
            t[1],
            t[2],
            1.0,
        ]))
    }

    #[inline]
    pub fn from_quat_translation(q: Quat, t: Vec3) -> Result<Self, String> {
        Self::from_trs(t, q, 1.0)
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [0.0f32; 16];
        let mut c = 0;
        while c < 4 {
            let mut r = 0;
            while r < 4 {
                let sum = f64::from(self.0[r]) * f64::from(rhs.0[c * 4])
                    + f64::from(self.0[4 + r]) * f64::from(rhs.0[c * 4 + 1])
                    + f64::from(self.0[8 + r]) * f64::from(rhs.0[c * 4 + 2])
                    + f64::from(self.0[12 + r]) * f64::from(rhs.0[c * 4 + 3]);
                out[c * 4 + r] = sum as f32;
                r += 1;
            }
            c += 1;
        }
        Self(out)
    }

    /// Invert a rigid or uniform-positively-scaled affine matrix (`M = [s R | t; 0 | 1]`).
    pub fn inverse_similarity(&self) -> Result<Self, String> {
        let m = &self.0;
        if (m[3]).abs() > 1e-5
            || (m[7]).abs() > 1e-5
            || (m[11]).abs() > 1e-5
            || (m[15] - 1.0).abs() > 1e-5
        {
            return Err("non-affine bottom row in Mat4::inverse_similarity".into());
        }
        let c0 = [m[0], m[1], m[2]];
        let c1 = [m[4], m[5], m[6]];
        let c2 = [m[8], m[9], m[10]];
        let s2_0 = dot(c0, c0);
        let s2_1 = dot(c1, c1);
        let s2_2 = dot(c2, c2);
        if !s2_0.is_finite() || s2_0 <= 1e-12 {
            return Err("singular scale in Mat4::inverse_similarity".into());
        }
        if (s2_0 - s2_1).abs() > 1e-3 * s2_0 || (s2_0 - s2_2).abs() > 1e-3 * s2_0 {
            return Err("non-uniform scale/shear rejected in Mat4::inverse_similarity".into());
        }
        if dot(c0, c1).abs() > 2e-3 * s2_0
            || dot(c0, c2).abs() > 2e-3 * s2_0
            || dot(c1, c2).abs() > 2e-3 * s2_0
        {
            return Err("shear rejected in Mat4::inverse_similarity".into());
        }
        if dot(cross(c0, c1), c2) <= 0.0 {
            return Err("negative-determinant reflection rejected in Mat4".into());
        }
        let inv_s2 = 1.0 / f64::from(s2_0);
        // Column-major m: col 0 = [m0,m1,m2], col 1 = [m4,m5,m6], col 2 = [m8,m9,m10]
        // Inverse 3x3 is (1/s^2) * R^T:
        //   row 0 of inv = [m0, m1, m2] * inv_s2
        //   row 1 of inv = [m4, m5, m6] * inv_s2
        //   row 2 of inv = [m8, m9, m10] * inv_s2
        let i00 = f64::from(m[0]) * inv_s2;
        let i01 = f64::from(m[1]) * inv_s2;
        let i02 = f64::from(m[2]) * inv_s2;
        let i10 = f64::from(m[4]) * inv_s2;
        let i11 = f64::from(m[5]) * inv_s2;
        let i12 = f64::from(m[6]) * inv_s2;
        let i20 = f64::from(m[8]) * inv_s2;
        let i21 = f64::from(m[9]) * inv_s2;
        let i22 = f64::from(m[10]) * inv_s2;

        let tx = f64::from(m[12]);
        let ty = f64::from(m[13]);
        let tz = f64::from(m[14]);
        let itx = -(i00 * tx + i01 * ty + i02 * tz);
        let ity = -(i10 * tx + i11 * ty + i12 * tz);
        let itz = -(i20 * tx + i21 * ty + i22 * tz);

        Ok(Self([
            i00 as f32, i10 as f32, i20 as f32, 0.0, i01 as f32, i11 as f32, i21 as f32, 0.0,
            i02 as f32, i12 as f32, i22 as f32, 0.0, itx as f32, ity as f32, itz as f32, 1.0,
        ]))
    }

    /// Conjugate world matrix into GLB 2.0 basis: `M_glb = C * M_world * C^-1`.
    pub fn to_glb_basis(&self) -> Self {
        const C: Mat4 = Mat4([
            1.0, 0.0, 0.0, 0.0, // C(e_x) = [1, 0, 0]
            0.0, 0.0, -1.0, 0.0, // C(e_y) = [0, 0, -1]
            0.0, 1.0, 0.0, 0.0, // C(e_z) = [0, 1, 0]
            0.0, 0.0, 0.0, 1.0,
        ]);
        const C_INV: Mat4 = Mat4([
            1.0, 0.0, 0.0, 0.0, // C^-1(e_gx) = [1, 0, 0]
            0.0, 0.0, 1.0, 0.0, // C^-1(e_gy) = [0, 0, 1]
            0.0, -1.0, 0.0, 0.0, // C^-1(e_gz) = [0, -1, 0]
            0.0, 0.0, 0.0, 1.0,
        ]);
        C.mul(self).mul(&C_INV)
    }

    #[inline]
    pub fn translation(&self) -> Vec3 {
        [self.0[12], self.0[13], self.0[14]]
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let m = &self.0;
        [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ]
    }

    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        let m = &self.0;
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
        ]
    }

    pub fn max_abs_diff(&self, other: &Self) -> f32 {
        let mut mx = 0.0f32;
        for i in 0..16 {
            mx = mx.max((self.0[i] - other.0[i]).abs());
        }
        mx
    }
}

#[inline]
pub fn dist3(a: Vec3, b: Vec3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn quat_mat4_and_glb_similarity_equivalence() {
        let q_yaw = quat_from_axis_angle([0.0, 0.0, 1.0], 25.0_f32.to_radians()).unwrap();
        let q_pitch = quat_from_axis_angle([0.0, 1.0, 0.0], -6.0_f32.to_radians()).unwrap();
        let q = quat_normalize_checked(quat_mul(q_yaw, q_pitch)).unwrap();
        let t = [1.25f32, -3.5, 79.45];
        let m = Mat4::from_quat_translation(q, t).unwrap();
        let inv = m.inverse_similarity().unwrap();
        assert!(m.mul(&inv).max_abs_diff(&Mat4::IDENTITY) < 1e-5);

        // Verify R_glb = C * R_world * C^-1 matches Mat4::from_quat_translation(quat_to_glb(q), pos_to_glb(t))!
        let m_glb_conj = m.to_glb_basis();
        let m_glb_direct = Mat4::from_quat_translation(quat_to_glb(q), pos_to_glb(t)).unwrap();
        assert!(
            m_glb_conj.max_abs_diff(&m_glb_direct) < 1e-5,
            "{m_glb_conj:?} vs {m_glb_direct:?}"
        );

        let p_world = [4.2, -7.1, 83.0];
        let p_posed_world = m.transform_point(p_world);
        let p_posed_glb = m_glb_direct.transform_point(pos_to_glb(p_world));
        assert!(dist3(pos_to_glb(p_posed_world), p_posed_glb) < 1e-4);
        assert!(dist3(pos_from_glb(p_posed_glb), p_posed_world) < 1e-4);

        // Antipodal quaternion slerp stays unit-length and follows shortest arc:
        let qa = quat_identity();
        let qb = [-qa[0], -qa[1], -qa[2], -qa[3]];
        let qm = quat_slerp_shortest(qa, qb, 0.5).unwrap();
        assert!((qm[3] - 1.0).abs() < 1e-5);

        // Zero-norm quaternion and shear rejected:
        assert!(quat_normalize_checked([0.0, 0.0, 0.0, 0.0]).is_err());
        let mut sheared = Mat4::IDENTITY;
        sheared.0[4] = 0.5;
        assert!(sheared.inverse_similarity().is_err());

        // 90-degree rotation check: +X rotated +90 deg around +Z -> +Y
        let q90 = quat_from_axis_angle([0.0, 0.0, 1.0], 0.5 * PI).unwrap();
        let v = quat_rotate_vec3(q90, [1.0, 0.0, 0.0]);
        assert!(dist3(v, [0.0, 1.0, 0.0]) < 1e-5);
    }
}
