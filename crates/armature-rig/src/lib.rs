//! Reference zero-dependency Rust 2021 (`MSRV 1.75.0`) core math, slerp,
//! u8x4/f32x4 skinning, Gram-Schmidt tangent re-orthogonalization, GLB [x, z, -y]
//! basis conjugation, dorsal-hinge compensation, signed viewport bbox clamping,
//! and analytical unit tests for `crates/armature-rig`.

#![forbid(unsafe_code)]

pub const MAX_JOINTS: usize = 128;
pub const MAX_CLIPS: usize = 64;
pub const MAX_INFLUENCES: usize = 4;
pub const MAX_FRAMES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalePolicy {
    UnitOnly,
}

/// Converts Armature world position `[x, y, z]` (+X fwd, +Y left, +Z up)
/// to GLB 2.0 `[x, z, -y]`.
#[inline]
pub fn pos_to_glb(p: [f32; 3]) -> [f32; 3] {
    [p[0], p[2], -p[1]]
}

/// Converts Armature scalar-last quaternion `[qx, qy, qz, qw]`
/// via proper-rotation similarity `C * q * C^-1` (`det(C) = +1`) to GLB 2.0.
#[inline]
pub fn quat_to_glb(q: [f32; 4]) -> [f32; 4] {
    [q[0], q[2], -q[1], q[3]]
}

#[inline]
pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq <= 1e-20 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Shortest-arc sign-continuous spherical linear interpolation (`slerp`):
/// `dot < 0.0` flips target sign; `dot > 0.9995` uses normalized linear fallback.
pub fn quat_slerp_shortest(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let a = quat_normalize(a);
    b = quat_normalize(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        let s = 1.0 - t;
        return quat_normalize([
            s * a[0] + t * b[0],
            s * a[1] + t * b[1],
            s * a[2] + t * b[2],
            s * a[3] + t * b[3],
        ]);
    }
    let theta_0 = dot.clamp(-1.0, 1.0).acos();
    let theta = theta_0 * t;
    let sin_theta = theta.sin();
    let sin_theta_0 = theta_0.sin();
    let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
    let s1 = sin_theta / sin_theta_0;
    quat_normalize([
        s0 * a[0] + s1 * b[0],
        s0 * a[1] + s1 * b[1],
        s0 * a[2] + s1 * b[2],
        s0 * a[3] + s1 * b[3],
    ])
}

#[inline]
pub fn quat_from_axis_angle(axis: [f32; 3], radians: f32) -> [f32; 4] {
    let half = 0.5 * radians;
    let (sin_h, cos_h) = half.sin_cos();
    quat_normalize([axis[0] * sin_h, axis[1] * sin_h, axis[2] * sin_h, cos_h])
}

/// Column-major 4x4 matrix (`m[col * 4 + row]`), matching glTF 2.0 `MAT4` layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);

    pub fn from_quat_translation(q: [f32; 4], t: [f32; 3]) -> Self {
        let [x, y, z, w] = quat_normalize(q);
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        Self([
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy + wz),
            2.0 * (xz - wy),
            0.0,
            2.0 * (xy - wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz + wx),
            0.0,
            2.0 * (xz + wy),
            2.0 * (yz - wx),
            1.0 - 2.0 * (xx + yy),
            0.0,
            t[0],
            t[1],
            t[2],
            1.0,
        ])
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [0.0f32; 16];
        let mut c = 0;
        while c < 4 {
            let mut r = 0;
            while r < 4 {
                out[c * 4 + r] = self.0[r] * rhs.0[c * 4]
                    + self.0[4 + r] * rhs.0[c * 4 + 1]
                    + self.0[8 + r] * rhs.0[c * 4 + 2]
                    + self.0[12 + r] * rhs.0[c * 4 + 3];
                r += 1;
            }
            c += 1;
        }
        Self(out)
    }

    pub fn inverse_rigid(&self) -> Self {
        let m = &self.0;
        let tx = m[12];
        let ty = m[13];
        let tz = m[14];
        let itx = -(m[0] * tx + m[1] * ty + m[2] * tz);
        let ity = -(m[4] * tx + m[5] * ty + m[6] * tz);
        let itz = -(m[8] * tx + m[9] * ty + m[10] * tz);
        Self([
            m[0], m[4], m[8], 0.0,
            m[1], m[5], m[9], 0.0,
            m[2], m[6], m[10], 0.0,
            itx, ity, itz, 1.0,
        ])
    }

    /// Conjugates an Armature world matrix into GLB 2.0 space: `C * M * C^-1`.
    pub fn to_glb_basis(&self) -> Self {
        const C: Mat4 = Mat4([
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);
        const C_INV: Mat4 = Mat4([
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, -1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);
        C.mul(self).mul(&C_INV)
    }

    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let m = &self.0;
        [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ]
    }

    pub fn transform_vector(&self, v: [f32; 3]) -> [f32; 3] {
        let m = &self.0;
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
        ]
    }
}

/// 4-influence vertex weights (`JOINTS_0` `u8x4` + `WEIGHTS_0` `f32x4`, `<= 128` joints).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexWeights {
    pub joints: [u8; MAX_INFLUENCES],
    pub weights: [f32; MAX_INFLUENCES],
}

impl VertexWeights {
    pub fn rigid(joint: u8) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    pub fn normalized(mut pairs: [(u8, f32); MAX_INFLUENCES]) -> Self {
        for p in &mut pairs {
            if p.1 < 0.0 || !p.1.is_finite() {
                p.1 = 0.0;
            }
        }
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let sum: f32 = pairs.iter().map(|p| p.1).sum();
        if sum <= 1e-12 {
            return Self::rigid(pairs[0].0);
        }
        let inv = 1.0 / sum;
        let mut joints = [0u8; MAX_INFLUENCES];
        let mut weights = [0.0f32; MAX_INFLUENCES];
        for i in 0..MAX_INFLUENCES {
            if pairs[i].1 > 0.0 {
                joints[i] = pairs[i].0;
                weights[i] = pairs[i].1 * inv;
            }
        }
        Self { joints, weights }
    }
}

/// Linear Blend Skinning (LBS) with Gram-Schmidt tangent re-orthogonalization
/// and preserved mirrored `tangent.w` handedness.
pub fn lbs_deform_vertex(
    pos: [f32; 3],
    normal: [f32; 3],
    tangent: [f32; 4],
    vw: &VertexWeights,
    skin_matrices: &[Mat4],
) -> ([f32; 3], [f32; 3], [f32; 4]) {
    let mut out_p = [0.0f32; 3];
    let mut out_n = [0.0f32; 3];
    let mut out_t = [0.0f32; 3];
    let tan_xyz = [tangent[0], tangent[1], tangent[2]];

    for i in 0..MAX_INFLUENCES {
        let w = vw.weights[i];
        if w <= 0.0 {
            continue;
        }
        let m = &skin_matrices[vw.joints[i] as usize];
        let tp = m.transform_point(pos);
        let tn = m.transform_vector(normal);
        let tt = m.transform_vector(tan_xyz);
        for k in 0..3 {
            out_p[k] += w * tp[k];
            out_n[k] += w * tn[k];
            out_t[k] += w * tt[k];
        }
    }

    let n_len = (out_n[0] * out_n[0] + out_n[1] * out_n[1] + out_n[2] * out_n[2]).sqrt();
    if n_len > 1e-12 {
        out_n = [out_n[0] / n_len, out_n[1] / n_len, out_n[2] / n_len];
    }
    // Gram-Schmidt re-orthogonalize tangent against deformed normal
    let ndott = out_n[0] * out_t[0] + out_n[1] * out_t[1] + out_n[2] * out_t[2];
    out_t = [
        out_t[0] - ndott * out_n[0],
        out_t[1] - ndott * out_n[1],
        out_t[2] - ndott * out_n[2],
    ];
    let t_len = (out_t[0] * out_t[0] + out_t[1] * out_t[1] + out_t[2] * out_t[2]).sqrt();
    if t_len > 1e-12 {
        out_t = [out_t[0] / t_len, out_t[1] / t_len, out_t[2] / t_len];
    }
    (out_p, out_n, [out_t[0], out_t[1], out_t[2], tangent[3]])
}

/// Dorsal-lame counter-pitch rule (`1.05 * |pitch|` when `pitch < 0`) for `neck_lame_lower`.
#[inline]
pub fn dorsal_lame_compensation_deg(head_pitch_deg: f32) -> f32 {
    if head_pitch_deg < 0.0 {
        1.05 * head_pitch_deg.abs()
    } else {
        0.0
    }
}

/// Signed screen-space triangle bounding-box clamping before `usize` cast.
#[inline]
pub fn clamp_triangle_bbox_signed(
    xs: [f32; 3],
    ys: [f32; 3],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let min_x = xs[0].min(xs[1]).min(xs[2]).floor() as isize;
    let max_x = xs[0].max(xs[1]).max(xs[2]).ceil() as isize;
    let min_y = ys[0].min(ys[1]).min(ys[2]).floor() as isize;
    let max_y = ys[0].max(ys[1]).max(ys[2]).ceil() as isize;

    let w_max = (width as isize) - 1;
    let h_max = (height as isize) - 1;

    if max_x < 0 || min_x > w_max || max_y < 0 || min_y > h_max {
        return None;
    }

    Some((
        min_x.max(0) as usize,
        min_y.max(0) as usize,
        max_x.min(w_max) as usize,
        max_y.min(h_max) as usize,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;

    #[test]
    fn glb_ibm_roundtrip_identity() {
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], -6.0_f32.to_radians());
        let w_bind = Mat4::from_quat_translation(q, [0.0, 0.0, 79.20]);
        let ibm = w_bind.inverse_rigid();
        let prod_glb = w_bind.to_glb_basis().mul(&ibm.to_glb_basis());
        for i in 0..16 {
            assert!((prod_glb.0[i] - Mat4::IDENTITY.0[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn lbs_90_deg_elbow_pinch_and_180_deg_candy_wrapper() {
        let vw_mid = VertexWeights::normalized([(0, 0.5), (1, 0.5), (0, 0.0), (0, 0.0)]);
        let m0 = Mat4::IDENTITY;

        let m1_90 = Mat4::from_quat_translation(quat_from_axis_angle([0.0, 1.0, 0.0], PI * 0.5), [0.0; 3]);
        let (p90, n90, t90) = lbs_deform_vertex(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
            &vw_mid,
            &[m0, m1_90],
        );
        let r90 = (p90[0] * p90[0] + p90[2] * p90[2]).sqrt();
        assert!((r90 - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        let ortho = n90[0] * t90[0] + n90[1] * t90[1] + n90[2] * t90[2];
        assert!(ortho.abs() < 1e-5);
        assert_eq!(t90[3], -1.0);

        let m1_180 = Mat4::from_quat_translation(quat_from_axis_angle([1.0, 0.0, 0.0], PI), [0.0; 3]);
        let (p180, _, _) = lbs_deform_vertex(
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            &vw_mid,
            &[m0, m1_180],
        );
        let r180 = (p180[1] * p180[1] + p180[2] * p180[2]).sqrt();
        assert!(r180 < 1e-6);
    }

    #[test]
    fn signed_viewport_bbox_clamping() {
        assert_eq!(
            clamp_triangle_bbox_signed([-120.0, -40.0, -5.2], [10.0, 20.0, 30.0], 512, 512),
            None
        );
        assert_eq!(
            clamp_triangle_bbox_signed([-15.4, 12.2, 4.0], [-8.1, 20.0, 520.0], 512, 512),
            Some((0, 0, 13, 511))
        );
    }

    #[test]
    fn dorsal_lame_compensation_matches_spec() {
        assert!((dorsal_lame_compensation_deg(-6.0) - 6.3).abs() < 1e-5);
        assert_eq!(dorsal_lame_compensation_deg(4.0), 0.0);
    }
}
