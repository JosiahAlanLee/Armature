//! Geometry-driven recessed panels, pocketed inlays, and architectural relief motifs (`W3-G4`).

use crate::shell::{profile_offset_shell, ShellGridSpec};
use crate::sweep::{path_pointed_arch, profile_beveled_rect, sweep_capped, sweep_closed_loop};
use crate::vec::{add, finite3, scale};
use armature_core::{Mesh, Vec3};

pub const MIN_RECESS_CLEARANCE: f32 = 0.04;

/// Validated physical depth and clearance budget (in map units) for a recessed panel assembly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecessClearancePolicy {
    pub recess_depth: f32,
    pub inlay_thickness: f32,
    pub back_clearance: f32,
    pub floor_thickness: f32,
    pub lateral_uv_margin: f32,
}

impl RecessClearancePolicy {
    pub fn validate(&self) -> Result<f32, String> {
        for v in [
            self.recess_depth,
            self.inlay_thickness,
            self.back_clearance,
            self.floor_thickness,
            self.lateral_uv_margin,
        ] {
            if !v.is_finite() {
                return Err("non-finite recess clearance parameter".into());
            }
        }
        if self.recess_depth < MIN_RECESS_CLEARANCE {
            return Err("recess_depth must be >= MIN_RECESS_CLEARANCE".into());
        }
        if self.inlay_thickness < MIN_RECESS_CLEARANCE
            || self.floor_thickness < MIN_RECESS_CLEARANCE
        {
            return Err("inlay and floor thicknesses must be >= MIN_RECESS_CLEARANCE".into());
        }
        if self.back_clearance < MIN_RECESS_CLEARANCE {
            return Err(
                "back_clearance must be >= MIN_RECESS_CLEARANCE to prevent pokethrough".into(),
            );
        }
        if !(0.005..=0.40).contains(&self.lateral_uv_margin) {
            return Err("lateral_uv_margin must be in [0.005, 0.40]".into());
        }
        Ok(self.recess_depth + self.inlay_thickness + self.back_clearance + self.floor_thickness)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecessedPanelMeshes {
    pub outer_frame: Mesh,
    pub pocket_floor: Mesh,
    pub inset_inlay: Mesh,
}

pub fn build_profile_recessed_panel(
    spec: ShellGridSpec,
    cut_i: (usize, usize),
    cut_j: (usize, usize),
    inlay_subdivs: (usize, usize),
    policy: RecessClearancePolicy,
    surface: impl Fn(f32, f32, f32) -> Vec3,
) -> Result<RecessedPanelMeshes, String> {
    let total_wall = policy.validate()?;
    spec.validate()?;
    if cut_i.0 == 0
        || cut_i.1 >= spec.nu
        || cut_i.0 >= cut_i.1
        || cut_j.0 == 0
        || cut_j.1 >= spec.nv
        || cut_j.0 >= cut_j.1
    {
        return Err("recess cutout cell range must lie strictly inside (1..nu) × (1..nv)".into());
    }

    let outer_frame = profile_offset_shell(
        spec,
        &surface,
        |_, _| total_wall,
        |i, j| !(i >= cut_i.0 && i < cut_i.1 && j >= cut_j.0 && j < cut_j.1),
    )?;

    let u0 = (cut_i.0 as f32) / (spec.nu as f32);
    let u1 = (cut_i.1 as f32) / (spec.nu as f32);
    let v0 = (cut_j.0 as f32) / (spec.nv as f32);
    let v1 = (cut_j.1 as f32) / (spec.nv as f32);

    let floor_top = -(policy.recess_depth + policy.inlay_thickness + policy.back_clearance);
    let du_lap = 0.5 / (spec.nu as f32);
    let dv_lap = 0.5 / (spec.nv as f32);
    let fu0 = (u0 - du_lap).max(0.0);
    let fu1 = (u1 + du_lap).min(1.0);
    let fv0 = (v0 - dv_lap).max(0.0);
    let fv1 = (v1 + dv_lap).min(1.0);

    let sub_spec = ShellGridSpec {
        nu: inlay_subdivs.0,
        nv: inlay_subdivs.1,
        periodic_u: false,
    };

    let pocket_floor = profile_offset_shell(
        sub_spec,
        |su, sv, off| {
            let u = fu0 + (fu1 - fu0) * su;
            let v = fv0 + (fv1 - fv0) * sv;
            surface(u, v, floor_top + off)
        },
        |_, _| policy.floor_thickness,
        |_, _| true,
    )?;

    let mu = (u1 - u0) * policy.lateral_uv_margin;
    let mv = (v1 - v0) * policy.lateral_uv_margin;
    let iu0 = u0 + mu;
    let iu1 = u1 - mu;
    let iv0 = v0 + mv;
    let iv1 = v1 - mv;

    let inset_inlay = profile_offset_shell(
        sub_spec,
        |su, sv, off| {
            let u = iu0 + (iu1 - iu0) * su;
            let v = iv0 + (iv1 - iv0) * sv;
            surface(u, v, -policy.recess_depth + off)
        },
        |_, _| policy.inlay_thickness,
        |_, _| true,
    )?;

    Ok(RecessedPanelMeshes {
        outer_frame,
        pocket_floor,
        inset_inlay,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointedArchMotif {
    pub panel: RecessedPanelMeshes,
    pub arch_molding: Mesh,
}

#[allow(clippy::too_many_arguments)]
pub fn build_pointed_arch_recess_motif(
    origin: Vec3,
    right_axis: Vec3,
    up_axis: Vec3,
    outward_normal: Vec3,
    outer_half_width: f32,
    outer_height: f32,
    arch_half_span: f32,
    arch_spring_z: f32,
    arch_apex_z: f32,
    policy: RecessClearancePolicy,
    master: bool,
) -> Result<PointedArchMotif, String> {
    if !finite3(origin)
        || arch_half_span <= 0.2
        || outer_half_width <= arch_half_span * 1.15
        || arch_apex_z <= arch_spring_z + 0.3
        || outer_height <= arch_apex_z * 1.10
    {
        return Err("invalid pointed-arch motif dimensions".into());
    }
    let (nu, nv) = if master { (24, 16) } else { (12, 8) };
    let i0 = nu / 4;
    let i1 = nu - i0;
    let j0 = nv / 8 + 1;
    let j1 = nv - (nv / 4).max(1);

    let v_top_cut = (j1 as f32) / (nv as f32);
    let v_bot_cut = (j0 as f32) / (nv as f32);

    let surface = |u: f32, v: f32, signed_offset: f32| -> Vec3 {
        let rx = (2.0 * u - 1.0) * outer_half_width;
        let ax: f32 = (rx / arch_half_span).clamp(-1.0, 1.0).abs();
        let arch_crown = arch_spring_z
            + (arch_apex_z - arch_spring_z) * (1.0f32 - ax.powf(1.15)).max(0.0).powf(0.82);
        let base_z = outer_height * v_bot_cut * 0.6;
        let uz = if v <= v_bot_cut {
            (v / v_bot_cut) * base_z
        } else if v <= v_top_cut {
            let s = (v - v_bot_cut) / (v_top_cut - v_bot_cut);
            base_z + s * (arch_crown - base_z)
        } else {
            let s = (v - v_top_cut) / (1.0 - v_top_cut);
            arch_crown + s * (outer_height - arch_crown)
        };
        add(
            origin,
            add(
                add(scale(right_axis, rx), scale(up_axis, uz)),
                scale(outward_normal, signed_offset),
            ),
        )
    };

    let panel = build_profile_recessed_panel(
        ShellGridSpec {
            nu,
            nv,
            periodic_u: false,
        },
        (i0, i1),
        (j0, j1),
        if master { (16, 12) } else { (8, 6) },
        policy,
        surface,
    )?;

    let m_prof = profile_beveled_rect(0.42, 0.36, 0.08)?;
    let base_z = outer_height * v_bot_cut * 0.6;
    let arch_base = add(
        origin,
        add(scale(up_axis, base_z), scale(outward_normal, 0.14)),
    );
    let arch_path = path_pointed_arch(
        arch_base,
        right_axis,
        up_axis,
        arch_half_span + 0.24,
        (arch_spring_z - base_z).max(0.2),
        arch_apex_z - base_z + 0.28,
        if master { 12 } else { 6 },
    )?;
    let arch_molding = sweep_capped(&arch_path, &m_prof, outward_normal, 0.0)?;

    Ok(PointedArchMotif {
        panel,
        arch_molding,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_stepped_border_molding(
    center: Vec3,
    right_axis: Vec3,
    up_axis: Vec3,
    outward_normal: Vec3,
    half_width: f32,
    half_height: f32,
    corner_radius: f32,
    master: bool,
) -> Result<(Mesh, Mesh), String> {
    if !finite3(center)
        || half_width <= 0.5
        || half_height <= 0.5
        || corner_radius <= 0.1
        || corner_radius >= half_width.min(half_height) * 0.9
    {
        return Err("invalid stepped border molding dimensions".into());
    }
    let c_segs = if master { 6 } else { 3 };
    let build_loop = |hw: f32, hh: f32, r: f32, z_off: f32| -> Vec<Vec3> {
        let corners = [
            (hw - r, -hh + r, -0.5 * std::f32::consts::PI),
            (hw - r, hh - r, 0.0),
            (-hw + r, hh - r, 0.5 * std::f32::consts::PI),
            (-hw + r, -hh + r, std::f32::consts::PI),
        ];
        let mut pts = Vec::with_capacity(4 * (c_segs + 1));
        for &(cx, cy, a0) in &corners {
            for s in 0..=c_segs {
                let a = a0 + (0.5 * std::f32::consts::PI) * (s as f32 / c_segs as f32);
                let x = cx + r * a.cos();
                let y = cy + r * a.sin();
                pts.push(add(
                    center,
                    add(
                        add(scale(right_axis, x), scale(up_axis, y)),
                        scale(outward_normal, z_off),
                    ),
                ));
            }
        }
        pts
    };

    let outer_prof = profile_beveled_rect(0.56, 0.28, 0.06)?;
    let inner_prof = profile_beveled_rect(0.32, 0.44, 0.07)?;
    let outer_ring = sweep_closed_loop(
        &build_loop(half_width, half_height, corner_radius, 0.12),
        &outer_prof,
        outward_normal,
        0.0,
    )?;
    let inner_ring = sweep_closed_loop(
        &build_loop(
            half_width - 0.18,
            half_height - 0.18,
            (corner_radius - 0.12).max(0.12),
            0.22,
        ),
        &inner_prof,
        outward_normal,
        0.0,
    )?;
    Ok((outer_ring, inner_ring))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::validate_closed_solid;

    #[test]
    fn recessed_panel_motifs_enforce_true_cutout_depth_and_zero_pokethrough() {
        let policy = RecessClearancePolicy {
            recess_depth: 0.40,
            inlay_thickness: 0.50,
            back_clearance: 0.15,
            floor_thickness: 0.45,
            lateral_uv_margin: 0.08,
        };
        let motif = build_pointed_arch_recess_motif(
            [0.0, 0.0, 80.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            5.0,
            10.0,
            3.0,
            4.5,
            8.0,
            policy,
            false,
        )
        .unwrap();

        let r_frame = validate_closed_solid(&motif.panel.outer_frame, 50_000, 100_000).unwrap();
        let r_floor = validate_closed_solid(&motif.panel.pocket_floor, 50_000, 100_000).unwrap();
        let r_inlay = validate_closed_solid(&motif.panel.inset_inlay, 50_000, 100_000).unwrap();
        let r_mold = validate_closed_solid(&motif.arch_molding, 50_000, 100_000).unwrap();

        assert!((r_frame.bounds_max[0] - 0.0).abs() < 1e-5);
        assert!((r_inlay.bounds_max[0] - (-0.40)).abs() < 1e-5);
        assert!((r_inlay.bounds_min[0] - (-0.90)).abs() < 1e-5);
        assert!((r_floor.bounds_max[0] - (-1.05)).abs() < 1e-5);
        assert!(r_inlay.bounds_min[0] > r_floor.bounds_max[0] + 0.14);
        assert!(r_mold.bounds_max[0] > 0.25);

        let center_ray_hits_outer_frame = motif.panel.outer_frame.triangles.iter().any(|t| {
            let [a, b, c] = t.map(|idx| motif.panel.outer_frame.positions[idx as usize]);
            let max_x = a[0].max(b[0]).max(c[0]);
            let min_y = a[1].min(b[1]).min(c[1]);
            let max_y = a[1].max(b[1]).max(c[1]);
            let min_z = a[2].min(b[2]).min(c[2]);
            let max_z = a[2].max(b[2]).max(c[2]);
            max_x > -0.1 && min_y <= 0.0 && max_y >= 0.0 && min_z <= 83.5 && max_z >= 83.5
        });
        assert!(
            !center_ray_hits_outer_frame,
            "outer_frame must be cut open over the recessed cavity!"
        );

        let (outer_b, inner_b) = build_stepped_border_molding(
            [0.0, 0.0, 85.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            4.0,
            5.0,
            0.8,
            false,
        )
        .unwrap();
        validate_closed_solid(&outer_b, 50_000, 100_000).unwrap();
        validate_closed_solid(&inner_b, 50_000, 100_000).unwrap();
    }
}
