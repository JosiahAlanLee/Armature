//! Armored Djinn Helmet + Gorget + Interior ShaderProxy fixture (`W3-G6`).
//!
//! Design notes (new procedural design built from `docs/wave3-geometry-brief.md`, not matched to an external reference image):
//! - World coordinates: `+X` forward, `+Y` left, `+Z` up, map units (`32 units/m`), seated directly
//!   above `cuirass` (`z ~ 48.69..75.38 u`) within the `96 u` full-body height envelope (`z_max <= 95.85 u`,
//!   combined width `<= 22.2 u <= 24 u`, combined depth `<= 19.6 u <= 22 u`).
//! - Hollow Timurid/ogival dome (`helmet_dome_shell`) uses `profile_offset_shell` (`periodic_u = true`)
//!   with spatially varying wall thickness (`1.05 u` at portal/base -> `0.82 u` near crown) and an
//!   explicit parameter-domain pointed-lancet facial cutout (`z = 79.45..88.55` on `+X`) exposing real
//!   concave interior bronze walls (no face, no eyes, no black filler plate).
//! - True geometric recesses (`build_profile_recessed_panel`) cut open backing windows with dedicated
//!   non-coplanar pocket floors (`back_clearance = 0.12 u`) for the turquoise-ceramic brow lancet,
//!   lateral temple panels, front gorget emblem, deep-cobalt cheek jambs, and dorsal gorget plate.
//! - Separate `attachment = "neck"` gorget assembly (`z = 73.65..78.95 u`) maintains a `0.50 u`
//!   articulation gap below the `attachment = "head"` helmet rim (`z = 79.45 u`) and `>= 0.45 u`
//!   clearance outside `cuirass` in rest pose and across `±25°` yaw / `±8°` pitch around `head_pivot`.

use crate::loft::{loft_hollow_solid, loft_solid, Section3D};
use crate::recess::{build_profile_recessed_panel, RecessClearancePolicy};
use crate::shell::{profile_offset_shell, ShellGridSpec};
use crate::socket::Socket;
use crate::sweep::{
    path_elliptical_rib, profile_beveled_rect, profile_pointed_crest, profile_rounded_rect,
    sweep_capped, sweep_capped_tapered, sweep_closed_loop,
};
use armature_core::{Material, Mesh, Part, Role, Scene, Vec3};
use std::f32::consts::{PI, TAU};

/// Smooth `C^2` Timurid ogival dome radial profile `(rx_depth, ry_width)` for `z in [79.45, 94.90]`.
pub fn helmet_dome_radii(z: f32) -> (f32, f32) {
    let u = ((z - 79.45) / (94.90 - 79.45)).clamp(0.0, 1.0);
    // Gentle entasis swell from base (u=0) to temple equator (u=0.28), then unbroken ogival taper to crown ring (u=1):
    let swell = (PI * (u / 0.56).min(1.0)).sin();
    let taper = if u <= 0.28 {
        0.0
    } else {
        ((u - 0.28) / 0.72).powf(1.62)
    };
    let rx = (6.95 + 1.02 * swell) * (1.0 - taper) + 1.32 * taper;
    let ry = (6.65 + 0.98 * swell) * (1.0 - taper) + 1.32 * taper;
    (rx, ry)
}

fn dome_point(a: f32, z: f32, radial_offset: f32) -> Vec3 {
    let (rx, ry) = helmet_dome_radii(z);
    // Subtle forward ogival brow projection (+0.35 u on +X around mid-dome):
    let brow_shift = 0.32 * ((z - 79.45) / 15.45 * PI).sin().max(0.0);
    let dx = (rx + radial_offset).max(0.25);
    let dy = (ry + radial_offset).max(0.25);
    [brow_shift + dx * a.cos(), dy * a.sin(), z]
}

fn regular_ellipse_ring(rx: f32, ry: f32, n: usize) -> Vec<[f32; 2]> {
    crate::sweep::ellipse_ring_points(rx, ry, n)
}

/// Parametric outer surface of the flared gorget skirt (`z in [73.65, 76.95]`), contoured to clear
/// Cuirass 01's clavicle peaks (`75.38 u`) and center keels (`74.60 u`) with `>= 0.55 u` margin.
fn gorget_skirt_point(a: f32, z: f32, radial_offset: f32) -> Vec3 {
    // s = 0 at bottom rim (z ~ 73.85), s = 1 at throat junction (z ~ 77.35)
    let t = ((z - 73.85) / (77.35 - 73.85)).clamp(0.0, 1.0);
    // Concave-downward flare `(1 - t^1.5)` keeps wide radial clearance over cuirass clavicle peak (z=75.38, rx=5.68, ry=9.38)
    // while staying strictly inside combined width <= 24 u and depth <= 22 u!
    let s = t.powf(1.45);
    let rx = 8.95 + s * (6.35 - 8.95) + radial_offset;
    let ry = 11.15 + s * (6.85 - 11.15) + radial_offset;
    [rx * a.cos(), ry * a.sin(), z]
}

/// Construct the Wave 3 Armored Djinn `helmet` scene (hollow helmet + gorget + interior `Role::ShaderProxy`).
pub fn helmet(master: bool) -> Result<Scene, String> {
    let materials = vec![
        Material {
            name: "bronze".into(),
            base_color: [0.36, 0.19, 0.08, 1.0],
            emissive: [0.0; 3],
            metallic: 0.82,
            roughness: 0.42,
        },
        Material {
            name: "ceramic".into(),
            base_color: [0.04, 0.27, 0.28, 1.0],
            emissive: [0.0; 3],
            metallic: 0.14,
            roughness: 0.30,
        },
        Material {
            name: "cobalt".into(),
            base_color: [0.025, 0.045, 0.13, 1.0],
            emissive: [0.0; 3],
            metallic: 0.12,
            roughness: 0.34,
        },
        Material {
            name: "void_proxy".into(),
            base_color: [0.08, 0.55, 0.62, 0.35],
            emissive: [0.0; 3],
            metallic: 0.0,
            roughness: 0.85,
        },
    ];

    let mut parts: Vec<Part> = Vec::with_capacity(34);
    let mut add_surface = |name: &str, mesh: Mesh, material: usize, attachment: &str| {
        parts.push(Part {
            name: name.into(),
            material,
            face_materials: Vec::new(),
            role: Role::Surface,
            attachment: Some(attachment.into()),
            mesh,
        });
    };

    // -------------------------------------------------------------------------
    // 1. Hollow Cranial Vault Shell (`helmet_dome_shell`) with open pointed-arch portal
    // -------------------------------------------------------------------------
    // Choose `nu` divisible by 16 so portal columns `[0..p_cols)` and `[nu - p_cols..nu)` align
    // identically in azimuth (`±0.125 * TAU = ±45°`? Let's use `nu = 40` game / `120` master,
    // with `p_half = nu / 10` => exact `±0.10 * TAU = ±36° = ±0.6283 rad` in BOTH game and master!).
    let (dome_nu, dome_nv, p_half, j_portal) = if master {
        (120usize, 36usize, 12usize, 18usize)
    } else {
        (40usize, 12usize, 4usize, 6usize)
    };
    let portal_half_a = TAU * (p_half as f32) / (dome_nu as f32); // exact 0.6283185 rad in both!
    let v_portal = (j_portal as f32) / (dome_nv as f32); // exact 0.50 in both!

    let dome_z_base = 79.45f32;
    let dome_z_top = 94.90f32;

    // Smooth latitude warp so `v == v_portal` traces the exact pointed lancet arch over `|a| <= portal_half_a`
    // (`z = 83.60` at jamb shoulders `|a| = portal_half_a`, rising to a pointed arch apex `z = 88.55` at `a = 0`)
    // and relaxes smoothly to `z = 85.20` around the sides/back!
    let portal_arch_z = |a_signed: f32| -> f32 {
        let abs_a = a_signed.abs();
        if abs_a <= portal_half_a {
            let norm = (abs_a / portal_half_a).clamp(0.0, 1.0);
            83.60 + 4.95 * (1.0 - norm.powf(1.12)).max(0.0).powf(0.82)
        } else {
            let blend = ((abs_a - portal_half_a) / (PI - portal_half_a)).clamp(0.0, 1.0);
            let s = blend * blend * (3.0 - 2.0 * blend);
            83.60 + s * (85.60 - 83.60)
        }
    };

    let dome_shell = profile_offset_shell(
        ShellGridSpec {
            nu: dome_nu,
            nv: dome_nv,
            periodic_u: true,
        },
        |u, v, signed_off| {
            let a = if u <= 0.5 { TAU * u } else { TAU * (u - 1.0) };
            let z_mid = portal_arch_z(a);
            let z = if v <= v_portal {
                dome_z_base + (v / v_portal) * (z_mid - dome_z_base)
            } else {
                z_mid + ((v - v_portal) / (1.0 - v_portal)) * (dome_z_top - z_mid)
            };
            dome_point(a, z, signed_off)
        },
        |_, v| 1.05 - 0.23 * v, // variable wall thickness: 1.05 u -> 0.82 u
        |i, j| {
            let in_front_portal_u = i < p_half || i >= (dome_nu - p_half);
            !(in_front_portal_u && j < j_portal)
        },
    )?;
    add_surface("helmet_dome_shell", dome_shell, 0, "head");

    // Crown cupola finial sealing the top oculus (`z = 94.35..95.62 <= 96.0`) via generalized solid loft:
    let crown_ring_n = if master { 24 } else { 12 };
    let crown_sections = vec![
        Section3D::new(
            [0.05, 0.0, 94.35],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(2.35, 2.25, crown_ring_n),
        )?,
        Section3D::new(
            [0.04, 0.0, 94.95],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(1.65, 1.60, crown_ring_n),
        )?,
        Section3D::new(
            [0.02, 0.0, 95.38],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(0.92, 0.90, crown_ring_n),
        )?,
        Section3D::new(
            [0.0, 0.0, 95.62],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(0.32, 0.32, crown_ring_n),
        )?,
    ];
    let crown_finial = loft_solid(&crown_sections, if master { 2 } else { 1 })?;
    add_surface("crown_cupola_finial", crown_finial, 0, "head");

    // -------------------------------------------------------------------------
    // 2. Recessed Facemask Cheek Guards (`cobalt` inlays) & Temple Panels (`ceramic` inlays)
    // -------------------------------------------------------------------------
    let cheek_policy = RecessClearancePolicy {
        recess_depth: 0.30,
        inlay_thickness: 0.28,
        back_clearance: 0.10,
        floor_thickness: 0.26,
        lateral_uv_margin: 0.10,
    };
    let (p_nu, p_nv) = if master { (20, 16) } else { (8, 8) };
    let (in_nu, in_nv) = if master { (14, 10) } else { (5, 5) };

    for (side, sign) in [("L", 1.0f32), ("R", -1.0f32)] {
        // Cheek guard panel flanking the open lancet portal (`|a| in [0.66, 1.30]`, `z in [79.35, 85.80]`),
        // layered +0.62 u proud of the cranial shell so its 0.94 u pocketed assembly sits cleanly on the cheek!
        let a_c0 = sign * 0.66;
        let a_c1 = sign * 1.30;
        let cheek = build_profile_recessed_panel(
            ShellGridSpec {
                nu: p_nu,
                nv: p_nv,
                periodic_u: false,
            },
            (p_nu / 4, p_nu - p_nu / 4),
            (p_nv / 4, p_nv - p_nv / 4),
            (in_nu, in_nv),
            cheek_policy,
            |u, v, off| {
                let a = a_c0 + (a_c1 - a_c0) * u;
                let z_bot = 79.35 + 0.35 * u;
                let z_top = 85.75 - 0.85 * u;
                let z = z_bot + (z_top - z_bot) * v;
                dome_point(a, z, 0.72 + off)
            },
        )?;
        add_surface(
            &format!("facemask_cheek_frame_{side}"),
            cheek.outer_frame,
            0,
            "head",
        );
        add_surface(
            &format!("facemask_cheek_floor_{side}"),
            cheek.pocket_floor,
            0,
            "head",
        );
        add_surface(
            &format!("facemask_cheek_inlay_{side}"),
            cheek.inset_inlay,
            2,
            "head",
        );

        // Lateral temple turquoise-ceramic recessed panel (`|a| in [1.38, 2.24]`, `z in [83.40, 90.80]`):
        let a_t0 = sign * 1.38;
        let a_t1 = sign * 2.24;
        let temple = build_profile_recessed_panel(
            ShellGridSpec {
                nu: p_nu,
                nv: p_nv,
                periodic_u: false,
            },
            (p_nu / 4, p_nu - p_nu / 4),
            (p_nv / 4, p_nv - p_nv / 4),
            (in_nu, in_nv),
            cheek_policy,
            |u, v, off| {
                let a = a_t0 + (a_t1 - a_t0) * u;
                let z_bot = 83.40 + 0.40 * (PI * u).sin();
                let z_top = 90.85 - 0.55 * (u - 0.5).abs();
                let z = z_bot + (z_top - z_bot) * v;
                dome_point(a, z, 0.68 + off)
            },
        )?;
        add_surface(
            &format!("temple_recess_frame_{side}"),
            temple.outer_frame,
            0,
            "head",
        );
        add_surface(
            &format!("temple_recess_floor_{side}"),
            temple.pocket_floor,
            0,
            "head",
        );
        add_surface(
            &format!("temple_ceramic_inlay_{side}"),
            temple.inset_inlay,
            1,
            "head",
        );
    }

    // -------------------------------------------------------------------------
    // 3. Recessed Pointed-Arch Brow Tympanum (`ceramic` inlay) & Sagittal Medial Crest
    // -------------------------------------------------------------------------
    let brow_policy = RecessClearancePolicy {
        recess_depth: 0.34,
        inlay_thickness: 0.30,
        back_clearance: 0.12,
        floor_thickness: 0.28,
        lateral_uv_margin: 0.09,
    };
    let (b_nu, b_nv) = if master { (24, 16) } else { (8, 8) };
    let jb1 = b_nv - b_nv / 4;
    let v_btop = (jb1 as f32) / (b_nv as f32);
    let v_bbot = ((b_nv / 4) as f32) / (b_nv as f32);

    let brow = build_profile_recessed_panel(
        ShellGridSpec {
            nu: b_nu,
            nv: b_nv,
            periodic_u: false,
        },
        (b_nu / 4, b_nu - b_nu / 4),
        (b_nv / 4, jb1),
        (in_nu, in_nv),
        brow_policy,
        |u, v, off| {
            let a = -0.50 + 1.00 * u;
            let arch_norm: f32 = (a.abs() / 0.25).clamp(0.0, 1.0);
            let z_cut_top = 91.60 + 1.25 * (1.0f32 - arch_norm.powf(1.15)).max(0.0).powf(0.85);
            let z_low = 88.75;
            let z_cut_bot = 89.35;
            let z_high = 93.55;
            let z = if v <= v_bbot {
                z_low + (v / v_bbot) * (z_cut_bot - z_low)
            } else if v <= v_btop {
                z_cut_bot + ((v - v_bbot) / (v_btop - v_bbot)) * (z_cut_top - z_cut_bot)
            } else {
                z_cut_top + ((v - v_btop) / (1.0 - v_btop)) * (z_high - z_cut_top)
            };
            dome_point(a, z, 0.78 + off)
        },
    )?;
    add_surface("brow_recess_frame", brow.outer_frame, 0, "head");
    add_surface("brow_recess_floor", brow.pocket_floor, 0, "head");
    add_surface("brow_ceramic_inlay", brow.inset_inlay, 1, "head");

    // Sagittal medial crest ridge sweeping from upper brow (`+X`, z=93.25) over crown (`z <= 95.85`) down occiput (`-X`, z=81.30):
    let crest_steps = if master { 40 } else { 16 };
    let mut crest_pts = Vec::with_capacity(crest_steps + 1);
    let mut crest_scales = Vec::with_capacity(crest_steps + 1);
    for i in 0..=crest_steps {
        let s = (i as f32) / (crest_steps as f32);
        let pt = if s <= 0.22 {
            // Front upper brow climb (`s in 0..0.22`): z from 93.25 -> 94.90 on +X
            let u = s / 0.22;
            let z = 93.25 + (94.90 - 93.25) * u;
            dome_point(0.0, z, 0.22)
        } else if s <= 0.42 {
            // Smooth arch across crown cupola (`s in 0.22..0.42`): x from front +1.86 over 0.0 to rear -1.54
            let u = (s - 0.22) / 0.20;
            let p0 = dome_point(0.0, 94.90, 0.22);
            let p1 = dome_point(PI, 94.90, 0.22);
            let x = p0[0] + (p1[0] - p0[0]) * u;
            let z = 94.90 + 0.56 * (PI * u).sin();
            [x, 0.0, z]
        } else {
            // Dorsal occipital spine (`s in 0.42..1.0`): z from 94.90 -> 81.30 on -X
            let u = (s - 0.42) / 0.58;
            let z = 94.90 - (94.90 - 81.30) * u;
            dome_point(PI, z, 0.24)
        };
        crest_pts.push(pt);
        let taper = 0.72 + 0.42 * (PI * s).sin();
        crest_scales.push([taper, taper]);
    }
    let crest_prof = profile_pointed_crest(0.74, 0.30, 0.20, 0.38)?;
    let medial_crest = sweep_capped_tapered(
        &crest_pts,
        &crest_prof,
        Some(&crest_scales),
        [0.0, 1.0, 0.0],
        -0.5 * PI,
    )?;
    add_surface("helmet_medial_crest", medial_crest, 0, "head");

    // -------------------------------------------------------------------------
    // 4. Swept Architectural Moldings (`portal_arch_molding`, `brow_cornice_molding_L/R`)
    // -------------------------------------------------------------------------
    let arch_segs = if master { 16 } else { 7 };
    let mut portal_molding_pts = Vec::with_capacity(2 * arch_segs + 3);
    // Left jamb base -> left shoulder -> pointed arch apex -> right shoulder -> right jamb base,
    // wrapped directly onto `dome_point(a, z, +0.36)`!
    let a_jamb = portal_half_a + 0.035;
    portal_molding_pts.push(dome_point(-a_jamb, 79.55, 0.36));
    for k in 0..arch_segs {
        let t = (k as f32) / (arch_segs as f32);
        let a = -a_jamb * (1.0 - t.powf(1.18));
        if a < -0.02 {
            let z = portal_arch_z(a) + 0.22;
            portal_molding_pts.push(dome_point(a, z, 0.42));
        }
    }
    portal_molding_pts.push(dome_point(0.0, portal_arch_z(0.0) + 0.28, 0.46));
    for k in 1..=arch_segs {
        let t = 1.0 - (k as f32) / (arch_segs as f32);
        let a = a_jamb * (1.0 - t.powf(1.18));
        if a > 0.02 {
            let z = portal_arch_z(a) + 0.22;
            portal_molding_pts.push(dome_point(a, z, 0.42));
        }
    }
    portal_molding_pts.push(dome_point(a_jamb, 79.55, 0.36));

    let portal_prof = profile_beveled_rect(0.46, 0.42, 0.09)?;
    let portal_molding = sweep_capped(&portal_molding_pts, &portal_prof, [1.0, 0.0, 0.0], 0.0)?;
    add_surface("portal_arch_molding", portal_molding, 0, "head");

    let cornice_prof = if master {
        profile_rounded_rect(0.44, 0.38, 0.10, 4)?
    } else {
        profile_beveled_rect(0.44, 0.38, 0.09)?
    };
    let cornice_segs = if master { 28 } else { 10 };
    for (side, sign) in [("L", 1.0f32), ("R", -1.0f32)] {
        let mut c_pts = Vec::with_capacity(cornice_segs + 1);
        for i in 0..=cornice_segs {
            let u = (i as f32) / (cornice_segs as f32);
            let a = sign * (0.58 + (PI - 0.66) * u);
            let z = 83.20 - 1.35 * u + 0.55 * (PI * u).sin();
            c_pts.push(dome_point(a, z, 0.46));
        }
        let cornice = sweep_capped(&c_pts, &cornice_prof, [0.0, 0.0, 1.0], 0.0)?;
        add_surface(&format!("brow_cornice_molding_{side}"), cornice, 0, "head");
    }

    // -------------------------------------------------------------------------
    // 5. Articulated Rear Neck Protection (`neck_guard_upper`, `neck_guard_lower`)
    // -------------------------------------------------------------------------
    let (ng_nu, ng_nv) = if master { (36, 8) } else { (14, 3) };
    for (idx, (name, z0, z1, rad_flare)) in [
        ("neck_guard_upper", 78.75f32, 80.55f32, 0.85f32),
        ("neck_guard_lower", 77.45f32, 79.20f32, 1.55f32),
    ]
    .into_iter()
    .enumerate()
    {
        let a_span = 1.12 - (idx as f32) * 0.06;
        let lame = profile_offset_shell(
            ShellGridSpec {
                nu: ng_nu,
                nv: ng_nv,
                periodic_u: false,
            },
            |u, v, off| {
                let a = (PI - a_span) + 2.0 * a_span * u;
                let arch_drop = 0.45 * (PI * u).sin();
                let z = (z0 - arch_drop) + ((z1 - z0) + 0.25 * arch_drop) * v;
                // Flared outward toward bottom (`1 - v`) so lames shingle cleanly outside the gorget throat!
                let flare = rad_flare + 0.48 * (1.0 - v);
                dome_point(a, 79.45, flare + off)
                    .into_iter()
                    .enumerate()
                    .fold([0.0; 3], |mut acc, (k, val)| {
                        acc[k] = if k == 2 { z } else { val };
                        acc
                    })
            },
            |_, _| 0.52,
            |_, _| true,
        )?;
        add_surface(name, lame, 0, "head");
    }

    // -------------------------------------------------------------------------
    // 6. Layered Overlapping Gorget Assembly (`attachment = "neck"`)
    // -------------------------------------------------------------------------
    // 6a. Hollow annular throat collar (`z = 75.85..78.90`, `0.55 u` below `helmet_dome_shell` `79.45`)
    let collar_ring_n = if master { 48 } else { 20 };
    let collar_outer = vec![
        Section3D::new(
            [0.0, 0.0, 75.85],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(6.45, 6.95, collar_ring_n),
        )?,
        Section3D::new(
            [0.05, 0.0, 77.40],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(6.18, 6.62, collar_ring_n),
        )?,
        Section3D::new(
            [0.08, 0.0, 78.30],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(6.05, 6.42, collar_ring_n),
        )?,
    ];
    let collar_inner = vec![
        Section3D::new(
            [0.0, 0.0, 75.85],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(5.45, 5.95, collar_ring_n),
        )?,
        Section3D::new(
            [0.05, 0.0, 77.40],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(5.22, 5.66, collar_ring_n),
        )?,
        Section3D::new(
            [0.08, 0.0, 78.30],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(5.12, 5.50, collar_ring_n),
        )?,
    ];
    let throat_collar =
        loft_hollow_solid(&collar_outer, &collar_inner, if master { 3 } else { 1 })?;
    add_surface("gorget_throat_collar", throat_collar, 0, "neck");

    // 360-degree beveled top rim molding around the gorget throat collar (`z = 78.78`):
    let collar_loop_n = if master { 48 } else { 20 };
    let collar_loop: Vec<Vec3> = (0..collar_loop_n)
        .map(|i| {
            let a = TAU * (i as f32) / (collar_loop_n as f32);
            [0.08 + 6.18 * a.cos(), 6.55 * a.sin(), 78.16]
        })
        .collect();
    let collar_rim_prof = profile_beveled_rect(0.42, 0.36, 0.08)?;
    let collar_molding = sweep_closed_loop(&collar_loop, &collar_rim_prof, [0.0, 0.0, 1.0], 0.0)?;
    add_surface("gorget_collar_molding", collar_molding, 0, "neck");

    // 6b. Recessed front (`ceramic` ID 2) & back (`cobalt` ID 3) gorget plates (`z = 74.20..76.95`)
    let gorget_policy = RecessClearancePolicy {
        recess_depth: 0.28,
        inlay_thickness: 0.26,
        back_clearance: 0.10,
        floor_thickness: 0.26,
        lateral_uv_margin: 0.10,
    };
    let (g_nu, g_nv) = if master { (24, 12) } else { (8, 8) };
    for (region, base_a, inlay_mat, inlay_name) in [
        ("front", 0.0f32, 1usize, "gorget_front_inlay"),
        ("back", PI, 2usize, "gorget_back_inlay"),
    ] {
        let g_panel = build_profile_recessed_panel(
            ShellGridSpec {
                nu: g_nu,
                nv: g_nv,
                periodic_u: false,
            },
            (g_nu / 4, g_nu - g_nu / 4),
            (g_nv / 4, g_nv - g_nv / 4),
            if master { (14, 8) } else { (5, 4) },
            gorget_policy,
            |u, v, off| {
                let a = base_a + (-0.78 + 1.56 * u);
                let z_bot = 75.05 + 0.55 * (PI * u).sin();
                let z_top = 77.30;
                let z = z_bot + (z_top - z_bot) * v;
                gorget_skirt_point(a, z, 0.58 + off)
            },
        )?;
        add_surface(
            &format!("gorget_{region}_frame"),
            g_panel.outer_frame,
            0,
            "neck",
        );
        add_surface(
            &format!("gorget_{region}_floor"),
            g_panel.pocket_floor,
            0,
            "neck",
        );
        add_surface(inlay_name, g_panel.inset_inlay, inlay_mat, "neck");
    }

    // 6c. Overlapping lateral gorget shoulder lames (`gorget_shoulder_lame_L/R`, `z = 73.90..77.05`)
    // plus swept lower gorget border ribs (`a in [±0.68, ±(PI - 0.68)]`, overlapping front/back
    // gorget frames `[±0.78]` by `0.10 rad` while clearing Cuirass 01's `75.38 u` clavicle peaks)!
    let (gs_nu, gs_nv) = if master { (28, 10) } else { (10, 4) };
    let g_rib_prof = profile_beveled_rect(0.40, 0.34, 0.08)?;
    for (side, sign) in [("L", 1.0f32), ("R", -1.0f32)] {
        let a0 = sign * 0.68;
        let a1 = sign * (PI - 0.68);
        let sh_lame = profile_offset_shell(
            ShellGridSpec {
                nu: gs_nu,
                nv: gs_nv,
                periodic_u: false,
            },
            |u, v, off| {
                let a = a0 + (a1 - a0) * u;
                // Starts at z=75.92 above cuirass clavicle peaks (75.38 u), then dips gracefully
                // into the lateral trapezius saddle (`z = 73.92` at `a = ±PI/2` where cuirass is ~70.1 u):
                let z_bot = 75.92 - 2.00 * (PI * u).sin();
                let z_top = 77.15 - 0.25 * (PI * u).sin();
                let z = z_bot + (z_top - z_bot) * v;
                gorget_skirt_point(a, z, 0.24 + off)
            },
            |_, _| 0.68,
            |_, _| true,
        )?;
        add_surface(&format!("gorget_shoulder_lame_{side}"), sh_lame, 0, "neck");

        let rib_pts = path_elliptical_rib(
            sign * 0.70,
            sign * (PI - 0.70),
            8.95,
            11.15,
            if master { 20 } else { 8 },
            |u| 75.94 - 1.96 * (PI * u).sin(),
        )?;
        let sh_rib = sweep_capped(&rib_pts, &g_rib_prof, [0.0, 0.0, 1.0], 0.0)?;
        add_surface(&format!("gorget_rim_molding_{side}"), sh_rib, 0, "neck");
    }

    // -------------------------------------------------------------------------
    // 7. Interior Cavity Shader Proxy (`visor_void_proxy`, `Role::ShaderProxy`)
    // -------------------------------------------------------------------------
    // Nestled strictly inside the hollow cranial chamber (`z = 80.80..90.60`, >= 0.95 u clearance
    // from all inner bronze walls and recessed behind the open front portal threshold).
    let proxy_ring_n = if master { 24 } else { 12 };
    let proxy_sections = vec![
        Section3D::new(
            [0.35, 0.0, 80.85],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(2.85, 3.10, proxy_ring_n),
        )?,
        Section3D::new(
            [0.75, 0.0, 84.50],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(3.35, 3.45, proxy_ring_n),
        )?,
        Section3D::new(
            [0.55, 0.0, 88.10],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(2.75, 2.85, proxy_ring_n),
        )?,
        Section3D::new(
            [0.20, 0.0, 90.60],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            regular_ellipse_ring(1.35, 1.40, proxy_ring_n),
        )?,
    ];
    let void_proxy = loft_solid(&proxy_sections, if master { 2 } else { 1 })?;
    parts.push(Part {
        name: "visor_void_proxy".into(),
        material: 3,
        face_materials: Vec::new(),
        role: Role::ShaderProxy,
        attachment: Some("head".into()),
        mesh: void_proxy,
    });

    Ok(Scene { materials, parts })
}

/// Validated rest-space attachment sockets for the `helmet` fixture (`armature.sockets.v0.1`).
pub fn helmet_sockets() -> Vec<Socket> {
    vec![
        Socket {
            name: "neck_base".into(),
            attachment: "neck".into(),
            position: [0.0, 0.0, 74.50],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Gorget lower seating reference over upper cuirass collar.".into(),
        },
        Socket {
            name: "head_pivot".into(),
            attachment: "head".into(),
            position: [0.0, 0.0, 79.45],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description:
                "Cervical yaw/pitch clearance pivot between gorget throat collar and helmet base."
                    .into(),
        },
        Socket {
            name: "visor_cavity".into(),
            attachment: "head".into(),
            position: [0.65, 0.0, 85.20],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Interior cranial void anchor for external shader proxy experiments."
                .into(),
        },
        Socket {
            name: "crown_apex".into(),
            attachment: "head".into(),
            position: [0.0, 0.0, 95.62],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Top cupola finial reference socket within the 96-unit design envelope."
                .into(),
        },
    ]
}

/// Combined upper-body alignment scene (`cuirass` + `helmet`) in shared world coordinates
/// without modifying either standalone fixture (`cuirass` part names prefixed with `cuirass_`).
pub fn helmet_with_cuirass(master: bool) -> Result<Scene, String> {
    let c = crate::cuirass::cuirass(master)?;
    let h = helmet(master)?;
    let mut parts = Vec::with_capacity(c.parts.len() + h.parts.len());
    for mut p in c.parts {
        p.name = format!("cuirass_{}", p.name);
        parts.push(p);
    }
    parts.extend(h.parts);
    Ok(Scene {
        materials: h.materials, // materials 0..3 are a strict superset of cuirass materials 0..2!
        parts,
    })
}
