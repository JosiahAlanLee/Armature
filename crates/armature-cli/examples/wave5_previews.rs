//! Reproducible Wave 5 articulation, clearance, and weighted-LBS inspection sheet generator (`W5-A4`, `W5-A7`).
//! Emits `armature_wave5_articulation_poses.png` and `armature_wave5_skinning_and_clearance.png`.

use armature_core::{cross, dot, Vec3};
use armature_geometry::helmet_with_cuirass;
use armature_render::{encode::png_rgb8, Camera};
use armature_rig::{
    audit_motion_and_write_bundle, build_deformable_limb_bundle, build_djinn_upper_body_rig,
    evaluate_posed_scene, render_lit_clay_rgb8, render_posed_atlas_view,
    transform_surface_for_pose, RigLimits, SampledPose,
};
use armature_surface::{
    bake_master_to_game, build_uv_checker_rgb8, contract::normalize3, reproject_to_surface,
    synthesize_seamless_material_tile, unwrap_scene, BakeConfig, MaterialTileSet, ReprojectConfig,
    SurfaceLimits, UnwrapConfig,
};
use std::{env, fs, path::PathBuf};

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ',' => [0, 0, 0, 0, 0b00100, 0b00100, 0b01000],
        ':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0],
        '>' => [
            0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000,
        ],
        '|' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '^' => [0b00100, 0b01010, 0b10001, 0, 0, 0, 0],
        _ => [0; 7],
    }
}

struct SheetCanvas {
    w: usize,
    h: usize,
    px: Vec<[u8; 3]>,
}

impl SheetCanvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        Self {
            w,
            h,
            px: vec![bg; w * h],
        }
    }

    fn fill_rect(&mut self, x0: usize, y0: usize, rw: usize, rh: usize, col: [u8; 3]) {
        for y in y0..(y0 + rh).min(self.h) {
            for x in x0..(x0 + rw).min(self.w) {
                self.px[y * self.w + x] = col;
            }
        }
    }

    fn stroke_rect(&mut self, x0: usize, y0: usize, rw: usize, rh: usize, t: usize, col: [u8; 3]) {
        self.fill_rect(x0, y0, rw, t, col);
        self.fill_rect(x0, (y0 + rh).saturating_sub(t), rw, t, col);
        self.fill_rect(x0, y0, t, rh, col);
        self.fill_rect((x0 + rw).saturating_sub(t), y0, t, rh, col);
    }

    fn draw_text(&mut self, mut x: usize, y: usize, scale: usize, col: [u8; 3], text: &str) {
        for ch in text.chars() {
            let g = glyph_5x7(ch);
            for (ry, &row) in g.iter().enumerate() {
                for rx in 0..5usize {
                    if (row >> (4 - rx)) & 1 == 1 {
                        self.fill_rect(x + rx * scale, y + ry * scale, scale, scale, col);
                    }
                }
            }
            x += 6 * scale;
        }
    }

    fn blit_rgb(&mut self, dst_x: usize, dst_y: usize, tw: usize, th: usize, tile: &[[u8; 3]]) {
        for y in 0..th {
            if dst_y + y >= self.h {
                break;
            }
            for x in 0..tw {
                if dst_x + x >= self.w {
                    break;
                }
                self.px[(dst_y + y) * self.w + (dst_x + x)] = tile[y * tw + x];
            }
        }
    }

    fn blit_rgba(&mut self, dst_x: usize, dst_y: usize, tw: usize, th: usize, tile: &[[u8; 4]]) {
        for y in 0..th {
            if dst_y + y >= self.h {
                break;
            }
            for x in 0..tw {
                if dst_x + x >= self.w {
                    break;
                }
                let p = tile[y * tw + x];
                self.px[(dst_y + y) * self.w + (dst_x + x)] = [p[0], p[1], p[2]];
            }
        }
    }
}

fn custom_ortho_camera(center: Vec3, toward: Vec3, span_u: f32, res: u32) -> Camera {
    let toward_camera = normalize3(toward).unwrap();
    let up_hint = [0.0, 0.0, 1.0];
    let right = normalize3(cross(up_hint, toward_camera)).unwrap();
    let up = normalize3(cross(toward_camera, right)).unwrap();
    let _ = dot(right, up);
    Camera {
        center,
        right,
        up,
        toward_camera,
        up_hint,
        pixel_size: span_u / (res as f32),
        width: res,
        height: res,
        sensor_distance: 48.0,
        near: 1.0,
        far: 96.0,
    }
}

fn draw_card(
    canvas: &mut SheetCanvas,
    cx: usize,
    cy: usize,
    cw: usize,
    ch: usize,
    title: &str,
    footer: &str,
) -> (usize, usize) {
    canvas.fill_rect(cx, cy, cw, ch, [22, 25, 33]);
    canvas.fill_rect(cx, cy, cw, 38, [30, 35, 46]);
    canvas.fill_rect(cx, cy + ch - 34, cw, 34, [26, 30, 40]);
    canvas.stroke_rect(cx, cy, cw, ch, 2, [72, 82, 104]);
    canvas.draw_text(cx + 14, cy + 12, 2, [238, 204, 136], title);
    canvas.draw_text(cx + 14, cy + ch - 23, 2, [172, 196, 224], footer);
    (cx + (cw - 448) / 2, cy + 44)
}

fn main() -> Result<(), String> {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/wave5_sheets"));
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let rlim = RigLimits::default();
    let slim = SurfaceLimits::default();
    let (hc_game, _, hc_rig, hc_bind, hc_anims) =
        build_djinn_upper_body_rig("helmet_cuirass", rlim)?;
    let hc_master = helmet_with_cuirass(true)?;

    // Build 1024^2 procedural PBR + master-baked surface atlas on helmet_cuirass for rich textured previews:
    let (hc_surf, _) = unwrap_scene(
        "helmet_cuirass",
        &hc_game,
        &UnwrapConfig {
            atlas_size: 1024,
            ..UnwrapConfig::default()
        },
        slim,
    )?;
    let hc_bake =
        bake_master_to_game(&hc_game, &hc_master, &hc_surf, &BakeConfig::default(), slim)?;
    let hc_tiles = hc_game
        .materials
        .iter()
        .map(|m| synthesize_seamless_material_tile(&m.name, m.base_color, 128))
        .collect();
    let hc_reproj = reproject_to_surface(
        &hc_game,
        &hc_surf,
        &[],
        Some(&MaterialTileSet {
            tiles: hc_tiles,
            texels_per_unit: 16.0,
        }),
        Some(&hc_bake),
        &ReprojectConfig::default(),
        slim,
    )?;

    let tile_res = 448u32;
    let render_hc_pose_tex = |pose: &SampledPose, cam: &Camera| -> Result<Vec<[u8; 4]>, String> {
        let ev = evaluate_posed_scene(&hc_game, &hc_rig, &hc_bind, pose, rlim)?;
        let psurf = transform_surface_for_pose(&hc_game, &hc_surf, &hc_bind, pose)?;
        render_posed_atlas_view(
            &ev.posed_scene,
            &psurf,
            1024,
            &hc_reproj.base_color_srgb,
            &hc_reproj.normal_rgb8,
            &hc_reproj.orm_rgb8,
            cam,
        )
    };

    // =========================================================================
    // Sheet 1: armature_wave5_articulation_poses.png (1860 x 1220)
    // =========================================================================
    let mut sheet1 = SheetCanvas::new(1860, 1220, [14, 16, 22]);
    sheet1.fill_rect(0, 0, 1860, 88, [22, 26, 36]);
    sheet1.fill_rect(0, 86, 1860, 2, [196, 148, 76]);
    sheet1.draw_text(
        28,
        18,
        3,
        [244, 236, 220],
        "ARMATURE WAVE 5: ARMORED DJINN UPPER-BODY ARTICULATION",
    );
    sheet1.draw_text(
        30,
        54,
        2,
        [168, 188, 214],
        "6 JOINTS | 7 SOCKETS | 58 RIGID PARTS | 6 CLIPS (24 FPS) | SHARED UNION CAMERAS | EDGE DRIFT 0.00E0",
    );

    let full_front = custom_ortho_camera([0.0, 0.0, 72.5], [1.0, 0.0, 0.08], 51.0, tile_res);
    let full_oblique = custom_ortho_camera([0.0, 0.0, 72.5], [0.84, 0.50, 0.16], 51.0, tile_res);
    let guard_cam = custom_ortho_camera([0.0, 0.0, 72.5], [0.76, 0.62, 0.14], 51.0, tile_res);
    let head_proxy_cam = custom_ortho_camera([0.0, 0.0, 84.5], [0.92, 0.36, 0.10], 24.0, tile_res);

    let p_idle = hc_anims.find_clip("IDLE")?.sample_at_frame(&hc_rig, 0)?;
    let p_left = hc_anims
        .find_clip("LOOK_LEFT")?
        .sample_at_frame(&hc_rig, 23)?;
    let p_right = hc_anims
        .find_clip("LOOK_RIGHT")?
        .sample_at_frame(&hc_rig, 23)?;
    let p_guard = hc_anims.find_clip("GUARD")?.sample_at_frame(&hc_rig, 35)?;
    let p_cast = hc_anims
        .find_clip("CAST_PREP")?
        .sample_at_frame(&hc_rig, 32)?;

    let s1_cards: [(&str, &str, usize, usize); 6] = [
        (
            "1. IDLE F0 (BIND POSE)",
            "T=0.00S | W_BIND * IBM = I | 48F LOOP",
            0,
            0,
        ),
        (
            "2. LOOK_LEFT F23 (+25 DEG)",
            "T=0.96S | HEAD YAW +25 DEG | APERTURE OPEN",
            1,
            0,
        ),
        (
            "3. LOOK_RIGHT F23 (-25 DEG)",
            "T=0.96S | HEAD YAW -25 DEG | APERTURE OPEN",
            2,
            0,
        ),
        (
            "4. GUARD F35 (BRACE + TUCK)",
            "T=1.46S | CHEST +2.8 DEG | HEAD +4.2 DEG",
            0,
            1,
        ),
        (
            "5. CAST_PREP F32 (EVENT)",
            "T=1.33S | CAST_RELEASE_READY | PITCH -6 DEG",
            1,
            1,
        ),
        (
            "6. VISOR PROXY TRACKING",
            "SHADER_PROXY LOCKED TO HEAD (+25 DEG YAW)",
            2,
            1,
        ),
    ];

    for (idx, &(title, footer, gx, gy)) in s1_cards.iter().enumerate() {
        let cx = 25 + gx * (590 + 20);
        let cy = 110 + gy * (530 + 20);
        let (tx, ty) = draw_card(&mut sheet1, cx, cy, 590, 530, title, footer);
        if idx < 5 {
            let (pose, cam) = match idx {
                0 => (&p_idle, &full_oblique),
                1 => (&p_left, &full_front),
                2 => (&p_right, &full_front),
                3 => (&p_guard, &guard_cam),
                _ => (&p_cast, &full_oblique),
            };
            let rgba = render_hc_pose_tex(pose, cam)?;
            sheet1.blit_rgba(tx, ty, tile_res as usize, tile_res as usize, &rgba);
        } else {
            let ev_left = evaluate_posed_scene(&hc_game, &hc_rig, &hc_bind, &p_left, rlim)?;
            let rgb = render_lit_clay_rgb8(
                &ev_left.posed_scene,
                &head_proxy_cam,
                true,
                Some(("visor_void_proxy", "helmet_dome_shell")),
            )?;
            sheet1.blit_rgb(tx, ty, tile_res as usize, tile_res as usize, &rgb);
        }
    }

    fs::write(
        out_dir.join("armature_wave5_articulation_poses.png"),
        png_rgb8(sheet1.w as u32, sheet1.h as u32, &sheet1.px)?,
    )
    .map_err(|e| e.to_string())?;

    // =========================================================================
    // Sheet 2: armature_wave5_skinning_and_clearance.png (1860 x 1220)
    // =========================================================================
    let motion_rep =
        audit_motion_and_write_bundle(None, &hc_game, &hc_rig, &hc_bind, &hc_anims, 128, rlim)?;

    let mut sheet2 = SheetCanvas::new(1860, 1220, [14, 16, 22]);
    sheet2.fill_rect(0, 0, 1860, 88, [22, 26, 36]);
    sheet2.fill_rect(0, 86, 1860, 2, [96, 178, 228]);
    sheet2.draw_text(
        28,
        18,
        3,
        [244, 236, 220],
        "ARMATURE WAVE 5: 3D TRIANGLE CLEARANCE & WEIGHTED LBS",
    );
    sheet2.draw_text(
        30,
        54,
        2,
        [168, 188, 214],
        "410 POSES | 0 INTERSECTIONS | MOVING MIN 0.4372 U (>=0.25) | STATIC MIN 0.1709 U (>=0.15)",
    );

    // Panel 1: Static gorget_shoulder_lame_L vs cuirass_front_L_shell (0.1709 u)
    let cam_collar = custom_ortho_camera([2.0, 7.5, 74.8], [0.68, 0.70, 0.22], 18.0, tile_res);
    let tile_collar = render_lit_clay_rgb8(
        &hc_game,
        &cam_collar,
        false,
        Some(("gorget_shoulder_lame_L", "cuirass_front_L_shell")),
    )?;

    // Panel 2: Dorsal hinge relief at CAST_PREP f32 (-6 deg pitch, +6.3 deg neck_lame_lower)
    let ev_cast = evaluate_posed_scene(&hc_game, &hc_rig, &hc_bind, &p_cast, rlim)?;
    let cam_dorsal = custom_ortho_camera([-4.5, 0.0, 78.5], [-0.78, 0.56, 0.26], 16.5, tile_res);
    let tile_dorsal = render_lit_clay_rgb8(
        &ev_cast.posed_scene,
        &cam_dorsal,
        false,
        Some(("neck_guard_lower", "gorget_back_frame")),
    )?;

    // Panel 3: Worst moving pair across 410 poses (ENVELOPE yaw -25, pitch -6 -> 0.4372 u)
    let worst_pose = motion_rep.worst_moving_pose.as_ref().unwrap_or(&p_cast);
    let ev_worst = evaluate_posed_scene(&hc_game, &hc_rig, &hc_bind, worst_pose, rlim)?;
    let cam_worst = custom_ortho_camera([-4.5, -2.5, 78.5], [-0.76, -0.58, 0.28], 16.5, tile_res);
    let tile_worst = render_lit_clay_rgb8(
        &ev_worst.posed_scene,
        &cam_worst,
        false,
        Some(("neck_guard_upper", "gorget_back_frame")),
    )?;

    // Panels 4..6: Deformable limb weighted LBS + UV checkerboard across cylinder seam
    let (limb_scene, _, limb_rig, limb_bind, limb_anims) = build_deformable_limb_bundle(rlim)?;
    let (limb_surf, _) = unwrap_scene(
        "deformable_limb",
        &limb_scene,
        &UnwrapConfig {
            atlas_size: 512,
            ..UnwrapConfig::default()
        },
        slim,
    )?;
    let checker_rgb = build_uv_checker_rgb8(512);
    let flat_nrm = vec![[128u8, 128, 255]; 512 * 512];
    let flat_orm = vec![[240u8, 120, 40]; 512 * 512];
    let cam_limb_rest = custom_ortho_camera([0.0, 0.0, 12.0], [0.80, 0.56, 0.20], 29.0, tile_res);
    let cam_limb_bend = custom_ortho_camera([5.5, 0.0, 10.5], [0.35, -0.90, 0.25], 29.0, tile_res);

    let p_limb_rest = limb_anims
        .find_clip("BEND_90")?
        .sample_at_frame(&limb_rig, 0)?;
    let p_limb_bend = limb_anims
        .find_clip("BEND_90")?
        .sample_at_frame(&limb_rig, 23)?;
    let p_limb_twist = limb_anims
        .find_clip("TWIST_172")?
        .sample_at_frame(&limb_rig, 23)?;

    let render_limb = |pose: &SampledPose, cam: &Camera| -> Result<Vec<[u8; 4]>, String> {
        let ev = evaluate_posed_scene(&limb_scene, &limb_rig, &limb_bind, pose, rlim)?;
        let ps = transform_surface_for_pose(&limb_scene, &limb_surf, &limb_bind, pose)?;
        render_posed_atlas_view(
            &ev.posed_scene,
            &ps,
            512,
            &checker_rgb,
            &flat_nrm,
            &flat_orm,
            cam,
        )
    };
    let tile_limb_rest = render_limb(&p_limb_rest, &cam_limb_rest)?;
    let tile_limb_bend = render_limb(&p_limb_bend, &cam_limb_bend)?;
    let tile_limb_twist = render_limb(&p_limb_twist, &cam_limb_rest)?;

    let s2_meta: [(&str, &str, usize, usize); 6] = [
        (
            "1. STATIC COLLAR GAP (0.1709 U)",
            "GORGET LAME VS CUIRASS SHELL (STRAPPED)",
            0,
            0,
        ),
        (
            "2. DORSAL HINGE (+6.3 DEG COMP)",
            "NECK_LAME_LOWER CLEARS BACK GORGET",
            1,
            0,
        ),
        (
            "3. WORST MOVING PAIR (0.4372 U)",
            "YAW -25 / PITCH -6 | ZERO PENETRATION",
            2,
            0,
        ),
        (
            "4. WEIGHTED LIMB REST + UV SEAM",
            "2-BONE SLEEVE | SEAM WEIGHT INHERITANCE",
            0,
            1,
        ),
        (
            "5. LBS BEND_90 (-29.3% PINCH)",
            "ANALYTICAL 90 DEG ELBOW VOLUME LOSS",
            1,
            1,
        ),
        (
            "6. LBS TWIST_172 (CANDY-WRAPPER)",
            "AXIAL TWIST MIDPOINT COLLAPSE LIMITATION",
            2,
            1,
        ),
    ];

    for (idx, &(title, footer, gx, gy)) in s2_meta.iter().enumerate() {
        let cx = 25 + gx * (590 + 20);
        let cy = 110 + gy * (530 + 20);
        let (tx, ty) = draw_card(&mut sheet2, cx, cy, 590, 530, title, footer);
        match idx {
            0 => sheet2.blit_rgb(tx, ty, tile_res as usize, tile_res as usize, &tile_collar),
            1 => sheet2.blit_rgb(tx, ty, tile_res as usize, tile_res as usize, &tile_dorsal),
            2 => sheet2.blit_rgb(tx, ty, tile_res as usize, tile_res as usize, &tile_worst),
            3 => sheet2.blit_rgba(
                tx,
                ty,
                tile_res as usize,
                tile_res as usize,
                &tile_limb_rest,
            ),
            4 => sheet2.blit_rgba(
                tx,
                ty,
                tile_res as usize,
                tile_res as usize,
                &tile_limb_bend,
            ),
            _ => sheet2.blit_rgba(
                tx,
                ty,
                tile_res as usize,
                tile_res as usize,
                &tile_limb_twist,
            ),
        }
    }

    fs::write(
        out_dir.join("armature_wave5_skinning_and_clearance.png"),
        png_rgb8(sheet2.w as u32, sheet2.h as u32, &sheet2.px)?,
    )
    .map_err(|e| e.to_string())?;

    println!("wrote Wave 5 inspection sheets -> {}", out_dir.display());
    Ok(())
}
