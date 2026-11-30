//! Reproducible Wave 4 surface preview generator (`W4-S4`, `W4-S7`):
//! Renders six re-projected orthographic views, two held-out oblique views, a sagittal `Y = 0`
//! interior cutaway (showing `material_tile` fallback on unobserved inner walls), and 3D UV
//! checkerboard previews for both `helmet` and `cuirass` at `2048²` atlas resolution.

use armature_geometry::{cuirass, helmet};
use armature_render::{encode::png_rgba8, six_view_cameras, Camera, FramingConfig, RenderLimits};
use armature_surface::{
    bake_master_to_game, build_uv_checker_rgb8, load_candidates_manifest, render_textured_view,
    reproject_to_surface, unwrap_scene, write_synthetic_oracle_candidates, BakeConfig,
    ReprojectConfig, ReprojectOutputs, SurfaceLimits, UnwrapConfig,
};
use std::{env, fs, path::PathBuf};

fn save_rgba(
    out_dir: &std::path::Path,
    name: &str,
    w: u32,
    h: u32,
    px: &[[u8; 4]],
) -> Result<(), String> {
    let bytes = png_rgba8(w, h, px)?;
    fs::write(out_dir.join(name), bytes).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/wave4_previews"));
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let limits = SurfaceLimits::default();

    // 1. Helmet 2048^2 full pipeline (`unwrap` + `bake` + `512^2` 6-view oracle + `material_tile` fallback)
    let h_game = helmet(false)?;
    let h_master = helmet(true)?;
    let (h_surf, _) = unwrap_scene(
        "helmet",
        &h_game,
        &UnwrapConfig {
            atlas_size: 2048,
            ..UnwrapConfig::default()
        },
        limits,
    )?;
    let h_bake = bake_master_to_game(&h_game, &h_master, &h_surf, &BakeConfig::default(), limits)?;

    let cand_tmp = out_dir.join("tmp_helmet_cands");
    write_synthetic_oracle_candidates(&cand_tmp, "helmet", &h_game, 512)?;
    let (h_cands, h_tiles) =
        load_candidates_manifest(&cand_tmp.join("candidates.json"), "helmet", &h_game, limits)?;
    let h_reproj = reproject_to_surface(
        &h_game,
        &h_surf,
        &h_cands,
        h_tiles.as_ref(),
        Some(&h_bake),
        &ReprojectConfig::default(),
        limits,
    )?;
    let _ = fs::remove_dir_all(&cand_tmp);

    // Render 6 cardinal views (768x768) from the reconstructed 2K atlas:
    let cams_6 = six_view_cameras(
        &h_game,
        &FramingConfig::square(768),
        RenderLimits::default(),
    )?;
    for (cv, cam) in &cams_6 {
        let lit = render_textured_view(&h_game, &h_surf, &h_reproj, cam, true)?;
        save_rgba(
            &out_dir,
            &format!("helmet_tex_{}.png", cv.slug()),
            768,
            768,
            &lit,
        )?;
    }

    // Held-out Oblique 1: 3/4 Front-Left (NOT in the 6 cardinal input cameras!)
    let cam_obl_front = Camera::from_look(
        [0.15, 0.0, 84.8],
        [0.80, 0.54, 0.26],
        [0.0, 0.0, 1.0],
        0.0285,
        896,
        896,
        24.0,
        0.5,
        48.0,
    )?;
    let obl_f_lit = render_textured_view(&h_game, &h_surf, &h_reproj, &cam_obl_front, true)?;
    let obl_f_unlit = render_textured_view(&h_game, &h_surf, &h_reproj, &cam_obl_front, false)?;
    save_rgba(
        &out_dir,
        "helmet_heldout_oblique_front_lit.png",
        896,
        896,
        &obl_f_lit,
    )?;
    save_rgba(
        &out_dir,
        "helmet_heldout_oblique_front_albedo.png",
        896,
        896,
        &obl_f_unlit,
    )?;

    // Held-out Oblique 2: 3/4 Rear-Right
    let cam_obl_rear = Camera::from_look(
        [0.0, 0.0, 84.8],
        [-0.78, -0.56, 0.26],
        [0.0, 0.0, 1.0],
        0.0285,
        896,
        896,
        24.0,
        0.5,
        48.0,
    )?;
    let obl_r_lit = render_textured_view(&h_game, &h_surf, &h_reproj, &cam_obl_rear, true)?;
    save_rgba(
        &out_dir,
        "helmet_heldout_oblique_rear_lit.png",
        896,
        896,
        &obl_r_lit,
    )?;

    // Sagittal `Y = 0` Interior Cutaway (`sensor_distance = 20.0, near = 20.0`) revealing unobserved
    // interior walls textured cleanly by `procedural_fallback: material_tile`!
    let cam_cutaway = Camera::from_look(
        [0.2, 0.0, 84.8],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        0.027,
        896,
        896,
        20.0,
        20.0,
        40.0,
    )?;
    let cut_lit = render_textured_view(&h_game, &h_surf, &h_reproj, &cam_cutaway, true)?;
    save_rgba(
        &out_dir,
        "helmet_interior_cutaway_lit.png",
        896,
        896,
        &cut_lit,
    )?;

    // 3D UV Checkerboard render on `helmet` (verifying upright L-markers, zero flips, importance density!)
    let mut checker_reproj = h_reproj.clone();
    checker_reproj.base_color_srgb = build_uv_checker_rgb8(2048);
    let chk_obl = render_textured_view(&h_game, &h_surf, &checker_reproj, &cam_obl_front, true)?;
    save_rgba(&out_dir, "helmet_uv_checker_3d.png", 896, 896, &chk_obl)?;

    // 2. Cuirass 2048^2 textured held-out oblique + UV checker preview:
    let c_game = cuirass(false)?;
    let c_master = cuirass(true)?;
    let (c_surf, _) = unwrap_scene(
        "cuirass",
        &c_game,
        &UnwrapConfig {
            atlas_size: 2048,
            ..UnwrapConfig::default()
        },
        limits,
    )?;
    let c_bake = bake_master_to_game(&c_game, &c_master, &c_surf, &BakeConfig::default(), limits)?;
    let c_cand_tmp = out_dir.join("tmp_cuirass_cands");
    write_synthetic_oracle_candidates(&c_cand_tmp, "cuirass", &c_game, 512)?;
    let (c_cands, c_tiles) = load_candidates_manifest(
        &c_cand_tmp.join("candidates.json"),
        "cuirass",
        &c_game,
        limits,
    )?;
    let c_reproj: ReprojectOutputs = reproject_to_surface(
        &c_game,
        &c_surf,
        &c_cands,
        c_tiles.as_ref(),
        Some(&c_bake),
        &ReprojectConfig::default(),
        limits,
    )?;
    let _ = fs::remove_dir_all(&c_cand_tmp);

    let cam_cu_obl = Camera::from_look(
        [0.0, 0.0, 62.0],
        [0.80, 0.54, 0.24],
        [0.0, 0.0, 1.0],
        0.034,
        896,
        896,
        28.0,
        0.5,
        56.0,
    )?;
    let cu_lit = render_textured_view(&c_game, &c_surf, &c_reproj, &cam_cu_obl, true)?;
    save_rgba(
        &out_dir,
        "cuirass_heldout_oblique_lit.png",
        896,
        896,
        &cu_lit,
    )?;

    let mut cu_chk = c_reproj;
    cu_chk.base_color_srgb = build_uv_checker_rgb8(2048);
    let cu_chk_img = render_textured_view(&c_game, &c_surf, &cu_chk, &cam_cu_obl, true)?;
    save_rgba(&out_dir, "cuirass_uv_checker_3d.png", 896, 896, &cu_chk_img)?;

    println!("Wrote Wave 4 surface previews -> {}", out_dir.display());
    Ok(())
}
