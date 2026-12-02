//! Reproducible Wave 3 geometry preview generator:
//! Renders actual Rust geometry (`helmet` master, `helmet_cuirass` alignment, `W3-G2` arch/sweep
//! motif, and true near-plane clipped sagittal & horizontal cross-sections) via `armature-render`.

use armature_core::{Material, Part, Role, Scene};
use armature_geometry::{
    helmet, helmet_with_cuirass,
    recess::{build_pointed_arch_recess_motif, RecessClearancePolicy},
    socket::filter_scene_by_role,
};
use armature_render::{
    encode::{
        build_material_palette, encode_flat_color_png, encode_material_palette_png,
        encode_normals_png,
    },
    render_view, Camera, CullMode, RenderLimits, RenderOptions,
};
use std::{env, fs, path::PathBuf};

fn save_view_set(
    out_dir: &std::path::Path,
    stem: &str,
    scene: &Scene,
    cam: &Camera,
    cull_mode: CullMode,
    include_proxies: bool,
) -> Result<(), String> {
    let opts = RenderOptions {
        include_shader_proxies: include_proxies,
        flat_color: true,
        cull_mode,
    };
    let pass = render_view(scene, cam, opts, RenderLimits::default())?;
    let pal = build_material_palette(scene.materials.len())?;
    if let Some(fc) = encode_flat_color_png(&pass)? {
        fs::write(out_dir.join(format!("{stem}_flat.png")), fc).map_err(|e| e.to_string())?;
    }
    fs::write(
        out_dir.join(format!("{stem}_normals.png")),
        encode_normals_png(&pass)?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        out_dir.join(format!("{stem}_palette.png")),
        encode_material_palette_png(&pass, &pal)?,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() -> Result<(), String> {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/wave3_previews"));
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let h_master = helmet(true)?;
    let h_surf = filter_scene_by_role(&h_master, Role::Surface, true)?;
    let combined = helmet_with_cuirass(true)?;

    // 1. 3/4 Front-Left Oblique Hero View (`helmet` master, 1024x1024)
    let cam_oblique_front = Camera::from_look(
        [0.15, 0.0, 84.8],
        [0.80, 0.54, 0.26],
        [0.0, 0.0, 1.0],
        0.0265,
        1024,
        1024,
        24.0,
        0.5,
        48.0,
    )?;
    save_view_set(
        &out_dir,
        "helmet_oblique_front",
        &h_surf,
        &cam_oblique_front,
        CullMode::Back,
        false,
    )?;

    // 2. 3/4 Front-Left Oblique WITH Role::ShaderProxy (`visor_void_proxy` inside cavity)
    save_view_set(
        &out_dir,
        "helmet_oblique_proxy",
        &h_master,
        &cam_oblique_front,
        CullMode::Back,
        true,
    )?;

    // 3. 3/4 Rear-Right Oblique View (`helmet` master, showing occipital crest, temple ceramic, aventail, dorsal gorget)
    let cam_oblique_rear = Camera::from_look(
        [0.0, 0.0, 84.8],
        [-0.78, -0.56, 0.26],
        [0.0, 0.0, 1.0],
        0.0265,
        1024,
        1024,
        24.0,
        0.5,
        48.0,
    )?;
    save_view_set(
        &out_dir,
        "helmet_oblique_rear",
        &h_surf,
        &cam_oblique_rear,
        CullMode::Back,
        false,
    )?;

    // 4. Sagittal Midline Cutaway (`Y = 0` near-plane clip looking from `+Y` toward `-Y`!):
    // Sensor at `Y = +20.0`, `near = 20.0` slices directly along the `Y = 0` sagittal plane!
    // Using `CullMode::Back` shows the true concave interior walls of the right (`-Y`) half-shell,
    // throat passage, recessed brow/gorget cross-sections, and internal `visor_void_proxy` clearance!
    let cam_sagittal_section = Camera::from_look(
        [0.2, 0.0, 84.8],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        0.025,
        1024,
        1024,
        20.0,
        20.0,
        40.0,
    )?;
    save_view_set(
        &out_dir,
        "section_sagittal_y0",
        &h_master,
        &cam_sagittal_section,
        CullMode::Back,
        true,
    )?;

    // 5. Horizontal Transverse Cutaway (`Z = 85.2` near-plane clip looking down from `+Z` toward `-Z`!):
    // Sensor at `Z = 105.2`, `near = 20.0` slices horizontally at `Z = 85.2` through the open front
    // lancet portal, recessed cobalt cheek guards, recessed ceramic temple panels, hollow dome wall,
    // and interior `visor_void_proxy`!
    let cam_horizontal_section = Camera::from_look(
        [0.2, 0.0, 85.2],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        0.022,
        1024,
        1024,
        20.0,
        20.0,
        40.0,
    )?;
    save_view_set(
        &out_dir,
        "section_horizontal_z85",
        &h_master,
        &cam_horizontal_section,
        CullMode::Back,
        true,
    )?;

    // 6. Combined `helmet + cuirass` Full Upper-Body Alignment Views (Front & 3/4 Oblique, 1024x1024)
    let cam_comb_front = Camera::from_look(
        [0.0, 0.0, 72.2],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        0.050,
        1024,
        1024,
        28.0,
        0.5,
        56.0,
    )?;
    let cam_comb_oblique = Camera::from_look(
        [0.0, 0.0, 72.2],
        [0.80, 0.55, 0.22],
        [0.0, 0.0, 1.0],
        0.050,
        1024,
        1024,
        28.0,
        0.5,
        56.0,
    )?;
    save_view_set(
        &out_dir,
        "combined_front",
        &combined,
        &cam_comb_front,
        CullMode::Back,
        false,
    )?;
    save_view_set(
        &out_dir,
        "combined_oblique",
        &combined,
        &cam_comb_oblique,
        CullMode::Back,
        false,
    )?;

    // 7. Standalone W3-G2 / W3-G4 Pointed-Arch & Swept Molding Test Fixture Render
    let motif = build_pointed_arch_recess_motif(
        [0.0, 0.0, 80.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        5.0,
        10.0,
        3.0,
        4.5,
        8.2,
        RecessClearancePolicy {
            recess_depth: 0.42,
            inlay_thickness: 0.45,
            back_clearance: 0.14,
            floor_thickness: 0.42,
            lateral_uv_margin: 0.08,
        },
        true,
    )?;
    let motif_scene = Scene {
        materials: vec![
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
        ],
        parts: vec![
            Part {
                name: "frame".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: motif.panel.outer_frame,
            },
            Part {
                name: "floor".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: motif.panel.pocket_floor,
            },
            Part {
                name: "inlay".into(),
                material: 1,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: motif.panel.inset_inlay,
            },
            Part {
                name: "arch_molding".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: motif.arch_molding,
            },
        ],
    };
    let cam_motif = Camera::from_look(
        [-0.5, 0.0, 85.0],
        [0.84, 0.46, 0.28],
        [0.0, 0.0, 1.0],
        0.015,
        768,
        768,
        18.0,
        0.5,
        36.0,
    )?;
    save_view_set(
        &out_dir,
        "motif_arch_oblique",
        &motif_scene,
        &cam_motif,
        CullMode::Back,
        false,
    )?;

    // 8. Exact shared-camera 1024x1024 f32 depth-error quantiles & edge-vs-interior breakdown
    // (computed outside `armature-render` per W3-G7 scope guidance):
    let h_game = helmet(false)?;
    let cfg1024 = armature_render::FramingConfig::square(1024);
    let ropts_surf = RenderOptions::default();
    let (lo_g, hi_g) = armature_render::scene_renderable_bounds(&h_game, false)?;
    let (lo_m, hi_m) = armature_render::scene_renderable_bounds(&h_master, false)?;
    let lo_u = [
        lo_g[0].min(lo_m[0]),
        lo_g[1].min(lo_m[1]),
        lo_g[2].min(lo_m[2]),
    ];
    let hi_u = [
        hi_g[0].max(hi_m[0]),
        hi_g[1].max(hi_m[1]),
        hi_g[2].max(hi_m[2]),
    ];
    let shared_cams = armature_render::six_view_cameras_from_bounds(
        lo_u,
        hi_u,
        &cfg1024,
        RenderLimits::default(),
    )?;
    let mut all_errs: Vec<f32> = Vec::new();
    let mut interior_errs: Vec<f32> = Vec::new();
    let mut boundary_errs: Vec<f32> = Vec::new();
    let mut per_view_json = Vec::new();

    for (cv, cam) in &shared_cams {
        let pg = render_view(&h_game, cam, ropts_surf, RenderLimits::default())?;
        let pm = render_view(&h_master, cam, ropts_surf, RenderLimits::default())?;
        let w = pg.width as usize;
        let h = pg.height as usize;
        let mut v_errs: Vec<f32> = Vec::new();
        let mut v_int: Vec<f32> = Vec::new();
        let mut v_bnd: Vec<f32> = Vec::new();

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if pg.silhouette[idx] > 0 && pm.silhouette[idx] > 0 {
                    let e = (pg.depth[idx] - pm.depth[idx]).abs();
                    v_errs.push(e);
                    all_errs.push(e);

                    // Classify pixel as 2-px silhouette or >1.0u internal step-edge boundary vs smooth interior:
                    let mut near_edge_or_step = false;
                    let d0 = pm.depth[idx];
                    let y0 = y.saturating_sub(2);
                    let y1 = (y + 2).min(h - 1);
                    let x0 = x.saturating_sub(2);
                    let x1 = (x + 2).min(w - 1);
                    'nbr: for ny in y0..=y1 {
                        for nx in x0..=x1 {
                            let nidx = ny * w + nx;
                            if pg.silhouette[nidx] == 0
                                || pm.silhouette[nidx] == 0
                                || (pm.depth[nidx] - d0).abs() > 1.0
                                || (pg.depth[nidx] - pg.depth[idx]).abs() > 1.0
                            {
                                near_edge_or_step = true;
                                break 'nbr;
                            }
                        }
                    }
                    if near_edge_or_step {
                        v_bnd.push(e);
                        boundary_errs.push(e);
                    } else {
                        v_int.push(e);
                        interior_errs.push(e);
                    }
                }
            }
        }
        v_errs.sort_by(|a, b| a.total_cmp(b));
        let q = |arr: &[f32], p: f64| -> f32 {
            if arr.is_empty() {
                0.0
            } else {
                let idx = ((arr.len() - 1) as f64 * p).round() as usize;
                arr[idx]
            }
        };
        let mean = |arr: &[f32]| -> f64 {
            if arr.is_empty() {
                0.0
            } else {
                arr.iter().map(|&x| f64::from(x)).sum::<f64>() / (arr.len() as f64)
            }
        };
        per_view_json.push(format!(
            "    {{\"view\": \"{}\", \"joint_px\": {}, \"p50\": {:.6}, \"p95\": {:.6}, \"p99\": {:.6}, \"max\": {:.6}, \"interior_px\": {}, \"interior_mae\": {:.6}, \"step_edge_px\": {}, \"step_edge_mae\": {:.6}}}",
            cv.slug(),
            v_errs.len(),
            q(&v_errs, 0.50),
            q(&v_errs, 0.95),
            q(&v_errs, 0.99),
            v_errs.last().copied().unwrap_or(0.0),
            v_int.len(),
            mean(&v_int),
            v_bnd.len(),
            mean(&v_bnd),
        ));
    }
    all_errs.sort_by(|a, b| a.total_cmp(b));
    let q_all = |p: f64| -> f32 {
        let idx = ((all_errs.len() - 1) as f64 * p).round() as usize;
        all_errs[idx]
    };
    let mean_f = |arr: &[f32]| -> f64 {
        arr.iter().map(|&x| f64::from(x)).sum::<f64>() / (arr.len().max(1) as f64)
    };
    let stats_doc = format!(
        "{{\n  \"global_joint_px\": {},\n  \"global_p50\": {:.6},\n  \"global_p95\": {:.6},\n  \"global_p99\": {:.6},\n  \"global_max\": {:.6},\n  \"global_interior_px\": {},\n  \"global_interior_mae\": {:.6},\n  \"global_step_edge_px\": {},\n  \"global_step_edge_mae\": {:.6},\n  \"views\": [\n{}\n  ]\n}}\n",
        all_errs.len(),
        q_all(0.50),
        q_all(0.95),
        q_all(0.99),
        all_errs.last().copied().unwrap_or(0.0),
        interior_errs.len(),
        mean_f(&interior_errs),
        boundary_errs.len(),
        mean_f(&boundary_errs),
        per_view_json.join(",\n")
    );
    fs::write(out_dir.join("shared_depth_quantiles.json"), stats_doc).map_err(|e| e.to_string())?;

    println!(
        "Wrote Wave 3 geometry & section previews -> {}",
        out_dir.display()
    );
    Ok(())
}
