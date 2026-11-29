use armature_render::{
    compare::{compare_scenes_six_views, ComparisonConfig},
    encode::{
        build_material_palette, compute_shared_depth_quantization, encode_camera_normals_png,
        encode_depth_gray16_png, encode_depth_le_bytes, encode_flat_color_png,
        encode_material_id_png, encode_material_palette_png, encode_normals_png,
        encode_silhouette_png, png_gray8, render_and_write_conditioning,
        render_and_write_six_views_streaming,
    },
    render_view, resolve_material_mask_ids, six_view_cameras, ConditioningOptions,
    DepthPngRangeMode, FramingConfig, MaterialMaskSelection, RenderLimits, RenderOptions,
};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn read_vmhwm_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn run_breakdown(master: bool, out_root: &std::path::Path) -> Result<(), String> {
    let scene = armature_geometry::cuirass(master)?;
    let opts = RenderOptions::default();
    let limits = RenderLimits::default();
    let palette = build_material_palette(scene.materials.len())?;
    let mask_ids =
        resolve_material_mask_ids(&scene, false, &MaterialMaskSelection::UsedInScene, limits)?;
    let label = if master { "master" } else { "game" };

    for &res in &[512u32, 1024u32] {
        let cfg = FramingConfig::square(res);
        let cams = six_view_cameras(&scene, &cfg, limits)?;
        let quant = compute_shared_depth_quantization(
            &scene,
            &cams,
            false,
            DepthPngRangeMode::SharedSceneBounds,
        )?;

        // Warmup
        for (_, cam) in &cams {
            let _ = render_view(&scene, cam, opts, limits)?;
        }

        let iters = 3usize;
        let mut raster_s = 0.0f64;
        let mut enc_r1_s = 0.0f64;
        let mut enc_w2_extra_s = 0.0f64;
        let mut io_r1_s = 0.0f64;
        let mut io_w2_extra_s = 0.0f64;

        let bench_dir = out_root.join(format!("bench_{label}_{res}"));
        fs::create_dir_all(&bench_dir).map_err(|e| e.to_string())?;
        let mut mask_scratch = Vec::new();

        for _ in 0..iters {
            for (cv, cam) in &cams {
                let slug = cv.slug();
                let t_r = Instant::now();
                let pass = render_view(&scene, cam, opts, limits)?;
                raster_s += t_r.elapsed().as_secs_f64();

                // R1 legacy 5-pass encode in memory
                let t_e1 = Instant::now();
                let b_depth = encode_depth_le_bytes(&pass);
                let b_nrm = encode_normals_png(&pass)?;
                let b_mid = encode_material_id_png(&pass)?;
                let b_sil = encode_silhouette_png(&pass)?;
                let b_fc = encode_flat_color_png(&pass)?.unwrap();
                enc_r1_s += t_e1.elapsed().as_secs_f64();

                // R1 IO
                let t_io1 = Instant::now();
                fs::write(bench_dir.join(format!("{slug}_depth.f32")), &b_depth)
                    .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_normal_world.png")), &b_nrm)
                    .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_material_id.png")), &b_mid)
                    .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_silhouette.png")), &b_sil)
                    .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_flat_color.png")), &b_fc)
                    .map_err(|e| e.to_string())?;
                io_r1_s += t_io1.elapsed().as_secs_f64();

                // Wave 2 additional passes (palette RGB8 + Gray16 depth + camera normal RGB8 + 3 Gray8 masks)
                let t_e2 = Instant::now();
                let b_pal = encode_material_palette_png(&pass, &palette)?;
                let b_g16 = encode_depth_gray16_png(&pass, &quant)?;
                let b_cnrm = encode_camera_normals_png(&pass)?;
                let mut mask_pngs = Vec::with_capacity(mask_ids.len());
                mask_scratch.resize(pass.material_id.len(), 0);
                for &id in &mask_ids {
                    for (dst, &mid) in mask_scratch.iter_mut().zip(pass.material_id.iter()) {
                        *dst = if mid == id { 255 } else { 0 };
                    }
                    mask_pngs.push((id, png_gray8(pass.width, pass.height, &mask_scratch)?));
                }
                enc_w2_extra_s += t_e2.elapsed().as_secs_f64();

                let t_io2 = Instant::now();
                fs::write(
                    bench_dir.join(format!("{slug}_material_palette.png")),
                    &b_pal,
                )
                .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_depth_gray16.png")), &b_g16)
                    .map_err(|e| e.to_string())?;
                fs::write(bench_dir.join(format!("{slug}_normal_camera.png")), &b_cnrm)
                    .map_err(|e| e.to_string())?;
                for (id, mpng) in &mask_pngs {
                    fs::write(bench_dir.join(format!("{slug}_mask_{id:02}.png")), mpng)
                        .map_err(|e| e.to_string())?;
                }
                io_w2_extra_s += t_io2.elapsed().as_secs_f64();
            }
        }
        let _ = fs::remove_dir_all(&bench_dir);
        let scale = 1000.0 / (iters as f64);
        println!(
            "Breakdown {label:<6} {res}x{res} (6 views, {iters}-run mean): raster={:.2} ms | R1_encode={:.2} ms | R1_IO={:.2} ms | W2_extra_encode={:.2} ms | W2_extra_IO={:.2} ms",
            raster_s * scale,
            enc_r1_s * scale,
            io_r1_s * scale,
            enc_w2_extra_s * scale,
            io_w2_extra_s * scale,
        );
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let out_dir = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/conditioning/cuirass_1024"));
    let master = args.iter().any(|a| a == "--master");
    let wave2_full = args.iter().any(|a| a == "--wave2");
    let run_compare = args.iter().any(|a| a == "--compare");
    let breakdown = args.iter().any(|a| a == "--breakdown");

    if breakdown {
        run_breakdown(master, &out_dir)?;
        if let Some(hwm) = read_vmhwm_kib() {
            println!(
                "Peak RSS (VmHWM): {hwm} KiB ({:.2} MiB)",
                hwm as f64 / 1024.0
            );
        }
        return Ok(());
    }

    if run_compare {
        let game = armature_geometry::cuirass(false)?;
        let master_scene = armature_geometry::cuirass(true)?;
        let cfg = ComparisonConfig::square(1024);
        let t0 = Instant::now();
        let rep = compare_scenes_six_views(&game, &master_scene, &cfg, RenderLimits::default())?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Compare game vs master (1024x1024, policy={}): {:.2} ms | mean_IoU={:.6} | min_IoU={:.6} | depth_MAE={:.6} u | max_depth_err={:.6} u | out_of_frame={}",
            rep.framing_policy.slug(),
            ms,
            rep.mean_silhouette_iou.unwrap_or(0.0),
            rep.min_silhouette_iou.unwrap_or(0.0),
            rep.global_depth_mae.unwrap_or(0.0),
            rep.global_depth_max_abs_err.unwrap_or(0.0),
            rep.any_out_of_frame
        );
        for v in &rep.views {
            println!(
                "  view={:<6} IoU={:.6} ref_px={:<7} cand_px={:<7} area_diff_px={:<+6} depth_MAE={:.6} u",
                v.view.map(|c| c.slug()).unwrap_or("custom"),
                v.silhouette_iou.unwrap_or(0.0),
                v.reference_pixels,
                v.candidate_pixels,
                v.area_diff_pixels,
                v.depth_mae.unwrap_or(0.0)
            );
        }
        if let Some(hwm) = read_vmhwm_kib() {
            println!(
                "Peak RSS (VmHWM): {hwm} KiB ({:.2} MiB)",
                hwm as f64 / 1024.0
            );
        }
        return Ok(());
    }

    let t_geom = Instant::now();
    let scene = armature_geometry::cuirass(master)?;
    let geom_ms = t_geom.elapsed().as_secs_f64() * 1000.0;
    let total_tris: usize = scene.parts.iter().map(|p| p.mesh.triangles.len()).sum();
    let total_verts: usize = scene.parts.iter().map(|p| p.mesh.positions.len()).sum();

    println!(
        "Fixture: cuirass (master={master}) | parts={} | verts={total_verts} | tris={total_tris} | build={geom_ms:.2} ms",
        scene.parts.len()
    );

    let opts = RenderOptions::default();
    let limits = RenderLimits::default();

    for &res in &[512u32, 1024u32] {
        let cfg = FramingConfig::square(res);
        let cams = six_view_cameras(&scene, &cfg, limits)?;
        for (_, cam) in &cams {
            let _ = render_view(&scene, cam, opts, limits)?;
        }
        let iters = 5usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            for (_, cam) in &cams {
                let pass = render_view(&scene, cam, opts, limits)?;
                std::hint::black_box(pass.covered_pixels);
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let per_view_ms = elapsed_ms / 6.0;
        println!(
            "Benchmark {res}x{res} (6 views, streaming 1 view at a time): raster={elapsed_ms:.2} ms ({per_view_ms:.2} ms/view)"
        );
    }

    let cfg_out = FramingConfig::square(1024);
    let cams_out = six_view_cameras(&scene, &cfg_out, limits)?;
    let t_write = Instant::now();
    let stats = if wave2_full {
        let cond = ConditioningOptions {
            render: opts,
            material_palette_png: true,
            depth_gray16_png: true,
            depth_range_mode: DepthPngRangeMode::SharedSceneBounds,
            camera_normals_png: true,
            material_masks: MaterialMaskSelection::UsedInScene,
        };
        render_and_write_conditioning(&out_dir, &scene, &cfg_out, &cond, limits)?
    } else {
        render_and_write_six_views_streaming(&out_dir, &scene, &cfg_out, opts, limits)?
    };
    let total_write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Wrote 1024x1024 six-camera conditioning set (wave2_full={wave2_full}, raster+encode+IO): {total_write_ms:.2} ms -> {}",
        out_dir.display()
    );
    for ((cv, covered, vis_tris), (_, cam)) in stats.iter().zip(cams_out.iter()) {
        println!(
            "  view={:<6} covered_px={:<7} visible_tris={:<6} px_size={:.6} center={:?}",
            cv.slug(),
            covered,
            vis_tris,
            cam.pixel_size,
            cam.center
        );
    }

    if let Some(hwm) = read_vmhwm_kib() {
        println!(
            "Peak RSS (VmHWM): {hwm} KiB ({:.2} MiB)",
            hwm as f64 / 1024.0
        );
    }
    Ok(())
}
