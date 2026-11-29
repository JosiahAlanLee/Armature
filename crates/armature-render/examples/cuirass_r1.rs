use armature_render::{
    encode::render_and_write_six_views_streaming, render_view, six_view_cameras, FramingConfig,
    RenderLimits, RenderOptions,
};
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn read_vmhwm_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let out_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/conditioning/cuirass_1024"));
    let master = args.iter().any(|a| a == "--master");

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
        // Warmup one view at a time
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
    let stats = render_and_write_six_views_streaming(&out_dir, &scene, &cfg_out, opts, limits)?;
    let total_write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Wrote 1024x1024 six-camera conditioning set (raster+encode+IO): {total_write_ms:.2} ms -> {}",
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
        println!("Peak RSS (VmHWM): {hwm} KiB ({:.2} MiB)", hwm as f64 / 1024.0);
    }
    Ok(())
}
