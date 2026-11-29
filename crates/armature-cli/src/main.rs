use armature_core::{Limits, Role, Scene};
use armature_render::{
    compare::{compare_and_write_six_views, ComparisonConfig, FramingPolicy},
    encode::render_and_write_conditioning,
    ConditioningOptions, DepthPngRangeMode, FramingConfig, MaterialMaskSelection, RenderLimits,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

const HELP_TEXT: &str = "\
Armature headless procedural asset compiler (v0.1 / Wave 2)

Usage:
  armature validate cuirass [--master]
  armature build cuirass <output.glb> [--master]
  armature condition cuirass <out_dir> [options]
  armature compare cuirass <out_dir> [options]

Condition options:
  --size <px>                   Square viewport size in pixels (default: 1024)
  --master                      Use master-tessellation procedural fixture
  --include-shader-proxies      Include Role::ShaderProxy parts in framing and passes
  --no-flat-color               Omit optional flat-shaded sRGB preview pass
  --no-material-palette         Omit opaque RGB8 material palette preview
  --no-depth-gray16             Omit shared-range Gray16 diffusion depth preview
  --depth-range <scene|clip>    Shared Gray16 depth range mode (default: scene)
  --camera-normals              Emit opaque RGB8 camera-space normal preview
  --material-masks              Emit Gray8 mask for each material ID used in scene
  --material-mask-ids <csv>     Emit Gray8 masks for comma-separated 1-based IDs (e.g. 1,2)
  --max-memory-mib <mib>        Working-buffer budget in MiB (default: 128)

Compare options (compares game cuirass reference vs master cuirass candidate):
  --size <px>                   Square viewport size in pixels (default: 1024)
  --framing <union|reference>   Shared camera framing policy (default: union)
  --include-shader-proxies      Include Role::ShaderProxy parts
  --no-diff-masks               Omit lossless RGB8 per-view silhouette diff masks
  --max-memory-mib <mib>        Working-buffer budget in MiB (default: 128)

Notes:
  Fixtures are constructed procedurally in memory (arbitrary GLB import is not yet supported).
  Condition and compare stage outputs beside <out_dir> before publishing.
  Use a new or empty directory, or an Armature output bundle with no extra files.";

fn build_validated_cuirass(master: bool) -> Result<Scene, String> {
    let scene = armature_geometry::cuirass(master)?;
    validate_closed_surface_scene(&scene).map(|_| scene)
}

fn validate_closed_surface_scene(scene: &Scene) -> Result<usize, String> {
    scene.validate(Limits::default())?;
    let mut tris = 0usize;
    for p in &scene.parts {
        if p.role == Role::Surface && (!p.mesh.closed_edges() || p.mesh.signed_volume() <= 0.0) {
            return Err(format!("not a closed oriented shell: {}", p.name));
        }
        tris += p.mesh.triangles.len();
    }
    Ok(tris)
}

fn parse_positive_u32(flag: &str, raw: &str) -> Result<u32, String> {
    let v: u32 = raw
        .parse()
        .map_err(|_| format!("invalid integer value '{raw}' for {flag}"))?;
    if v == 0 {
        return Err(format!("{flag} must be greater than zero"));
    }
    Ok(v)
}

fn parse_budget_bytes(raw: &str) -> Result<usize, String> {
    let mib: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer MiB value '{raw}' for --max-memory-mib"))?;
    if mib == 0 {
        return Err("--max-memory-mib must be greater than zero".into());
    }
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| "--max-memory-mib value overflows address space".into())
}

fn parse_mask_id_csv(raw: &str) -> Result<Vec<u32>, String> {
    if raw.trim().is_empty() {
        return Err("--material-mask-ids requires at least one 1-based ID".into());
    }
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let id: u32 = tok
            .trim()
            .parse()
            .map_err(|_| format!("invalid material ID '{tok}' in --material-mask-ids"))?;
        if id == 0 {
            return Err("material IDs are 1-based (0 is reserved for background)".into());
        }
        out.push(id);
    }
    Ok(out)
}

#[derive(Debug)]
struct ParsedConditionCmd {
    fixture: String,
    out_dir: PathBuf,
    size: u32,
    master: bool,
    cond: ConditioningOptions,
    limits: RenderLimits,
}

fn parse_condition_cmd(tail: &[String]) -> Result<ParsedConditionCmd, String> {
    if tail.len() < 2 {
        return Err("usage: armature condition cuirass <out_dir> [options]".into());
    }
    let fixture = tail[0].clone();
    if fixture != "cuirass" {
        return Err(format!("unknown fixture '{fixture}'; supported: cuirass"));
    }
    let out_dir = PathBuf::from(&tail[1]);

    let mut size = 1024u32;
    let mut master = false;
    let mut cond = ConditioningOptions::default();
    let mut limits = RenderLimits::default();
    let mut saw_mask_flag = false;

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--master" => {
                master = true;
                i += 1;
            }
            "--include-shader-proxies" => {
                cond.render.include_shader_proxies = true;
                i += 1;
            }
            "--no-flat-color" => {
                cond.render.flat_color = false;
                i += 1;
            }
            "--no-material-palette" => {
                cond.material_palette_png = false;
                i += 1;
            }
            "--no-depth-gray16" => {
                cond.depth_gray16_png = false;
                i += 1;
            }
            "--camera-normals" => {
                cond.camera_normals_png = true;
                i += 1;
            }
            "--material-masks" => {
                if saw_mask_flag {
                    return Err(
                        "specify at most one of --material-masks or --material-mask-ids".into(),
                    );
                }
                saw_mask_flag = true;
                cond.material_masks = MaterialMaskSelection::UsedInScene;
                i += 1;
            }
            "--material-mask-ids" => {
                if saw_mask_flag {
                    return Err(
                        "specify at most one of --material-masks or --material-mask-ids".into(),
                    );
                }
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --material-mask-ids")?;
                saw_mask_flag = true;
                cond.material_masks = MaterialMaskSelection::SelectedIds(parse_mask_id_csv(val)?);
                i += 2;
            }
            "--depth-range" => {
                let val = tail.get(i + 1).ok_or("missing value after --depth-range")?;
                cond.depth_range_mode = match val.as_str() {
                    "scene" => DepthPngRangeMode::SharedSceneBounds,
                    "clip" => DepthPngRangeMode::SharedCameraClip,
                    _ => {
                        return Err(format!(
                            "invalid --depth-range '{val}'; expected 'scene' or 'clip'"
                        ))
                    }
                };
                i += 2;
            }
            "--size" => {
                let val = tail.get(i + 1).ok_or("missing value after --size")?;
                size = parse_positive_u32("--size", val)?;
                i += 2;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = limits.with_max_working_bytes(parse_budget_bytes(val)?);
                i += 2;
            }
            other => return Err(format!("unknown condition option '{other}'; use --help")),
        }
    }

    Ok(ParsedConditionCmd {
        fixture,
        out_dir,
        size,
        master,
        cond,
        limits,
    })
}

pub(crate) fn run_condition_scene(
    scene: &Scene,
    out_dir: &Path,
    size: u32,
    cond: &ConditioningOptions,
    limits: RenderLimits,
) -> Result<(), String> {
    let tris = validate_closed_surface_scene(scene)?;
    let mut cfg = FramingConfig::square(size);
    cfg.include_shader_proxies = cond.render.include_shader_proxies;
    let stats = render_and_write_conditioning(out_dir, scene, &cfg, cond, limits)?;
    let total_fg: usize = stats.iter().map(|(_, c, _)| *c).sum();
    println!(
        "{} parts; {} triangles; conditioned 6 views at {}x{} ({} foreground px) -> {}",
        scene.parts.len(),
        tris,
        size,
        size,
        total_fg,
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_compare(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err("usage: armature compare cuirass <out_dir> [options]".into());
    }
    if tail[0] != "cuirass" {
        return Err(format!("unknown fixture '{}'; supported: cuirass", tail[0]));
    }
    let out_dir = PathBuf::from(&tail[1]);
    let mut size = 1024u32;
    let mut policy = FramingPolicy::UnionBounds;
    let mut include_proxies = false;
    let mut write_diff_masks = true;
    let mut limits = RenderLimits::default();

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--size" => {
                let val = tail.get(i + 1).ok_or("missing value after --size")?;
                size = parse_positive_u32("--size", val)?;
                i += 2;
            }
            "--framing" => {
                let val = tail.get(i + 1).ok_or("missing value after --framing")?;
                policy = match val.as_str() {
                    "union" => FramingPolicy::UnionBounds,
                    "reference" => FramingPolicy::ReferenceBounds,
                    _ => {
                        return Err(format!(
                            "invalid --framing '{val}'; expected 'union' or 'reference'"
                        ))
                    }
                };
                i += 2;
            }
            "--include-shader-proxies" => {
                include_proxies = true;
                i += 1;
            }
            "--no-diff-masks" => {
                write_diff_masks = false;
                i += 1;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = limits.with_max_working_bytes(parse_budget_bytes(val)?);
                i += 2;
            }
            other => return Err(format!("unknown compare option '{other}'; use --help")),
        }
    }

    let game = build_validated_cuirass(false)?;
    let master = build_validated_cuirass(true)?;
    let mut cfg = ComparisonConfig::square(size);
    cfg.framing.include_shader_proxies = include_proxies;
    cfg.framing_policy = policy;
    cfg.write_diff_masks = write_diff_masks;

    let report = compare_and_write_six_views(&out_dir, &game, &master, &cfg, limits)?;
    println!(
        "compared cuirass game ({} tris) vs master ({} tris) at {}x{} ({}): mean_IoU={:.6}, min_IoU={:.6}, depth_MAE={:.6} u, out_of_frame={} -> {}",
        report.reference_summary.total_triangles,
        report.candidate_summary.total_triangles,
        size,
        size,
        report.framing_policy.slug(),
        report.mean_silhouette_iou.unwrap_or(0.0),
        report.min_silhouette_iou.unwrap_or(0.0),
        report.global_depth_mae.unwrap_or(0.0),
        report.any_out_of_frame,
        out_dir.display()
    );
    Ok(())
}

pub(crate) fn run_args(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        println!("{HELP_TEXT}");
        return Ok(());
    }
    match args[0].as_str() {
        "condition" => {
            let parsed = parse_condition_cmd(&args[1..])?;
            debug_assert_eq!(parsed.fixture, "cuirass");
            let scene = build_validated_cuirass(parsed.master)?;
            run_condition_scene(
                &scene,
                &parsed.out_dir,
                parsed.size,
                &parsed.cond,
                parsed.limits,
            )
        }
        "compare" => parse_and_run_compare(&args[1..]),
        "build" | "validate" => {
            let (output, master) = match args {
                [cmd, fixture, path] if cmd == "build" && fixture == "cuirass" => {
                    (Some(path), false)
                }
                [cmd, fixture, path, flag]
                    if cmd == "build" && fixture == "cuirass" && flag == "--master" =>
                {
                    (Some(path), true)
                }
                [cmd, fixture] if cmd == "validate" && fixture == "cuirass" => (None, false),
                [cmd, fixture, flag]
                    if cmd == "validate" && fixture == "cuirass" && flag == "--master" =>
                {
                    (None, true)
                }
                _ => return Err("invalid command; use --help".into()),
            };
            let s = build_validated_cuirass(master)?;
            println!(
                "{} parts; {} triangles",
                s.parts.len(),
                s.parts
                    .iter()
                    .map(|p| p.mesh.triangles.len())
                    .sum::<usize>()
            );
            if let Some(path) = output {
                let p = Path::new(path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                let data = armature_export::glb(&s, Limits::default())?;
                fs::write(p, data).map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        _ => Err("invalid command; use --help".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run_args(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::{Material, Mesh, Part};

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn cli_preserves_unrelated_files_in_output_directories() {
        let root = env::temp_dir().join(format!("armature_cli_outputs_{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (cmd, manifest) in [
            ("condition", "conditioning_manifest.json"),
            ("compare", "comparison_manifest.json"),
        ] {
            let out = root.join(cmd);
            fs::create_dir(&out).unwrap();
            let sentinel = out.join("cuirass.glb");
            let args = svec(&[cmd, "cuirass", out.to_str().unwrap(), "--size", "32"]);

            fs::write(&sentinel, b"unrelated export").unwrap();
            assert!(run_args(&args).unwrap_err().contains("refusing to replace"));
            assert_eq!(fs::read(&sentinel).unwrap(), b"unrelated export");
            assert!(!out.join(manifest).exists());

            fs::remove_file(&sentinel).unwrap();
            run_args(&args).unwrap();
            let previous = fs::read(out.join(manifest)).unwrap();
            let extra = out.join("front_user_notes.png");
            fs::write(&extra, b"unrelated image").unwrap();
            assert!(run_args(&args).unwrap_err().contains("refusing to replace"));
            assert_eq!(fs::read(&extra).unwrap(), b"unrelated image");
            assert_eq!(fs::read(out.join(manifest)).unwrap(), previous);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cli_condition_compare_proxy_and_negative_staging_safety() {
        let root = env::temp_dir().join(format!("armature_cli_w2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // 1. Existing validate + build commands remain compatible (including nested parent creation)
        assert!(run_args(&svec(&["--help"])).is_ok());
        assert!(run_args(&svec(&["validate", "cuirass"])).is_ok());
        let glb_out = root.join("nested/cuirass.glb");
        assert!(run_args(&svec(&["build", "cuirass", glb_out.to_str().unwrap()])).is_ok());
        assert!(glb_out.is_file());

        // 2. Negative CLI checks: bad size, bad budget, unknown flag, bad mask ID -> fail without publishing manifest!
        let fail_dir = root.join("never_created");
        for bad in [
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--size",
                "0",
            ],
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--size",
                "notanumber",
            ],
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--size",
                "4096",
            ],
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--size",
                "512",
                "--max-memory-mib",
                "2",
            ],
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--unknown-flag",
            ],
            vec![
                "condition",
                "cuirass",
                fail_dir.to_str().unwrap(),
                "--material-mask-ids",
                "99",
            ],
        ] {
            assert!(
                run_args(&svec(&bad)).is_err(),
                "expected failure for {bad:?}"
            );
            assert!(
                !fail_dir.join("conditioning_manifest.json").exists(),
                "failed run must never publish a manifest!"
            );
        }

        // 3. Failed output target (existing regular file passed as out_dir) leaves file intact and fails cleanly!
        let blocking_file = root.join("not_a_dir.txt");
        fs::write(&blocking_file, b"sentinel").unwrap();
        assert!(run_args(&svec(&[
            "condition",
            "cuirass",
            blocking_file.to_str().unwrap(),
            "--size",
            "64"
        ]))
        .is_err());
        assert_eq!(fs::read(&blocking_file).unwrap(), b"sentinel");

        // 4. Deterministic byte-for-byte repeat across two directories
        let d1 = root.join("cond_run_a");
        let d2 = root.join("cond_run_b");
        for d in [&d1, &d2] {
            run_args(&svec(&[
                "condition",
                "cuirass",
                d.to_str().unwrap(),
                "--size",
                "64",
                "--camera-normals",
                "--material-masks",
            ]))
            .unwrap();
        }
        let entries_a: Vec<_> = fs::read_dir(&d1)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert!(d1.join("conditioning_manifest.json").is_file());
        for fname in entries_a {
            assert_eq!(
                fs::read(d1.join(&fname)).unwrap(),
                fs::read(d2.join(&fname)).unwrap()
            );
        }

        // 5. Failed subsequent run targeting an existing valid directory preserves prior valid manifest intact!
        let manifest_before = fs::read(d1.join("conditioning_manifest.json")).unwrap();
        assert!(run_args(&svec(&[
            "condition",
            "cuirass",
            d1.to_str().unwrap(),
            "--size",
            "1024",
            "--max-memory-mib",
            "4",
        ]))
        .is_err());
        assert_eq!(
            fs::read(d1.join("conditioning_manifest.json")).unwrap(),
            manifest_before
        );

        // 6. Exercise --include-shader-proxies on a synthetic scene containing Role::ShaderProxy!
        let mut synth = armature_geometry::cuirass(false).unwrap();
        synth.parts.push(Part {
            name: "djinn_heat_shroud_proxy".into(),
            material: 1,
            role: Role::ShaderProxy,
            attachment: Some("chest".into()),
            mesh: Mesh {
                positions: vec![
                    [12.0, -6.0, 56.0],
                    [12.0, 6.0, 56.0],
                    [12.0, 6.0, 68.0],
                    [12.0, -6.0, 68.0],
                ],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
            },
        });
        // Add an extra unused material to confirm IDs stay stable
        synth.materials.push(Material {
            name: "proxy_glass".into(),
            base_color: [0.2, 0.8, 0.9, 1.0],
            metallic: 0.0,
            roughness: 0.1,
        });
        let p_excl = root.join("proxy_excluded");
        let p_incl = root.join("proxy_included");
        let cond_excl = ConditioningOptions::default();
        let mut cond_incl = ConditioningOptions::default();
        cond_incl.render.include_shader_proxies = true;
        run_condition_scene(&synth, &p_excl, 64, &cond_excl, RenderLimits::default()).unwrap();
        run_condition_scene(&synth, &p_incl, 64, &cond_incl, RenderLimits::default()).unwrap();
        assert_ne!(
            fs::read(p_excl.join("front_depth.f32")).unwrap(),
            fs::read(p_incl.join("front_depth.f32")).unwrap(),
            "ShaderProxy inclusion must alter front conditioning output on synthetic proxy scene"
        );

        // 7. CLI compare subcommand
        let cmp_dir = root.join("cmp_out");
        run_args(&svec(&[
            "compare",
            "cuirass",
            cmp_dir.to_str().unwrap(),
            "--size",
            "64",
        ]))
        .unwrap();
        assert!(cmp_dir.join("comparison_manifest.json").is_file());
        assert!(cmp_dir.join("front_diff_mask.png").is_file());

        let _ = fs::remove_dir_all(&root);
    }
}
