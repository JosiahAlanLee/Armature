use armature_core::{Limits, Role, Scene};
use armature_geometry::{
    fixture_names_csv, lookup_fixture,
    socket::{filter_scene_by_role, sockets_manifest_json},
    validate::validate_closed_solid,
};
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
Armature headless procedural asset compiler (v0.1 / Wave 3)

Usage:
  armature validate <fixture> [--master]
  armature build <fixture> <output.glb> [--master] [--proxies-only | --surfaces-only]
  armature sockets <fixture> <output.json>
  armature condition <fixture> <out_dir> [options]
  armature compare <fixture> <out_dir> [options]

Fixtures (constructed procedurally in memory):
  cuirass         Structural Armored Djinn Cuirass 01 baseline (22 parts)
  helmet          Hollow Armored Djinn helmet + gorget + recessed inlays + visor ShaderProxy
  helmet_cuirass  Combined world-space Cuirass 01 + Helmet + Gorget alignment assembly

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

Compare options (compares game reference vs master candidate on shared cameras):
  --size <px>                   Square viewport size in pixels (default: 1024)
  --framing <union|reference>   Shared camera framing policy (default: union)
  --include-shader-proxies      Include Role::ShaderProxy parts
  --no-diff-masks               Omit lossless RGB8 per-view silhouette diff masks
  --max-memory-mib <mib>        Working-buffer budget in MiB (default: 128)

Notes:
  Fixtures are constructed procedurally in memory (arbitrary GLB import is not yet supported).
  Condition and compare stage outputs beside <out_dir> before publishing.
  Use a new or empty directory, or an Armature output bundle with no extra files.";

fn validate_scene_solids(scene: &Scene) -> Result<(usize, usize), String> {
    scene.validate(Limits::default())?;
    let mut surf_tris = 0usize;
    let mut proxy_tris = 0usize;
    for p in &scene.parts {
        validate_closed_solid(&p.mesh, 250_000, 400_000)
            .map_err(|e| format!("part '{}' failed closed-solid validation: {e}", p.name))?;
        match p.role {
            Role::Surface => surf_tris += p.mesh.triangles.len(),
            Role::ShaderProxy => proxy_tris += p.mesh.triangles.len(),
        }
    }
    Ok((surf_tris, proxy_tris))
}

fn build_validated_fixture(fixture_name: &str, master: bool) -> Result<Scene, String> {
    let desc = lookup_fixture(fixture_name)?;
    let scene = (desc.build)(master)?;
    validate_scene_solids(&scene)?;
    Ok(scene)
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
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
        return Err(format!(
            "usage: armature condition <fixture> <out_dir> [options] (fixtures: {})",
            fixture_names_csv()
        ));
    }
    let fixture = tail[0].clone();
    lookup_fixture(&fixture)?;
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
    scene.validate(Limits::default())?;
    for p in &scene.parts {
        if p.role == Role::Surface && (!p.mesh.closed_edges() || p.mesh.signed_volume() <= 0.0) {
            return Err(format!("not a closed oriented shell: {}", p.name));
        }
    }
    let tris: usize = scene.parts.iter().map(|p| p.mesh.triangles.len()).sum();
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
        return Err(format!(
            "usage: armature compare <fixture> <out_dir> [options] (fixtures: {})",
            fixture_names_csv()
        ));
    }
    let fixture = &tail[0];
    lookup_fixture(fixture)?;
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

    let game = build_validated_fixture(fixture, false)?;
    let master = build_validated_fixture(fixture, true)?;
    let mut cfg = ComparisonConfig::square(size);
    cfg.framing.include_shader_proxies = include_proxies;
    cfg.framing_policy = policy;
    cfg.write_diff_masks = write_diff_masks;

    let report = compare_and_write_six_views(&out_dir, &game, &master, &cfg, limits)?;
    println!(
        "compared {fixture} game ({} tris) vs master ({} tris) at {}x{} ({}): mean_IoU={:.6}, min_IoU={:.6}, depth_MAE={:.6} u, out_of_frame={} -> {}",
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

fn parse_and_run_validate(tail: &[String]) -> Result<(), String> {
    let (fixture, master) = match tail {
        [f] => (f.as_str(), false),
        [f, flag] if flag == "--master" => (f.as_str(), true),
        _ => return Err("usage: armature validate <fixture> [--master]".into()),
    };
    let s = build_validated_fixture(fixture, master)?;
    let (surf_tris, proxy_tris) = validate_scene_solids(&s)?;
    if proxy_tris == 0 {
        println!("{} parts; {} triangles", s.parts.len(), surf_tris);
    } else {
        println!(
            "{} parts; {} surface triangles; {} proxy triangles ({} total)",
            s.parts.len(),
            surf_tris,
            proxy_tris,
            surf_tris + proxy_tris
        );
    }
    Ok(())
}

fn parse_and_run_build(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err(
            "usage: armature build <fixture> <output.glb> [--master] [--proxies-only | --surfaces-only]"
                .into(),
        );
    }
    let fixture = &tail[0];
    let out_path = Path::new(&tail[1]);
    let mut master = false;
    let mut role_filter: Option<Role> = None;

    for flag in &tail[2..] {
        match flag.as_str() {
            "--master" => master = true,
            "--proxies-only" => {
                if role_filter.is_some() {
                    return Err("cannot combine --proxies-only and --surfaces-only".into());
                }
                role_filter = Some(Role::ShaderProxy);
            }
            "--surfaces-only" => {
                if role_filter.is_some() {
                    return Err("cannot combine --proxies-only and --surfaces-only".into());
                }
                role_filter = Some(Role::Surface);
            }
            _ => return Err(format!("invalid build flag '{flag}'; use --help")),
        }
    }

    let base_scene = build_validated_fixture(fixture, master)?;
    let export_scene = match role_filter {
        Some(role) => filter_scene_by_role(&base_scene, role, true)?,
        None => base_scene,
    };
    let (surf_tris, proxy_tris) = validate_scene_solids(&export_scene)?;
    if proxy_tris == 0 {
        println!(
            "{} parts; {} triangles",
            export_scene.parts.len(),
            surf_tris
        );
    } else {
        println!(
            "{} parts; {} surface triangles; {} proxy triangles ({} total)",
            export_scene.parts.len(),
            surf_tris,
            proxy_tris,
            surf_tris + proxy_tris
        );
    }
    ensure_parent_dir(out_path)?;
    let data = armature_export::glb(&export_scene, Limits::default())?;
    fs::write(out_path, data).map_err(|e| e.to_string())
}

fn parse_and_run_sockets(tail: &[String]) -> Result<(), String> {
    let [fixture, out_raw] = tail else {
        return Err("usage: armature sockets <fixture> <output.json>".into());
    };
    let desc = lookup_fixture(fixture)?;
    let sockets = (desc.sockets)();
    let json = sockets_manifest_json(desc.name, &sockets)?;
    let out_path = Path::new(out_raw);
    ensure_parent_dir(out_path)?;
    fs::write(out_path, json).map_err(|e| e.to_string())?;
    println!("{} sockets -> {}", sockets.len(), out_path.display());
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
            let scene = build_validated_fixture(&parsed.fixture, parsed.master)?;
            run_condition_scene(
                &scene,
                &parsed.out_dir,
                parsed.size,
                &parsed.cond,
                parsed.limits,
            )
        }
        "compare" => parse_and_run_compare(&args[1..]),
        "validate" => parse_and_run_validate(&args[1..]),
        "build" => parse_and_run_build(&args[1..]),
        "sockets" => parse_and_run_sockets(&args[1..]),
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
    use armature_render::render_six_views;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn cli_preserves_unrelated_files_in_output_directories() {
        let root = env::temp_dir().join(format!("armature_cli_outputs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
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

        assert!(run_args(&svec(&["--help"])).is_ok());
        assert!(run_args(&svec(&["validate", "cuirass"])).is_ok());
        let glb_out = root.join("nested/cuirass.glb");
        assert!(run_args(&svec(&["build", "cuirass", glb_out.to_str().unwrap()])).is_ok());
        assert!(glb_out.is_file());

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
            vec!["validate", "unknown_fixture_name"],
        ] {
            assert!(
                run_args(&svec(&bad)).is_err(),
                "expected failure for {bad:?}"
            );
            assert!(!fail_dir.join("conditioning_manifest.json").exists());
        }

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
        for fname in entries_a {
            assert_eq!(
                fs::read(d1.join(&fname)).unwrap(),
                fs::read(d2.join(&fname)).unwrap()
            );
        }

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
            fs::read(p_incl.join("front_depth.f32")).unwrap()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn wave3_helmet_cli_proxy_equivalence_and_lod_regression_gates() {
        let root = env::temp_dir().join(format!("armature_cli_w3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // 1. CLI validate, build (full & --proxies-only), and sockets for `helmet`
        run_args(&svec(&["validate", "helmet"])).unwrap();
        run_args(&svec(&["validate", "helmet", "--master"])).unwrap();
        let h_glb = root.join("helmet.glb");
        let hp_glb = root.join("helmet-proxy.glb");
        let hs_json = root.join("helmet-sockets.json");
        run_args(&svec(&["build", "helmet", h_glb.to_str().unwrap()])).unwrap();
        run_args(&svec(&[
            "build",
            "helmet",
            hp_glb.to_str().unwrap(),
            "--proxies-only",
        ]))
        .unwrap();
        run_args(&svec(&["sockets", "helmet", hs_json.to_str().unwrap()])).unwrap();
        assert!(h_glb.is_file() && hp_glb.is_file() && hs_json.is_file());
        assert!(fs::metadata(&h_glb).unwrap().len() > fs::metadata(&hp_glb).unwrap().len());

        // 2. W3-G5 requirement: excluding proxies leaves surface geometry and ALL default pass buffers
        // bit-for-bit identical to an equivalent surface-only scene!
        let full_helmet = armature_geometry::helmet(false).unwrap();
        let surface_only = filter_scene_by_role(&full_helmet, Role::Surface, true).unwrap();
        let cfg = FramingConfig::square(96);
        let ropts = armature_render::RenderOptions::default(); // include_shader_proxies = false
        let views_full =
            render_six_views(&full_helmet, &cfg, ropts, RenderLimits::default()).unwrap();
        let views_surf =
            render_six_views(&surface_only, &cfg, ropts, RenderLimits::default()).unwrap();
        assert_eq!(
            views_full, views_surf,
            "default pass buffers must match surface-only scene identically"
        );

        // Also verify CLI --include-shader-proxies changes front conditioning pass on `helmet`
        // (since visor_void_proxy is visible through the open faceless pointed-arch portal!):
        let c_default = root.join("helmet_default");
        let c_proxy = root.join("helmet_proxy");
        run_args(&svec(&[
            "condition",
            "helmet",
            c_default.to_str().unwrap(),
            "--size",
            "96",
        ]))
        .unwrap();
        run_args(&svec(&[
            "condition",
            "helmet",
            c_proxy.to_str().unwrap(),
            "--size",
            "96",
            "--include-shader-proxies",
        ]))
        .unwrap();
        assert_ne!(
            fs::read(c_default.join("front_material_id.png")).unwrap(),
            fs::read(c_proxy.join("front_material_id.png")).unwrap(),
            "visor_void_proxy must appear through open helmet portal when --include-shader-proxies is set"
        );

        // 3. W3-G7 LOD comparison gate on `helmet` (game vs master, shared cameras, proxies excluded):
        let game_h = armature_geometry::helmet(false).unwrap();
        let master_h = armature_geometry::helmet(true).unwrap();
        let cmp = armature_render::compare::compare_scenes_six_views(
            &game_h,
            &master_h,
            &ComparisonConfig::square(256),
            RenderLimits::default(),
        )
        .unwrap();
        assert!(!cmp.any_out_of_frame);
        assert!(
            cmp.mean_silhouette_iou.unwrap() >= 0.98,
            "mean IoU {} < 0.98",
            cmp.mean_silhouette_iou.unwrap()
        );
        assert!(
            cmp.min_silhouette_iou.unwrap() >= 0.95,
            "min IoU {} < 0.95",
            cmp.min_silhouette_iou.unwrap()
        );
        assert!(
            cmp.global_depth_mae.unwrap() <= 0.10,
            "depth MAE {} > 0.10",
            cmp.global_depth_mae.unwrap()
        );

        // 4. W3-G2 / W3-G4 requirement: render pointed-arch recessed panel + curved molding test fixture
        let motif = armature_geometry::recess::build_pointed_arch_recess_motif(
            [0.0, 0.0, 80.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            5.0,
            10.0,
            3.0,
            4.5,
            8.2,
            armature_geometry::recess::RecessClearancePolicy {
                recess_depth: 0.42,
                inlay_thickness: 0.45,
                back_clearance: 0.14,
                floor_thickness: 0.42,
                lateral_uv_margin: 0.08,
            },
            false,
        )
        .unwrap();
        let motif_scene = Scene {
            materials: vec![
                Material {
                    name: "bronze".into(),
                    base_color: [0.36, 0.19, 0.08, 1.0],
                    metallic: 0.82,
                    roughness: 0.42,
                },
                Material {
                    name: "ceramic".into(),
                    base_color: [0.04, 0.27, 0.28, 1.0],
                    metallic: 0.14,
                    roughness: 0.30,
                },
            ],
            parts: vec![
                Part {
                    name: "frame".into(),
                    material: 0,
                    role: Role::Surface,
                    attachment: None,
                    mesh: motif.panel.outer_frame,
                },
                Part {
                    name: "floor".into(),
                    material: 0,
                    role: Role::Surface,
                    attachment: None,
                    mesh: motif.panel.pocket_floor,
                },
                Part {
                    name: "inlay".into(),
                    material: 1,
                    role: Role::Surface,
                    attachment: None,
                    mesh: motif.panel.inset_inlay,
                },
                Part {
                    name: "arch_molding".into(),
                    material: 0,
                    role: Role::Surface,
                    attachment: None,
                    mesh: motif.arch_molding,
                },
            ],
        };
        let motif_views = render_six_views(
            &motif_scene,
            &FramingConfig::square(96),
            ropts,
            RenderLimits::default(),
        )
        .unwrap();
        assert!(motif_views.iter().all(|(_, p)| p.covered_pixels > 0));
        let front_pass = &motif_views
            .iter()
            .find(|(v, _)| v.slug() == "front")
            .unwrap()
            .1;
        assert!(
            front_pass.material_id.contains(&1),
            "bronze frame/arch must be visible in front view"
        );
        assert!(
            front_pass.material_id.contains(&2),
            "recessed ceramic inlay must be visible in front view"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
