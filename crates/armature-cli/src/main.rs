mod preview;
mod reference;

use armature_core::{Limits, Role, Scene};
use armature_export::{
    glb_with_unit_scale, verify_animated_glb_pose_reconstruction, AnimatedGlbInput,
    TexturedGlbInput, MAP_UNITS_PER_METRE,
};
use armature_geometry::{
    fixture_names_csv, lookup_fixture,
    socket::{filter_scene_by_role, sockets_manifest_json},
    validate::validate_closed_solid,
};
use armature_recipe::Recipe;
use armature_render::{
    compare::{compare_and_write_six_views, ComparisonConfig, FramingPolicy},
    encode::{decode_rgb8_atlas_png, render_and_write_conditioning_with_fingerprint},
    ConditioningOptions, DepthPngRangeMode, FramingConfig, MaterialMaskSelection, RenderLimits,
};
use armature_rig::{
    audit_motion_and_write_bundle, build_deformable_limb_bundle, build_rig_fixture,
    evaluate_posed_scene, load_rig_bundle, retarget_animations, write_pose_bundle,
    write_rig_bundle, OptionalAtlasInput, PoseBundleOptions, RetargetMap, RigLimits, SceneBindings,
};
use armature_surface::{
    bake_master_to_game, json::parse_json_bounded, load_bake_bundle, load_candidates_manifest,
    load_surface_mesh_set, reproject::reproject_source_limits, reproject_to_surface,
    scene_surface_fingerprint, synthesize_seamless_material_tile, unwrap_scene, write_bake_bundle,
    write_reproject_bundle, write_synthetic_oracle_candidates_with_limits, write_unwrap_bundle,
    BakeConfig, MaterialTileSet, ReprojectConfig, SurfaceLimits, UnwrapConfig, SURFACE_SCHEMA_V01,
};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Mutex, OnceLock},
};

const HELP_TEXT: &str = "\
Armature headless procedural asset, surface & articulation compiler (v0.1 / Wave 5)

Usage (<fixture> is a built-in fixture name or a path to a recipe .json; see docs/recipes.md):
  armature validate <fixture> [--master]
  armature build <fixture> <output.glb> [--master] [--proxies-only | --surfaces-only] [--surface <surface_dir>] [--metres | --unit-scale <map_units_per_unit>] [--max-memory-mib <mib>]
  armature sockets <fixture> <output.json>
  armature preview <fixture> <output.png> [options]
  armature condition <fixture> <out_dir> [options]
  armature reference <fixture> <output.svg> --sheet <reference.json> [--clip <name> --frame <n>]
  armature compare <fixture> <out_dir> [options]
  armature unwrap <fixture> <out_dir> [--size <px>] [--padding <px>] [--chart-merge-angle <deg>] [--tight] [--master] [--max-memory-mib <mib>]
  armature bake <fixture> <out_dir> [--size <px>] [--uv <uv_dir>] [--ray-distance <u>] [--min-normal-cos <f>] [--no-ao] [--max-memory-mib <mib>]
  armature reproject <fixture> <out_dir> --uv <uv_dir> [--bake <bake_dir>] [--candidates <candidates.json> | --procedural | --emit-oracle <dir>] [--max-memory-mib <mib>]
  armature rig <fixture> <out_dir> [--max-memory-mib <mib>]
  armature validate-rig <fixture> --rig <rig_dir> [--master] [--max-memory-mib <mib>]
  armature retarget <target-fixture> <out_dir> --source-rig <rig_dir> --target-rig <rig_dir> --map <retarget.json> [--max-memory-mib <mib>]
  armature glb2iqm <input.glb> [<output.iqm> | --list] [--clip <name>] [--fps <fps>] [--map-units-per-unit <n>] [--up y|z]
  armature animate <fixture> <output.glb|output.iqm> [--format glb|iqm] [--atlas-skin <filename>] [--rig <rig_dir>] [--surface <surface_dir>] [--master] [--surfaces-only] [--metres | --unit-scale <map_units_per_unit>] [--max-memory-mib <mib>]
  armature pose <fixture> <out_dir> --rig <rig_dir> --clip <CLIP> (--frame <n> | --time <sec>) [--surface <surface_dir>] [--size <px>] [--include-shader-proxies] [--max-memory-mib <mib>]
  armature check-motion <fixture> <out_dir> --rig <rig_dir> [--size <px>] [--max-memory-mib <mib>]

Fixtures (constructed procedurally in memory):
  cuirass         Structural Armored Djinn Cuirass 01 baseline (22 parts)
  helmet          Hollow Armored Djinn helmet + gorget + recessed inlays + visor ShaderProxy
  helmet_cuirass  Combined world-space Cuirass 01 + Helmet + Gorget alignment assembly
  deformable_limb Synthetic 2-bone weighted cylindrical sleeve for LBS & seam tests (Wave 5)

Recipes (armature.recipe.v0.1 JSON; docs/recipes.md): pass the file path in place of a fixture,
e.g. examples/recipes/cage_lamp.json or examples/recipes/lever_switch.json (rigged).

Units: GLBs are written in map units (32 u = 1 m). --metres wraps the scene in one node scaled
by 1/32 for glTF tools that expect metres; vertex, joint and animation data are unchanged.

Preview options (a lit perspective picture for looking at the asset; glass is see-through):
  --clip <name>                 Show an animation clip as a sheet of posed frames
  --frame <n,n,...>             Frames to show (default: up to 8 spread over the clip)
  --turntable <views>           Show this many views around the asset, one row per frame
  --azimuth <deg>               Camera angle: 0 front (+X), 90 left side (+Y) (default: 35)
  --elevation <deg>             Camera height angle (default: 20)
  --focus <part>                Fill the frame with one part, leaving the rest in place
  --surface <surface_dir>       Shade with a finished texture bundle
  --rig <rig_dir>               Take the clip from a rig bundle instead of the recipe
  --size <px>                   Pixels per tile (default: 1024 for one tile, 448 for a sheet)
  --master                      Show the master-detail model
  --include-shader-proxies      Draw proxy volumes too

Condition options:
  --size <px>                   Square viewport size in pixels (default: 1024)
  --master                      Use master-tessellation procedural fixture
  --include-shader-proxies      Include Role::ShaderProxy parts in framing and passes
  --no-flat-color               Omit optional flat-shaded sRGB preview pass
  --no-material-palette         Omit opaque RGB8 material palette preview
  --no-depth-gray16             Omit shared-range Gray16 diffusion depth preview
  --depth-range <scene|clip>    Shared Gray16 depth range mode (default: scene)
  --surface-source              Bind game conditioning to its geometry for external candidate reprojection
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

Surface options (unwrap / bake / reproject / build --surface; default budget: 256 MiB):
  --size <px>                   Atlas resolution in {256, 512, 1024, 2048, 4096} (default: 2048)
  --padding <px>                Per-side island gutter padding in texels (default: 8 at 2048)
  --chart-merge-angle <deg>     Enable chart merging up to this angle in [0, 180)
  --tight                       Pack chart shapes, not boxes: finer texels, but a new layout
  --uv <uv_dir>                 Reuse validated unwrap bundle (required for reproject; optional for bake)
  --bake <bake_dir>             Compose validated master-to-game normal + ORM maps into reproject
  --ray-distance <u>            Bidirectional bake ray distance in map units (default: 0.5)
  --min-normal-cos <f>          Minimum normal cosine agreement for bake hits (default: 0.35)
  --no-ao                       Disable 12-ray local hemisphere Ambient Occlusion during bake
  --candidates <file.json>      External PPM/RGB8 candidate manifest (`armature.candidates.v0.1`)
  --procedural                  Tile-only procedural material fallback path (no external candidates)
  --emit-oracle <cand_dir>      Write synthetic rest-space 6-view PPM P6 oracle candidates + reproject
  --surface <surface_dir>       Export textured GLB 2.0 (`POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, PNGs)
  --max-memory-mib <mib>        Surface working-set budget in MiB (default: 256)";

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

fn recipe_registry() -> &'static Mutex<BTreeMap<String, Recipe>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<String, Recipe>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn registered_recipe(name: &str) -> Option<Recipe> {
    recipe_registry().lock().ok()?.get(name).cloned()
}

/// A target argument naming a `.json` file (or any existing file) is a recipe: load it, register
/// it under its own `name`, and return that name so manifests and stage-to-stage checks see a
/// clean identifier. Anything else passes through unchanged.
fn resolve_target_arg(arg: &str) -> Result<String, String> {
    if lookup_fixture(arg).is_ok() || arg == "deformable_limb" {
        return Ok(arg.to_string());
    }
    let path = Path::new(arg);
    if !(arg.ends_with(".json") || path.is_file()) {
        return Ok(arg.to_string());
    }
    let recipe = Recipe::load(path)?;
    if lookup_fixture(&recipe.name).is_ok() || recipe.name == "deformable_limb" {
        return Err(format!(
            "recipe name '{}' collides with a built-in fixture; rename the recipe",
            recipe.name
        ));
    }
    let name = recipe.name.clone();
    recipe_registry()
        .lock()
        .map_err(|_| "recipe registry poisoned".to_string())?
        .insert(name.clone(), recipe);
    Ok(name)
}

fn check_target(name: &str) -> Result<(), String> {
    if registered_recipe(name).is_some() {
        return Ok(());
    }
    lookup_fixture(name)
        .map(|_| ())
        .map_err(|e| format!("{e}, or a path to a recipe .json"))
}

fn build_target_scene(name: &str, master: bool) -> Result<Scene, String> {
    if let Some(recipe) = registered_recipe(name) {
        return recipe.build_scene(master);
    }
    let desc = lookup_fixture(name).map_err(|e| format!("{e}, or a path to a recipe .json"))?;
    (desc.build)(master)
}

fn rig_bundle_for(name: &str, limits: RigLimits) -> Result<armature_recipe::RigBundle, String> {
    match registered_recipe(name) {
        Some(recipe) => recipe.rig_bundle(limits),
        None => build_rig_fixture(name, limits),
    }
}

/// `--metres` or `--unit-scale <map_units_per_unit>` at `opts[i]`: returns the factor and how
/// many arguments it used, or `None` when `opts[i]` is not a units flag.
fn parse_units_flag(opts: &[String], i: usize) -> Result<Option<(f32, usize)>, String> {
    match opts[i].as_str() {
        "--metres" | "--meters" => Ok(Some((MAP_UNITS_PER_METRE, 1))),
        "--unit-scale" => {
            let v = opts.get(i + 1).ok_or("missing value after --unit-scale")?;
            let f: f32 = v
                .parse()
                .map_err(|_| format!("invalid --unit-scale '{v}' (map units per output unit)"))?;
            if !f.is_finite() || f <= 0.0 {
                return Err("--unit-scale must be a positive number".into());
            }
            Ok(Some((f, 2)))
        }
        _ => Ok(None),
    }
}

fn build_validated_fixture(fixture_name: &str, master: bool) -> Result<Scene, String> {
    let scene = build_target_scene(fixture_name, master)?;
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

fn parse_f32_flag(flag: &str, raw: &str) -> Result<f32, String> {
    let v: f32 = raw
        .parse()
        .map_err(|_| format!("invalid float value '{raw}' for {flag}"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite"));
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

fn parse_surface_limits_mib(raw: &str) -> Result<SurfaceLimits, String> {
    let mib: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer MiB value '{raw}' for --max-memory-mib"))?;
    SurfaceLimits::default().with_max_working_mib(mib)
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
    surface_source: bool,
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
    check_target(&fixture)?;
    let out_dir = PathBuf::from(&tail[1]);

    let mut size = 1024u32;
    let mut master = false;
    let mut surface_source = false;
    let mut cond = ConditioningOptions::default();
    let mut limits = RenderLimits::default();
    let mut saw_mask_flag = false;

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--surface-source" => {
                surface_source = true;
                i += 1;
            }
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

    if surface_source && (master || cond.render.include_shader_proxies) {
        return Err("--surface-source requires the game surface without shader proxies".into());
    }

    Ok(ParsedConditionCmd {
        fixture,
        out_dir,
        size,
        master,
        surface_source,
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
    surface_source: bool,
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
    let fingerprint = surface_source.then(|| scene_surface_fingerprint(scene));
    let stats = render_and_write_conditioning_with_fingerprint(
        out_dir,
        scene,
        &cfg,
        cond,
        limits,
        fingerprint.as_deref(),
    )?;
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
    check_target(fixture)?;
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

fn parse_and_run_unwrap(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err(format!(
            "usage: armature unwrap <fixture> <out_dir> [--size <px>] [--padding <px>] [--chart-merge-angle <deg>] [--tight] [--master] [--max-memory-mib <mib>] (fixtures: {})",
            fixture_names_csv()
        ));
    }
    let fixture = &tail[0];
    check_target(fixture)?;
    let out_dir = PathBuf::from(&tail[1]);

    let mut cfg = UnwrapConfig::default();
    let mut master = false;
    let mut limits = SurfaceLimits::default();

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--master" => {
                master = true;
                i += 1;
            }
            "--size" => {
                let val = tail.get(i + 1).ok_or("missing value after --size")?;
                cfg.atlas_size = parse_positive_u32("--size", val)?;
                i += 2;
            }
            "--padding" => {
                let val = tail.get(i + 1).ok_or("missing value after --padding")?;
                cfg.padding_texels = Some(parse_positive_u32("--padding", val)?);
                i += 2;
            }
            "--chart-merge-angle" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --chart-merge-angle")?;
                cfg.chart_merge_angle_deg = Some(parse_f32_flag("--chart-merge-angle", val)?);
                i += 2;
            }
            "--tight" => {
                cfg.tight_pack = true;
                i += 1;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_surface_limits_mib(val)?;
                i += 2;
            }
            other => return Err(format!("unknown unwrap option '{other}'; use --help")),
        }
    }
    cfg.resolved_padding()?;

    let scene = build_validated_fixture(fixture, master)?;
    let (surf, stats) = unwrap_scene(fixture, &scene, &cfg, limits)?;
    write_unwrap_bundle(&out_dir, &surf, &stats, limits)?;
    println!(
        "unwrapped {fixture}: {} charts, {}x{} (pad {}px, {} safe mips), occ={:.3}, mean_tpu={:.2}, L2_stretch={:.4} -> {}",
        stats.chart_count,
        stats.atlas_size,
        stats.atlas_size,
        stats.padding_texels,
        stats.effective_safe_mip_levels,
        stats.occupied_uv_fraction,
        stats.mean_texels_per_unit,
        stats.mean_l2_stretch,
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_bake(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err(format!(
            "usage: armature bake <fixture> <out_dir> [--size <px>] [--uv <uv_dir>] [--ray-distance <u>] [--min-normal-cos <f>] [--no-ao] [--max-memory-mib <mib>] (fixtures: {})",
            fixture_names_csv()
        ));
    }
    let fixture = &tail[0];
    check_target(fixture)?;
    let out_dir = PathBuf::from(&tail[1]);

    let mut size_opt: Option<u32> = None;
    let mut uv_dir: Option<PathBuf> = None;
    let mut cfg = BakeConfig::default();
    let mut limits = SurfaceLimits::default();

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--size" => {
                let val = tail.get(i + 1).ok_or("missing value after --size")?;
                size_opt = Some(parse_positive_u32("--size", val)?);
                i += 2;
            }
            "--uv" => {
                let val = tail.get(i + 1).ok_or("missing value after --uv")?;
                uv_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--ray-distance" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --ray-distance")?;
                cfg.max_ray_distance = parse_f32_flag("--ray-distance", val)?;
                i += 2;
            }
            "--min-normal-cos" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --min-normal-cos")?;
                cfg.min_normal_cos = parse_f32_flag("--min-normal-cos", val)?;
                i += 2;
            }
            "--no-ao" => {
                cfg.bake_ao = false;
                i += 1;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_surface_limits_mib(val)?;
                i += 2;
            }
            other => return Err(format!("unknown bake option '{other}'; use --help")),
        }
    }

    let game_scene = build_validated_fixture(fixture, false)?;
    let master_scene = build_validated_fixture(fixture, true)?;

    let surf = if let Some(ref udir) = uv_dir {
        let loaded = load_surface_mesh_set(udir, limits)?;
        if let Some(req_sz) = size_opt {
            if loaded.atlas_size != req_sz {
                return Err(format!(
                    "--size {req_sz} conflicts with --uv '{}' atlas_size {}",
                    udir.display(),
                    loaded.atlas_size
                ));
            }
        }
        loaded.validate(&game_scene, limits)?;
        loaded
    } else {
        let ucfg = UnwrapConfig {
            atlas_size: size_opt.unwrap_or(2048),
            ..UnwrapConfig::default()
        };
        ucfg.resolved_padding()?;
        unwrap_scene(fixture, &game_scene, &ucfg, limits)?.0
    };

    let bake = bake_master_to_game(&game_scene, &master_scene, &surf, &cfg, limits)?;
    write_bake_bundle(&out_dir, &surf, &bake, limits)?;
    let hit_pct = if bake.total_covered_texels > 0 {
        100.0 * (bake.total_valid_hits as f64) / (bake.total_covered_texels as f64)
    } else {
        0.0
    };
    println!(
        "baked {fixture} master->game at {}x{}: {}/{} valid texels ({hit_pct:.2}%), {} rejected, {} misses -> {}",
        bake.atlas_size,
        bake.atlas_size,
        bake.total_valid_hits,
        bake.total_covered_texels,
        bake.total_rejected_incompatible,
        bake.total_ray_misses,
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_reproject(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err(format!(
            "usage: armature reproject <fixture> <out_dir> --uv <uv_dir> [--bake <bake_dir>] [--candidates <file.json> | --procedural | --emit-oracle <dir>] (fixtures: {})",
            fixture_names_csv()
        ));
    }
    let fixture = &tail[0];
    check_target(fixture)?;
    let out_dir = PathBuf::from(&tail[1]);

    let mut uv_dir: Option<PathBuf> = None;
    let mut bake_dir: Option<PathBuf> = None;
    let mut candidates_json: Option<PathBuf> = None;
    let mut procedural_only = false;
    let mut emit_oracle_dir: Option<PathBuf> = None;
    let mut oracle_size = 512u32;
    let mut limits = SurfaceLimits::default();

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--uv" => {
                let val = tail.get(i + 1).ok_or("missing value after --uv")?;
                uv_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--bake" => {
                let val = tail.get(i + 1).ok_or("missing value after --bake")?;
                bake_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--candidates" => {
                let val = tail.get(i + 1).ok_or("missing value after --candidates")?;
                candidates_json = Some(PathBuf::from(val));
                i += 2;
            }
            "--procedural" => {
                procedural_only = true;
                i += 1;
            }
            "--emit-oracle" => {
                let val = tail.get(i + 1).ok_or("missing value after --emit-oracle")?;
                emit_oracle_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--oracle-size" => {
                let val = tail.get(i + 1).ok_or("missing value after --oracle-size")?;
                oracle_size = parse_positive_u32("--oracle-size", val)?;
                i += 2;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_surface_limits_mib(val)?;
                i += 2;
            }
            other => return Err(format!("unknown reproject option '{other}'; use --help")),
        }
    }

    let udir = uv_dir.ok_or("reproject requires --uv <uv_dir>")?;
    let source_modes = usize::from(candidates_json.is_some())
        + usize::from(procedural_only)
        + usize::from(emit_oracle_dir.is_some());
    if source_modes != 1 {
        return Err(
            "reproject requires exactly one source mode: --candidates <candidates.json>, --procedural, or --emit-oracle <dir>"
                .into(),
        );
    }

    let game_scene = build_validated_fixture(fixture, false)?;
    let surf = load_surface_mesh_set(&udir, limits)?;
    surf.validate(&game_scene, limits)?;

    let bake_opt = match bake_dir {
        Some(ref bdir) => Some(load_bake_bundle(bdir, &surf, limits)?),
        None => None,
    };

    let source_limits = reproject_source_limits(&surf, bake_opt.as_ref(), limits)?;
    let (cands, tiles_opt) = if procedural_only {
        let tile_bytes = game_scene
            .materials
            .len()
            .checked_mul(128 * 128 * 3)
            .ok_or("procedural tile budget overflow")?;
        if tile_bytes > source_limits.max_working_bytes {
            return Err("procedural tiles exceed remaining max_working_bytes".into());
        }
        let tiles = game_scene
            .materials
            .iter()
            .map(|m| synthesize_seamless_material_tile(&m.name, m.base_color, 128))
            .collect();
        (
            Vec::new(),
            Some(MaterialTileSet {
                tiles,
                texels_per_unit: 16.0,
            }),
        )
    } else if let Some(ref odir) = emit_oracle_dir {
        write_synthetic_oracle_candidates_with_limits(
            odir,
            fixture,
            &game_scene,
            oracle_size,
            source_limits,
        )?;
        load_candidates_manifest(
            &odir.join("candidates.json"),
            fixture,
            &game_scene,
            source_limits,
        )?
    } else {
        let cpath = candidates_json.unwrap();
        load_candidates_manifest(&cpath, fixture, &game_scene, source_limits)?
    };

    let reproj = reproject_to_surface(
        &game_scene,
        &surf,
        &cands,
        tiles_opt.as_ref(),
        bake_opt.as_ref(),
        &ReprojectConfig::default(),
        limits,
    )?;
    drop((cands, tiles_opt, bake_opt));
    write_reproject_bundle(&out_dir, &surf, &reproj, limits)?;

    let obs: usize = reproj.part_reports.iter().map(|r| r.observed_texels).sum();
    let tile_fb: usize = reproj
        .part_reports
        .iter()
        .map(|r| r.tile_fallback_texels)
        .sum();
    println!(
        "reprojected {fixture} at {}x{}: {} observed px, {} material_tile fallback px, seam_MAE {:.5}->{:.5} -> {}",
        reproj.atlas_size,
        reproj.atlas_size,
        obs,
        tile_fb,
        reproj.seam_rgb_mae_before,
        reproj.seam_rgb_mae_after,
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_build(tail: &[String]) -> Result<(), String> {
    if tail.len() < 2 {
        return Err(
            "usage: armature build <fixture> <output.glb> [--master] [--proxies-only | --surfaces-only] [--surface <surface_dir>]"
                .into(),
        );
    }
    let fixture = &tail[0];
    let out_path = Path::new(&tail[1]);
    let mut master = false;
    let mut role_filter: Option<Role> = None;
    let mut surface_dir: Option<PathBuf> = None;
    let mut surf_limits = SurfaceLimits::default();
    let mut unit_scale = 1.0f32;

    let mut i = 2usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--master" => {
                master = true;
                i += 1;
            }
            "--proxies-only" => {
                if role_filter.is_some() {
                    return Err("cannot combine --proxies-only and --surfaces-only".into());
                }
                role_filter = Some(Role::ShaderProxy);
                i += 1;
            }
            "--surfaces-only" => {
                if role_filter.is_some() {
                    return Err("cannot combine --proxies-only and --surfaces-only".into());
                }
                role_filter = Some(Role::Surface);
                i += 1;
            }
            "--surface" => {
                let val = tail.get(i + 1).ok_or("missing value after --surface")?;
                surface_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--max-memory-mib" => {
                let val = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                surf_limits = parse_surface_limits_mib(val)?;
                i += 2;
            }
            other => {
                if let Some((f, used)) = parse_units_flag(tail, i)? {
                    unit_scale = f;
                    i += used;
                    continue;
                }
                return Err(format!("invalid build flag '{other}'; use --help"));
            }
        }
    }

    if surface_dir.is_some() && role_filter == Some(Role::ShaderProxy) {
        return Err("cannot combine --surface with --proxies-only".into());
    }

    let base_scene = build_validated_fixture(fixture, master)?;
    let export_scene = match role_filter {
        Some(role) => filter_scene_by_role(&base_scene, role, true)?,
        None => base_scene,
    };
    let (surf_tris, proxy_tris) = validate_scene_solids(&export_scene)?;

    let data = if let Some(ref sdir) = surface_dir {
        let man_str = fs::read_to_string(sdir.join("surface_manifest.json")).map_err(|e| {
            format!(
                "missing or unreadable surface_manifest.json in '{}': {e}",
                sdir.display()
            )
        })?;
        let man = parse_json_bounded(&man_str)?;
        if man.req_str("schema")? != SURFACE_SCHEMA_V01 || man.req_str("stage")? != "surface" {
            return Err(format!(
                "'{}' is not a completed 'surface' reproject bundle (expected stage='surface')",
                sdir.display()
            ));
        }
        if man.req_str("fixture")? != fixture {
            return Err(format!(
                "surface bundle fixture '{}' does not match requested fixture '{fixture}'",
                man.req_str("fixture")?
            ));
        }
        let surf = load_surface_mesh_set(sdir, surf_limits)?;
        surf.validate(&export_scene, surf_limits)?;

        let read_tex = |name: &str| -> Result<Vec<u8>, String> {
            let p = sdir.join(name);
            let meta = fs::metadata(&p)
                .map_err(|e| format!("missing '{name}' in '{}': {e}", sdir.display()))?;
            if usize::try_from(meta.len()).map_or(true, |n| n > surf_limits.max_output_bytes) {
                return Err(format!("'{name}' exceeds surface byte budget"));
            }
            fs::read(&p).map_err(|e| e.to_string())
        };
        let base_png = read_tex("base_color.png")?;
        let norm_png = read_tex("normal.png")?;
        let orm_png = read_tex("orm.png")?;

        armature_export::glb_textured(
            &export_scene,
            &TexturedGlbInput {
                surface: &surf,
                base_color_png: &base_png,
                normal_png: &norm_png,
                orm_png: &orm_png,
            },
            Limits::default(),
            surf_limits,
        )?
    } else {
        armature_export::glb(&export_scene, Limits::default())?
    };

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
    let data = glb_with_unit_scale(&data, unit_scale)?;
    ensure_parent_dir(out_path)?;
    fs::write(out_path, data).map_err(|e| e.to_string())
}

fn parse_and_run_sockets(tail: &[String]) -> Result<(), String> {
    let [fixture, out_raw] = tail else {
        return Err("usage: armature sockets <fixture> <output.json>".into());
    };
    let sockets = match registered_recipe(fixture) {
        Some(recipe) => recipe.sockets(),
        None => (lookup_fixture(fixture)
            .map_err(|e| format!("{e}, or a path to a recipe .json"))?
            .sockets)(),
    };
    let json = sockets_manifest_json(fixture, &sockets)?;
    let out_path = Path::new(out_raw);
    ensure_parent_dir(out_path)?;
    fs::write(out_path, json).map_err(|e| e.to_string())?;
    println!("{} sockets -> {}", sockets.len(), out_path.display());
    Ok(())
}

fn parse_rig_limits_mib(raw: &str) -> Result<RigLimits, String> {
    let mib: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer MiB value '{raw}' for --max-memory-mib"))?;
    RigLimits::default().with_max_working_mib(mib)
}

fn build_validated_rig_scene(fixture_name: &str, master: bool) -> Result<Scene, String> {
    if fixture_name == "deformable_limb" {
        let (scene, _, _, _, _) = build_deformable_limb_bundle(RigLimits::default())?;
        validate_scene_solids(&scene)?;
        Ok(scene)
    } else {
        build_validated_fixture(fixture_name, master)
    }
}

fn extract_target_path_and_opts(
    tail: &[String],
    usage: &str,
) -> Result<(String, PathBuf, Vec<String>), String> {
    if tail.is_empty() {
        return Err(usage.into());
    }
    let fixture = tail[0].clone();
    let mut out_opt: Option<PathBuf> = None;
    let mut rest = Vec::new();
    let mut i = 1usize;
    if let Some(second) = tail.get(1) {
        if !second.starts_with("--") {
            out_opt = Some(PathBuf::from(second));
            i = 2;
        }
    }
    while i < tail.len() {
        if tail[i] == "--out" {
            let v = tail.get(i + 1).ok_or("missing value after --out")?;
            if out_opt.is_some() {
                return Err("duplicate output path (positional and --out both supplied)".into());
            }
            out_opt = Some(PathBuf::from(v));
            i += 2;
        } else {
            rest.push(tail[i].clone());
            i += 1;
        }
    }
    let out = out_opt.ok_or_else(|| usage.to_string())?;
    Ok((fixture, out, rest))
}

fn parse_and_run_rig(tail: &[String]) -> Result<(), String> {
    let usage = "usage: armature rig <fixture> <out_dir> [--max-memory-mib <mib>]";
    let (fixture, out_dir, opts) = extract_target_path_and_opts(tail, usage)?;
    let mut limits = RigLimits::default();
    let mut i = 0usize;
    while i < opts.len() {
        match opts[i].as_str() {
            "--max-memory-mib" => {
                let val = opts
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_rig_limits_mib(val)?;
                i += 2;
            }
            other => return Err(format!("unknown rig option '{other}'; use --help")),
        }
    }
    let (_scene, spec, vrig, bindings, anims) = rig_bundle_for(&fixture, limits)?;
    write_rig_bundle(&out_dir, &spec, &vrig, &bindings, &anims, limits)?;
    println!(
        "rigged {fixture}: {} joints, {} sockets, {} bound parts, {} clips -> {}",
        spec.joints.len(),
        spec.sockets.len(),
        bindings.parts.len(),
        anims.clips.len(),
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_validate_rig(tail: &[String]) -> Result<(), String> {
    if tail.is_empty() {
        return Err("usage: armature validate-rig <fixture> --rig <rig_dir> [--master]".into());
    }
    let fixture = &tail[0];
    let mut rig_dir: Option<PathBuf> = None;
    let mut master = false;
    let mut limits = RigLimits::default();
    let mut i = 1usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--rig" => {
                let v = tail.get(i + 1).ok_or("missing value after --rig")?;
                rig_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--master" => {
                master = true;
                i += 1;
            }
            "--max-memory-mib" => {
                let v = tail
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_rig_limits_mib(v)?;
                i += 2;
            }
            other => return Err(format!("unknown validate-rig option '{other}'; use --help")),
        }
    }
    let rdir = rig_dir.ok_or("validate-rig requires --rig <rig_dir>")?;
    let (spec, vrig, bindings, anims) = load_rig_bundle(&rdir, limits)?;
    if spec.fixture_name != *fixture {
        return Err(format!(
            "rig fixture '{}' does not match requested fixture '{fixture}'",
            spec.fixture_name
        ));
    }
    let game_scene = build_validated_rig_scene(fixture, false)?;
    spec.validate_against_game_scene(&game_scene)?;
    let (target_scene, target_bindings) = if master {
        let m_scene = build_validated_rig_scene(fixture, true)?;
        if let Some(rec) = registered_recipe(fixture) {
            if rec.has_weighted_spans() {
                bindings.validate(&game_scene, &vrig, limits)?;
                let mb = rec.bindings_for_scene(&m_scene, &vrig)?;
                mb.validate(&m_scene, &vrig, limits)?;
                (m_scene, mb)
            } else {
                bindings.validate_lod_correspondence(&game_scene, &m_scene, &vrig, limits)?;
                let mb = SceneBindings::from_rigid_scene(&m_scene, &vrig)?;
                (m_scene, mb)
            }
        } else {
            bindings.validate_lod_correspondence(&game_scene, &m_scene, &vrig, limits)?;
            let mb = SceneBindings::from_rigid_scene(&m_scene, &vrig)?;
            (m_scene, mb)
        }
    } else {
        bindings.validate(&game_scene, &vrig, limits)?;
        (game_scene, bindings.clone())
    };
    let bind_pose = anims.clips[0].sample_at_time(&vrig, 0.0)?;
    let eval = evaluate_posed_scene(&target_scene, &vrig, &target_bindings, &bind_pose, limits)?;
    println!(
        "validated rig {fixture} ({}): {} joints, {} bound parts, {} clips, edge_drift={:.2e}, socket_drift={:.2e} u",
        if master { "master" } else { "game" },
        spec.joints.len(),
        bindings.parts.len(),
        anims.clips.len(),
        eval.max_rel_edge_drift,
        eval.max_socket_drift_u
    );
    Ok(())
}

struct LoadedSurfacePngs {
    surface: armature_surface::SurfaceMeshSet,
    base_color_png: Vec<u8>,
    normal_png: Vec<u8>,
    orm_png: Vec<u8>,
}

fn load_surface_bundle_for_cli(
    sdir: &Path,
    fixture: &str,
    export_scene: &Scene,
    surf_limits: SurfaceLimits,
) -> Result<LoadedSurfacePngs, String> {
    let man_str = fs::read_to_string(sdir.join("surface_manifest.json")).map_err(|e| {
        format!(
            "missing or unreadable surface_manifest.json in '{}': {e}",
            sdir.display()
        )
    })?;
    let man = parse_json_bounded(&man_str)?;
    if man.req_str("schema")? != SURFACE_SCHEMA_V01 || man.req_str("stage")? != "surface" {
        return Err(format!(
            "'{}' is not a completed 'surface' reproject bundle (expected stage='surface')",
            sdir.display()
        ));
    }
    if man.req_str("fixture")? != fixture {
        return Err(format!(
            "surface bundle fixture '{}' does not match requested fixture '{fixture}'",
            man.req_str("fixture")?
        ));
    }
    let surf = load_surface_mesh_set(sdir, surf_limits)?;
    surf.validate(export_scene, surf_limits)?;
    let read_tex = |name: &str| -> Result<Vec<u8>, String> {
        let p = sdir.join(name);
        let meta = fs::metadata(&p)
            .map_err(|e| format!("missing '{name}' in '{}': {e}", sdir.display()))?;
        if usize::try_from(meta.len()).map_or(true, |n| n > surf_limits.max_output_bytes) {
            return Err(format!("'{name}' exceeds surface byte budget"));
        }
        fs::read(&p).map_err(|e| e.to_string())
    };
    Ok(LoadedSurfacePngs {
        surface: surf,
        base_color_png: read_tex("base_color.png")?,
        normal_png: read_tex("normal.png")?,
        orm_png: read_tex("orm.png")?,
    })
}

fn parse_and_run_animate(tail: &[String]) -> Result<(), String> {
    let usage =
        "usage: armature animate <fixture> <output.glb|output.iqm> [--format glb|iqm] [--rig <rig_dir>] [--surface <surface_dir>] [--master] [--surfaces-only]";
    let (fixture, out_path, opts) = extract_target_path_and_opts(tail, usage)?;
    let mut rig_dir: Option<PathBuf> = None;
    let mut surface_dir: Option<PathBuf> = None;
    let mut master = false;
    let mut surfaces_only = false;
    let mut rig_limits = RigLimits::default();
    let mut surf_limits = SurfaceLimits::default();
    let mut unit_scale = 1.0f32;
    let mut format = None;
    let mut atlas_skin = None;

    let mut i = 0usize;
    while i < opts.len() {
        match opts[i].as_str() {
            "--format" => {
                format = Some(
                    opts.get(i + 1)
                        .ok_or("missing value after --format")?
                        .as_str(),
                );
                i += 2;
            }
            "--atlas-skin" => {
                atlas_skin = Some(
                    opts.get(i + 1)
                        .ok_or("missing value after --atlas-skin")?
                        .as_str(),
                );
                i += 2;
            }
            "--rig" => {
                let v = opts.get(i + 1).ok_or("missing value after --rig")?;
                rig_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--surface" => {
                let v = opts.get(i + 1).ok_or("missing value after --surface")?;
                surface_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--master" => {
                master = true;
                i += 1;
            }
            "--surfaces-only" => {
                surfaces_only = true;
                i += 1;
            }
            "--max-memory-mib" => {
                let v = opts
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                rig_limits = parse_rig_limits_mib(v)?;
                surf_limits = parse_surface_limits_mib(v)?;
                i += 2;
            }
            other => {
                if let Some((f, used)) = parse_units_flag(&opts, i)? {
                    unit_scale = f;
                    i += used;
                    continue;
                }
                return Err(format!("unknown animate option '{other}'; use --help"));
            }
        }
    }

    let format = format.unwrap_or_else(|| {
        if out_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("iqm"))
        {
            "iqm"
        } else {
            "glb"
        }
    });
    if !matches!(format, "iqm" | "glb") {
        return Err(format!("unknown animate format '{format}'"));
    }
    if format == "iqm" && unit_scale != 1.0 {
        return Err("native IQM is in map units; omit GLB unit scaling options".into());
    }
    if atlas_skin.is_some() && (format != "iqm" || surface_dir.is_none()) {
        return Err("--atlas-skin requires IQM output and --surface".into());
    }

    let (spec, vrig, loaded_bindings, anims) = if let Some(ref rdir) = rig_dir {
        load_rig_bundle(rdir, rig_limits)?
    } else if fixture == "deformable_limb" {
        let (_, s, vr, b, a) = build_deformable_limb_bundle(rig_limits)?;
        (s, vr, b, a)
    } else {
        return Err("animate requires --rig <rig_dir>".into());
    };
    if spec.fixture_name != fixture {
        return Err(format!(
            "rig fixture '{}' does not match requested fixture '{fixture}'",
            spec.fixture_name
        ));
    }

    let game_scene = build_validated_rig_scene(&fixture, false)?;
    spec.validate_against_game_scene(&game_scene)?;
    let weighted_recipe = registered_recipe(&fixture).filter(|r| r.has_weighted_spans());
    let base_scene = if master {
        let m_scene = build_validated_rig_scene(&fixture, true)?;
        if weighted_recipe.is_some() {
            loaded_bindings.validate(&game_scene, &vrig, rig_limits)?;
        } else {
            loaded_bindings.validate_lod_correspondence(
                &game_scene,
                &m_scene,
                &vrig,
                rig_limits,
            )?;
        }
        m_scene
    } else {
        game_scene
    };

    let (export_scene, export_bindings) = if surfaces_only {
        let filtered = filter_scene_by_role(&base_scene, Role::Surface, true)?;
        let filtered_bindings = if fixture == "deformable_limb" {
            loaded_bindings
        } else if let Some(ref rec) = weighted_recipe {
            rec.bindings_for_scene(&filtered, &vrig)?
        } else {
            SceneBindings::from_rigid_scene(&filtered, &vrig)?
        };
        (filtered, filtered_bindings)
    } else if master && fixture != "deformable_limb" {
        let mb = if let Some(ref rec) = weighted_recipe {
            rec.bindings_for_scene(&base_scene, &vrig)?
        } else {
            SceneBindings::from_rigid_scene(&base_scene, &vrig)?
        };
        (base_scene, mb)
    } else {
        (base_scene, loaded_bindings)
    };

    let loaded_surf = match surface_dir {
        Some(ref sdir) => Some(load_surface_bundle_for_cli(
            sdir,
            &fixture,
            &export_scene,
            surf_limits,
        )?),
        None => None,
    };
    if format == "iqm" {
        let result = armature_export::iqm::iqm_animated(
            &export_scene,
            &armature_export::iqm::IqmAnimatedInput {
                rig: &vrig,
                bindings: &export_bindings,
                animations: &anims,
                surface: loaded_surf.as_ref().map(|ls| &ls.surface),
                include_shader_proxies: !surfaces_only,
            },
            Limits::default(),
            surf_limits,
            rig_limits,
            atlas_skin.unwrap_or("base_color.png"),
        )?;
        return write_iqm_result(&out_path, result);
    }
    let tex_input = loaded_surf.as_ref().map(|ls| TexturedGlbInput {
        surface: &ls.surface,
        base_color_png: &ls.base_color_png,
        normal_png: &ls.normal_png,
        orm_png: &ls.orm_png,
    });

    let glb_bytes = armature_export::glb_animated(
        &export_scene,
        &AnimatedGlbInput {
            rig: &vrig,
            bindings: &export_bindings,
            animations: &anims,
            textured: tex_input.as_ref(),
            include_shader_proxies: !surfaces_only,
        },
        Limits::default(),
        surf_limits,
        rig_limits,
    )?;

    // Self-verify independent binary GLB pose reconstruction on clip 0 midpoint before writing output!
    let c0 = &anims.clips[0];
    let recon_err = verify_animated_glb_pose_reconstruction(
        &glb_bytes,
        &export_scene,
        &vrig,
        &export_bindings,
        &anims,
        &c0.name,
        c0.duration_sec() * 0.5,
    )?;

    // Units are applied after verification: the rewrite only adds a scaled parent node.
    let glb_bytes = glb_with_unit_scale(&glb_bytes, unit_scale)?;
    ensure_parent_dir(&out_path)?;
    fs::write(&out_path, &glb_bytes).map_err(|e| e.to_string())?;
    println!(
        "animated {fixture}: {} joints, {} clips, {} bytes (recon_err={recon_err:.2e} u, textured={}) -> {}",
        spec.joints.len(),
        anims.clips.len(),
        glb_bytes.len(),
        tex_input.is_some(),
        out_path.display()
    );
    Ok(())
}

fn write_iqm_result(path: &Path, result: armature_export::iqm::IqmExport) -> Result<(), String> {
    for warning in &result.warnings {
        eprintln!("warning: {warning}");
    }
    ensure_parent_dir(path)?;
    fs::write(path, &result.bytes).map_err(|e| e.to_string())?;
    println!(
        "IQM v2 round-trip passed: {} joints, {} meshes, {} vertices, {} triangles -> {}",
        result.joints,
        result.meshes,
        result.vertices,
        result.triangles,
        path.display()
    );
    print_iqm_height(&result);
    println!("clip,fps,frames,sampled_frames,max_posed_vertex_error_map_units");
    for r in result.clips {
        println!(
            "\"{}\",{},{},{},{:.8}",
            r.name.replace('"', "\"\""),
            r.fps,
            r.frames,
            r.compared_frames,
            r.max_error_units
        );
    }
    Ok(())
}

fn print_iqm_height(result: &armature_export::iqm::IqmExport) {
    let height = result.height_units();
    println!(
        "Model height: {height:.4} map units ({:.4} m)",
        height / f64::from(MAP_UNITS_PER_METRE)
    );
}

fn parse_and_run_glb2iqm(tail: &[String]) -> Result<(), String> {
    use armature_export::glb2iqm::{convert_glb_to_iqm_clip, GlbIqmOptions, GlbUp};
    let usage = "usage: armature glb2iqm <input.glb> [<output.iqm> | --list] [--clip <name>] [--fps <fps>] [--map-units-per-unit <n>] [--up y|z]";
    let (source, opts) = tail.split_first().ok_or(usage)?;
    let mut opts = opts.iter().peekable();
    let mut out = opts
        .next_if(|arg| !arg.starts_with("--"))
        .map(PathBuf::from);
    let mut options = GlbIqmOptions::default();
    let mut clip = None;
    let mut list = false;
    while let Some(flag) = opts.next() {
        if flag == "--list" {
            list = true;
            continue;
        }
        let value = opts
            .next_if(|arg| !arg.starts_with("--"))
            .ok_or_else(|| format!("missing value after {flag}"))?;
        match flag.as_str() {
            "--fps" => options.fps = value.parse().map_err(|_| "invalid --fps")?,
            "--map-units-per-unit" => {
                options.map_units_per_unit =
                    Some(value.parse().map_err(|_| "invalid --map-units-per-unit")?);
            }
            "--up" => {
                options.up = match value.as_str() {
                    "y" => GlbUp::Y,
                    "z" => GlbUp::Z,
                    _ => return Err(format!("invalid --up value '{value}', expected y or z")),
                };
            }
            "--clip" => clip = Some(value.as_str()),
            "--out" if out.is_none() => out = Some(PathBuf::from(value)),
            "--out" => return Err("duplicate glb2iqm output path".into()),
            _ => return Err(format!("unknown glb2iqm option '{flag}'")),
        }
    }
    if !list && out.is_none() {
        return Err(usage.into());
    }
    let bytes = fs::read(source).map_err(|e| format!("failed to read '{source}': {e}"))?;
    let result = convert_glb_to_iqm_clip(&bytes, options, clip)?;
    if !list {
        return write_iqm_result(&out.ok_or(usage)?, result);
    }
    for warning in &result.warnings {
        eprintln!("warning: {warning}");
    }
    print_iqm_height(&result);
    println!(
        "Posed bounding box (Z-up map units): min {:?}, max {:?}",
        result.bounds[0], result.bounds[1]
    );
    println!("Clips ({})", result.clips.len());
    for c in &result.clips {
        println!("  {}: {} frames at {} fps", c.name, c.frames, c.fps);
    }
    println!("Joints ({}) in IQM order", result.joints);
    for (index, name) in result.joint_names.iter().enumerate() {
        println!("  {index}: {name}");
    }
    Ok(())
}

fn parse_and_run_pose(tail: &[String]) -> Result<(), String> {
    let usage =
        "usage: armature pose <fixture> <out_dir> --rig <rig_dir> --clip <CLIP> (--frame <n> | --time <sec>) [--surface <surface_dir>] [--size <px>]";
    let (fixture, out_dir, opts) = extract_target_path_and_opts(tail, usage)?;
    let mut rig_dir: Option<PathBuf> = None;
    let mut surface_dir: Option<PathBuf> = None;
    let mut clip_name: Option<String> = None;
    let mut frame_opt: Option<u32> = None;
    let mut time_opt: Option<f32> = None;
    let mut size = 512u32;
    let mut include_proxies = false;
    let mut rig_limits = RigLimits::default();
    let mut surf_limits = SurfaceLimits::default();

    let mut i = 0usize;
    while i < opts.len() {
        match opts[i].as_str() {
            "--rig" => {
                let v = opts.get(i + 1).ok_or("missing value after --rig")?;
                rig_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--surface" => {
                let v = opts.get(i + 1).ok_or("missing value after --surface")?;
                surface_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--clip" => {
                let v = opts.get(i + 1).ok_or("missing value after --clip")?;
                clip_name = Some(v.clone());
                i += 2;
            }
            "--frame" => {
                let v = opts.get(i + 1).ok_or("missing value after --frame")?;
                let f: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer '{v}' for --frame"))?;
                frame_opt = Some(f);
                i += 2;
            }
            "--time" => {
                let v = opts.get(i + 1).ok_or("missing value after --time")?;
                time_opt = Some(parse_f32_flag("--time", v)?);
                i += 2;
            }
            "--size" | "--res" => {
                let v = opts.get(i + 1).ok_or("missing value after --size")?;
                size = parse_positive_u32("--size", v)?;
                i += 2;
            }
            "--include-shader-proxies" => {
                include_proxies = true;
                i += 1;
            }
            "--max-memory-mib" => {
                let v = opts
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                rig_limits = parse_rig_limits_mib(v)?;
                surf_limits = parse_surface_limits_mib(v)?;
                i += 2;
            }
            other => return Err(format!("unknown pose option '{other}'; use --help")),
        }
    }

    if frame_opt.is_some() == time_opt.is_some() {
        return Err("pose requires exactly one of --frame <n> or --time <sec>".into());
    }
    let rdir = rig_dir.ok_or("pose requires --rig <rig_dir>")?;
    let cname = clip_name.ok_or("pose requires --clip <CLIP>")?;

    let (spec, vrig, bindings, anims) = load_rig_bundle(&rdir, rig_limits)?;
    if spec.fixture_name != fixture {
        return Err(format!(
            "rig fixture '{}' does not match requested fixture '{fixture}'",
            spec.fixture_name
        ));
    }
    let game_scene = build_validated_rig_scene(&fixture, false)?;
    spec.validate_against_game_scene(&game_scene)?;

    let clip = anims.find_clip(&cname)?;
    let sampled = match frame_opt {
        Some(f) => clip.sample_at_frame(&vrig, f)?,
        None => clip.sample_at_time(&vrig, time_opt.unwrap())?,
    };

    let decoded_atlas = if let Some(ref sdir) = surface_dir {
        let ls = load_surface_bundle_for_cli(sdir, &fixture, &game_scene, surf_limits)?;
        let sz = ls.surface.atlas_size;
        let bc = decode_rgb8_atlas_png(&ls.base_color_png, sz, surf_limits.max_working_bytes)?;
        let nm = decode_rgb8_atlas_png(&ls.normal_png, sz, surf_limits.max_working_bytes)?;
        let orm = decode_rgb8_atlas_png(&ls.orm_png, sz, surf_limits.max_working_bytes)?;
        Some((ls.surface, bc, nm, orm))
    } else {
        None
    };
    let atlas_ref = decoded_atlas
        .as_ref()
        .map(|(surf, bc, nm, orm)| OptionalAtlasInput {
            surface: surf,
            base_color_srgb: bc,
            normal_rgb: nm,
            orm_rgb: orm,
        });

    let eval = write_pose_bundle(
        &out_dir,
        &game_scene,
        &vrig,
        &bindings,
        &sampled,
        PoseBundleOptions {
            size,
            include_proxies,
            atlas: atlas_ref.as_ref(),
            limits: rig_limits,
        },
    )?;
    println!(
        "posed {fixture} ({cname} @ {:.4}s) at {size}x{size}: edge_drift={:.2e}, socket_drift={:.2e} u -> {}",
        sampled.effective_time_sec,
        eval.max_rel_edge_drift,
        eval.max_socket_drift_u,
        out_dir.display()
    );
    Ok(())
}

fn parse_and_run_retarget(tail: &[String]) -> Result<(), String> {
    let usage = "usage: armature retarget <target-fixture> <out_dir> --source-rig <rig_dir> --target-rig <rig_dir> --map <retarget.json>";
    let (fixture, out_dir, opts) = extract_target_path_and_opts(tail, usage)?;
    let mut source_dir: Option<PathBuf> = None;
    let mut target_dir: Option<PathBuf> = None;
    let mut map_path: Option<PathBuf> = None;
    let mut limits = RigLimits::default();
    let mut i = 0usize;
    while i < opts.len() {
        match opts[i].as_str() {
            "--source-rig" => {
                let value = opts.get(i + 1).ok_or("missing value after --source-rig")?;
                source_dir = Some(PathBuf::from(value));
                i += 2;
            }
            "--target-rig" => {
                let value = opts.get(i + 1).ok_or("missing value after --target-rig")?;
                target_dir = Some(PathBuf::from(value));
                i += 2;
            }
            "--map" => {
                let value = opts.get(i + 1).ok_or("missing value after --map")?;
                map_path = Some(PathBuf::from(value));
                i += 2;
            }
            "--max-memory-mib" => {
                let value = opts
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_rig_limits_mib(value)?;
                i += 2;
            }
            other => return Err(format!("unknown retarget option '{other}'; use --help")),
        }
    }
    let source_dir = source_dir.ok_or("retarget requires --source-rig <rig_dir>")?;
    let target_dir = target_dir.ok_or("retarget requires --target-rig <rig_dir>")?;
    let map_path = map_path.ok_or("retarget requires --map <retarget.json>")?;
    let (_, source_rig, _, source_animations) = load_rig_bundle(&source_dir, limits)?;
    let (target_spec, target_rig, target_bindings, _) = load_rig_bundle(&target_dir, limits)?;
    if target_spec.fixture_name != fixture {
        return Err(format!(
            "rig fixture '{}' does not match requested fixture '{fixture}'",
            target_spec.fixture_name
        ));
    }
    let map_metadata = fs::metadata(&map_path)
        .map_err(|e| format!("failed reading '{}': {e}", map_path.display()))?;
    if usize::try_from(map_metadata.len()).map_or(true, |size| {
        size > limits.max_working_bytes.min(4 * 1024 * 1024)
    }) {
        return Err("retarget map exceeds JSON size limit".into());
    }
    let map_json = fs::read_to_string(&map_path)
        .map_err(|e| format!("failed reading '{}': {e}", map_path.display()))?;
    let map = RetargetMap::from_json_str(&map_json, &source_rig, &target_rig)?;
    let result = retarget_animations(&source_rig, &source_animations, &target_rig, &map, limits)?;
    let game_scene = build_validated_rig_scene(&fixture, false)?;
    target_spec.validate_against_game_scene(&game_scene)?;
    target_bindings.validate(&game_scene, &target_rig, limits)?;
    write_rig_bundle(
        &out_dir,
        &target_spec,
        &target_rig,
        &target_bindings,
        &result.animations,
        limits,
    )?;
    fs::write(
        out_dir.join("retarget.json"),
        result.report.to_json_string(),
    )
    .map_err(|e| e.to_string())?;
    println!(
        "retargeted {} -> {}: {} joints, {} clips -> {}",
        result.report.source_fixture,
        result.report.target_fixture,
        result.report.mapped_joint_count,
        result.animations.clips.len(),
        out_dir.display()
    );
    for clip in &result.report.clips {
        for foot in &clip.feet {
            println!(
                "foot {} / {}: contact={}/{}, below_ground={}, min_clearance={:.4} u, max_contact_speed={:.4} u/s",
                clip.clip_name,
                foot.joint_name,
                foot.contact_frames,
                foot.sample_count,
                foot.below_ground_frames,
                foot.min_clearance_u,
                foot.max_contact_speed_u_per_sec
            );
        }
    }
    Ok(())
}

fn parse_and_run_check_motion(tail: &[String]) -> Result<(), String> {
    let usage = "usage: armature check-motion <fixture> <out_dir> --rig <rig_dir> [--size <px>]";
    let (fixture, out_dir, opts) = extract_target_path_and_opts(tail, usage)?;
    let mut rig_dir: Option<PathBuf> = None;
    let mut size = 512u32;
    let mut limits = RigLimits::default();

    let mut i = 0usize;
    while i < opts.len() {
        match opts[i].as_str() {
            "--rig" => {
                let v = opts.get(i + 1).ok_or("missing value after --rig")?;
                rig_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--size" | "--res" => {
                let v = opts.get(i + 1).ok_or("missing value after --size")?;
                size = parse_positive_u32("--size", v)?;
                i += 2;
            }
            "--max-memory-mib" => {
                let v = opts
                    .get(i + 1)
                    .ok_or("missing value after --max-memory-mib")?;
                limits = parse_rig_limits_mib(v)?;
                i += 2;
            }
            other => return Err(format!("unknown check-motion option '{other}'; use --help")),
        }
    }
    let rdir = rig_dir.ok_or("check-motion requires --rig <rig_dir>")?;
    let (spec, vrig, bindings, anims) = load_rig_bundle(&rdir, limits)?;
    if spec.fixture_name != fixture {
        return Err(format!(
            "rig fixture '{}' does not match requested fixture '{fixture}'",
            spec.fixture_name
        ));
    }
    let game_scene = build_validated_rig_scene(&fixture, false)?;
    spec.validate_against_game_scene(&game_scene)?;

    let rep = audit_motion_and_write_bundle(
        Some(&out_dir),
        &game_scene,
        &vrig,
        &bindings,
        &anims,
        size,
        limits,
    )?;
    if rep.intersection_count > 0 {
        return Err(format!(
            "motion check failed on '{fixture}': {} unexpected intersections (worst: {:?})",
            rep.intersection_count, rep.worst_moving
        ));
    }
    if rep.moving_min_distance < 0.25 {
        return Err(format!(
            "motion check failed on '{fixture}': moving_min_distance {:.4} u < 0.25 u gate",
            rep.moving_min_distance
        ));
    }
    println!(
        "checked motion on {fixture} ({} poses): 0 intersections, moving_min={:.4} u, static_min={:.4} u -> {}",
        rep.evaluated_pose_count,
        rep.moving_min_distance,
        rep.static_min_distance,
        out_dir.display()
    );
    Ok(())
}

pub(crate) fn run_args(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        println!("{HELP_TEXT}");
        return Ok(());
    }
    let mut owned = args.to_vec();
    if owned.len() >= 2 && owned[0] != "glb2iqm" && !owned[1].starts_with("--") {
        owned[1] = resolve_target_arg(&owned[1])?;
    }
    let args = owned.as_slice();
    match args[0].as_str() {
        "reference" => reference::run(&args[1..]),
        "condition" => {
            let parsed = parse_condition_cmd(&args[1..])?;
            let scene = build_validated_fixture(&parsed.fixture, parsed.master)?;
            run_condition_scene(
                &scene,
                &parsed.out_dir,
                parsed.size,
                &parsed.cond,
                parsed.limits,
                parsed.surface_source,
            )
        }
        "compare" => parse_and_run_compare(&args[1..]),
        "validate" => parse_and_run_validate(&args[1..]),
        "build" => parse_and_run_build(&args[1..]),
        "sockets" => parse_and_run_sockets(&args[1..]),
        "unwrap" => parse_and_run_unwrap(&args[1..]),
        "bake" => parse_and_run_bake(&args[1..]),
        "reproject" => parse_and_run_reproject(&args[1..]),
        "rig" => parse_and_run_rig(&args[1..]),
        "validate-rig" => parse_and_run_validate_rig(&args[1..]),
        "retarget" => parse_and_run_retarget(&args[1..]),
        "animate" => parse_and_run_animate(&args[1..]),
        "glb2iqm" => parse_and_run_glb2iqm(&args[1..]),
        "pose" => parse_and_run_pose(&args[1..]),
        "preview" => preview::run(&args[1..]),
        "check-motion" => parse_and_run_check_motion(&args[1..]),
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

    #[test]
    fn recipe_paths_run_build_metres_sockets_rig_and_motion() {
        let ex = |n: &str| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/recipes")
                .join(n)
                .to_string_lossy()
                .into_owned()
        };
        let (lamp, switch) = (ex("cage_lamp.json"), ex("lever_switch.json"));
        let root = env::temp_dir().join(format!("armature_cli_recipes_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let p = |n: &str| root.join(n).to_string_lossy().into_owned();

        run_args(&svec(&["validate", &lamp, "--master"])).unwrap();
        run_args(&svec(&["build", &lamp, &p("lamp.glb")])).unwrap();
        run_args(&svec(&["build", &lamp, &p("lamp-m.glb"), "--metres"])).unwrap();
        let (a, b) = (
            fs::read(p("lamp.glb")).unwrap(),
            fs::read(p("lamp-m.glb")).unwrap(),
        );
        assert_ne!(a, b);
        assert!(String::from_utf8_lossy(&b).contains(r#""units":"metres""#));
        run_args(&svec(&["sockets", &lamp, &p("lamp-sockets.json")])).unwrap();
        let sj = fs::read_to_string(p("lamp-sockets.json")).unwrap();
        assert!(sj.contains(r#""fixture": "cage_lamp""#) && sj.contains("light_origin"));
        let e = run_args(&svec(&["rig", &lamp, &p("lamp-rig")])).unwrap_err();
        assert!(e.contains("no 'rig' section"), "{e}");

        run_args(&svec(&["rig", &switch, &p("sw-rig")])).unwrap();
        run_args(&svec(&[
            "validate-rig",
            &switch,
            "--rig",
            &p("sw-rig"),
            "--master",
        ]))
        .unwrap();
        run_args(&svec(&[
            "check-motion",
            &switch,
            &p("sw-motion"),
            "--rig",
            &p("sw-rig"),
            "--size",
            "128",
        ]))
        .unwrap();
        run_args(&svec(&[
            "animate",
            &switch,
            &p("sw.glb"),
            "--rig",
            &p("sw-rig"),
            "--metres",
        ]))
        .unwrap();
        // A recipe may not shadow a built-in fixture.
        let shadow = root.join("shadow.json");
        fs::write(
            &shadow,
            fs::read_to_string(&lamp).unwrap().replacen(
                r#""name": "cage_lamp""#,
                r#""name": "helmet""#,
                1,
            ),
        )
        .unwrap();
        let e = run_args(&svec(&["validate", &shadow.to_string_lossy()])).unwrap_err();
        assert!(e.contains("collides with a built-in fixture"), "{e}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pane_tints_keep_one_part_through_condition_atlas_and_animated_export() {
        let root = env::temp_dir().join(format!("armature_cli_pane_tints_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let text = include_str!("../../../examples/recipes/leaded_glass.json");
        let path = root.join("leaded_glass.json");
        fs::write(&path, text).unwrap();
        let fixture = path.to_str().unwrap();
        let call = |command: &str, output: &str, options: &[&str]| {
            let out = root.join(output);
            let mut args = vec![command, fixture, out.to_str().unwrap()];
            args.extend_from_slice(options);
            run_args(&svec(&args)).unwrap();
        };
        let recipe = Recipe::from_json_str(text).unwrap();
        let scene = recipe.build_scene(false).unwrap();
        assert_eq!(scene.parts.len(), 4);
        let pane_materials: Vec<_> = scene.parts[0]
            .material_runs()
            .map(|(_, id)| scene.materials[id].name.as_str())
            .collect();
        assert_eq!(
            pane_materials,
            [
                "glass--variant-amber",
                "glass--variant-oxide",
                "glass--variant-smoke_teal",
                "glass--variant-amber",
            ]
        );
        let altered = text.replace("[1,0.56,0.24]", "[1,0.52,0.24]");
        let changed = Recipe::from_json_str(&altered)
            .unwrap()
            .build_scene(false)
            .unwrap();
        assert_ne!(
            scene_surface_fingerprint(&scene),
            scene_surface_fingerprint(&changed)
        );
        assert_eq!(scene.parts[0].mesh, changed.parts[0].mesh);
        let v = text.replace(
            r#""material_variant": "oxide""#,
            r#""material_variant": "amber""#,
        );
        assert!(Recipe::from_json_str(&v)
            .unwrap()
            .build_scene(false)
            .unwrap_err()
            .contains("conflicting"));
        let v = text
            .replace(
                r#""material_variant": "oxide""#,
                r#""material_variant": "missing""#,
            )
            .replace(
                r#""material_variant": "amber", "panel_shell""#,
                r#""material_variant": "oxide", "panel_shell""#,
            );
        assert!(Recipe::from_json_str(&v)
            .unwrap()
            .build_scene(false)
            .unwrap_err()
            .contains("no tint definition"));

        call(
            "condition",
            "condition",
            &["--size", "128", "--material-masks"],
        );
        let condition =
            fs::read_to_string(root.join("condition/conditioning_manifest.json")).unwrap();
        assert!(condition.contains("glass--variant-smoke_teal"));
        call("build", "flat.glb", &[]);
        call(
            "unwrap",
            "uv",
            &[
                "--size",
                "512",
                "--padding",
                "2",
                "--chart-merge-angle",
                "165",
            ],
        );
        let uv = root.join("uv");
        call(
            "reproject",
            "surface",
            &["--uv", uv.to_str().unwrap(), "--procedural"],
        );
        let surf = root.join("surface");
        call(
            "build",
            "textured.glb",
            &["--surface", surf.to_str().unwrap()],
        );
        call("rig", "rig", &[]);
        let rig = root.join("rig");
        call(
            "animate",
            "animated.glb",
            &[
                "--rig",
                rig.to_str().unwrap(),
                "--surface",
                surf.to_str().unwrap(),
            ],
        );
        call(
            "pose",
            "pose",
            &[
                "--rig",
                rig.to_str().unwrap(),
                "--surface",
                surf.to_str().unwrap(),
                "--clip",
                "SWAY",
                "--frame",
                "12",
                "--size",
                "128",
            ],
        );
        for filename in ["flat.glb", "textured.glb", "animated.glb"] {
            let bytes = fs::read(root.join(filename)).unwrap();
            let json_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let json = std::str::from_utf8(&bytes[20..20 + json_size]).unwrap();
            let glb = armature_surface::json::parse_json_bounded(json).unwrap();
            let meshes = glb.as_obj().unwrap()["meshes"].as_arr().unwrap();
            assert_eq!(meshes.len(), 4);
            let primitives = meshes[0].as_obj().unwrap()["primitives"].as_arr().unwrap();
            let ids: Vec<_> = primitives
                .iter()
                .map(|p| p.req_u32("material").unwrap())
                .collect();
            assert_eq!(ids.len(), 4);
            assert_eq!(ids[0], ids[3]);
            assert_ne!(ids[0], ids[1]);
            assert_ne!(ids[0], ids[2]);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn recipe_emission_survives_the_shared_atlas_and_leaves_silhouettes_unchanged() {
        let root = env::temp_dir().join(format!("armature_cli_emissive_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let original = include_str!("../../../examples/recipes/lever_switch.json");
        let rgb = r#""name": "switch_paint","#;
        assert!(original.contains(rgb));
        let path = root.join("lever.json");
        let fixture = path.to_str().unwrap();
        let command = |name: &str, out: &str, flags: &[&str]| {
            let output = root.join(out);
            let mut args = vec![name, fixture, output.to_str().unwrap()];
            args.extend_from_slice(flags);
            run_args(&svec(&args)).unwrap();
        };
        fs::write(&path, original).unwrap();
        command("condition", "neutral", &["--size", "64"]);
        fs::write(
            &path,
            original.replace(rgb, &format!(r#"{rgb} "emissive": [0.42, 0.11, 0.01],"#)),
        )
        .unwrap();
        command("condition", "glow", &["--size", "64"]);
        let read = |key| fs::read(root.join(key)).unwrap();
        assert_eq!(
            read("neutral/front_silhouette.png"),
            read("glow/front_silhouette.png")
        );
        assert_ne!(
            read("neutral/front_flat_color.png"),
            read("glow/front_flat_color.png")
        );
        assert!(String::from_utf8(read("glow/conditioning_manifest.json"))
            .unwrap()
            .contains(r#""emissive_linear":[0.420000,0.110000,0.010000]"#));

        let rig = root.join("rig");
        let uv = root.join("uv");
        let surface = root.join("surface");
        command("rig", "rig", &[]);
        command("unwrap", "uv", &["--size", "256"]);
        command(
            "reproject",
            "surface",
            &["--uv", uv.to_str().unwrap(), "--procedural"],
        );
        command("build", "flat.glb", &[]);
        command(
            "build",
            "textured.glb",
            &["--surface", surface.to_str().unwrap()],
        );
        command("animate", "rigged.glb", &["--rig", rig.to_str().unwrap()]);
        command(
            "animate",
            "both.glb",
            &[
                "--rig",
                rig.to_str().unwrap(),
                "--surface",
                surface.to_str().unwrap(),
            ],
        );
        for glb in ["flat.glb", "textured.glb", "rigged.glb", "both.glb"] {
            let bytes = read(glb);
            let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let json = std::str::from_utf8(&bytes[20..20 + len]).unwrap();
            assert_eq!(
                json.matches(r#""emissiveFactor":[0.42,0.11,0.01]"#).count(),
                1
            );
        }
        command(
            "pose",
            "pose_glow",
            &[
                "--rig",
                rig.to_str().unwrap(),
                "--surface",
                surface.to_str().unwrap(),
                "--clip",
                "THROW_ON",
                "--frame",
                "0",
                "--size",
                "64",
            ],
        );
        fs::write(&path, original).unwrap();
        command(
            "pose",
            "pose_plain",
            &[
                "--rig",
                rig.to_str().unwrap(),
                "--surface",
                surface.to_str().unwrap(),
                "--clip",
                "THROW_ON",
                "--frame",
                "0",
                "--size",
                "64",
            ],
        );
        assert_ne!(
            read("pose_glow/front_posed.png"),
            read("pose_plain/front_posed.png")
        );
        fs::write(
            &path,
            original.replace(rgb, &format!(r#"{rgb} "emissive": [1.01, 0.11, 0.01],"#)),
        )
        .unwrap();
        assert!(run_args(&svec(&["validate", fixture]))
            .unwrap_err()
            .contains("emissive"));
        let _ = fs::remove_dir_all(&root);
    }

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
            ("unwrap", "surface_manifest.json"),
        ] {
            let out = root.join(cmd);
            fs::create_dir(&out).unwrap();
            let sentinel = out.join("cuirass.glb");
            let sz = if cmd == "unwrap" { "256" } else { "32" };
            let args = svec(&[cmd, "cuirass", out.to_str().unwrap(), "--size", sz]);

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
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cli_condition_compare_proxy_and_negative_staging_safety() {
        let root = env::temp_dir().join(format!("armature_cli_w2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        assert!(run_args(&svec(&[])).is_ok());
        assert!(run_args(&svec(&["--help"])).is_ok());
        assert!(run_args(&svec(&["condition", "unknown_fixture", "out"])).is_err());
        assert!(run_args(&svec(&[
            "condition",
            "cuirass",
            root.join("bad_size").to_str().unwrap(),
            "--size",
            "0"
        ]))
        .is_err());
        assert!(run_args(&svec(&[
            "condition",
            "cuirass",
            root.join("bad_mem").to_str().unwrap(),
            "--size",
            "1024",
            "--max-memory-mib",
            "1"
        ]))
        .is_err());

        let blocking_file = root.join("not_a_dir");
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
            face_materials: Vec::new(),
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
            emissive: [0.0; 3],
            metallic: 0.0,
            roughness: 0.1,
        });
        let p_excl = root.join("proxy_excluded");
        let p_incl = root.join("proxy_included");
        let cond_excl = ConditioningOptions::default();
        let mut cond_incl = ConditioningOptions::default();
        cond_incl.render.include_shader_proxies = true;
        run_condition_scene(
            &synth,
            &p_excl,
            64,
            &cond_excl,
            RenderLimits::default(),
            false,
        )
        .unwrap();
        run_condition_scene(
            &synth,
            &p_incl,
            64,
            &cond_incl,
            RenderLimits::default(),
            false,
        )
        .unwrap();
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

        let full_helmet = armature_geometry::helmet(false).unwrap();
        let surface_only = filter_scene_by_role(&full_helmet, Role::Surface, true).unwrap();
        let cfg = FramingConfig::square(96);
        let ropts = armature_render::RenderOptions::default();
        let views_full =
            render_six_views(&full_helmet, &cfg, ropts, RenderLimits::default()).unwrap();
        let views_surf =
            render_six_views(&surface_only, &cfg, ropts, RenderLimits::default()).unwrap();
        assert_eq!(views_full, views_surf);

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
            fs::read(c_proxy.join("front_material_id.png")).unwrap()
        );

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
        assert!(cmp.mean_silhouette_iou.unwrap() >= 0.98);
        assert!(cmp.min_silhouette_iou.unwrap() >= 0.95);
        assert!(cmp.global_depth_mae.unwrap() <= 0.10);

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
        assert!(front_pass.material_id.contains(&1));
        assert!(front_pass.material_id.contains(&2));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn wave4_external_sources_require_matching_conditioning_and_enforce_budget() {
        let root = env::temp_dir().join(format!("armature_cli_w4_sources_{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let source = root.join("source");
        let manifest = root.join("candidates.json");
        let fixture = build_validated_fixture("helmet", false).unwrap();
        run_args(&svec(&[
            "condition",
            "helmet",
            source.to_str().unwrap(),
            "--size",
            "256",
            "--surface-source",
        ]))
        .unwrap();
        let source_path = source.join("conditioning_manifest.json");
        let source_text = fs::read_to_string(&source_path).unwrap();
        let fp = scene_surface_fingerprint(&fixture);
        let hash = armature_surface::sha256_hex(source_text.as_bytes());
        let ppm = armature_surface::encode_ppm_p6(256, 256, &vec![[64; 3]; 256 * 256]).unwrap();
        fs::write(root.join("albedo.ppm"), ppm).unwrap();

        let source_json = parse_json_bounded(&source_text).unwrap();
        assert_eq!(source_json.req_str("topology_fingerprint").unwrap(), fp);
        let views = source_json.as_obj().unwrap()["views"].as_arr().unwrap();
        let candidate = |name: &str, extra: &str| {
            format!(
                r#"{{"view":"{name}","image":"albedo.ppm","format":"ppm","color_space":"srgb","width":256,"height":256{extra}}}"#
            )
        };
        let all_views = views
            .iter()
            .map(|v| candidate(v.req_str("view").unwrap(), ""))
            .collect::<Vec<_>>()
            .join(",");
        let manifest_with = |views: &str, fp: &str, hash: &str| {
            format!(
                r#"{{"schema":"armature.candidates.v0.1","fixture":"helmet",
                "topology_fingerprint":"{fp}","conditioning_manifest":"source/conditioning_manifest.json",
                "conditioning_manifest_sha256":"{hash}","views":[{views}]}}"#
            )
        };
        let load = |limits| load_candidates_manifest(&manifest, "helmet", &fixture, limits);
        let defaults = SurfaceLimits::default();

        fs::write(&manifest, manifest_with(&all_views, &fp, &hash)).unwrap();
        assert_eq!(load(defaults).unwrap().0.len(), 6);
        let small = SurfaceLimits {
            max_working_bytes: 8 * 1024 * 1024,
            ..defaults
        };
        assert!(load(small)
            .unwrap_err()
            .contains("exceeds max_working_bytes"));

        let shifted = candidate(
            "front",
            r#","camera":{"center":[0,4,84],"from_direction":[1,0,0],"up":[0,0,1],
                "pixel_size":0.1,"sensor_offset":24,"near":0.5,"far":48}"#,
        );
        fs::write(&manifest, manifest_with(&shifted, &fp, &hash)).unwrap();
        assert!(load(defaults)
            .unwrap_err()
            .contains("camera does not match source"));
        let one_view = candidate("front", "");
        fs::write(&manifest, manifest_with(&one_view, &fp, "stale")).unwrap();
        assert!(load(defaults).unwrap_err().contains("SHA-256 mismatch"));
        fs::write(
            &manifest,
            manifest_with(&one_view, &fp, &hash)
                .replace(&format!(r#""topology_fingerprint":"{fp}","#), ""),
        )
        .unwrap();
        assert!(load(defaults).unwrap_err().contains("topology_fingerprint"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn wave4_cli_unwrap_bake_reproject_surface_build_determinism_and_budget_gates() {
        let root = env::temp_dir().join(format!("armature_cli_w4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let uv_a = root.join("helmet_uv_a");
        let uv_b = root.join("helmet_uv_b");
        for d in [&uv_a, &uv_b] {
            run_args(&svec(&[
                "unwrap",
                "helmet",
                d.to_str().unwrap(),
                "--size",
                "256",
            ]))
            .unwrap();
        }
        for e in fs::read_dir(&uv_a).unwrap() {
            let fname = e.unwrap().file_name();
            assert_eq!(
                fs::read(uv_a.join(&fname)).unwrap(),
                fs::read(uv_b.join(&fname)).unwrap()
            );
        }

        // Bake with --no-ao at 256 for fast smoke check:
        let bake_dir = root.join("helmet_bake");
        run_args(&svec(&[
            "bake",
            "helmet",
            bake_dir.to_str().unwrap(),
            "--uv",
            uv_a.to_str().unwrap(),
            "--no-ao",
        ]))
        .unwrap();

        // Reproject via synthetic oracle AND procedural tile-only mode:
        let oracle_cands = root.join("oracle_cands");
        let surf_oracle = root.join("helmet_surf_oracle");
        run_args(&svec(&[
            "reproject",
            "helmet",
            surf_oracle.to_str().unwrap(),
            "--uv",
            uv_a.to_str().unwrap(),
            "--bake",
            bake_dir.to_str().unwrap(),
            "--emit-oracle",
            oracle_cands.to_str().unwrap(),
            "--oracle-size",
            "256",
        ]))
        .unwrap();

        let surf_proc = root.join("helmet_surf_proc");
        run_args(&svec(&[
            "reproject",
            "helmet",
            surf_proc.to_str().unwrap(),
            "--uv",
            uv_a.to_str().unwrap(),
            "--bake",
            bake_dir.to_str().unwrap(),
            "--procedural",
        ]))
        .unwrap();

        // Build both --surfaces-only AND full scene (including visor_void_proxy fire_frame!) textured GLBs:
        let glb_surf_only = root.join("helmet_textured_surf.glb");
        let glb_full_a = root.join("helmet_textured_full_a.glb");
        let glb_full_b = root.join("helmet_textured_full_b.glb");
        run_args(&svec(&[
            "build",
            "helmet",
            glb_surf_only.to_str().unwrap(),
            "--surfaces-only",
            "--surface",
            surf_oracle.to_str().unwrap(),
        ]))
        .unwrap();
        run_args(&svec(&[
            "build",
            "helmet",
            glb_full_a.to_str().unwrap(),
            "--surface",
            surf_oracle.to_str().unwrap(),
        ]))
        .unwrap();
        run_args(&svec(&[
            "build",
            "helmet",
            glb_full_b.to_str().unwrap(),
            "--surface",
            surf_oracle.to_str().unwrap(),
        ]))
        .unwrap();
        assert_eq!(
            fs::read(&glb_full_a).unwrap(),
            fs::read(&glb_full_b).unwrap(),
            "textured GLB export must be byte-repeatable"
        );

        // A corrupt texture cannot replace an existing exported GLB.
        let original_glb = fs::read(&glb_full_a).unwrap();
        let mut corrupt_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        corrupt_png.resize(32, 0);
        fs::write(surf_oracle.join("base_color.png"), corrupt_png).unwrap();
        let error = run_args(&svec(&[
            "build",
            "helmet",
            glb_full_a.to_str().unwrap(),
            "--surface",
            surf_oracle.to_str().unwrap(),
        ]))
        .unwrap_err();
        assert!(error.contains("invalid 'base_color.png'"));
        assert_eq!(fs::read(&glb_full_a).unwrap(), original_glb);

        // Negative gates: mismatched fixture, unwrap-only dir passed to --surface, and tiny memory budget rejected!
        assert!(run_args(&svec(&[
            "build",
            "cuirass",
            root.join("wrong.glb").to_str().unwrap(),
            "--surface",
            surf_oracle.to_str().unwrap()
        ]))
        .is_err());
        assert!(run_args(&svec(&[
            "build",
            "helmet",
            root.join("incomplete.glb").to_str().unwrap(),
            "--surface",
            uv_a.to_str().unwrap()
        ]))
        .is_err());
        assert!(run_args(&svec(&[
            "unwrap",
            "helmet",
            root.join("oom_uv").to_str().unwrap(),
            "--size",
            "2048",
            "--max-memory-mib",
            "1"
        ]))
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn wave5_cli_rig_validate_animate_pose_check_motion_determinism_and_negative_gates() {
        let root = env::temp_dir().join(format!("armature_cli_w5_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let rig_a = root.join("djinn_rig_a");
        let rig_b = root.join("djinn_rig_b");
        run_args(&svec(&["rig", "helmet_cuirass", rig_a.to_str().unwrap()])).unwrap();
        run_args(&svec(&[
            "rig",
            "helmet_cuirass",
            "--out",
            rig_b.to_str().unwrap(),
        ]))
        .unwrap();
        for fname in [
            "rig_manifest.json",
            "rig.json",
            "bindings.json",
            "animation.json",
        ] {
            assert_eq!(
                fs::read(rig_a.join(fname)).unwrap(),
                fs::read(rig_b.join(fname)).unwrap()
            );
        }

        // Foreign file refusal in rig output directory:
        let foreign_dir = root.join("foreign");
        fs::create_dir_all(&foreign_dir).unwrap();
        fs::write(foreign_dir.join("notes.txt"), b"keep").unwrap();
        assert!(run_args(&svec(&[
            "rig",
            "helmet_cuirass",
            foreign_dir.to_str().unwrap()
        ]))
        .unwrap_err()
        .contains("refusing to replace"));
        assert_eq!(fs::read(foreign_dir.join("notes.txt")).unwrap(), b"keep");

        // Validate both game and --master LOD correspondence:
        run_args(&svec(&[
            "validate-rig",
            "helmet_cuirass",
            "--rig",
            rig_a.to_str().unwrap(),
        ]))
        .unwrap();
        run_args(&svec(&[
            "validate-rig",
            "helmet_cuirass",
            "--rig",
            rig_a.to_str().unwrap(),
            "--master",
        ]))
        .unwrap();

        // Untextured animated GLB repeatability:
        let anim_a = root.join("djinn_anim_a.glb");
        let anim_b = root.join("djinn_anim_b.glb");
        run_args(&svec(&[
            "animate",
            "helmet_cuirass",
            anim_a.to_str().unwrap(),
            "--rig",
            rig_a.to_str().unwrap(),
        ]))
        .unwrap();
        run_args(&svec(&[
            "animate",
            "helmet_cuirass",
            anim_b.to_str().unwrap(),
            "--rig",
            rig_a.to_str().unwrap(),
        ]))
        .unwrap();
        assert_eq!(fs::read(&anim_a).unwrap(), fs::read(&anim_b).unwrap());

        // Textured 256^2 combined surface + animated GLB + posed textured preview:
        let hc_uv = root.join("hc_uv");
        let hc_surf = root.join("hc_surf");
        run_args(&svec(&[
            "unwrap",
            "helmet_cuirass",
            hc_uv.to_str().unwrap(),
            "--size",
            "256",
        ]))
        .unwrap();
        run_args(&svec(&[
            "reproject",
            "helmet_cuirass",
            hc_surf.to_str().unwrap(),
            "--uv",
            hc_uv.to_str().unwrap(),
            "--procedural",
        ]))
        .unwrap();

        let anim_tex = root.join("djinn_tex_anim.glb");
        run_args(&svec(&[
            "animate",
            "helmet_cuirass",
            anim_tex.to_str().unwrap(),
            "--rig",
            rig_a.to_str().unwrap(),
            "--surface",
            hc_surf.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(fs::metadata(&anim_tex).unwrap().len() > fs::metadata(&anim_a).unwrap().len());

        let pose_dir = root.join("pose_look_left");
        run_args(&svec(&[
            "pose",
            "helmet_cuirass",
            pose_dir.to_str().unwrap(),
            "--rig",
            rig_a.to_str().unwrap(),
            "--clip",
            "LOOK_LEFT",
            "--frame",
            "12",
            "--surface",
            hc_surf.to_str().unwrap(),
            "--size",
            "128",
        ]))
        .unwrap();
        assert!(pose_dir.join("pose_manifest.json").is_file());
        assert!(pose_dir.join("front_posed.png").is_file());

        // Check-motion on helmet (fast 256px smoke):
        let h_rig = root.join("helmet_rig");
        let h_motion = root.join("helmet_motion");
        run_args(&svec(&["rig", "helmet", h_rig.to_str().unwrap()])).unwrap();
        run_args(&svec(&[
            "check-motion",
            "helmet",
            h_motion.to_str().unwrap(),
            "--rig",
            h_rig.to_str().unwrap(),
            "--size",
            "128",
        ]))
        .unwrap();
        assert!(h_motion.join("motion_manifest.json").is_file());
        assert!(h_motion.join("motion_contact_sheet.png").is_file());

        // Deformable limb animated GLB:
        let limb_glb = root.join("limb.glb");
        run_args(&svec(&[
            "animate",
            "deformable_limb",
            limb_glb.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(limb_glb.is_file());

        // Malformed / mismatched rig negative tests:
        assert!(run_args(&svec(&[
            "validate-rig",
            "cuirass",
            "--rig",
            rig_a.to_str().unwrap()
        ]))
        .is_err());
        let bad_rig = root.join("bad_rig");
        fs::create_dir_all(&bad_rig).unwrap();
        let tampered = fs::read_to_string(rig_a.join("rig.json"))
            .unwrap()
            .replace(r#""parent_index":0"#, r#""parent_index":4"#);
        fs::write(bad_rig.join("rig.json"), tampered).unwrap();
        fs::copy(rig_a.join("bindings.json"), bad_rig.join("bindings.json")).unwrap();
        fs::copy(rig_a.join("animation.json"), bad_rig.join("animation.json")).unwrap();
        assert!(run_args(&svec(&[
            "validate-rig",
            "helmet_cuirass",
            "--rig",
            bad_rig.to_str().unwrap()
        ]))
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn retarget_cli_writes_a_valid_target_bundle_and_report() {
        let root = env::temp_dir().join(format!("armature_cli_retarget_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir(&root).unwrap();
        let source = root.join("source");
        let output = root.join("output");
        let map_path = root.join("map.json");
        run_args(&svec(&["rig", "helmet", source.to_str().unwrap()])).unwrap();
        fs::write(
            &map_path,
            r#"{
                "schema":"armature.retarget.v0.1",
                "joints":{
                    "root":"root","spine":"spine","chest":"chest",
                    "neck":"neck","head":"head","neck_lame_lower":"neck_lame_lower"
                },
                "root":"root",
                "root_motion_scale":1.0,
                "feet":[]
            }"#,
        )
        .unwrap();
        run_args(&svec(&[
            "retarget",
            "helmet",
            output.to_str().unwrap(),
            "--source-rig",
            source.to_str().unwrap(),
            "--target-rig",
            source.to_str().unwrap(),
            "--map",
            map_path.to_str().unwrap(),
        ]))
        .unwrap();
        let (_, rig, _, animations) = load_rig_bundle(&output, RigLimits::default()).unwrap();
        assert_eq!(animations.clips.len(), 6);
        assert_eq!(rig.spec.joints.len(), 6);
        let report = fs::read_to_string(output.join("retarget.json")).unwrap();
        assert!(report.contains("\"mapped_joint_count\": 6"));
        run_args(&svec(&[
            "validate-rig",
            "helmet",
            "--rig",
            output.to_str().unwrap(),
        ]))
        .unwrap();
        let _ = fs::remove_dir_all(&root);
    }
}
