//! `armature preview`: lit perspective pictures of an asset, its clips and its textures.
use super::*;
use armature_core::{cross, dot, sub, Vec3};
use armature_render::preview::{
    render_preview_sheet, PreviewAngle, PreviewAtlas, PreviewMaterial, PreviewTriangle,
};
use armature_rig::transform_surface_for_pose;
use armature_surface::SurfaceMeshSet;
use std::collections::HashMap;

const USAGE: &str = "usage: armature preview <fixture> <output.png> [--clip <name> [--frame <n,n,...>]] [--turntable <views>] [--azimuth <deg>] [--elevation <deg>] [--focus <part>] [--surface <surface_dir>] [--rig <rig_dir>] [--size <px>] [--master] [--include-shader-proxies]";
const CREASE_DEG: f32 = 46.0;

/// Corner normals smoothed across edges flatter than the exporter's default crease.
fn smooth_normals(part: &armature_core::Part) -> Vec<[Vec3; 3]> {
    let mesh = &part.mesh;
    let key = |i: u32| mesh.positions[i as usize].map(|c| (c + 0.0).to_bits());
    // Length is twice the face area, so large faces carry more weight.
    let faces: Vec<Vec3> = mesh
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
            cross(sub(b, a), sub(c, a))
        })
        .collect();
    let mut around: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (ti, t) in mesh.triangles.iter().enumerate() {
        for &i in t {
            around.entry(key(i)).or_default().push(ti);
        }
    }
    let crease = CREASE_DEG.to_radians().cos();
    let len = |v: Vec3| dot(v, v).sqrt().max(1e-20);
    mesh.triangles
        .iter()
        .enumerate()
        .map(|(ti, t)| {
            let own = faces[ti];
            t.map(|i| {
                let mut sum = [0.0f32; 3];
                for &other in &around[&key(i)] {
                    let f = faces[other];
                    if dot(own, f) >= crease * len(own) * len(f) {
                        sum = [sum[0] + f[0], sum[1] + f[1], sum[2] + f[2]];
                    }
                }
                let l = len(sum);
                sum.map(|c| c / l)
            })
        })
        .collect()
}

fn triangles(
    scene: &Scene,
    surface: Option<&SurfaceMeshSet>,
    proxies: bool,
) -> Vec<PreviewTriangle> {
    let mut out = Vec::new();
    let mut textured = surface.map(|s| s.parts.iter());
    for part in &scene.parts {
        let atlas_part = match (&mut textured, part.role) {
            (Some(parts), Role::Surface) => parts.next(),
            _ => None,
        };
        if part.role == Role::ShaderProxy && !proxies {
            continue;
        }
        let smooth = match atlas_part {
            Some(_) => Vec::new(),
            None => smooth_normals(part),
        };
        for (ti, t) in part.mesh.triangles.iter().enumerate() {
            let corners = atlas_part.map(|p| p.corners[ti]);
            out.push(PreviewTriangle {
                positions: t.map(|i| part.mesh.positions[i as usize]),
                normals: corners.map_or_else(|| smooth[ti], |c| c.map(|a| a.normal)),
                atlas: corners.map(|c| c.map(|a| (a.uv, a.tangent))),
                // Proxy triangles use a second copy of the material that casts no shadow.
                material: part.material_at(ti)
                    + if part.role == Role::ShaderProxy {
                        scene.materials.len()
                    } else {
                        0
                    },
            });
        }
    }
    out
}

pub(super) fn run(tail: &[String]) -> Result<(), String> {
    let (fixture, output, opts) = extract_target_path_and_opts(tail, USAGE)?;
    if output.extension().and_then(|ext| ext.to_str()) != Some("png") {
        return Err("preview output must use the .png extension".into());
    }
    let (mut clip_name, mut frames, mut focus) = (None, None, None);
    let (mut surface_dir, mut rig_dir) = (None, None);
    let (mut azimuth, mut elevation) = (35.0f32, 20.0f32);
    let (mut turntable, mut size) = (1u32, None);
    let (mut master, mut proxies) = (false, false);
    let mut i = 0;
    while i < opts.len() {
        match opts[i].as_str() {
            "--master" => {
                master = true;
                i += 1;
                continue;
            }
            "--include-shader-proxies" => {
                proxies = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        let flag = opts[i].as_str();
        let value = || {
            opts.get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))
        };
        match flag {
            "--clip" => clip_name = Some(value()?.clone()),
            "--frame" | "--frames" => {
                let raw = value()?;
                frames = Some(
                    raw.split(',')
                        .map(|f| f.trim().parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| format!("invalid frame list '{raw}' for {flag}"))?,
                );
            }
            "--focus" => focus = Some(value()?.clone()),
            "--surface" => surface_dir = Some(PathBuf::from(value()?)),
            "--rig" => rig_dir = Some(PathBuf::from(value()?)),
            "--azimuth" => azimuth = parse_f32_flag(flag, value()?)?,
            "--elevation" => elevation = parse_f32_flag(flag, value()?)?,
            "--turntable" => turntable = parse_positive_u32(flag, value()?)?,
            "--size" => size = Some(parse_positive_u32(flag, value()?)?),
            other => {
                return Err(format!("unknown preview option '{other}'; use --help"));
            }
        }
        i += 2;
    }
    if clip_name.is_none() && (frames.is_some() || rig_dir.is_some()) {
        return Err("--frame and --rig need --clip <name>".into());
    }
    if master && (surface_dir.is_some() || clip_name.is_some()) {
        return Err("--master previews the resting model without --surface or --clip".into());
    }

    let rest = build_validated_rig_scene(&fixture, master)?;
    let surf_limits = SurfaceLimits::default();
    let bundle = surface_dir
        .map(|dir| load_surface_bundle_for_cli(&dir, &fixture, &rest, surf_limits))
        .transpose()?;
    let surface = bundle.as_ref().map(|b| &b.surface);

    let mut poses = Vec::new();
    let mut labels = Vec::new();
    match clip_name {
        None => {
            poses.push(triangles(&rest, surface, proxies));
            labels.push("rest".to_string());
        }
        Some(name) => {
            let limits = RigLimits::default();
            let (vrig, bindings, anims) = match rig_dir {
                Some(dir) => {
                    let (spec, vrig, bindings, anims) = load_rig_bundle(&dir, limits)?;
                    if spec.fixture_name != fixture {
                        return Err(format!(
                            "rig fixture '{}' does not match requested fixture '{fixture}'",
                            spec.fixture_name
                        ));
                    }
                    spec.validate_against_game_scene(&rest)?;
                    (vrig, bindings, anims)
                }
                None => {
                    let (_, _, vrig, bindings, anims) = rig_bundle_for(&fixture, limits)?;
                    (vrig, bindings, anims)
                }
            };
            let Some(clip) = anims.clips.iter().find(|c| c.name == name) else {
                let known: Vec<&str> = anims.clips.iter().map(|c| c.name.as_str()).collect();
                return Err(format!(
                    "no clip named '{name}'; '{fixture}' has {}",
                    known.join(", ")
                ));
            };
            // Without a list, spread up to eight frames over the clip, both ends included.
            let last = clip.sample_count - 1;
            let frames = frames.unwrap_or_else(|| {
                let shown = clip.sample_count.clamp(2, 8);
                (0..shown).map(|k| k * last / (shown - 1)).collect()
            });
            for f in frames {
                if f > last {
                    return Err(format!("frame {f} is outside clip '{name}' (0..={last})"));
                }
                let pose = clip.sample_at_frame(&vrig, f)?;
                let posed = evaluate_posed_scene(&rest, &vrig, &bindings, &pose, limits)?;
                let skin = surface
                    .map(|s| transform_surface_for_pose(&rest, s, &bindings, &pose))
                    .transpose()?;
                poses.push(triangles(&posed.posed_scene, skin.as_ref(), proxies));
                labels.push(format!("{name}:{f}"));
            }
        }
    }

    let focus = focus
        .map(|name| {
            let mut at = 0usize;
            for part in &rest.parts {
                if part.role == Role::ShaderProxy && !proxies {
                    continue;
                }
                let n = part.mesh.triangles.len();
                if part.name == name {
                    return Ok((at..at + n).collect::<Vec<_>>());
                }
                at += n;
            }
            let known: Vec<&str> = rest.parts.iter().map(|p| p.name.as_str()).collect();
            Err(format!(
                "no visible part named '{name}'; '{fixture}' has {}",
                known.join(", ")
            ))
        })
        .transpose()?;
    let materials: Vec<PreviewMaterial> = [true, false]
        .iter()
        .flat_map(|&casts_shadow| {
            rest.materials.iter().map(move |m| PreviewMaterial {
                base_color: m.base_color,
                emissive: m.emissive,
                metallic: m.metallic,
                roughness: m.roughness,
                casts_shadow,
            })
        })
        .collect();
    let pages = bundle
        .as_ref()
        .map(|b| {
            let n = b.surface.atlas_size;
            let read = |png: &[u8]| decode_rgb8_atlas_png(png, n, surf_limits.max_working_bytes);
            Ok::<_, String>((
                n,
                read(&b.base_color_png)?,
                read(&b.normal_png)?,
                read(&b.orm_png)?,
            ))
        })
        .transpose()?;
    let atlas = pages
        .as_ref()
        .map(|(size, base, normal, orm)| PreviewAtlas {
            size: *size,
            base_color_srgb: base,
            normal_rgb: normal,
            orm_rgb: orm,
        });
    let angles: Vec<PreviewAngle> = (0..turntable)
        .map(|k| PreviewAngle {
            azimuth_deg: azimuth + 360.0 * k as f32 / turntable as f32,
            elevation_deg: elevation,
        })
        .collect();
    let tiles = poses.len() * angles.len();
    let size = size.unwrap_or(if tiles == 1 { 1024 } else { 448 });
    let sheet = render_preview_sheet(&poses, focus.as_deref(), &materials, atlas, &angles, size)?;
    ensure_parent_dir(&output)?;
    let png = armature_render::encode::png_rgb8(sheet.width, sheet.height, &sheet.pixels)?;
    fs::write(&output, png).map_err(|e| format!("{}: {e}", output.display()))?;
    let views: Vec<String> = angles
        .iter()
        .map(|a| {
            format!(
                "{}",
                (a.azimuth_deg.rem_euclid(360.0) * 10.0).round() / 10.0
            )
        })
        .collect();
    println!(
        "previewed {fixture}: {}x{} px, {} per row, left to right: poses {} at azimuths {} -> {}",
        sheet.width,
        sheet.height,
        sheet.width / size,
        labels.join(" "),
        views.join(" "),
        output.display()
    );
    Ok(())
}
