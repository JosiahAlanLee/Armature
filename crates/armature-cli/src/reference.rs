use super::{build_target_scene, extract_target_path_and_opts, registered_recipe, rig_bundle_for};
use armature_core::{Scene, Vec3};
use armature_render::{
    encode::png_rgba8, render_view_with_part_ids, Camera, RenderLimits, RenderOptions,
};
use armature_rig::{evaluate_posed_scene, RigLimits};
use armature_surface::json::{parse_json_bounded, JsonValue};
use std::{fmt::Write, fs, io::Read, path::Path};

const MAX_IMAGE_BYTES: u64 = 8 * 1024 * 1024;

fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    let file = fs::File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
    if bytes.len() as u64 > max {
        return Err(format!(
            "{} exceeds the reference input size limit",
            path.display()
        ));
    }
    Ok(bytes)
}

fn coordinates<const N: usize>(value: &JsonValue) -> Result<[f32; N], String> {
    let values = value.as_arr()?;
    if values.len() != N {
        return Err(format!("expected {N} coordinates"));
    }
    let mut out = [0.0; N];
    for (dst, value) in out.iter_mut().zip(values) {
        let n = value.as_f64()? as f32;
        if !n.is_finite() {
            return Err("reference coordinates must be finite".into());
        }
        *dst = n;
    }
    Ok(out)
}

fn png_dimensions(png: &[u8]) -> Result<(u32, u32), String> {
    if png.len() < 24 || &png[..8] != b"\x89PNG\r\n\x1a\n" || &png[12..16] != b"IHDR" {
        return Err("reference image must be a PNG".into());
    }
    Ok((
        u32::from_be_bytes(png[16..20].try_into().unwrap()),
        u32::from_be_bytes(png[20..24].try_into().unwrap()),
    ))
}

fn image_base64(svg: &mut String, bytes: &[u8]) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for c in bytes.chunks(3) {
        let a = c[0];
        let b = c.get(1).copied().unwrap_or(0);
        let d = c.get(2).copied().unwrap_or(0);
        svg.push(TABLE[usize::from(a >> 2)] as char);
        svg.push(TABLE[usize::from((a & 3) << 4 | b >> 4)] as char);
        svg.push(if c.len() > 1 {
            TABLE[usize::from((b & 15) << 2 | d >> 6)] as char
        } else {
            '='
        });
        svg.push(if c.len() > 2 {
            TABLE[usize::from(d & 63)] as char
        } else {
            '='
        });
    }
}

fn authored_camera(
    scene: &Scene,
    front: bool,
    width: u32,
    height: u32,
    origin: [f32; 2],
    pixels_per_unit: f32,
) -> Result<Camera, String> {
    if !pixels_per_unit.is_finite() || pixels_per_unit <= 0.0 {
        return Err("pixels_per_unit must be positive and finite".into());
    }
    let pixel_size = pixels_per_unit.recip();
    let across = (width as f32 * 0.5 - origin[0]) * pixel_size;
    let vertical = (origin[1] - height as f32 * 0.5) * pixel_size;
    let (center, toward, depth_axis) = if front {
        ([0.0, across, vertical], [1.0, 0.0, 0.0], 0)
    } else {
        ([across, 0.0, vertical], [0.0, -1.0, 0.0], 1)
    };
    let extent = 1.0
        + scene
            .parts
            .iter()
            .flat_map(|part| &part.mesh.positions)
            .map(|p| p[depth_axis].abs())
            .fold(0.0_f32, f32::max);
    Camera::from_look(
        center,
        toward,
        [0.0, 0.0, 1.0],
        pixel_size,
        width,
        height,
        extent,
        0.0,
        2.0 * extent,
    )
}

fn append_edges(svg: &mut String, ids: &[u32], width: u32, height: u32) -> Result<(), String> {
    let w = width as usize;
    let h = height as usize;
    let pixels = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let x = i % w;
            let y = i / w;
            if id != 0
                && (x == 0
                    || y == 0
                    || x + 1 == w
                    || y + 1 == h
                    || ids[i - 1] != id
                    || ids[i + 1] != id
                    || ids[i - w] != id
                    || ids[i + w] != id)
            {
                [39, 230, 235, 220]
            } else {
                [0; 4]
            }
        })
        .collect::<Vec<_>>();
    let png = png_rgba8(width, height, &pixels)?;
    write!(
        svg,
        "<image width='{width}' height='{height}' href='data:image/png;base64,"
    )
    .unwrap();
    image_base64(svg, &png);
    svg.push_str("'/>");
    Ok(())
}

fn append_landmarks(
    svg: &mut String,
    view: &JsonValue,
    camera: &Camera,
    joints: &[(String, Vec3)],
) -> Result<(), String> {
    let obj = view.as_obj()?;
    let Some(landmarks) = obj.get("landmarks") else {
        return Ok(());
    };
    for item in landmarks.as_arr()? {
        let pin = item.as_obj()?;
        let [sx, sy] = coordinates(pin.get("pixel").ok_or("landmark requires pixel")?)?;
        let model = match (pin.get("point"), pin.get("joint")) {
            (Some(p), None) => coordinates(p)?,
            (None, Some(joint)) => {
                let name = joint.as_str()?;
                joints
                    .iter()
                    .find(|j| j.0 == name)
                    .map(|j| j.1)
                    .ok_or_else(|| format!("unknown landmark joint '{name}'"))?
            }
            _ => return Err("landmark requires exactly one of point or joint".into()),
        };
        let [mx, my, _] = camera.project_point(model);
        write!(svg, "<line x1='{sx}' y1='{sy}' x2='{mx}' y2='{my}' stroke='#ffd66b'/>            <circle cx='{sx}' cy='{sy}' r='3' fill='#ffd66b'/>            <circle cx='{mx}' cy='{my}' r='3' fill='#27e6eb'/>").expect("writing to a string cannot fail");
    }
    Ok(())
}

pub(super) fn run(tail: &[String]) -> Result<(), String> {
    let (fixture, output, opts) = extract_target_path_and_opts(
        tail, "usage: armature reference <fixture> <output.svg> --sheet <reference.json> [--clip <name> --frame <n>]",
    )?;
    if output.extension().and_then(|ext| ext.to_str()) != Some("svg") {
        return Err("reference output must use the .svg extension".into());
    }
    let mut sheet = None;
    let mut clip = None;
    let mut frame = None;
    for pair in opts.chunks(2) {
        let val = pair
            .get(1)
            .ok_or_else(|| format!("missing value after {}", pair[0]))?;
        match pair[0].as_str() {
            "--sheet" => sheet = Some(Path::new(val)),
            "--clip" => clip = Some(val.as_str()),
            "--frame" => frame = Some(val.parse::<u32>().map_err(|_| "invalid reference frame")?),
            other => return Err(format!("unknown reference option '{other}'")),
        }
    }
    let sheet = sheet.ok_or("reference requires --sheet")?;
    let parent = sheet.parent().unwrap_or(Path::new("."));
    let bytes = read_bounded(sheet, 256 * 1024)?;
    let doc = parse_json_bounded(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)?;
    let (scene, joints): (Scene, Vec<(String, Vec3)>) = match (clip, frame) {
        (Some(clip), Some(frame)) => {
            let limits = RigLimits::default();
            let (rest, spec, rig, bindings, anims) = rig_bundle_for(&fixture, limits)?;
            let clip = anims.find_clip(clip)?;
            if frame >= clip.sample_count {
                return Err("reference frame is outside the clip".into());
            }
            let pose = clip.sample_at_frame(&rig, frame)?;
            let joints = spec
                .joints
                .iter()
                .zip(&pose.world_pose)
                .map(|(joint, transform)| (joint.name.clone(), transform.transform_point([0.0; 3])))
                .collect();
            (
                evaluate_posed_scene(&rest, &rig, &bindings, &pose, limits)?.posed_scene,
                joints,
            )
        }
        (None, None) => {
            let joints = registered_recipe(&fixture)
                .and_then(|recipe| recipe.rig)
                .map(|rig| {
                    rig.joints
                        .iter()
                        .map(|joint| (joint.name.clone(), joint.pivot))
                        .collect()
                })
                .unwrap_or_default();
            (build_target_scene(&fixture, false)?, joints)
        }
        _ => return Err("reference needs both --clip and --frame for a posed overlay".into()),
    };
    let views = doc.as_obj()?;
    let front = views
        .get("front")
        .ok_or("reference sheet requires a front view")?;
    let side = views
        .get("side")
        .ok_or("reference sheet requires a side view")?;
    let mut groups = String::new();
    let mut total_width = 0;
    let mut total_height = 0;
    for (name, view) in [("front", front), ("side", side)] {
        let image = read_bounded(&parent.join(view.req_str("image")?), MAX_IMAGE_BYTES)?;
        let (width, height) = png_dimensions(&image)?;
        let origin = coordinates(
            view.as_obj()?
                .get("origin")
                .ok_or("reference view requires origin")?,
        )?;
        let scale = view
            .as_obj()?
            .get("pixels_per_unit")
            .ok_or("reference view requires pixels_per_unit")?
            .as_f64()? as f32;
        let camera = authored_camera(&scene, name == "front", width, height, origin, scale)?;
        let (_, ids) = render_view_with_part_ids(
            &scene,
            &camera,
            RenderOptions {
                flat_color: false,
                ..Default::default()
            },
            RenderLimits::default(),
        )?;
        let _ = write!(groups, "<g id='{name}' transform='translate({total_width} 0)'><title>{name}</title>            <image width='{width}' height='{height}' href='data:image/png;base64,");
        image_base64(&mut groups, &image);
        groups.push_str("'/>");
        append_edges(&mut groups, &ids, width, height)?;
        append_landmarks(&mut groups, view, &camera, &joints)?;
        groups.push_str("</g>\n");
        total_width += width;
        total_height = total_height.max(height);
    }
    fs::write(&output, format!("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {total_width} {total_height}'>\n{groups}</svg>\n"))
        .map_err(|err| format!("{}: {err}", output.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_render::encode::png_gray8;

    #[test]
    fn reference_aligns_the_same_world_origin_and_scale_in_both_views() {
        let scene = Scene::default();
        let front = authored_camera(&scene, true, 100, 120, [42.0, 93.0], 4.0).unwrap();
        let side = authored_camera(&scene, false, 100, 120, [42.0, 93.0], 4.0).unwrap();
        assert_eq!(front.project_point([8.0, 3.0, 2.0])[..2], [54.0, 85.0]);
        assert_eq!(side.project_point([8.0, 3.0, 2.0])[..2], [74.0, 85.0]);
        assert!(authored_camera(&scene, true, 100, 120, [42.0, 93.0], 0.0).is_err());
    }

    #[test]
    fn reference_cli_exports_calibrated_rest_and_pose() {
        let root = std::env::temp_dir().join(format!("armature_reference_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let fixture = root.join("leaf.json");
        fs::write(
            &fixture,
            include_str!("../../../examples/recipes/framed_skirt.json"),
        )
        .unwrap();
        let sheet = root.join("sheet.json");
        fs::write(
            root.join("ref.png"),
            png_gray8(64, 64, &[128; 4096]).unwrap(),
        )
        .unwrap();
        let view = r#"{"image":"ref.png","origin":[28,59],"pixels_per_unit":3,
                      "landmarks":[{"pixel":[21,22],"joint":"hinge"}]}"#;
        fs::write(&sheet, format!(r#"{{"front":{view},"side":{view}}}"#)).unwrap();
        let run = |name: &str, opts: &[&str]| {
            let output = root.join(name);
            let mut args = vec![
                "reference",
                fixture.to_str().unwrap(),
                output.to_str().unwrap(),
                "--sheet",
                sheet.to_str().unwrap(),
            ];
            args.extend_from_slice(opts);
            super::super::run_args(&args.into_iter().map(str::to_owned).collect::<Vec<_>>())
                .unwrap();
            fs::read_to_string(output).unwrap()
        };
        let rest = run("rest.svg", &[]);
        let posed = run("posed.svg", &["--clip", "SWING", "--frame", "6"]);
        assert!(rest.contains("viewBox='0 0 128 64'"));
        assert!(rest.contains("<circle cx='22' cy='17'"));
        assert!(posed.contains("id='side'"));
        assert_ne!(rest, posed);
        fs::remove_dir_all(root).unwrap();
    }
}
