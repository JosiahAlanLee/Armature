//! GLB 2.0 static exporter. Internal +X forward, Z up -> [x,z,-y].
//!
//! - `glb`: Legacy Wave 1–3 untextured exporter (preserved verbatim for bit-for-bit regression identity).
//! - `glb_textured`: Opt-in Wave 4 surface exporter (`W4-S5`, `11.4`, `11.5`) emitting seam-split
//!   `POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, embedded `image/png` BaseColor/Normal/ORM
//!   `bufferViews`, `CLAMP_TO_EDGE` atlas sampler, unit PBR factors (`[1,1,1,1]`), and stable
//!   `Role::ShaderProxy` fire-frame coordinates & `TEXCOORD_0` UVs.

use armature_core::{Limits, Role, Scene};
use armature_surface::{to_glb_vec3, SurfaceLimits, SurfaceMeshSet};

fn v3(v: [f32; 3]) -> String {
    format!("[{},{},{}]", v[0], v[1], v[2])
}
fn v4(v: [f32; 4]) -> String {
    format!("[{},{},{},{}]", v[0], v[1], v[2], v[3])
}
fn v2(v: [f32; 2]) -> String {
    format!("[{},{}]", v[0], v[1])
}
fn append_u32(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes());
}
fn pad4(b: &mut Vec<u8>) {
    while b.len() % 4 != 0 {
        b.push(0);
    }
}

/// Legacy Wave 1–3 untextured GLB 2.0 exporter (preserved byte-for-byte unchanged!).
/// Null Run map units per metre (`32 u = 1 m`).
pub const MAP_UNITS_PER_METRE: f32 = 32.0;

fn glb_chunks(glb: &[u8]) -> Result<(&str, &[u8]), String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" {
        return Err("not a GLB container".into());
    }
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    if &glb[16..20] != b"JSON" || 20 + json_len > glb.len() {
        return Err("GLB JSON chunk missing or truncated".into());
    }
    let json = std::str::from_utf8(&glb[20..20 + json_len]).map_err(|e| e.to_string())?;
    let rest = &glb[20 + json_len..];
    if rest.is_empty() {
        return Ok((json, rest));
    }
    if rest.len() < 8 || &rest[4..8] != b"BIN\0" {
        return Err("GLB BIN chunk header missing".into());
    }
    Ok((json, rest))
}

/// Index of the `]` closing the array whose `[` is at `open` (string-aware).
fn matching_bracket(text: &[u8], open: usize) -> Result<usize, String> {
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &c) in text.iter().enumerate().skip(open) {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, b'\\') => esc = true,
                (false, b'"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
    }
    Err("unbalanced JSON array in GLB".into())
}

/// Re-express an Armature GLB in other units without touching vertex, joint or animation data:
/// every scene root is parented under one new `armature_units` node scaled by
/// `1 / map_units_per_unit` (`32.0` gives metres, the glTF convention), and `asset.extras`
/// records the change. A factor of `1.0` returns the input unchanged.
pub fn glb_with_unit_scale(glb: &[u8], map_units_per_unit: f32) -> Result<Vec<u8>, String> {
    if !map_units_per_unit.is_finite() || map_units_per_unit <= 0.0 {
        return Err("unit scale must be finite and positive".into());
    }
    if map_units_per_unit == 1.0 {
        return Ok(glb.to_vec());
    }
    let (json, bin_chunk) = glb_chunks(glb)?;
    let doc = armature_surface::json::parse_json_bounded(json.trim_end())?;
    let root = doc.as_obj()?;
    let node_count = root.get("nodes").ok_or("GLB has no nodes")?.as_arr()?.len();
    let scenes = root.get("scenes").ok_or("GLB has no scenes")?.as_arr()?;
    if scenes.len() != 1 {
        return Err("expected exactly one scene".into());
    }
    let roots: Vec<String> = scenes[0]
        .as_obj()?
        .get("nodes")
        .ok_or("scene has no nodes")?
        .as_arr()?
        .iter()
        .map(|v| v.as_u32().map(|n| n.to_string()))
        .collect::<Result<_, _>>()?;
    let old_scene = format!(r#""scenes":[{{"nodes":[{}]}}]"#, roots.join(","));
    if json.matches(&old_scene).count() != 1 {
        return Err("unexpected GLB scene layout (not written by Armature?)".into());
    }
    let s = 1.0 / map_units_per_unit;
    let mut text = json.trim_end().replacen(
        &old_scene,
        &format!(r#""scenes":[{{"nodes":[{node_count}]}}]"#),
        1,
    );
    // Armature writes the top-level node array straight after the scene list.
    let marker = format!(r#""scenes":[{{"nodes":[{node_count}]}}],"nodes":["#);
    let nodes_at = text
        .find(&marker)
        .map(|i| i + marker.len() - 1)
        .ok_or("top-level nodes array not found after scenes")?;
    let close = matching_bracket(text.as_bytes(), nodes_at)?;
    let unit_node = format!(
        r#",{{"name":"armature_units","scale":[{s},{s},{s}],"children":[{}],"extras":{{"map_units_per_unit":{map_units_per_unit}}}}}"#,
        roots.join(",")
    );
    text.insert_str(close, &unit_node);
    let units = if (map_units_per_unit - MAP_UNITS_PER_METRE).abs() < 1e-6 {
        "metres".to_string()
    } else {
        format!("map_units_div_{map_units_per_unit}")
    };
    let old_units = r#""units":"map_units""#;
    if !text.contains(old_units) {
        return Err("GLB asset extras do not declare map units".into());
    }
    text = text.replacen(
        old_units,
        &format!(r#""units":"{units}","source_units":"map_units","map_units_per_unit":{map_units_per_unit}"#),
        1,
    );
    armature_surface::json::parse_json_bounded(&text)
        .map_err(|e| format!("unit-scaled GLB JSON failed to re-parse: {e}"))?;
    let mut json_bytes = text.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + bin_chunk.len();
    let mut out = Vec::with_capacity(total);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((json_bytes.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(json_bytes);
    out.extend(bin_chunk);
    Ok(out)
}

pub fn glb(scene: &Scene, limits: Limits) -> Result<Vec<u8>, String> {
    scene.validate(limits)?;
    let mut bin = Vec::new();
    let (mut views, mut accessors, mut meshes, mut nodes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let materials: Vec<_> = scene
        .materials
        .iter()
        .map(|m| {
            let [r, g, b, a] = m.base_color;
            format!(
                r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},{a}],"metallicFactor":{},"roughnessFactor":{}}},"alphaMode":"{}"}}"#,
                m.name,
                m.metallic,
                m.roughness,
                if a < 1. { "BLEND" } else { "OPAQUE" }
            )
        })
        .collect();
    for p in &scene.parts {
        let idx = views.len();
        let offset = bin.len();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &[x, y, z] in &p.mesh.positions {
            let v = [x, z, -y];
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
                bin.extend(v[k].to_le_bytes());
            }
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{},"target":34962}}"#,
            bin.len() - offset
        ));
        accessors.push(format!(
            r#"{{"bufferView":{idx},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,
            p.mesh.positions.len(),
            v3(lo),
            v3(hi)
        ));
        let offset = bin.len();
        for t in &p.mesh.triangles {
            for &i in t {
                append_u32(&mut bin, i);
            }
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{},"target":34963}}"#,
            bin.len() - offset
        ));
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            idx + 1,
            p.mesh.triangles.len() * 3
        ));
        let i = meshes.len();
        meshes.push(format!(
            r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{idx}}},"indices":{},"material":{}}}]}}"#,
            p.name,
            idx + 1,
            p.material
        ));
        let attachment = p
            .attachment
            .as_ref()
            .map(|s| format!(r#","attachment":"{s}""#))
            .unwrap_or_default();
        let role = match p.role {
            Role::Surface => "surface",
            Role::ShaderProxy => "shader_proxy",
        };
        nodes.push(format!(
            r#"{{"name":"{}","mesh":{i},"extras":{{"role":"{role}"{attachment}}}}}"#,
            p.name
        ));
    }
    let roots = (0..nodes.len())
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"Armature 0.1","extras":{{"units":"map_units","axis":"X_forward_Y_up"}}}},"scene":0,"scenes":[{{"nodes":[{roots}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        nodes.join(","),
        meshes.join(","),
        materials.join(","),
        accessors.join(","),
        views.join(","),
        bin.len()
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = u32::try_from(28usize + json.len() + bin.len()).map_err(|_| "GLB too large")?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend(b"glTF");
    append_u32(&mut out, 2);
    append_u32(&mut out, total);
    append_u32(&mut out, json.len() as u32);
    out.extend(b"JSON");
    out.extend(json);
    append_u32(&mut out, bin.len() as u32);
    out.extend(b"BIN\0");
    out.extend(bin);
    Ok(out)
}

pub struct TexturedGlbInput<'a> {
    pub surface: &'a SurfaceMeshSet,
    pub base_color_png: &'a [u8],
    pub normal_png: &'a [u8],
    pub orm_png: &'a [u8],
}

/// Opt-in Wave 4 textured GLB 2.0 exporter (`W4-S5`, `11.4`, `11.5`).
///
/// Material binding rule:
/// - `Role::Surface` materials share the single packed BaseColor (`sRGB`), Normal (`linear`, OpenGL `+Y` up),
///   and ORM (`linear`, `R = AO`, `G = Roughness`, `B = Metallic`) textures with `baseColorFactor = [1,1,1,1]`,
///   `metallicFactor = 1.0`, `roughnessFactor = 1.0` so material factors are NEVER double-applied on top
///   of the atlas, while keeping stable distinct material names and part->material indices!
/// - `Role::ShaderProxy` materials remain untextured (`BLEND` / `OPAQUE` from `m.base_color`), and proxy
///   parts export `POSITION`, `NORMAL`, cylindrical `TEXCOORD_0` UVs, and `extras.fire_frame` matching
///   the socket metadata (`11.5`).
pub fn glb_textured(
    scene: &Scene,
    input: &TexturedGlbInput<'_>,
    limits: Limits,
    surf_limits: SurfaceLimits,
) -> Result<Vec<u8>, String> {
    scene.validate(limits)?;
    input.surface.validate(scene, surf_limits)?;
    for (name, png) in [
        ("base_color.png", input.base_color_png),
        ("normal.png", input.normal_png),
        ("orm.png", input.orm_png),
    ] {
        armature_render::encode::validate_rgb8_atlas_png(
            png,
            input.surface.atlas_size,
            surf_limits.max_working_bytes,
        )
        .map_err(|err| format!("invalid '{name}': {err}"))?;
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut accessors: Vec<String> = Vec::new();
    let mut meshes: Vec<String> = Vec::new();
    let mut nodes: Vec<String> = Vec::new();

    // Track which material indices are actually used by Surface vs ShaderProxy parts:
    let mut mat_used_by_proxy = vec![false; scene.materials.len()];
    for p in &scene.parts {
        if p.role == Role::ShaderProxy {
            mat_used_by_proxy[p.material] = true;
        }
    }

    let mut total_expanded_verts = 0usize;
    let mut surf_ord = 0usize;
    let mut proxy_ord = 0usize;

    for p in &scene.parts {
        match p.role {
            Role::Surface => {
                let rem = surf_limits
                    .max_expanded_vertices
                    .checked_sub(total_expanded_verts)
                    .ok_or("expanded vertex budget exceeded")?;
                let flat = input.surface.flatten_part_for_glb(surf_ord, &p.mesh, rem)?;
                surf_ord += 1;
                total_expanded_verts += flat.positions_glb.len();

                // 1. POSITION (VEC3, target 34962)
                pad4(&mut bin);
                let pos_bv = views.len();
                let pos_off = bin.len();
                let mut p_lo = [f32::INFINITY; 3];
                let mut p_hi = [f32::NEG_INFINITY; 3];
                for &v in &flat.positions_glb {
                    for k in 0..3 {
                        p_lo[k] = p_lo[k].min(v[k]);
                        p_hi[k] = p_hi[k].max(v[k]);
                        bin.extend_from_slice(&v[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - pos_off
                ));
                let pos_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,
                    flat.positions_glb.len(),
                    v3(p_lo),
                    v3(p_hi)
                ));

                // 2. NORMAL (VEC3, target 34962)
                pad4(&mut bin);
                let nrm_bv = views.len();
                let nrm_off = bin.len();
                let mut n_lo = [f32::INFINITY; 3];
                let mut n_hi = [f32::NEG_INFINITY; 3];
                for &n in &flat.normals_glb {
                    for k in 0..3 {
                        n_lo[k] = n_lo[k].min(n[k]);
                        n_hi[k] = n_hi[k].max(n[k]);
                        bin.extend_from_slice(&n[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - nrm_off
                ));
                let nrm_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,
                    flat.normals_glb.len(),
                    v3(n_lo),
                    v3(n_hi)
                ));

                // 3. TANGENT (VEC4, target 34962)
                pad4(&mut bin);
                let tan_bv = views.len();
                let tan_off = bin.len();
                let mut t_lo = [f32::INFINITY; 4];
                let mut t_hi = [f32::NEG_INFINITY; 4];
                for &t in &flat.tangents_glb {
                    for k in 0..4 {
                        t_lo[k] = t_lo[k].min(t[k]);
                        t_hi[k] = t_hi[k].max(t[k]);
                        bin.extend_from_slice(&t[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{tan_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - tan_off
                ));
                let tan_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{tan_bv},"componentType":5126,"count":{},"type":"VEC4","min":{},"max":{}}}"#,
                    flat.tangents_glb.len(),
                    v4(t_lo),
                    v4(t_hi)
                ));

                // 4. TEXCOORD_0 (VEC2, target 34962)
                pad4(&mut bin);
                let uv_bv = views.len();
                let uv_off = bin.len();
                let mut u_lo = [f32::INFINITY; 2];
                let mut u_hi = [f32::NEG_INFINITY; 2];
                for &uv in &flat.uvs {
                    for k in 0..2 {
                        u_lo[k] = u_lo[k].min(uv[k]);
                        u_hi[k] = u_hi[k].max(uv[k]);
                        bin.extend_from_slice(&uv[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{uv_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - uv_off
                ));
                let uv_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{uv_bv},"componentType":5126,"count":{},"type":"VEC2","min":{},"max":{}}}"#,
                    flat.uvs.len(),
                    v2(u_lo),
                    v2(u_hi)
                ));

                // 5. INDICES (SCALAR u32, target 34963)
                pad4(&mut bin);
                let idx_bv = views.len();
                let idx_off = bin.len();
                for &ix in &flat.indices {
                    append_u32(&mut bin, ix);
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}}"#,
                    bin.len() - idx_off
                ));
                let idx_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{idx_bv},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
                    flat.indices.len()
                ));

                let mesh_idx = meshes.len();
                meshes.push(format!(
                    r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TANGENT":{tan_acc},"TEXCOORD_0":{uv_acc}}},"indices":{idx_acc},"material":{}}}]}}"#,
                    p.name, p.material
                ));
                let attachment = p
                    .attachment
                    .as_ref()
                    .map(|s| format!(r#","attachment":"{s}""#))
                    .unwrap_or_default();
                nodes.push(format!(
                    r#"{{"name":"{}","mesh":{mesh_idx},"extras":{{"role":"surface"{attachment}}}}}"#,
                    p.name
                ));
            }
            Role::ShaderProxy => {
                // Export ShaderProxy with seam-split cylindrical UVs (`TEXCOORD_0`), smooth `NORMAL`,
                // untextured proxy material, and explicit `extras.fire_frame` matching socket (`11.5`)!
                let pf = input
                    .surface
                    .proxy_frames
                    .get(proxy_ord)
                    .ok_or("missing ProxyFireFrame for Role::ShaderProxy part")?;
                proxy_ord += 1;

                let nv = p.mesh.triangles.len() * 3;
                pad4(&mut bin);
                let pos_bv = views.len();
                let pos_off = bin.len();
                let mut p_lo = [f32::INFINITY; 3];
                let mut p_hi = [f32::NEG_INFINITY; 3];
                for &tri in &p.mesh.triangles {
                    for &vi in &tri {
                        let pg = to_glb_vec3(p.mesh.positions[vi as usize]);
                        for k in 0..3 {
                            p_lo[k] = p_lo[k].min(pg[k]);
                            p_hi[k] = p_hi[k].max(pg[k]);
                            bin.extend_from_slice(&pg[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - pos_off
                ));
                let pos_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(p_lo),
                    v3(p_hi)
                ));

                pad4(&mut bin);
                let nrm_bv = views.len();
                let nrm_off = bin.len();
                let mut n_lo = [f32::INFINITY; 3];
                let mut n_hi = [f32::NEG_INFINITY; 3];
                for nrms in &pf.normals {
                    for &n in nrms {
                        let ng = to_glb_vec3(n);
                        for k in 0..3 {
                            n_lo[k] = n_lo[k].min(ng[k]);
                            n_hi[k] = n_hi[k].max(ng[k]);
                            bin.extend_from_slice(&ng[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - nrm_off
                ));
                let nrm_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(n_lo),
                    v3(n_hi)
                ));

                pad4(&mut bin);
                let uv_bv = views.len();
                let uv_off = bin.len();
                let mut u_lo = [f32::INFINITY; 2];
                let mut u_hi = [f32::NEG_INFINITY; 2];
                for uvs in &pf.corners {
                    for &uv in uvs {
                        for k in 0..2 {
                            u_lo[k] = u_lo[k].min(uv[k]);
                            u_hi[k] = u_hi[k].max(uv[k]);
                            bin.extend_from_slice(&uv[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{uv_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - uv_off
                ));
                let uv_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{uv_bv},"componentType":5126,"count":{nv},"type":"VEC2","min":{},"max":{}}}"#,
                    v2(u_lo),
                    v2(u_hi)
                ));

                pad4(&mut bin);
                let idx_bv = views.len();
                let idx_off = bin.len();
                for ix in 0..(nv as u32) {
                    append_u32(&mut bin, ix);
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}}"#,
                    bin.len() - idx_off
                ));
                let idx_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{idx_bv},"componentType":5125,"count":{nv},"type":"SCALAR"}}"#
                ));

                let mesh_idx = meshes.len();
                meshes.push(format!(
                    r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TEXCOORD_0":{uv_acc}}},"indices":{idx_acc},"material":{}}}]}}"#,
                    p.name, p.material
                ));
                let attachment = p
                    .attachment
                    .as_ref()
                    .map(|s| format!(r#","attachment":"{s}""#))
                    .unwrap_or_default();
                let glb_piv = to_glb_vec3(pf.pivot);
                nodes.push(format!(
                    r#"{{"name":"{}","mesh":{mesh_idx},"extras":{{"role":"shader_proxy"{attachment},"fire_frame":{{"socket":"{}","world_pivot":{},"glb_pivot":{},"units":"map_units","uv_convention":"cylindrical_azimuth_x_elevation_z"}}}}}}"#,
                    p.name,
                    pf.socket_name,
                    v3(pf.pivot),
                    v3(glb_piv)
                ));
            }
        }
    }

    // Embed aligned PNG images (`0: base_color`, `1: normal`, `2: orm`) in binary bufferViews (no `target` per glTF 2.0 spec!):
    let mut images_json = Vec::with_capacity(3);
    for (img_name, img_bytes) in [
        ("base_color", input.base_color_png),
        ("normal", input.normal_png),
        ("orm", input.orm_png),
    ] {
        pad4(&mut bin);
        let bv_idx = views.len();
        let off = bin.len();
        bin.extend_from_slice(img_bytes);
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{off},"byteLength":{}}}"#,
            img_bytes.len()
        ));
        images_json.push(format!(
            r#"{{"name":"{img_name}","bufferView":{bv_idx},"mimeType":"image/png"}}"#
        ));
    }
    pad4(&mut bin);

    // Sampler 0: LINEAR mag (9729), LINEAR_MIPMAP_LINEAR min (9987), CLAMP_TO_EDGE wrapS/wrapT (33071)
    let samplers_json = r#"[{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}]"#;
    let textures_json =
        r#"[{"sampler":0,"source":0},{"sampler":0,"source":1},{"sampler":0,"source":2}]"#;

    let materials_json: Vec<String> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(mi, m)| {
            if mat_used_by_proxy[mi] {
                let [r, g, b, a] = m.base_color;
                format!(
                    r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},{a}],"metallicFactor":{},"roughnessFactor":{}}},"alphaMode":"{}"}}"#,
                    m.name,
                    m.metallic,
                    m.roughness,
                    if a < 1.0 { "BLEND" } else { "OPAQUE" }
                )
            } else {
                // Textured surface material sharing the unified BaseColor (tex 0), Normal (tex 1), and ORM (tex 2):
                // Factors set to 1.0 so PBR values from the atlas are never double-multiplied!
                format!(
                    r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[1,1,1,1],"baseColorTexture":{{"index":0}},"metallicFactor":1,"roughnessFactor":1,"metallicRoughnessTexture":{{"index":2}}}},"normalTexture":{{"index":1,"scale":1}},"occlusionTexture":{{"index":2,"strength":1}},"alphaMode":"OPAQUE"}}"#,
                    m.name
                )
            }
        })
        .collect();

    let roots = (0..nodes.len())
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"Armature 0.1","extras":{{"units":"map_units","axis":"X_forward_Y_up","surface_schema":"{}","normal_map_y":"opengl_plus_y_up","tangent_basis":"uv_derivative_gram_schmidt"}}}},"scene":0,"scenes":[{{"nodes":[{roots}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"textures":{textures_json},"images":[{}],"samplers":{samplers_json},"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        input.surface.schema,
        nodes.join(","),
        meshes.join(","),
        materials_json.join(","),
        images_json.join(","),
        accessors.join(","),
        views.join(","),
        bin.len()
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }

    let total = u32::try_from(28usize + json.len() + bin.len()).map_err(|_| "GLB too large")?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend(b"glTF");
    append_u32(&mut out, 2);
    append_u32(&mut out, total);
    append_u32(&mut out, json.len() as u32);
    out.extend(b"JSON");
    out.extend(json);
    append_u32(&mut out, bin.len() as u32);
    out.extend(b"BIN\0");
    out.extend(bin);
    Ok(out)
}

pub struct AnimatedGlbInput<'a> {
    pub rig: &'a armature_rig::ValidatedRig,
    pub bindings: &'a armature_rig::SceneBindings,
    pub animations: &'a armature_rig::AnimationSet,
    pub textured: Option<&'a TexturedGlbInput<'a>>,
    pub include_shader_proxies: bool,
}

fn compute_untextured_smooth_normals(mesh: &armature_core::Mesh) -> Vec<[f32; 3]> {
    let mut accum = vec![[0.0f32; 3]; mesh.positions.len()];
    for &t in &mesh.triangles {
        let p0 = mesh.positions[t[0] as usize];
        let p1 = mesh.positions[t[1] as usize];
        let p2 = mesh.positions[t[2] as usize];
        let fnrm = armature_core::cross(armature_core::sub(p1, p0), armature_core::sub(p2, p0));
        for &vi in &t {
            for k in 0..3 {
                accum[vi as usize][k] += fnrm[k];
            }
        }
    }
    for n in &mut accum {
        let len = armature_core::dot(*n, *n).sqrt();
        if len > 1e-12 {
            *n = [n[0] / len, n[1] / len, n[2] / len];
        } else {
            *n = [0.0, 0.0, 1.0];
        }
    }
    accum
}

/// Opt-in Wave 5 animated GLB 2.0 exporter (`W5-A5`).
///
/// Leaves `glb()` and `glb_textured()` completely untouched when animation is not requested.
/// Exports hierarchical joint nodes (`0..J`), skinned mesh nodes (`J..J+M`) referencing `skin: 0`,
/// `JOINTS_0` (`UNSIGNED_BYTE` `VEC4`), `WEIGHTS_0` (`FLOAT` `VEC4`, unit sum), column-major `MAT4`
/// `inverseBindMatrices` (`M_glb = C * M_world * C^-1`), `animations` channels in seconds,
/// optional Wave 4 PBR PNG textures, and `Role::ShaderProxy` `fire_frame` metadata.
pub fn glb_animated(
    scene: &Scene,
    input: &AnimatedGlbInput<'_>,
    limits: Limits,
    surf_limits: SurfaceLimits,
    rig_limits: armature_rig::RigLimits,
) -> Result<Vec<u8>, String> {
    scene.validate(limits)?;
    input.bindings.validate(scene, input.rig, rig_limits)?;
    input.animations.validate(input.rig, rig_limits)?;

    if let Some(tex) = input.textured {
        tex.surface.validate(scene, surf_limits)?;
        for (name, png) in [
            ("base_color.png", tex.base_color_png),
            ("normal.png", tex.normal_png),
            ("orm.png", tex.orm_png),
        ] {
            armature_render::encode::validate_rgb8_atlas_png(
                png,
                tex.surface.atlas_size,
                surf_limits.max_working_bytes,
            )
            .map_err(|err| format!("invalid '{name}': {err}"))?;
        }
    }

    let nj = input.rig.spec.joints.len();
    if nj > rig_limits.max_joints || nj > 255 {
        return Err(format!("joint count {nj} exceeds animated GLB u8 limit"));
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut accessors: Vec<String> = Vec::new();
    let mut meshes: Vec<String> = Vec::new();
    let mut nodes: Vec<String> = Vec::new();

    // 1. Build joint hierarchy nodes `0..nj` in topological parent-first order:
    let mut children_per_joint: Vec<Vec<usize>> = vec![Vec::new(); nj];
    let mut root_nodes: Vec<usize> = Vec::new();
    for (ji, j) in input.rig.spec.joints.iter().enumerate() {
        match j.parent {
            Some(p) => children_per_joint[p].push(ji),
            None => root_nodes.push(ji),
        }
    }
    for (ji, j) in input.rig.spec.joints.iter().enumerate() {
        let gt = armature_rig::pos_to_glb(j.rest_local_translation);
        let gq = armature_rig::quat_to_glb(j.rest_local_rotation);
        let ch_field = if children_per_joint[ji].is_empty() {
            String::new()
        } else {
            let cs = children_per_joint[ji]
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(r#","children":[{cs}]"#)
        };
        nodes.push(format!(
            r#"{{"name":"{}","translation":{},"rotation":{}{ch_field},"extras":{{"role":"joint","joint_index":{ji}}}}}"#,
            j.name,
            v3(gt),
            v4(gq),
        ));
    }

    let mut mat_used_by_proxy = vec![false; scene.materials.len()];
    for p in &scene.parts {
        if p.role == Role::ShaderProxy {
            mat_used_by_proxy[p.material] = true;
        }
    }

    // Helper to push JOINTS_0 (u8x4, 5121) & WEIGHTS_0 (f32x4, 5126):
    let push_skin_attrs = |bin: &mut Vec<u8>,
                           views: &mut Vec<String>,
                           accessors: &mut Vec<String>,
                           vws: &[armature_rig::VertexWeights]|
     -> (usize, usize) {
        pad4(bin);
        let j_bv = views.len();
        let j_off = bin.len();
        for vw in vws {
            bin.extend_from_slice(&vw.joints);
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{j_off},"byteLength":{},"target":34962}}"#,
            bin.len() - j_off
        ));
        let j_acc = accessors.len();
        accessors.push(format!(
            r#"{{"bufferView":{j_bv},"componentType":5121,"count":{},"type":"VEC4"}}"#,
            vws.len()
        ));

        pad4(bin);
        let w_bv = views.len();
        let w_off = bin.len();
        let mut w_lo = [f32::INFINITY; 4];
        let mut w_hi = [f32::NEG_INFINITY; 4];
        for vw in vws {
            for k in 0..4 {
                w_lo[k] = w_lo[k].min(vw.weights[k]);
                w_hi[k] = w_hi[k].max(vw.weights[k]);
                bin.extend_from_slice(&vw.weights[k].to_le_bytes());
            }
        }
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{w_off},"byteLength":{},"target":34962}}"#,
            bin.len() - w_off
        ));
        let w_acc = accessors.len();
        accessors.push(format!(
            r#"{{"bufferView":{w_bv},"componentType":5126,"count":{},"type":"VEC4","min":{},"max":{}}}"#,
            vws.len(),
            v4(w_lo),
            v4(w_hi)
        ));
        (j_acc, w_acc)
    };

    let mesh_origin = input.rig.spec.mesh_node_origin;
    let has_mesh_origin = mesh_origin.iter().any(|&c| c.abs() > 1e-7);
    let mesh_origin_glb = armature_rig::pos_to_glb(mesh_origin);

    let mut total_expanded_verts = 0usize;
    let mut surf_ord = 0usize;
    let mut proxy_ord = 0usize;

    // 2. Emit skinned mesh primitives & nodes (`nj .. nj + M`):
    for (pi, p) in scene.parts.iter().enumerate() {
        if p.role == Role::ShaderProxy && !input.include_shader_proxies {
            if input.textured.is_some() {
                proxy_ord += 1;
            }
            continue;
        }

        match (p.role, input.textured) {
            (Role::Surface, Some(tex)) => {
                let rem = surf_limits
                    .max_expanded_vertices
                    .checked_sub(total_expanded_verts)
                    .ok_or("expanded vertex budget exceeded in glb_animated")?;
                let flat_orig = tex
                    .surface
                    .flatten_part_for_glb_with_orig_indices(surf_ord, &p.mesh, rem)?;
                surf_ord += 1;
                let flat = &flat_orig.flat;
                total_expanded_verts += flat.positions_glb.len();
                let vws = input
                    .bindings
                    .expand_weights_for_part(pi, &flat_orig.orig_vertex_indices)?;

                // Shift positions into mesh-local GLB space if mesh_node_origin != 0:
                pad4(&mut bin);
                let pos_bv = views.len();
                let pos_off = bin.len();
                let mut p_lo = [f32::INFINITY; 3];
                let mut p_hi = [f32::NEG_INFINITY; 3];
                for &vg in &flat.positions_glb {
                    let v_local = [
                        vg[0] - mesh_origin_glb[0],
                        vg[1] - mesh_origin_glb[1],
                        vg[2] - mesh_origin_glb[2],
                    ];
                    for k in 0..3 {
                        p_lo[k] = p_lo[k].min(v_local[k]);
                        p_hi[k] = p_hi[k].max(v_local[k]);
                        bin.extend_from_slice(&v_local[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - pos_off
                ));
                let pos_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,
                    flat.positions_glb.len(),
                    v3(p_lo),
                    v3(p_hi)
                ));

                pad4(&mut bin);
                let nrm_bv = views.len();
                let nrm_off = bin.len();
                let mut n_lo = [f32::INFINITY; 3];
                let mut n_hi = [f32::NEG_INFINITY; 3];
                for &n in &flat.normals_glb {
                    for k in 0..3 {
                        n_lo[k] = n_lo[k].min(n[k]);
                        n_hi[k] = n_hi[k].max(n[k]);
                        bin.extend_from_slice(&n[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - nrm_off
                ));
                let nrm_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3","min":{},"max":{}}}"#,
                    flat.normals_glb.len(),
                    v3(n_lo),
                    v3(n_hi)
                ));

                pad4(&mut bin);
                let tan_bv = views.len();
                let tan_off = bin.len();
                let mut t_lo = [f32::INFINITY; 4];
                let mut t_hi = [f32::NEG_INFINITY; 4];
                for &t in &flat.tangents_glb {
                    for k in 0..4 {
                        t_lo[k] = t_lo[k].min(t[k]);
                        t_hi[k] = t_hi[k].max(t[k]);
                        bin.extend_from_slice(&t[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{tan_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - tan_off
                ));
                let tan_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{tan_bv},"componentType":5126,"count":{},"type":"VEC4","min":{},"max":{}}}"#,
                    flat.tangents_glb.len(),
                    v4(t_lo),
                    v4(t_hi)
                ));

                pad4(&mut bin);
                let uv_bv = views.len();
                let uv_off = bin.len();
                let mut u_lo = [f32::INFINITY; 2];
                let mut u_hi = [f32::NEG_INFINITY; 2];
                for &uv in &flat.uvs {
                    for k in 0..2 {
                        u_lo[k] = u_lo[k].min(uv[k]);
                        u_hi[k] = u_hi[k].max(uv[k]);
                        bin.extend_from_slice(&uv[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{uv_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - uv_off
                ));
                let uv_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{uv_bv},"componentType":5126,"count":{},"type":"VEC2","min":{},"max":{}}}"#,
                    flat.uvs.len(),
                    v2(u_lo),
                    v2(u_hi)
                ));

                let (j_acc, w_acc) = push_skin_attrs(&mut bin, &mut views, &mut accessors, &vws);

                pad4(&mut bin);
                let idx_bv = views.len();
                let idx_off = bin.len();
                for &ix in &flat.indices {
                    append_u32(&mut bin, ix);
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}}"#,
                    bin.len() - idx_off
                ));
                let idx_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{idx_bv},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
                    flat.indices.len()
                ));

                let mesh_idx = meshes.len();
                meshes.push(format!(
                    r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TANGENT":{tan_acc},"TEXCOORD_0":{uv_acc},"JOINTS_0":{j_acc},"WEIGHTS_0":{w_acc}}},"indices":{idx_acc},"material":{}}}]}}"#,
                    p.name, p.material
                ));
                let attachment = p
                    .attachment
                    .as_ref()
                    .map(|s| format!(r#","attachment":"{s}""#))
                    .unwrap_or_default();
                let tr_field = if has_mesh_origin {
                    format!(r#","translation":{}"#, v3(mesh_origin_glb))
                } else {
                    String::new()
                };
                let node_idx = nodes.len();
                nodes.push(format!(
                    r#"{{"name":"{}","mesh":{mesh_idx},"skin":0{tr_field},"extras":{{"role":"surface"{attachment}}}}}"#,
                    p.name
                ));
                root_nodes.push(node_idx);
            }
            (Role::Surface, None) => {
                let nv = p.mesh.positions.len();
                total_expanded_verts = total_expanded_verts
                    .checked_add(nv)
                    .ok_or("vertex overflow")?;
                if total_expanded_verts > rig_limits.max_posed_vertices {
                    return Err("animated GLB vertex count exceeds RigLimits".into());
                }
                let orig_ids: Vec<u32> = (0..(nv as u32)).collect();
                let vws = input.bindings.expand_weights_for_part(pi, &orig_ids)?;
                let smooth_nrms = compute_untextured_smooth_normals(&p.mesh);

                pad4(&mut bin);
                let pos_bv = views.len();
                let pos_off = bin.len();
                let mut p_lo = [f32::INFINITY; 3];
                let mut p_hi = [f32::NEG_INFINITY; 3];
                for &pw in &p.mesh.positions {
                    let pm = input.rig.mesh_node_inverse.transform_point(pw);
                    let vg = armature_rig::pos_to_glb(pm);
                    for k in 0..3 {
                        p_lo[k] = p_lo[k].min(vg[k]);
                        p_hi[k] = p_hi[k].max(vg[k]);
                        bin.extend_from_slice(&vg[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - pos_off
                ));
                let pos_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(p_lo),
                    v3(p_hi)
                ));

                pad4(&mut bin);
                let nrm_bv = views.len();
                let nrm_off = bin.len();
                let mut n_lo = [f32::INFINITY; 3];
                let mut n_hi = [f32::NEG_INFINITY; 3];
                for &nw in &smooth_nrms {
                    let ng = armature_rig::pos_to_glb(nw);
                    for k in 0..3 {
                        n_lo[k] = n_lo[k].min(ng[k]);
                        n_hi[k] = n_hi[k].max(ng[k]);
                        bin.extend_from_slice(&ng[k].to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - nrm_off
                ));
                let nrm_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(n_lo),
                    v3(n_hi)
                ));

                let (j_acc, w_acc) = push_skin_attrs(&mut bin, &mut views, &mut accessors, &vws);

                pad4(&mut bin);
                let idx_bv = views.len();
                let idx_off = bin.len();
                for &tri in &p.mesh.triangles {
                    for &ix in &tri {
                        append_u32(&mut bin, ix);
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}}"#,
                    bin.len() - idx_off
                ));
                let idx_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{idx_bv},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
                    p.mesh.triangles.len() * 3
                ));

                let mesh_idx = meshes.len();
                meshes.push(format!(
                    r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"JOINTS_0":{j_acc},"WEIGHTS_0":{w_acc}}},"indices":{idx_acc},"material":{}}}]}}"#,
                    p.name, p.material
                ));
                let attachment = p
                    .attachment
                    .as_ref()
                    .map(|s| format!(r#","attachment":"{s}""#))
                    .unwrap_or_default();
                let tr_field = if has_mesh_origin {
                    format!(r#","translation":{}"#, v3(mesh_origin_glb))
                } else {
                    String::new()
                };
                let node_idx = nodes.len();
                nodes.push(format!(
                    r#"{{"name":"{}","mesh":{mesh_idx},"skin":0{tr_field},"extras":{{"role":"surface"{attachment}}}}}"#,
                    p.name
                ));
                root_nodes.push(node_idx);
            }
            (Role::ShaderProxy, tex_opt) => {
                let pf_owned;
                let pf = if let Some(tex) = tex_opt {
                    let r = tex
                        .surface
                        .proxy_frames
                        .get(proxy_ord)
                        .ok_or("missing ProxyFireFrame for Role::ShaderProxy")?;
                    proxy_ord += 1;
                    r
                } else {
                    pf_owned = armature_surface::build_proxy_fire_frame(p)?;
                    &pf_owned
                };

                let nv = p.mesh.triangles.len() * 3;
                let mut orig_ids = Vec::with_capacity(nv);
                pad4(&mut bin);
                let pos_bv = views.len();
                let pos_off = bin.len();
                let mut p_lo = [f32::INFINITY; 3];
                let mut p_hi = [f32::NEG_INFINITY; 3];
                for &tri in &p.mesh.triangles {
                    for &vi in &tri {
                        orig_ids.push(vi);
                        let pm = input
                            .rig
                            .mesh_node_inverse
                            .transform_point(p.mesh.positions[vi as usize]);
                        let pg = to_glb_vec3(pm);
                        for k in 0..3 {
                            p_lo[k] = p_lo[k].min(pg[k]);
                            p_hi[k] = p_hi[k].max(pg[k]);
                            bin.extend_from_slice(&pg[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - pos_off
                ));
                let pos_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(p_lo),
                    v3(p_hi)
                ));

                pad4(&mut bin);
                let nrm_bv = views.len();
                let nrm_off = bin.len();
                let mut n_lo = [f32::INFINITY; 3];
                let mut n_hi = [f32::NEG_INFINITY; 3];
                for nrms in &pf.normals {
                    for &n in nrms {
                        let ng = to_glb_vec3(n);
                        for k in 0..3 {
                            n_lo[k] = n_lo[k].min(ng[k]);
                            n_hi[k] = n_hi[k].max(ng[k]);
                            bin.extend_from_slice(&ng[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - nrm_off
                ));
                let nrm_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{nv},"type":"VEC3","min":{},"max":{}}}"#,
                    v3(n_lo),
                    v3(n_hi)
                ));

                pad4(&mut bin);
                let uv_bv = views.len();
                let uv_off = bin.len();
                let mut u_lo = [f32::INFINITY; 2];
                let mut u_hi = [f32::NEG_INFINITY; 2];
                for uvs in &pf.corners {
                    for &uv in uvs {
                        for k in 0..2 {
                            u_lo[k] = u_lo[k].min(uv[k]);
                            u_hi[k] = u_hi[k].max(uv[k]);
                            bin.extend_from_slice(&uv[k].to_le_bytes());
                        }
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{uv_off},"byteLength":{},"target":34962}}"#,
                    bin.len() - uv_off
                ));
                let uv_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{uv_bv},"componentType":5126,"count":{nv},"type":"VEC2","min":{},"max":{}}}"#,
                    v2(u_lo),
                    v2(u_hi)
                ));

                let vws = input.bindings.expand_weights_for_part(pi, &orig_ids)?;
                let (j_acc, w_acc) = push_skin_attrs(&mut bin, &mut views, &mut accessors, &vws);

                pad4(&mut bin);
                let idx_bv = views.len();
                let idx_off = bin.len();
                for ix in 0..(nv as u32) {
                    append_u32(&mut bin, ix);
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}}"#,
                    bin.len() - idx_off
                ));
                let idx_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{idx_bv},"componentType":5125,"count":{nv},"type":"SCALAR"}}"#
                ));

                let mesh_idx = meshes.len();
                meshes.push(format!(
                    r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc},"NORMAL":{nrm_acc},"TEXCOORD_0":{uv_acc},"JOINTS_0":{j_acc},"WEIGHTS_0":{w_acc}}},"indices":{idx_acc},"material":{}}}]}}"#,
                    p.name, p.material
                ));
                let attachment = p
                    .attachment
                    .as_ref()
                    .map(|s| format!(r#","attachment":"{s}""#))
                    .unwrap_or_default();
                let glb_piv = to_glb_vec3(pf.pivot);
                let tr_field = if has_mesh_origin {
                    format!(r#","translation":{}"#, v3(mesh_origin_glb))
                } else {
                    String::new()
                };
                let node_idx = nodes.len();
                nodes.push(format!(
                    r#"{{"name":"{}","mesh":{mesh_idx},"skin":0{tr_field},"extras":{{"role":"shader_proxy"{attachment},"fire_frame":{{"socket":"{}","world_pivot":{},"glb_pivot":{},"units":"map_units","uv_convention":"cylindrical_azimuth_x_elevation_z","runtime_shader_note":"apply inverse(W_pose_head) to world fragment position before evaluating rest-space fire_frame"}}}}}}"#,
                    p.name,
                    pf.socket_name,
                    v3(pf.pivot),
                    v3(glb_piv)
                ));
                root_nodes.push(node_idx);
            }
        }
    }

    // 3. Emit inverseBindMatrices accessor (`MAT4` FLOAT 5126, column-major, no target):
    pad4(&mut bin);
    let ibm_bv = views.len();
    let ibm_off = bin.len();
    for ibm in input.rig.inverse_bind_matrices.iter().take(nj) {
        let m_glb = ibm.to_glb_basis();
        for &val in &m_glb.0 {
            bin.extend_from_slice(&val.to_le_bytes());
        }
    }
    views.push(format!(
        r#"{{"buffer":0,"byteOffset":{ibm_off},"byteLength":{}}}"#,
        bin.len() - ibm_off
    ));
    let ibm_acc = accessors.len();
    accessors.push(format!(
        r#"{{"bufferView":{ibm_bv},"componentType":5126,"count":{nj},"type":"MAT4"}}"#
    ));
    let joint_list = (0..nj).map(|j| j.to_string()).collect::<Vec<_>>().join(",");
    let skins_json = format!(
        r#"[{{"name":"{}_skin","skeleton":0,"joints":[{joint_list}],"inverseBindMatrices":{ibm_acc}}}]"#,
        input.rig.spec.fixture_name
    );

    // 4. Emit animations (`samplers` + `channels` in seconds):
    let mut anims_json = Vec::with_capacity(input.animations.clips.len());
    for clip in &input.animations.clips {
        let mut samplers_j = Vec::new();
        let mut channels_j = Vec::new();

        for ch in &clip.channels {
            pad4(&mut bin);
            let t_bv = views.len();
            let t_off = bin.len();
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;
            for &ts in &ch.times_sec {
                t_min = t_min.min(ts);
                t_max = t_max.max(ts);
                bin.extend_from_slice(&ts.to_le_bytes());
            }
            views.push(format!(
                r#"{{"buffer":0,"byteOffset":{t_off},"byteLength":{}}}"#,
                bin.len() - t_off
            ));
            let t_acc = accessors.len();
            accessors.push(format!(
                r#"{{"bufferView":{t_bv},"componentType":5126,"count":{},"type":"SCALAR","min":[{t_min}],"max":[{t_max}]}}"#,
                ch.times_sec.len()
            ));

            if let Some(ref trs) = ch.translations {
                pad4(&mut bin);
                let out_bv = views.len();
                let out_off = bin.len();
                for &p in trs {
                    let pg = armature_rig::pos_to_glb(p);
                    for &c in &pg {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{out_off},"byteLength":{}}}"#,
                    bin.len() - out_off
                ));
                let out_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{out_bv},"componentType":5126,"count":{},"type":"VEC3"}}"#,
                    trs.len()
                ));
                let samp_idx = samplers_j.len();
                samplers_j.push(format!(
                    r#"{{"input":{t_acc},"interpolation":"LINEAR","output":{out_acc}}}"#
                ));
                channels_j.push(format!(
                    r#"{{"sampler":{samp_idx},"target":{{"node":{},"path":"translation"}}}}"#,
                    ch.joint_index
                ));
            }

            if let Some(ref rots) = ch.rotations {
                pad4(&mut bin);
                let out_bv = views.len();
                let out_off = bin.len();
                for &q in rots {
                    let qg = armature_rig::quat_to_glb(q);
                    for &c in &qg {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{out_off},"byteLength":{}}}"#,
                    bin.len() - out_off
                ));
                let out_acc = accessors.len();
                accessors.push(format!(
                    r#"{{"bufferView":{out_bv},"componentType":5126,"count":{},"type":"VEC4"}}"#,
                    rots.len()
                ));
                let samp_idx = samplers_j.len();
                samplers_j.push(format!(
                    r#"{{"input":{t_acc},"interpolation":"LINEAR","output":{out_acc}}}"#
                ));
                channels_j.push(format!(
                    r#"{{"sampler":{samp_idx},"target":{{"node":{},"path":"rotation"}}}}"#,
                    ch.joint_index
                ));
            }
        }

        let ev_j: Vec<String> = clip
            .events
            .iter()
            .map(|ev| {
                format!(
                    r#"{{"frame":{},"time_sec":{},"name":"{}"}}"#,
                    ev.frame, ev.time_sec, ev.name
                )
            })
            .collect();
        anims_json.push(format!(
            r#"{{"name":"{}","samplers":[{}],"channels":[{}],"extras":{{"fps":{},"sample_count":{},"looping":{},"events":[{}]}}}}"#,
            clip.name,
            samplers_j.join(","),
            channels_j.join(","),
            clip.fps,
            clip.sample_count,
            clip.looping,
            ev_j.join(",")
        ));
    }

    // 5. Optional embedded PNG textures (`base_color`, `normal`, `orm`):
    let (tex_fields, materials_json) = if let Some(tex) = input.textured {
        let mut images_json = Vec::with_capacity(3);
        for (img_name, img_bytes) in [
            ("base_color", tex.base_color_png),
            ("normal", tex.normal_png),
            ("orm", tex.orm_png),
        ] {
            pad4(&mut bin);
            let bv_idx = views.len();
            let off = bin.len();
            bin.extend_from_slice(img_bytes);
            views.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{}}}"#,
                img_bytes.len()
            ));
            images_json.push(format!(
                r#"{{"name":"{img_name}","bufferView":{bv_idx},"mimeType":"image/png"}}"#
            ));
        }
        let samplers_json = r#"[{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}]"#;
        let textures_json =
            r#"[{"sampler":0,"source":0},{"sampler":0,"source":1},{"sampler":0,"source":2}]"#;
        let mats: Vec<String> = scene
            .materials
            .iter()
            .enumerate()
            .map(|(mi, m)| {
                if mat_used_by_proxy[mi] {
                    let [r, g, b, a] = m.base_color;
                    format!(
                        r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},{a}],"metallicFactor":{},"roughnessFactor":{}}},"alphaMode":"{}"}}"#,
                        m.name,
                        m.metallic,
                        m.roughness,
                        if a < 1.0 { "BLEND" } else { "OPAQUE" }
                    )
                } else {
                    format!(
                        r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[1,1,1,1],"baseColorTexture":{{"index":0}},"metallicFactor":1,"roughnessFactor":1,"metallicRoughnessTexture":{{"index":2}}}},"normalTexture":{{"index":1,"scale":1}},"occlusionTexture":{{"index":2,"strength":1}},"alphaMode":"OPAQUE"}}"#,
                        m.name
                    )
                }
            })
            .collect();
        (
            format!(
                r#","textures":{textures_json},"images":[{}],"samplers":{samplers_json}"#,
                images_json.join(",")
            ),
            mats,
        )
    } else {
        let mats: Vec<String> = scene
            .materials
            .iter()
            .map(|m| {
                let [r, g, b, a] = m.base_color;
                format!(
                    r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},{a}],"metallicFactor":{},"roughnessFactor":{}}},"alphaMode":"{}"}}"#,
                    m.name,
                    m.metallic,
                    m.roughness,
                    if a < 1.0 { "BLEND" } else { "OPAQUE" }
                )
            })
            .collect();
        (String::new(), mats)
    };
    pad4(&mut bin);

    let roots = root_nodes
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mut json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"Armature 0.1","extras":{{"units":"map_units","axis":"X_forward_Y_up","rig_schema":"armature.rig.v0.1","animation_schema":"armature.animation.v0.1"}}}},"scene":0,"scenes":[{{"nodes":[{roots}]}}],"nodes":[{}],"skins":{skins_json},"animations":[{}],"meshes":[{}],"materials":[{}]{tex_fields},"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        nodes.join(","),
        anims_json.join(","),
        meshes.join(","),
        materials_json.join(","),
        accessors.join(","),
        views.join(","),
        bin.len()
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }

    let total_usize = 28usize
        .checked_add(json.len())
        .and_then(|n| n.checked_add(bin.len()))
        .ok_or("GLB byte size overflow")?;
    if total_usize > rig_limits.max_output_bytes {
        return Err("animated GLB exceeds RigLimits.max_output_bytes".into());
    }
    let total = u32::try_from(total_usize).map_err(|_| "GLB too large")?;
    let mut out = Vec::with_capacity(total_usize);
    out.extend(b"glTF");
    append_u32(&mut out, 2);
    append_u32(&mut out, total);
    append_u32(&mut out, json.len() as u32);
    out.extend(b"JSON");
    out.extend(json);
    append_u32(&mut out, bin.len() as u32);
    out.extend(b"BIN\0");
    out.extend(bin);
    Ok(out)
}

/// Independent binary GLB 2.0 skin & animation pose reconstructor (`W5-A5`).
///
/// Parses the exported `.glb` bytes from scratch, reconstructs the joint tree, `inverseBindMatrices`,
/// `JOINTS_0`, `WEIGHTS_0`, `POSITION`, `NORMAL`, and animation channels at `(clip_name, time_sec)`,
/// evaluates glTF 2.0 vertex skinning in GLB space, maps back via `C^-1` (`pos_from_glb`), and verifies
/// agreement against `armature_rig::evaluate_posed_scene` (returning max vertex position error in `u`).
pub fn verify_animated_glb_pose_reconstruction(
    glb_bytes: &[u8],
    rest_scene: &Scene,
    rig: &armature_rig::ValidatedRig,
    bindings: &armature_rig::SceneBindings,
    anims: &armature_rig::AnimationSet,
    clip_name: &str,
    time_sec: f32,
) -> Result<f32, String> {
    if glb_bytes.len() < 28 || &glb_bytes[0..4] != b"glTF" {
        return Err("invalid GLB magic".into());
    }
    let read_u32 =
        |o: usize| -> u32 { u32::from_le_bytes(glb_bytes[o..o + 4].try_into().unwrap()) };
    if read_u32(4) != 2 || read_u32(8) as usize != glb_bytes.len() {
        return Err("invalid GLB header version or length".into());
    }
    let j_len = read_u32(12) as usize;
    if &glb_bytes[16..20] != b"JSON" || 28 + j_len > glb_bytes.len() {
        return Err("invalid GLB JSON chunk".into());
    }
    let j_str = std::str::from_utf8(&glb_bytes[20..20 + j_len]).map_err(|_| "bad GLB UTF-8")?;
    let b_off = 20 + j_len;
    let b_len = read_u32(b_off) as usize;
    if &glb_bytes[b_off + 4..b_off + 8] != b"BIN\0" || b_off + 8 + b_len != glb_bytes.len() {
        return Err("invalid GLB BIN chunk".into());
    }
    let bin = &glb_bytes[b_off + 8..b_off + 8 + b_len];

    let doc = armature_surface::json::parse_json_bounded(j_str)?;
    let root = doc.as_obj()?;
    let nodes = root.get("nodes").ok_or("missing nodes")?.as_arr()?;
    let skins = root.get("skins").ok_or("missing skins")?.as_arr()?;
    let meshes = root.get("meshes").ok_or("missing meshes")?.as_arr()?;
    let accessors = root.get("accessors").ok_or("missing accessors")?.as_arr()?;
    let bvs = root
        .get("bufferViews")
        .ok_or("missing bufferViews")?
        .as_arr()?;
    let gltf_anims = root
        .get("animations")
        .ok_or("missing animations")?
        .as_arr()?;

    let read_f32 = |o: usize| -> f32 { f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()) };
    let acc_offset_and_count = |acc_i: usize| -> Result<(usize, usize, u32), String> {
        let a = &accessors[acc_i];
        let bv_i = a.req_u32("bufferView")? as usize;
        let count = a.req_u32("count")? as usize;
        let ctype = a.req_u32("componentType")?;
        let off = bvs[bv_i].req_u32("byteOffset")? as usize;
        Ok((off, count, ctype))
    };

    // Reconstruct node parent links & rest local TRS:
    let mut parent_of = vec![None::<usize>; nodes.len()];
    let mut node_tr = vec![[0.0f32; 3]; nodes.len()];
    let mut node_rot = vec![[0.0f32, 0.0, 0.0, 1.0]; nodes.len()];
    for (ni, nv) in nodes.iter().enumerate() {
        let nobj = nv.as_obj()?;
        if let Some(tv) = nobj.get("translation") {
            let a = tv.as_arr()?;
            node_tr[ni] = [
                a[0].as_f64()? as f32,
                a[1].as_f64()? as f32,
                a[2].as_f64()? as f32,
            ];
        }
        if let Some(rv) = nobj.get("rotation") {
            let a = rv.as_arr()?;
            node_rot[ni] = [
                a[0].as_f64()? as f32,
                a[1].as_f64()? as f32,
                a[2].as_f64()? as f32,
                a[3].as_f64()? as f32,
            ];
        }
        if let Some(ch) = nobj.get("children") {
            for c in ch.as_arr()? {
                let ci = c.as_u32()? as usize;
                parent_of[ci] = Some(ni);
            }
        }
    }

    // Verify bind W_bind_glb * IBM_glb == I for all skin joints:
    let skin = &skins[0];
    let joint_nodes: Vec<usize> = skin
        .as_obj()?
        .get("joints")
        .ok_or("missing skin joints")?
        .as_arr()?
        .iter()
        .map(|v| Ok(v.as_u32()? as usize))
        .collect::<Result<_, String>>()?;
    let (ibm_off, ibm_cnt, _) =
        acc_offset_and_count(skin.req_u32("inverseBindMatrices")? as usize)?;
    if ibm_cnt != joint_nodes.len() {
        return Err("skin IBM count != joint count".into());
    }
    let mut ibms_glb = Vec::with_capacity(ibm_cnt);
    for j in 0..ibm_cnt {
        let mut m = [0.0f32; 16];
        for (k, slot) in m.iter_mut().enumerate() {
            *slot = read_f32(ibm_off + (j * 16 + k) * 4);
        }
        ibms_glb.push(armature_rig::Mat4(m));
    }

    let eval_world_glb =
        |trs: &[[f32; 3]], rots: &[[f32; 4]]| -> Result<Vec<armature_rig::Mat4>, String> {
            let mut out = vec![armature_rig::Mat4::IDENTITY; nodes.len()];
            let mut done = vec![false; nodes.len()];
            fn rec(
                ni: usize,
                parent_of: &[Option<usize>],
                trs: &[[f32; 3]],
                rots: &[[f32; 4]],
                out: &mut [armature_rig::Mat4],
                done: &mut [bool],
            ) -> Result<armature_rig::Mat4, String> {
                if done[ni] {
                    return Ok(out[ni]);
                }
                let loc = armature_rig::Mat4::from_quat_translation(rots[ni], trs[ni])?;
                let w = match parent_of[ni] {
                    Some(p) => rec(p, parent_of, trs, rots, out, done)?.mul(&loc),
                    None => loc,
                };
                out[ni] = w;
                done[ni] = true;
                Ok(w)
            }
            for ni in 0..nodes.len() {
                rec(ni, &parent_of, trs, rots, &mut out, &mut done)?;
            }
            Ok(out)
        };

    // Sample matching glTF animation at `time_sec`:
    let anim_v = gltf_anims
        .iter()
        .find(|a| a.req_str("name").ok() == Some(clip_name))
        .ok_or_else(|| format!("clip '{clip_name}' not found in GLB animations"))?;
    let aobj = anim_v.as_obj()?;
    let samplers = aobj.get("samplers").ok_or("missing samplers")?.as_arr()?;
    let channels = aobj.get("channels").ok_or("missing channels")?.as_arr()?;
    let extras = aobj.get("extras").ok_or("missing anim extras")?.as_obj()?;
    let looping = extras.get("looping").ok_or("missing looping")?.as_bool()?;
    let fps = extras.get("fps").ok_or("missing fps")?.as_u32()?;
    let sample_cnt = extras
        .get("sample_count")
        .ok_or("missing sample_count")?
        .as_u32()?;
    let dur = if looping {
        (sample_cnt as f32) / (fps as f32)
    } else {
        ((sample_cnt - 1) as f32) / (fps as f32)
    };
    let t_eff = if looping {
        time_sec.rem_euclid(dur)
    } else {
        time_sec.clamp(0.0, dur)
    };

    let mut posed_tr = node_tr.clone();
    let mut posed_rot = node_rot.clone();
    for ch in channels {
        let samp_i = ch.req_u32("sampler")? as usize;
        let target = ch.as_obj()?.get("target").ok_or("missing target")?;
        let node_i = target.req_u32("node")? as usize;
        let path = target.req_str("path")?;
        let samp = &samplers[samp_i];
        let (in_off, k_len, _) = acc_offset_and_count(samp.req_u32("input")? as usize)?;
        let (out_off, _, _) = acc_offset_and_count(samp.req_u32("output")? as usize)?;
        let times: Vec<f32> = (0..k_len).map(|i| read_f32(in_off + i * 4)).collect();
        let (i0, i1, alpha) = if t_eff <= times[0] {
            (0, 0, 0.0f32)
        } else if t_eff >= times[k_len - 1] {
            if looping {
                let span = (dur - times[k_len - 1]).max(1e-6);
                (
                    k_len - 1,
                    0,
                    ((t_eff - times[k_len - 1]) / span).clamp(0.0, 1.0),
                )
            } else {
                (k_len - 1, k_len - 1, 0.0f32)
            }
        } else {
            let mut seg = 0;
            for i in 0..(k_len - 1) {
                if t_eff >= times[i] && t_eff <= times[i + 1] {
                    seg = i;
                    break;
                }
            }
            (
                seg,
                seg + 1,
                ((t_eff - times[seg]) / (times[seg + 1] - times[seg])).clamp(0.0, 1.0),
            )
        };
        if path == "translation" {
            let mut a = [0.0f32; 3];
            let mut b = [0.0f32; 3];
            for k in 0..3 {
                a[k] = read_f32(out_off + (i0 * 3 + k) * 4);
                b[k] = read_f32(out_off + (i1 * 3 + k) * 4);
            }
            posed_tr[node_i] = [
                a[0] + (b[0] - a[0]) * alpha,
                a[1] + (b[1] - a[1]) * alpha,
                a[2] + (b[2] - a[2]) * alpha,
            ];
        } else if path == "rotation" {
            let mut a = [0.0f32; 4];
            let mut b = [0.0f32; 4];
            for k in 0..4 {
                a[k] = read_f32(out_off + (i0 * 4 + k) * 4);
                b[k] = read_f32(out_off + (i1 * 4 + k) * 4);
            }
            posed_rot[node_i] = armature_rig::quat_slerp_shortest(a, b, alpha)?;
        }
    }

    let w_posed_nodes = eval_world_glb(&posed_tr, &posed_rot)?;
    let skin_mats_glb: Vec<armature_rig::Mat4> = joint_nodes
        .iter()
        .enumerate()
        .map(|(slot, &n_idx)| w_posed_nodes[n_idx].mul(&ibms_glb[slot]))
        .collect();

    // Compare reconstructed posed triangle vertices against internal CPU evaluator:
    let internal_pose = anims.find_clip(clip_name)?.sample_at_time(rig, time_sec)?;
    let internal_eval = armature_rig::evaluate_posed_scene(
        rest_scene,
        rig,
        bindings,
        &internal_pose,
        armature_rig::RigLimits::default(),
    )?;

    let mut max_err = 0.0f32;
    for (mi, mval) in meshes.iter().enumerate() {
        let mname = mval.req_str("name")?;
        let exp_part = internal_eval
            .posed_scene
            .parts
            .iter()
            .find(|p| p.name == mname)
            .ok_or_else(|| format!("GLB mesh '{mname}' missing in internal posed scene"))?;
        let prim = &mval
            .as_obj()?
            .get("primitives")
            .ok_or("missing primitives")?
            .as_arr()?[0];
        let attrs = prim
            .as_obj()?
            .get("attributes")
            .ok_or("missing attributes")?
            .as_obj()?;
        let (p_off, v_cnt, _) = acc_offset_and_count(attrs["POSITION"].as_u32()? as usize)?;
        let (n_off, _, _) = acc_offset_and_count(attrs["NORMAL"].as_u32()? as usize)?;
        let (j_off, _, j_ctype) = acc_offset_and_count(attrs["JOINTS_0"].as_u32()? as usize)?;
        let (w_off, _, _) = acc_offset_and_count(attrs["WEIGHTS_0"].as_u32()? as usize)?;
        if j_ctype != 5121 {
            return Err("expected JOINTS_0 componentType 5121 (UNSIGNED_BYTE)".into());
        }
        let (idx_off, idx_cnt, _) = acc_offset_and_count(prim.req_u32("indices")? as usize)?;
        if idx_cnt != exp_part.mesh.triangles.len() * 3 {
            return Err(format!("mesh {mi} triangle index count mismatch"));
        }

        let mut skinned_world_verts = Vec::with_capacity(v_cnt);
        for vi in 0..v_cnt {
            let p_attr = [
                read_f32(p_off + vi * 12),
                read_f32(p_off + vi * 12 + 4),
                read_f32(p_off + vi * 12 + 8),
            ];
            let n_attr = [
                read_f32(n_off + vi * 12),
                read_f32(n_off + vi * 12 + 4),
                read_f32(n_off + vi * 12 + 8),
            ];
            let js = [
                bin[j_off + vi * 4] as usize,
                bin[j_off + vi * 4 + 1] as usize,
                bin[j_off + vi * 4 + 2] as usize,
                bin[j_off + vi * 4 + 3] as usize,
            ];
            let ws = [
                read_f32(w_off + vi * 16),
                read_f32(w_off + vi * 16 + 4),
                read_f32(w_off + vi * 16 + 8),
                read_f32(w_off + vi * 16 + 12),
            ];
            let wsum: f32 = ws.iter().sum();
            if (wsum - 1.0).abs() > 1e-4 {
                return Err(format!("mesh {mi} vertex {vi} weight sum {wsum} != 1.0"));
            }
            let mut pg = [0.0f32; 3];
            let mut ng = [0.0f32; 3];
            for k in 0..4 {
                if ws[k] > 0.0 {
                    let tp = skin_mats_glb[js[k]].transform_point(p_attr);
                    let tn = skin_mats_glb[js[k]].transform_vector(n_attr);
                    for c in 0..3 {
                        pg[c] += ws[k] * tp[c];
                        ng[c] += ws[k] * tn[c];
                    }
                }
            }
            let nlen = (ng[0] * ng[0] + ng[1] * ng[1] + ng[2] * ng[2]).sqrt();
            if !nlen.is_finite() || nlen <= 1e-4 {
                return Err(format!("mesh {mi} vertex {vi} degenerate deformed normal"));
            }
            skinned_world_verts.push(armature_rig::pos_from_glb(pg));
        }

        // Compare every triangle corner 1-to-1 with internal posed mesh:
        for (ti, &exp_tri) in exp_part.mesh.triangles.iter().enumerate() {
            for ci in 0..3 {
                let glb_vi = u32::from_le_bytes(
                    bin[idx_off + (ti * 3 + ci) * 4..idx_off + (ti * 3 + ci + 1) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let recon_p = skinned_world_verts[glb_vi];
                let exp_p = exp_part.mesh.positions[exp_tri[ci] as usize];
                max_err = max_err.max(armature_rig::dist3(recon_p, exp_p));
            }
        }
    }

    if max_err > 1e-3 {
        return Err(format!(
            "GLB pose reconstruction discrepancy {max_err:.6e} u exceeds 1e-3 u"
        ));
    }
    Ok(max_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::{dot, Material, Mesh, Part};
    use armature_render::encode::png_rgb8;
    use armature_surface::{
        json::parse_json_bounded,
        unwrap::{unwrap_scene, UnwrapConfig},
    };

    #[test]
    fn glb_header_and_axis() {
        let scene = Scene {
            materials: vec![Material {
                name: "m".into(),
                base_color: [1.; 4],
                metallic: 0.,
                roughness: 1.,
            }],
            parts: vec![Part {
                name: "p".into(),
                material: 0,
                role: Role::Surface,
                attachment: Some("chest".into()),
                mesh: Mesh {
                    positions: vec![[1., 2., 3.], [2., 2., 3.], [1., 3., 3.]],
                    triangles: vec![[0, 1, 2]],
                },
            }],
        };
        let b = glb(&scene, Limits::default()).unwrap();
        let read = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!(&b[0..4], b"glTF");
        assert_eq!(read(4), 2);
        assert_eq!(read(8), b.len());
        let n = read(12);
        let j = std::str::from_utf8(&b[20..20 + n]).unwrap();
        assert!(j.contains(r#""attachment":"chest""#));
        let pos = 28 + n;
        assert_eq!(
            f32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()),
            3.
        );
        assert_eq!(
            f32::from_le_bytes(b[pos + 8..pos + 12].try_into().unwrap()),
            -2.
        );
        assert_eq!(b, glb(&scene, Limits::default()).unwrap());
    }

    #[test]
    fn textured_glb_embeds_valid_attributes_png_chunks_material_bindings_and_proxy_fire_frame() {
        let helmet = armature_geometry::helmet(false).unwrap();
        // Verify legacy glb() remains 100% deterministic & untouched:
        let legacy_a = glb(&helmet, Limits::default()).unwrap();
        let legacy_b = glb(&helmet, Limits::default()).unwrap();
        assert_eq!(legacy_a, legacy_b);

        let (surf, _) = unwrap_scene(
            "helmet",
            &helmet,
            &UnwrapConfig {
                atlas_size: 256,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let px_n = 256 * 256;
        let base_png = png_rgb8(256, 256, &vec![[180, 120, 70]; px_n]).unwrap();
        let norm_png = png_rgb8(256, 256, &vec![[128, 128, 255]; px_n]).unwrap();
        let orm_png = png_rgb8(256, 256, &vec![[240, 108, 210]; px_n]).unwrap();

        let tglb = glb_textured(
            &helmet,
            &TexturedGlbInput {
                surface: &surf,
                base_color_png: &base_png,
                normal_png: &norm_png,
                orm_png: &orm_png,
            },
            Limits::default(),
            SurfaceLimits::default(),
        )
        .unwrap();

        let wrong_size = png_rgb8(1, 1, &[[128, 128, 255]]).unwrap();
        let mut bad_crc = base_png.clone();
        bad_crc[29] ^= 1;
        for (png, message) in [
            (&wrong_size, "do not match atlas"),
            (&bad_crc, "CRC mismatch"),
        ] {
            let err = glb_textured(
                &helmet,
                &TexturedGlbInput {
                    surface: &surf,
                    base_color_png: png,
                    normal_png: &norm_png,
                    orm_png: &orm_png,
                },
                Limits::default(),
                SurfaceLimits::default(),
            )
            .unwrap_err();
            assert!(err.contains(message), "{err}");
        }

        // Independent binary GLB 2.0 structural & accessor validation:
        let read_u32 =
            |off: usize| u32::from_le_bytes(tglb[off..off + 4].try_into().unwrap()) as usize;
        assert_eq!(&tglb[0..4], b"glTF");
        assert_eq!(read_u32(4), 2);
        assert_eq!(read_u32(8), tglb.len());
        assert_eq!(tglb.len() % 4, 0);

        let j_len = read_u32(12);
        assert_eq!(j_len % 4, 0);
        assert_eq!(&tglb[16..20], b"JSON");
        let j_str = std::str::from_utf8(&tglb[20..20 + j_len]).unwrap();
        let b_chunk_off = 20 + j_len;
        let b_len = read_u32(b_chunk_off);
        assert_eq!(b_len % 4, 0);
        assert_eq!(&tglb[b_chunk_off + 4..b_chunk_off + 8], b"BIN\0");
        let bin = &tglb[b_chunk_off + 8..b_chunk_off + 8 + b_len];
        assert_eq!(b_chunk_off + 8 + b_len, tglb.len());

        let gltf = parse_json_bounded(j_str).unwrap();
        let accessors = gltf.as_obj().unwrap()["accessors"].as_arr().unwrap();
        let bvs = gltf.as_obj().unwrap()["bufferViews"].as_arr().unwrap();
        let meshes = gltf.as_obj().unwrap()["meshes"].as_arr().unwrap();
        let nodes = gltf.as_obj().unwrap()["nodes"].as_arr().unwrap();
        let images = gltf.as_obj().unwrap()["images"].as_arr().unwrap();
        let materials = gltf.as_obj().unwrap()["materials"].as_arr().unwrap();

        assert_eq!(meshes.len(), 36);
        assert_eq!(images.len(), 3);
        assert_eq!(materials.len(), 4);

        // Check embedded PNG signatures & exact byte lengths in bufferViews:
        for img in images {
            let bv_i = img.req_u32("bufferView").unwrap() as usize;
            assert_eq!(img.req_str("mimeType").unwrap(), "image/png");
            let off = bvs[bv_i].req_u32("byteOffset").unwrap() as usize;
            let len = bvs[bv_i].req_u32("byteLength").unwrap() as usize;
            assert!(len > 32 && off + len <= bin.len());
            assert_eq!(off % 4, 0);
            assert_eq!(&bin[off..off + 8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }

        // Check every mesh's attributes, index bounds, unit normals, and orthogonal tangents:
        for (mi, m) in meshes.iter().enumerate() {
            let prim = &m.as_obj().unwrap()["primitives"].as_arr().unwrap()[0];
            let attrs = prim.as_obj().unwrap()["attributes"].as_obj().unwrap();
            let pos_acc = &accessors[attrs["POSITION"].as_u32().unwrap() as usize];
            let nrm_acc = &accessors[attrs["NORMAL"].as_u32().unwrap() as usize];
            let uv_acc = &accessors[attrs["TEXCOORD_0"].as_u32().unwrap() as usize];
            let v_count = pos_acc.req_u32("count").unwrap() as usize;
            assert_eq!(nrm_acc.req_u32("count").unwrap() as usize, v_count);
            assert_eq!(uv_acc.req_u32("count").unwrap() as usize, v_count);

            let idx_acc = &accessors[prim.req_u32("indices").unwrap() as usize];
            let idx_bv = &bvs[idx_acc.req_u32("bufferView").unwrap() as usize];
            let idx_off = idx_bv.req_u32("byteOffset").unwrap() as usize;
            let idx_cnt = idx_acc.req_u32("count").unwrap() as usize;
            for k in 0..idx_cnt {
                let o = idx_off + k * 4;
                let ix = u32::from_le_bytes(bin[o..o + 4].try_into().unwrap()) as usize;
                assert!(ix < v_count, "mesh {mi} index {ix} >= {v_count}");
            }

            if let Some(tan_id) = attrs.get("TANGENT") {
                let tan_acc = &accessors[tan_id.as_u32().unwrap() as usize];
                assert_eq!(tan_acc.req_u32("count").unwrap() as usize, v_count);
                let n_off = bvs[nrm_acc.req_u32("bufferView").unwrap() as usize]
                    .req_u32("byteOffset")
                    .unwrap() as usize;
                let t_off = bvs[tan_acc.req_u32("bufferView").unwrap() as usize]
                    .req_u32("byteOffset")
                    .unwrap() as usize;
                for v in 0..v_count {
                    let read_f = |o: usize| f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
                    let n = [
                        read_f(n_off + v * 12),
                        read_f(n_off + v * 12 + 4),
                        read_f(n_off + v * 12 + 8),
                    ];
                    let t = [
                        read_f(t_off + v * 16),
                        read_f(t_off + v * 16 + 4),
                        read_f(t_off + v * 16 + 8),
                    ];
                    let tw = read_f(t_off + v * 16 + 12);
                    assert!((dot(n, n).sqrt() - 1.0).abs() < 1e-3);
                    assert!((dot(t, t).sqrt() - 1.0).abs() < 1e-3);
                    assert!(dot(n, t).abs() < 2e-3);
                    assert!(tw == 1.0 || tw == -1.0);
                }
            } else {
                // Proxy node must carry `fire_frame` with `visor_cavity`!
                let extras = nodes[mi].as_obj().unwrap()["extras"].as_obj().unwrap();
                let ff = extras["fire_frame"].as_obj().unwrap();
                assert_eq!(ff["socket"].as_str().unwrap(), "visor_cavity");
            }
        }
    }

    #[test]
    fn animated_glb_untextured_textured_nonzero_origin_and_weighted_limb_reconstruction() {
        let rlim = armature_rig::RigLimits::default();
        let (hc_scene, mut hc_spec, hc_rig, hc_bind, hc_anims) =
            armature_rig::build_djinn_upper_body_rig("helmet_cuirass", rlim).unwrap();

        // 1. Untextured helmet_cuirass animated GLB + independent pose reconstruction across clips:
        let aglb = glb_animated(
            &hc_scene,
            &AnimatedGlbInput {
                rig: &hc_rig,
                bindings: &hc_bind,
                animations: &hc_anims,
                textured: None,
                include_shader_proxies: true,
            },
            Limits::default(),
            SurfaceLimits::default(),
            rlim,
        )
        .unwrap();
        // Repeat determinism:
        let aglb_b = glb_animated(
            &hc_scene,
            &AnimatedGlbInput {
                rig: &hc_rig,
                bindings: &hc_bind,
                animations: &hc_anims,
                textured: None,
                include_shader_proxies: true,
            },
            Limits::default(),
            SurfaceLimits::default(),
            rlim,
        )
        .unwrap();
        assert_eq!(aglb, aglb_b);

        for (clip, t) in [
            ("IDLE", 0.0),
            ("LOOK_LEFT", 0.5),
            ("CAST_PREP", 32.0 / 24.0),
        ] {
            let err = verify_animated_glb_pose_reconstruction(
                &aglb, &hc_scene, &hc_rig, &hc_bind, &hc_anims, clip, t,
            )
            .unwrap();
            assert!(err < 1e-4, "{clip}@{t} reconstruction err = {err}");
        }

        // 2. Non-zero mesh_node_origin equivalence check:
        hc_spec.mesh_node_origin = [3.5, -2.25, 12.0];
        let hc_rig_off = hc_spec.validate(rlim).unwrap();
        let hc_bind_off =
            armature_rig::SceneBindings::from_rigid_scene(&hc_scene, &hc_rig_off).unwrap();
        let mut hc_anims_off = hc_anims.clone();
        hc_anims_off.rig_fingerprint = hc_rig_off.rig_fingerprint.clone();
        let aglb_off = glb_animated(
            &hc_scene,
            &AnimatedGlbInput {
                rig: &hc_rig_off,
                bindings: &hc_bind_off,
                animations: &hc_anims_off,
                textured: None,
                include_shader_proxies: true,
            },
            Limits::default(),
            SurfaceLimits::default(),
            rlim,
        )
        .unwrap();
        let err_off = verify_animated_glb_pose_reconstruction(
            &aglb_off,
            &hc_scene,
            &hc_rig_off,
            &hc_bind_off,
            &hc_anims_off,
            "LOOK_LEFT",
            0.75,
        )
        .unwrap();
        assert!(err_off < 1e-4, "nonzero mesh origin err = {err_off}");

        // 3. Textured weighted `deformable_limb` animated GLB across UV seams:
        let (limb_scene, _, limb_rig, limb_bind, limb_anims) =
            armature_rig::build_deformable_limb_bundle(rlim).unwrap();
        let (limb_surf, _) = unwrap_scene(
            "deformable_limb",
            &limb_scene,
            &UnwrapConfig {
                atlas_size: 256,
                ..UnwrapConfig::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let px_n = 256 * 256;
        let base_png = png_rgb8(256, 256, &vec![[180, 140, 95]; px_n]).unwrap();
        let norm_png = png_rgb8(256, 256, &vec![[128, 128, 255]; px_n]).unwrap();
        let orm_png = png_rgb8(256, 256, &vec![[235, 115, 180]; px_n]).unwrap();
        let tex_in = TexturedGlbInput {
            surface: &limb_surf,
            base_color_png: &base_png,
            normal_png: &norm_png,
            orm_png: &orm_png,
        };
        let limb_glb = glb_animated(
            &limb_scene,
            &AnimatedGlbInput {
                rig: &limb_rig,
                bindings: &limb_bind,
                animations: &limb_anims,
                textured: Some(&tex_in),
                include_shader_proxies: false,
            },
            Limits::default(),
            SurfaceLimits::default(),
            rlim,
        )
        .unwrap();
        let err_limb = verify_animated_glb_pose_reconstruction(
            &limb_glb,
            &limb_scene,
            &limb_rig,
            &limb_bind,
            &limb_anims,
            "BEND_90",
            23.0 / 24.0,
        )
        .unwrap();
        assert!(err_limb < 1e-4, "weighted limb GLB err = {err_limb}");
    }
}

#[cfg(test)]
mod unit_scale_tests {
    use super::*;
    use armature_core::Limits;

    #[test]
    fn metres_rewrite_wraps_roots_keeps_bin_and_is_a_no_op_at_one() {
        let scene = armature_geometry::helmet(false).unwrap();
        let src = glb(&scene, Limits::default()).unwrap();
        assert_eq!(glb_with_unit_scale(&src, 1.0).unwrap(), src);
        let out = glb_with_unit_scale(&src, MAP_UNITS_PER_METRE).unwrap();
        let total = u32::from_le_bytes(out[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, out.len());
        let (json_in, bin_in) = glb_chunks(&src).unwrap();
        let (json_out, bin_out) = glb_chunks(&out).unwrap();
        assert_eq!(bin_in, bin_out, "vertex data must not change");
        let a = armature_surface::json::parse_json_bounded(json_in.trim_end()).unwrap();
        let b = armature_surface::json::parse_json_bounded(json_out.trim_end()).unwrap();
        let n_in = a.as_obj().unwrap()["nodes"].as_arr().unwrap().len();
        let nodes = b.as_obj().unwrap()["nodes"].as_arr().unwrap();
        assert_eq!(nodes.len(), n_in + 1);
        let unit = nodes[n_in].as_obj().unwrap();
        assert_eq!(unit["name"].as_str().unwrap(), "armature_units");
        let sc = unit["scale"].as_arr().unwrap();
        assert!((sc[0].as_f64().unwrap() - 1.0 / 32.0).abs() < 1e-9);
        assert_eq!(unit["children"].as_arr().unwrap().len(), n_in);
        let roots = b.as_obj().unwrap()["scenes"].as_arr().unwrap()[0]
            .as_obj()
            .unwrap()["nodes"]
            .as_arr()
            .unwrap()
            .iter()
            .map(|v| v.as_u32().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(roots, [n_in as u32]);
        assert!(json_out.contains(r#""units":"metres""#));
        assert!(glb_with_unit_scale(&src, 0.0).is_err());
        assert!(glb_with_unit_scale(b"not a glb at all....", 32.0).is_err());
    }
}
