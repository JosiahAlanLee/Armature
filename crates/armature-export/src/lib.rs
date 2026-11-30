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
}
