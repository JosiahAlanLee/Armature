//! Attachment socket sidecar metadata and `Role::ShaderProxy` volume helpers (`W3-G5`).
//!
//! Contract boundaries:
//! - Does NOT alter `armature_core::Scene`, `Part`, `Mesh`, or `Material` structs.
//! - `Part::attachment` carries stable ASCII identifiers (`"head"`, `"neck"`, `"chest"`, `"spine"`).
//! - Rest-space socket positions and right-handed orthonormal frames are exposed through `Socket`
//!   and serialized via versioned JSON sidecars (`armature.sockets.v0.1`), remaining identical
//!   between game (`master = false`) and master (`master = true`) builds.
//! - Also records the exact GLB `[x, z, -y]` coordinate mapping matching `armature-export`.

use crate::vec::finite3;
use armature_core::{cross, dot, Material, Part, Role, Scene, Vec3};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Socket {
    pub name: String,
    pub attachment: String,
    /// Rest-space world position (`+X` forward, `+Y` left, `+Z` up, map units).
    pub position: Vec3,
    pub forward: Vec3,
    pub left: Vec3,
    pub up: Vec3,
    pub description: String,
}

impl Socket {
    pub fn validate(&self) -> Result<(), String> {
        if !is_identifier(&self.name) || !is_identifier(&self.attachment) {
            return Err(format!(
                "socket name '{}' and attachment '{}' must be 1-128 ASCII letters, digits, '_' or '-'",
                self.name, self.attachment
            ));
        }
        if !finite3(self.position)
            || !finite3(self.forward)
            || !finite3(self.left)
            || !finite3(self.up)
        {
            return Err(format!("non-finite socket coordinates in '{}'", self.name));
        }
        for v in [self.forward, self.left, self.up] {
            if (dot(v, v).sqrt() - 1.0).abs() > 1e-4 {
                return Err(format!("non-unit basis vector in socket '{}'", self.name));
            }
        }
        if dot(self.forward, self.left).abs() > 1e-4
            || dot(self.forward, self.up).abs() > 1e-4
            || dot(self.left, self.up).abs() > 1e-4
            || dot(cross(self.forward, self.left), self.up) < 0.999
        {
            return Err(format!(
                "socket '{}' basis must be right-handed orthonormal (forward × left = up)",
                self.name
            ));
        }
        Ok(())
    }

    /// Transform internal `[x, y, z]` (`+X` forward, `+Y` left, `+Z` up) to GLB `[x, z, -y]` (`+X` forward, `+Y` up, `+Z` right).
    #[inline]
    pub fn to_glb_vec(v: Vec3) -> Vec3 {
        [v[0], v[2], -v[1]]
    }

    pub fn glb_position(&self) -> Vec3 {
        Self::to_glb_vec(self.position)
    }
}

fn fmt_v3(v: Vec3) -> String {
    format!("[{:.6},{:.6},{:.6}]", v[0], v[1], v[2])
}

/// Serialize a fixture's validated socket table as deterministic `armature.sockets.v0.1` JSON.
fn is_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Escape text for the inside of a JSON string literal (quotes, backslashes, control characters).
pub fn json_escape_inner(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub fn sockets_manifest_json(fixture: &str, sockets: &[Socket]) -> Result<String, String> {
    for s in sockets {
        s.validate()?;
    }
    let entries: Vec<String> = sockets
        .iter()
        .map(|s| {
            format!(
                concat!(
                    r#"    {{"name":"{name}","attachment":"{att}","#,
                    r#""position":{pos},"basis":{{"forward":{fwd},"left":{left},"up":{up}}},"#,
                    r#""glb_position":{gpos},"glb_basis":{{"forward":{gfwd},"left":{gleft},"up":{gup}}},"#,
                    r#""description":"{desc}"}}"#
                ),
                name = s.name,
                att = s.attachment,
                pos = fmt_v3(s.position),
                fwd = fmt_v3(s.forward),
                left = fmt_v3(s.left),
                up = fmt_v3(s.up),
                gpos = fmt_v3(s.glb_position()),
                gfwd = fmt_v3(Socket::to_glb_vec(s.forward)),
                gleft = fmt_v3(Socket::to_glb_vec(s.left)),
                gup = fmt_v3(Socket::to_glb_vec(s.up)),
                desc = json_escape_inner(&s.description),
            )
        })
        .collect();

    Ok(format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.sockets.v0.1","#,
            "\n",
            r#"  "fixture": "{fixture}","#,
            "\n",
            r#"  "note": "Static rest-space attachment socket metadata only; not an animated skeleton or joint hierarchy.","#,
            "\n",
            r#"  "world_contract": {{"handedness":"right_handed","axes":"X_forward_Y_left_Z_up","units":"map_units","null_run_units_per_meter":32.0,"glb_export_transform":"[x, z, -y]"}},"#,
            "\n",
            r#"  "sockets": ["#,
            "\n{entries}\n  ]\n}}\n"
        ),
        fixture = json_escape_inner(fixture),
        entries = entries.join(",\n"),
    ))
}

/// Filter a `Scene` down to parts matching `target_role` (e.g. `Role::ShaderProxy` for a proxy-only
/// GLB, or `Role::Surface` for a surface-only baseline check), compacting unused trailing materials
/// when `compact_materials` is `true` or preserving original material indices when `false`.
pub fn filter_scene_by_role(
    scene: &Scene,
    target_role: Role,
    compact_materials: bool,
) -> Result<Scene, String> {
    let matching: Vec<&Part> = scene
        .parts
        .iter()
        .filter(|p| p.role == target_role)
        .collect();
    if matching.is_empty() {
        return Err(format!("scene contains no parts with role {target_role:?}"));
    }

    if !compact_materials {
        return Ok(Scene {
            materials: scene.materials.clone(),
            parts: matching.into_iter().cloned().collect(),
        });
    }

    let used: std::collections::BTreeSet<usize> = matching.iter().map(|p| p.material).collect();
    let mut mat_remap = BTreeMap::<usize, usize>::new();
    let mut materials: Vec<Material> = Vec::with_capacity(used.len());
    for old_idx in used {
        let new_idx = materials.len();
        materials.push(scene.materials[old_idx].clone());
        mat_remap.insert(old_idx, new_idx);
    }
    let mut parts: Vec<Part> = Vec::with_capacity(matching.len());
    for &p in &matching {
        let mut cloned = p.clone();
        cloned.material = mat_remap[&p.material];
        parts.push(cloned);
    }
    Ok(Scene { materials, parts })
}
