//! Versioned rig and transform contract (`armature.rig.v0.1`, `W5-A1`).

use crate::math::{
    dist3, finite_vec3, quat_from_orthonormal_cols, quat_identity, quat_require_unit, Mat4, Quat,
    ScalePolicy,
};
use armature_core::{Scene, Vec3};
use armature_geometry::socket::Socket;
use armature_surface::{
    json::{parse_json_bounded, JsonValue},
    scene_connectivity_fingerprint, scene_surface_fingerprint, Sha256,
};
use std::collections::{BTreeMap, BTreeSet};

pub const RIG_SCHEMA_V01: &str = "armature.rig.v0.1";

#[derive(Clone, Copy, Debug)]
pub struct RigLimits {
    pub max_joints: usize,
    pub max_clips: usize,
    pub max_influences: usize,
    pub max_frames_per_clip: usize,
    pub max_posed_vertices: usize,
    pub max_collision_pairs: usize,
    pub max_working_bytes: usize,
    pub max_output_bytes: usize,
}

impl Default for RigLimits {
    fn default() -> Self {
        Self {
            max_joints: 128,
            max_clips: 64,
            max_influences: 4,
            max_frames_per_clip: 4096,
            max_posed_vertices: 750_000,
            max_collision_pairs: 16_384,
            max_working_bytes: 256 * 1024 * 1024,
            max_output_bytes: 256 * 1024 * 1024,
        }
    }
}

impl RigLimits {
    pub fn with_max_working_mib(mut self, mib: usize) -> Result<Self, String> {
        if mib == 0 {
            return Err("rig working memory budget must be >= 1 MiB".into());
        }
        let bytes = mib
            .checked_mul(1024 * 1024)
            .ok_or("rig working memory budget overflow")?;
        self.max_working_bytes = bytes;
        if bytes > self.max_output_bytes {
            self.max_output_bytes = bytes;
        }
        Ok(self)
    }
}

pub(crate) fn valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimitsDeg {
    pub yaw_deg: [f32; 2],
    pub pitch_deg: [f32; 2],
    pub roll_deg: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointDef {
    pub name: String,
    /// Optional parent joint index (`parent < index` enforced for topological parent-first order).
    pub parent: Option<usize>,
    pub rest_local_translation: Vec3,
    pub rest_local_rotation: Quat,
    pub rest_local_scale: f32,
    pub limits_deg: Option<JointLimitsDeg>,
    pub pivot_source: String,
}

/// Parent-local socket converted once from world-rest `armature.sockets.v0.1` (`W5-A1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RigSocket {
    pub name: String,
    pub parent_joint: usize,
    pub parent_joint_name: String,
    pub world_rest_position: Vec3,
    pub world_rest_forward: Vec3,
    pub world_rest_left: Vec3,
    pub world_rest_up: Vec3,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RigSpec {
    pub schema: String,
    pub fixture_name: String,
    pub scale_policy: ScalePolicy,
    /// Optional mesh node origin in world coordinates (`[0, 0, 0]` preferred default).
    pub mesh_node_origin: Vec3,
    pub surface_topology_fingerprint: String,
    pub connectivity_fingerprint: String,
    pub joints: Vec<JointDef>,
    pub sockets: Vec<RigSocket>,
    /// Optional per-part attachment overrides (e.g. `"neck_guard_lower" -> "neck_lame_lower"`).
    pub part_joint_overrides: BTreeMap<String, String>,
    /// Explicitly documented mechanically joined / overlapping rest part pairs (`(part_a, part_b)` sorted).
    pub allowed_overlap_pairs: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ValidatedRig {
    pub spec: RigSpec,
    pub joint_index_by_name: BTreeMap<String, usize>,
    pub rest_local_matrices: Vec<Mat4>,
    pub world_bind_matrices: Vec<Mat4>,
    pub inverse_bind_matrices: Vec<Mat4>,
    pub mesh_node_matrix: Mat4,
    pub mesh_node_inverse: Mat4,
    pub rig_fingerprint: String,
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn fmt_f32_arr<const N: usize>(v: [f32; N]) -> String {
    let items: Vec<String> = v
        .iter()
        .map(|&x| {
            let clean = if x.abs() < 5e-7 { 0.0 } else { x };
            format!("{clean:.6}")
        })
        .collect();
    format!("[{}]", items.join(","))
}

impl RigSpec {
    /// Convert world-rest `armature.sockets.v0.1` entries to parent-local frames ONCE (`W5-A1`),
    /// preventing double-translation bugs when parent joints already carry world-rest offsets.
    pub fn attach_world_sockets(
        &mut self,
        world_sockets: &[Socket],
        limits: RigLimits,
    ) -> Result<(), String> {
        // Validate joint hierarchy first so world_bind / inverse_bind are guaranteed sound:
        let prelim = self.clone_without_sockets().validate(limits)?;
        let mut converted = Vec::with_capacity(world_sockets.len());
        let mut seen = BTreeSet::new();

        for s in world_sockets {
            s.validate()?;
            if !valid_identifier(&s.name) || !seen.insert(s.name.to_string()) {
                return Err(format!("invalid or duplicate socket name '{}'", s.name));
            }
            let &j_idx = prelim
                .joint_index_by_name
                .get(s.attachment.as_str())
                .ok_or_else(|| {
                    format!(
                        "socket '{}' references unknown joint '{}'",
                        s.name, s.attachment
                    )
                })?;
            let ibm = prelim.world_bind_matrices[j_idx].inverse_similarity()?;
            let local_pos = ibm.transform_point(s.position);
            let local_fwd = ibm.transform_vector(s.forward);
            let local_left = ibm.transform_vector(s.left);
            let local_up = ibm.transform_vector(s.up);
            let local_rot = quat_from_orthonormal_cols(local_fwd, local_left, local_up)?;

            converted.push(RigSocket {
                name: s.name.to_string(),
                parent_joint: j_idx,
                parent_joint_name: self.joints[j_idx].name.clone(),
                world_rest_position: s.position,
                world_rest_forward: s.forward,
                world_rest_left: s.left,
                world_rest_up: s.up,
                local_translation: local_pos,
                local_rotation: local_rot,
                description: s.description.to_string(),
            });
        }
        self.sockets = converted;
        Ok(())
    }

    fn clone_without_sockets(&self) -> Self {
        let mut c = self.clone();
        c.sockets.clear();
        c
    }

    pub fn validate(&self, limits: RigLimits) -> Result<ValidatedRig, String> {
        if self.schema != RIG_SCHEMA_V01 {
            return Err(format!(
                "unsupported rig schema '{}': expected '{RIG_SCHEMA_V01}'",
                self.schema
            ));
        }
        if !valid_identifier(&self.fixture_name) {
            return Err(format!("invalid fixture_name '{}'", self.fixture_name));
        }
        if self.joints.is_empty() || self.joints.len() > limits.max_joints {
            return Err(format!(
                "joint count {} outside 1..={}",
                self.joints.len(),
                limits.max_joints
            ));
        }
        if !finite_vec3(self.mesh_node_origin) {
            return Err("non-finite mesh_node_origin".into());
        }

        let mesh_node_matrix = Mat4::from_quat_translation(quat_identity(), self.mesh_node_origin)?;
        let mesh_node_inverse = mesh_node_matrix.inverse_similarity()?;

        let mut joint_index_by_name = BTreeMap::new();
        let mut rest_local_matrices = Vec::with_capacity(self.joints.len());
        let mut world_bind_matrices: Vec<Mat4> = Vec::with_capacity(self.joints.len());
        let mut inverse_bind_matrices = Vec::with_capacity(self.joints.len());

        for (idx, j) in self.joints.iter().enumerate() {
            if !valid_identifier(&j.name) {
                return Err(format!(
                    "invalid joint identifier '{}' at index {idx}",
                    j.name
                ));
            }
            if joint_index_by_name.insert(j.name.clone(), idx).is_some() {
                return Err(format!("duplicate joint name '{}'", j.name));
            }
            if let Some(p_idx) = j.parent {
                if p_idx >= idx {
                    return Err(format!(
                        "joint '{}' (index {idx}) has non-topological or cyclic parent index {p_idx} (must satisfy parent < index)",
                        j.name
                    ));
                }
            }
            if !finite_vec3(j.rest_local_translation) {
                return Err(format!(
                    "joint '{}' has non-finite rest_local_translation",
                    j.name
                ));
            }
            let unit_q = quat_require_unit(j.rest_local_rotation)
                .map_err(|e| format!("joint '{}': {e}", j.name))?;
            self.scale_policy
                .validate_scale(j.rest_local_scale)
                .map_err(|e| format!("joint '{}': {e}", j.name))?;

            if let Some(lim) = j.limits_deg {
                for [lo, hi] in [lim.yaw_deg, lim.pitch_deg, lim.roll_deg] {
                    if !lo.is_finite() || !hi.is_finite() || lo > hi || lo < -360.0 || hi > 360.0 {
                        return Err(format!(
                            "joint '{}' has invalid angle limits [{lo}, {hi}]",
                            j.name
                        ));
                    }
                }
            }

            let local_m = Mat4::from_trs(j.rest_local_translation, unit_q, j.rest_local_scale)?;
            let world_m = match j.parent {
                Some(p_idx) => world_bind_matrices[p_idx].mul(&local_m),
                None => local_m,
            };
            let world_inv = world_m.inverse_similarity()?;
            // In mesh-local coordinates (`p_mesh = M_mesh^-1 * p_world`),
            // `IBM_mesh = W_bind^-1 * M_mesh` so `Skin_bind = M_mesh^-1 * W_bind * IBM_mesh = I`!
            let ibm = world_inv.mul(&mesh_node_matrix);
            let skin_bind = mesh_node_inverse.mul(&world_m).mul(&ibm);
            if skin_bind.max_abs_diff(&Mat4::IDENTITY) > 1e-4 {
                return Err(format!(
                    "bind skinning matrix for joint '{}' deviates from identity",
                    j.name
                ));
            }

            rest_local_matrices.push(local_m);
            world_bind_matrices.push(world_m);
            inverse_bind_matrices.push(ibm);
        }

        let mut seen_sockets = BTreeSet::new();
        for s in &self.sockets {
            if !valid_identifier(&s.name) || !seen_sockets.insert(s.name.as_str()) {
                return Err(format!("invalid or duplicate socket '{}'", s.name));
            }
            if s.parent_joint >= self.joints.len()
                || self.joints[s.parent_joint].name != s.parent_joint_name
            {
                return Err(format!(
                    "socket '{}' parent joint mismatch ({}, '{}')",
                    s.name, s.parent_joint, s.parent_joint_name
                ));
            }
            let q = quat_require_unit(s.local_rotation)
                .map_err(|e| format!("socket '{}': {e}", s.name))?;
            if !finite_vec3(s.local_translation) || !finite_vec3(s.world_rest_position) {
                return Err(format!("socket '{}' has non-finite coordinates", s.name));
            }
            let local_m = Mat4::from_quat_translation(q, s.local_translation)?;
            let world_s = world_bind_matrices[s.parent_joint].mul(&local_m);
            let drift = dist3(world_s.translation(), s.world_rest_position);
            if drift > 1e-3 {
                return Err(format!(
                    "socket '{}' local->world bind roundtrip drift {drift:.6} u exceeds 1e-3 u (check for double offset)",
                    s.name
                ));
            }
        }

        for (part, jname) in &self.part_joint_overrides {
            if !valid_identifier(part) || !joint_index_by_name.contains_key(jname) {
                return Err(format!("invalid part_joint_override '{part}' -> '{jname}'"));
            }
        }

        for (pa, pb) in &self.allowed_overlap_pairs {
            if !valid_identifier(pa) || !valid_identifier(pb) || pa == pb {
                return Err(format!("invalid allowed_overlap_pair ('{pa}', '{pb}')"));
            }
        }

        let mut h = Sha256::new();
        h.update_str(RIG_SCHEMA_V01);
        h.update_str(&self.fixture_name);
        h.update_str(self.scale_policy.slug());
        for &c in &self.mesh_node_origin {
            h.update_f32(c);
        }
        h.update_str(&self.connectivity_fingerprint);
        h.update_u32(self.joints.len() as u32);
        for j in &self.joints {
            h.update_str(&j.name);
            h.update_u32(j.parent.map(|p| p as u32 + 1).unwrap_or(0));
            for &c in &j.rest_local_translation {
                h.update_f32(c);
            }
            for &c in &j.rest_local_rotation {
                h.update_f32(c);
            }
            h.update_f32(j.rest_local_scale);
        }
        for (k, v) in &self.part_joint_overrides {
            h.update_str(k);
            h.update_str(v);
        }
        let rig_fingerprint = h.finalize_hex();

        Ok(ValidatedRig {
            spec: self.clone(),
            joint_index_by_name,
            rest_local_matrices,
            world_bind_matrices,
            inverse_bind_matrices,
            mesh_node_matrix,
            mesh_node_inverse,
            rig_fingerprint,
        })
    }

    /// Validate that `scene` matches the stored connectivity fingerprint (game scene matches exact
    /// surface + connectivity fingerprints; master LOD validates via part-level binding correspondence).
    pub fn validate_against_game_scene(&self, game_scene: &Scene) -> Result<(), String> {
        let surf_fp = scene_surface_fingerprint(game_scene);
        let conn_fp = scene_connectivity_fingerprint(game_scene);
        if self.surface_topology_fingerprint != surf_fp || self.connectivity_fingerprint != conn_fp
        {
            return Err(
                "stale rig: game scene geometry/connectivity fingerprint does not match rig".into(),
            );
        }
        Ok(())
    }

    pub fn to_json_string(&self, limits: RigLimits) -> Result<String, String> {
        let validated = self.validate(limits)?;
        let joints_json: Vec<String> = self
            .joints
            .iter()
            .enumerate()
            .map(|(i, j)| {
                let parent_str = match j.parent {
                    Some(p) => json_escape(&self.joints[p].name),
                    None => "null".into(),
                };
                let parent_idx_str = match j.parent {
                    Some(p) => p.to_string(),
                    None => "null".into(),
                };
                let lim_str = match j.limits_deg {
                    Some(l) => format!(
                        r#"{{"yaw_deg":{},"pitch_deg":{},"roll_deg":{}}}"#,
                        fmt_f32_arr(l.yaw_deg),
                        fmt_f32_arr(l.pitch_deg),
                        fmt_f32_arr(l.roll_deg)
                    ),
                    None => "null".into(),
                };
                let world_pos = validated.world_bind_matrices[i].translation();
                format!(
                    concat!(
                        r#"    {{"index":{i},"name":{name},"parent":{parent},"parent_index":{pidx},"#,
                        r#""rest_local_translation":{t},"rest_local_rotation":{q},"rest_local_scale":{s:.6},"#,
                        r#""world_bind_position":{wp},"limits_deg":{lim},"pivot_source":{psrc}}}"#
                    ),
                    i = i,
                    name = json_escape(&j.name),
                    parent = parent_str,
                    pidx = parent_idx_str,
                    t = fmt_f32_arr(j.rest_local_translation),
                    q = fmt_f32_arr(j.rest_local_rotation),
                    s = j.rest_local_scale,
                    wp = fmt_f32_arr(world_pos),
                    lim = lim_str,
                    psrc = json_escape(&j.pivot_source),
                )
            })
            .collect();

        let sockets_json: Vec<String> = self
            .sockets
            .iter()
            .map(|s| {
                format!(
                    concat!(
                        r#"    {{"name":{name},"parent_joint":{pj},"parent_joint_name":{pjn},"#,
                        r#""world_rest_position":{wp},"world_rest_basis":{{"forward":{wf},"left":{wl},"up":{wu}}},"#,
                        r#""local_translation":{lt},"local_rotation":{lr},"description":{desc}}}"#
                    ),
                    name = json_escape(&s.name),
                    pj = s.parent_joint,
                    pjn = json_escape(&s.parent_joint_name),
                    wp = fmt_f32_arr(s.world_rest_position),
                    wf = fmt_f32_arr(s.world_rest_forward),
                    wl = fmt_f32_arr(s.world_rest_left),
                    wu = fmt_f32_arr(s.world_rest_up),
                    lt = fmt_f32_arr(s.local_translation),
                    lr = fmt_f32_arr(s.local_rotation),
                    desc = json_escape(&s.description),
                )
            })
            .collect();

        let overrides_json: Vec<String> = self
            .part_joint_overrides
            .iter()
            .map(|(k, v)| format!("    {}: {}", json_escape(k), json_escape(v)))
            .collect();

        let overlaps_json: Vec<String> = self
            .allowed_overlap_pairs
            .iter()
            .map(|(a, b)| format!("    [{}, {}]", json_escape(a), json_escape(b)))
            .collect();

        Ok(format!(
            concat!(
                "{{\n",
                r#"  "schema": "armature.rig.v0.1","#,
                "\n",
                r#"  "fixture": {fixture},"#,
                "\n",
                r#"  "rig_fingerprint": {fp},"#,
                "\n",
                r#"  "surface_topology_fingerprint": {sfp},"#,
                "\n",
                r#"  "connectivity_fingerprint": {cfp},"#,
                "\n",
                r#"  "world_contract": {{"handedness":"right_handed","axes":"X_forward_Y_left_Z_up","units":"map_units","null_run_units_per_meter":32.0,"quaternion_order":"[x,y,z,w]","matrix_order":"column_major","glb_similarity":"C=[x,z,-y], R_glb = C * R_world * C^-1"}},"#,
                "\n",
                r#"  "scale_policy": {sp},"#,
                "\n",
                r#"  "mesh_node_origin": {mno},"#,
                "\n",
                r#"  "joints": ["#,
                "\n{joints}\n  ],\n",
                r#"  "sockets": ["#,
                "\n{sockets}\n  ],\n",
                r#"  "part_joint_overrides": {{"#,
                "{overrides_nl}}},\n",
                r#"  "allowed_overlap_pairs": ["#,
                "{overlaps_nl}]\n}}\n"
            ),
            fixture = json_escape(&self.fixture_name),
            fp = json_escape(&validated.rig_fingerprint),
            sfp = json_escape(&self.surface_topology_fingerprint),
            cfp = json_escape(&self.connectivity_fingerprint),
            sp = json_escape(self.scale_policy.slug()),
            mno = fmt_f32_arr(self.mesh_node_origin),
            joints = joints_json.join(",\n"),
            sockets = sockets_json.join(",\n"),
            overrides_nl = if overrides_json.is_empty() {
                String::new()
            } else {
                format!("\n{}\n  ", overrides_json.join(",\n"))
            },
            overlaps_nl = if overlaps_json.is_empty() {
                String::new()
            } else {
                format!("\n{}\n  ", overlaps_json.join(",\n"))
            },
        ))
    }

    pub fn from_json_str(src: &str, limits: RigLimits) -> Result<Self, String> {
        let root = parse_json_bounded(src)?;
        let schema = root.req_str("schema")?.to_string();
        if schema != RIG_SCHEMA_V01 {
            return Err(format!(
                "unsupported rig schema '{schema}': expected '{RIG_SCHEMA_V01}'"
            ));
        }
        let fixture_name = root.req_str("fixture")?.to_string();
        let surface_topology_fingerprint =
            root.req_str("surface_topology_fingerprint")?.to_string();
        let connectivity_fingerprint = root.req_str("connectivity_fingerprint")?.to_string();
        let scale_policy = ScalePolicy::from_slug(root.req_str("scale_policy")?)?;
        let mesh_node_origin = root.req_vec3("mesh_node_origin")?;

        let obj = root.as_obj()?;
        let joints_arr = obj
            .get("joints")
            .ok_or("missing 'joints' array")?
            .as_arr()?;
        if joints_arr.len() > limits.max_joints {
            return Err(format!(
                "rig JSON joint count {} exceeds max_joints {}",
                joints_arr.len(),
                limits.max_joints
            ));
        }

        let mut joints = Vec::with_capacity(joints_arr.len());
        let mut name_to_idx = BTreeMap::new();
        for (idx, jv) in joints_arr.iter().enumerate() {
            let jobj = jv.as_obj()?;
            let name = jv.req_str("name")?.to_string();
            let parent = match jobj.get("parent_index") {
                Some(JsonValue::Null) | None => match jobj.get("parent") {
                    Some(JsonValue::Null) | None => None,
                    Some(JsonValue::Str(pname)) => {
                        Some(*name_to_idx.get(pname).ok_or_else(|| {
                            format!("joint '{name}' references unknown/forward parent '{pname}'")
                        })?)
                    }
                    _ => return Err("invalid 'parent' field in joint".into()),
                },
                Some(v) => Some(v.as_u32()? as usize),
            };
            name_to_idx.insert(name.clone(), idx);
            let rest_local_translation = jv.req_vec3("rest_local_translation")?;
            let q_arr = jobj
                .get("rest_local_rotation")
                .ok_or("missing 'rest_local_rotation'")?
                .as_arr()?;
            if q_arr.len() != 4 {
                return Err("rest_local_rotation must have 4 elements".into());
            }
            let rest_local_rotation = [
                q_arr[0].as_f64()? as f32,
                q_arr[1].as_f64()? as f32,
                q_arr[2].as_f64()? as f32,
                q_arr[3].as_f64()? as f32,
            ];
            let rest_local_scale = jv.req_f64("rest_local_scale")? as f32;
            let limits_deg = match jobj.get("limits_deg") {
                Some(JsonValue::Null) | None => None,
                Some(lv) => {
                    let parse_pair = |k: &str| -> Result<[f32; 2], String> {
                        let a = lv.as_obj()?.get(k).ok_or("missing limit axis")?.as_arr()?;
                        if a.len() != 2 {
                            return Err("limit pair must have 2 elements".into());
                        }
                        Ok([a[0].as_f64()? as f32, a[1].as_f64()? as f32])
                    };
                    Some(JointLimitsDeg {
                        yaw_deg: parse_pair("yaw_deg")?,
                        pitch_deg: parse_pair("pitch_deg")?,
                        roll_deg: parse_pair("roll_deg")?,
                    })
                }
            };
            let pivot_source = jv.req_str("pivot_source")?.to_string();
            joints.push(JointDef {
                name,
                parent,
                rest_local_translation,
                rest_local_rotation,
                rest_local_scale,
                limits_deg,
                pivot_source,
            });
        }

        let mut sockets = Vec::new();
        if let Some(sv_arr) = obj.get("sockets") {
            for sv in sv_arr.as_arr()? {
                let sobj = sv.as_obj()?;
                let basis = sobj
                    .get("world_rest_basis")
                    .ok_or("missing world_rest_basis")?;
                let lr_arr = sobj
                    .get("local_rotation")
                    .ok_or("missing local_rotation")?
                    .as_arr()?;
                if lr_arr.len() != 4 {
                    return Err("socket local_rotation must have 4 elements".into());
                }
                sockets.push(RigSocket {
                    name: sv.req_str("name")?.to_string(),
                    parent_joint: sv.req_u32("parent_joint")? as usize,
                    parent_joint_name: sv.req_str("parent_joint_name")?.to_string(),
                    world_rest_position: sv.req_vec3("world_rest_position")?,
                    world_rest_forward: basis.req_vec3("forward")?,
                    world_rest_left: basis.req_vec3("left")?,
                    world_rest_up: basis.req_vec3("up")?,
                    local_translation: sv.req_vec3("local_translation")?,
                    local_rotation: [
                        lr_arr[0].as_f64()? as f32,
                        lr_arr[1].as_f64()? as f32,
                        lr_arr[2].as_f64()? as f32,
                        lr_arr[3].as_f64()? as f32,
                    ],
                    description: sv.req_str("description")?.to_string(),
                });
            }
        }

        let mut part_joint_overrides = BTreeMap::new();
        if let Some(ov) = obj.get("part_joint_overrides") {
            for (k, v) in ov.as_obj()? {
                part_joint_overrides.insert(k.clone(), v.as_str()?.to_string());
            }
        }

        let mut allowed_overlap_pairs = Vec::new();
        if let Some(ap) = obj.get("allowed_overlap_pairs") {
            for item in ap.as_arr()? {
                let pair = item.as_arr()?;
                if pair.len() != 2 {
                    return Err("allowed_overlap_pairs entry must have 2 strings".into());
                }
                allowed_overlap_pairs
                    .push((pair[0].as_str()?.to_string(), pair[1].as_str()?.to_string()));
            }
        }

        let spec = Self {
            schema,
            fixture_name,
            scale_policy,
            mesh_node_origin,
            surface_topology_fingerprint,
            connectivity_fingerprint,
            joints,
            sockets,
            part_joint_overrides,
            allowed_overlap_pairs,
        };
        spec.validate(limits)?;
        Ok(spec)
    }
}

impl ValidatedRig {
    /// Evaluate world joint matrices and mesh-space skinning matrices for given pose-local `(translation, rotation)` per joint.
    pub fn evaluate_pose(
        &self,
        local_translations: &[Vec3],
        local_rotations: &[Quat],
    ) -> Result<(Vec<Mat4>, Vec<Mat4>), String> {
        let nj = self.spec.joints.len();
        if local_translations.len() != nj || local_rotations.len() != nj {
            return Err("pose channel length does not match joint count".into());
        }
        let mut world_pose: Vec<Mat4> = Vec::with_capacity(nj);
        let mut skin_mats = Vec::with_capacity(nj);
        for i in 0..nj {
            let q = quat_require_unit(local_rotations[i])?;
            let local_m = Mat4::from_trs(
                local_translations[i],
                q,
                self.spec.joints[i].rest_local_scale,
            )?;
            let wm = match self.spec.joints[i].parent {
                Some(p) => world_pose[p].mul(&local_m),
                None => local_m,
            };
            // Skinning matrix in mesh space: M_mesh^-1 * W_pose[i] * IBM[i]
            let sm = self
                .mesh_node_inverse
                .mul(&wm)
                .mul(&self.inverse_bind_matrices[i]);
            world_pose.push(wm);
            skin_mats.push(sm);
        }
        Ok((world_pose, skin_mats))
    }

    pub fn evaluate_socket_world(
        &self,
        world_pose: &[Mat4],
        socket_idx: usize,
    ) -> Result<Mat4, String> {
        let s = self
            .spec
            .sockets
            .get(socket_idx)
            .ok_or("socket index out of bounds")?;
        let local_m = Mat4::from_quat_translation(s.local_rotation, s.local_translation)?;
        Ok(world_pose[s.parent_joint].mul(&local_m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;

    #[test]
    fn parent_first_chain_nonzero_mesh_origin_socket_single_offset_and_rejections() {
        let mut spec = RigSpec {
            schema: RIG_SCHEMA_V01.into(),
            fixture_name: "synth".into(),
            scale_policy: ScalePolicy::UnitOnly,
            mesh_node_origin: [2.0, -3.0, 10.0],
            surface_topology_fingerprint: "fp_s".into(),
            connectivity_fingerprint: "fp_c".into(),
            joints: vec![
                JointDef {
                    name: "root".into(),
                    parent: None,
                    rest_local_translation: [0.0, 0.0, 0.0],
                    rest_local_rotation: quat_identity(),
                    rest_local_scale: 1.0,
                    limits_deg: None,
                    pivot_source: "origin".into(),
                },
                JointDef {
                    name: "neck".into(),
                    parent: Some(0),
                    rest_local_translation: [0.0, 0.0, 74.50],
                    rest_local_rotation: quat_identity(),
                    rest_local_scale: 1.0,
                    limits_deg: None,
                    pivot_source: "neck_base".into(),
                },
                JointDef {
                    name: "head".into(),
                    parent: Some(1),
                    rest_local_translation: [0.0, 0.0, 4.95], // world z = 79.45
                    rest_local_rotation: quat_identity(),
                    rest_local_scale: 1.0,
                    limits_deg: Some(JointLimitsDeg {
                        yaw_deg: [-25.0, 25.0],
                        pitch_deg: [-6.0, 6.0],
                        roll_deg: [-4.0, 4.0],
                    }),
                    pivot_source: "head_pivot".into(),
                },
            ],
            sockets: Vec::new(),
            part_joint_overrides: BTreeMap::new(),
            allowed_overlap_pairs: Vec::new(),
        };

        spec.attach_world_sockets(&armature_geometry::helmet_sockets(), RigLimits::default())
            .unwrap();
        // Verify visor_cavity ([0.65, 0, 85.20] world) converted once into head ([0, 0, 79.45]) -> [0.65, 0, 5.75]:
        let vc = spec
            .sockets
            .iter()
            .find(|s| s.name == "visor_cavity")
            .unwrap();
        assert!(dist3(vc.local_translation, [0.65, 0.0, 5.75]) < 1e-4);

        let vrig = spec.validate(RigLimits::default()).unwrap();
        // Bind pose with non-zero mesh_node_origin still yields exact identity skin matrices!
        let rest_t: Vec<_> = spec
            .joints
            .iter()
            .map(|j| j.rest_local_translation)
            .collect();
        let rest_q: Vec<_> = spec.joints.iter().map(|j| j.rest_local_rotation).collect();
        let (wp, sm) = vrig.evaluate_pose(&rest_t, &rest_q).unwrap();
        for m in &sm {
            assert!(m.max_abs_diff(&Mat4::IDENTITY) < 1e-5);
        }
        let vc_w = vrig.evaluate_socket_world(&wp, 2).unwrap();
        assert!(dist3(vc_w.translation(), [0.65, 0.0, 85.20]) < 1e-5);

        // Rotate neck +90 deg around Z -> head & visor_cavity swing from +X to +Y:
        let mut pose_q = rest_q.clone();
        pose_q[1] = quat_from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let (wp_rot, _) = vrig.evaluate_pose(&rest_t, &pose_q).unwrap();
        let vc_rot = vrig.evaluate_socket_world(&wp_rot, 2).unwrap();
        assert!(dist3(vc_rot.translation(), [0.0, 0.65, 85.20]) < 1e-4);

        // Deterministic JSON serialization roundtrip:
        let j1 = spec.to_json_string(RigLimits::default()).unwrap();
        let parsed = RigSpec::from_json_str(&j1, RigLimits::default()).unwrap();
        let j2 = parsed.to_json_string(RigLimits::default()).unwrap();
        assert_eq!(j1, j2);

        // Reject forward parent / cycle, duplicate name, non-unit scale:
        let mut bad_parent = spec.clone();
        bad_parent.joints[0].parent = Some(1);
        assert!(bad_parent.validate(RigLimits::default()).is_err());

        let mut dup_name = spec.clone();
        dup_name.joints[2].name = "neck".into();
        assert!(dup_name.validate(RigLimits::default()).is_err());

        let mut bad_scale = spec;
        bad_scale.joints[1].rest_local_scale = 1.25;
        assert!(bad_scale.validate(RigLimits::default()).is_err());
    }
}
