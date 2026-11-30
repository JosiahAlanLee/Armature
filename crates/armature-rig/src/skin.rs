//! Rigid part attachments, 4-influence weighted LBS deformation, seam-split weight inheritance,
//! and proxy fire-frame preservation (`armature.bindings.v0.1`, `W5-A2`).

use crate::math::{Mat4, MAX_JOINTS_U8_LIMIT};
use crate::rig::{fmt_f32_arr, json_escape, valid_identifier, RigLimits, ValidatedRig};
use armature_core::{cross, dot, Role, Scene, Vec3};
use armature_surface::{contract::normalize3, json::parse_json_bounded};

pub const BINDINGS_SCHEMA_V01: &str = "armature.bindings.v0.1";
pub const MAX_INFLUENCES: usize = 4;

/// Four-influence vertex skinning weights (`JOINTS_0` `u8x4`, `WEIGHTS_0` `f32x4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexWeights {
    pub joints: [u8; MAX_INFLUENCES],
    pub weights: [f32; MAX_INFLUENCES],
}

impl VertexWeights {
    pub fn rigid(joint: usize) -> Result<Self, String> {
        if joint > MAX_JOINTS_U8_LIMIT {
            return Err(format!("joint index {joint} exceeds u8 JOINTS_0 limit"));
        }
        Ok(Self {
            joints: [joint as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        })
    }

    /// Deterministically validate, prune to top-4 nonnegative finite influences, sort descending by weight
    /// (ties broken by ascending joint index), and normalize to unit sum (`1.0`).
    pub fn from_influences(raw: &[(usize, f32)], num_joints: usize) -> Result<Self, String> {
        if raw.is_empty() {
            return Err("empty vertex influence list".into());
        }
        let mut accum: Vec<(u8, f64)> = Vec::with_capacity(raw.len());
        for &(j, w) in raw {
            if j >= num_joints || j > MAX_JOINTS_U8_LIMIT {
                return Err(format!(
                    "influence joint index {j} out of bounds (num_joints = {num_joints})"
                ));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(format!("negative or non-finite vertex weight {w}"));
            }
            if w == 0.0 {
                continue;
            }
            if let Some(entry) = accum.iter_mut().find(|(ej, _)| *ej == j as u8) {
                entry.1 += f64::from(w);
            } else {
                accum.push((j as u8, f64::from(w)));
            }
        }
        if accum.is_empty() {
            return Err("zero total vertex skinning weight".into());
        }
        accum.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        if accum.len() > MAX_INFLUENCES {
            accum.truncate(MAX_INFLUENCES);
        }
        let sum: f64 = accum.iter().map(|(_, w)| *w).sum();
        if sum <= 1e-12 {
            return Err("underflow in vertex weight sum".into());
        }
        let mut joints = [0u8; MAX_INFLUENCES];
        let mut weights = [0.0f32; MAX_INFLUENCES];
        let mut f32_sum = 0.0f32;
        for (i, &(j, w)) in accum.iter().enumerate() {
            joints[i] = j;
            weights[i] = (w / sum) as f32;
            f32_sum += weights[i];
        }
        // Adjust primary weight by residual ulp so `sum(weights) == 1.0` to `f32` precision:
        weights[0] += 1.0 - f32_sum;
        Ok(Self { joints, weights })
    }

    pub fn validate(&self, num_joints: usize) -> Result<(), String> {
        let mut sum = 0.0f32;
        for i in 0..MAX_INFLUENCES {
            let w = self.weights[i];
            if !w.is_finite() || w < 0.0 {
                return Err(format!("invalid weight {w} at slot {i}"));
            }
            if w > 0.0 && usize::from(self.joints[i]) >= num_joints {
                return Err(format!(
                    "joint index {} out of bounds (num_joints = {num_joints})",
                    self.joints[i]
                ));
            }
            sum += w;
        }
        if (sum - 1.0).abs() > 1e-4 {
            return Err(format!("vertex weights sum to {sum:.6} (expected 1.0)"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BindingMode {
    Rigid {
        joint_index: usize,
        joint_name: String,
        source: String,
    },
    Weighted {
        original_vertex_weights: Vec<VertexWeights>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartBinding {
    pub part_name: String,
    pub role: Role,
    pub mode: BindingMode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneBindings {
    pub schema: String,
    pub fixture_name: String,
    pub rig_fingerprint: String,
    pub parts: Vec<PartBinding>,
}

impl SceneBindings {
    /// Resolve deterministic rigid bindings for a modular armor `Scene` from `Part.attachment`
    /// plus `rig.spec.part_joint_overrides` (`W5-A2`).
    pub fn from_rigid_scene(scene: &Scene, rig: &ValidatedRig) -> Result<Self, String> {
        let mut parts = Vec::with_capacity(scene.parts.len());
        for p in &scene.parts {
            let (jname, source) = if let Some(ov) = rig.spec.part_joint_overrides.get(&p.name) {
                (ov.as_str(), "rig_override")
            } else if let Some(ref att) = p.attachment {
                (att.as_str(), "part_attachment")
            } else {
                return Err(format!(
                    "part '{}' lacks Part.attachment and has no rig.part_joint_overrides entry",
                    p.name
                ));
            };
            let &joint_index = rig.joint_index_by_name.get(jname).ok_or_else(|| {
                format!(
                    "part '{}' attachment '{}' does not match any joint in rig '{}'",
                    p.name, jname, rig.spec.fixture_name
                )
            })?;
            parts.push(PartBinding {
                part_name: p.name.clone(),
                role: p.role,
                mode: BindingMode::Rigid {
                    joint_index,
                    joint_name: jname.to_string(),
                    source: source.to_string(),
                },
            });
        }
        Ok(Self {
            schema: BINDINGS_SCHEMA_V01.into(),
            fixture_name: rig.spec.fixture_name.clone(),
            rig_fingerprint: rig.rig_fingerprint.clone(),
            parts,
        })
    }

    pub fn validate(
        &self,
        scene: &Scene,
        rig: &ValidatedRig,
        limits: RigLimits,
    ) -> Result<(), String> {
        if self.schema != BINDINGS_SCHEMA_V01 {
            return Err(format!(
                "unsupported bindings schema '{}': expected '{BINDINGS_SCHEMA_V01}'",
                self.schema
            ));
        }
        if self.rig_fingerprint != rig.rig_fingerprint {
            return Err("stale bindings: rig_fingerprint mismatch".into());
        }
        if self.parts.len() != scene.parts.len() {
            return Err(format!(
                "binding part count {} does not match scene part count {}",
                self.parts.len(),
                scene.parts.len()
            ));
        }
        let nj = rig.spec.joints.len();
        let mut total_verts = 0usize;
        for (pb, sp) in self.parts.iter().zip(scene.parts.iter()) {
            if !valid_identifier(&pb.part_name) || pb.part_name != sp.name || pb.role != sp.role {
                return Err(format!(
                    "binding part '{}' metadata mismatch against scene part '{}'",
                    pb.part_name, sp.name
                ));
            }
            total_verts = total_verts
                .checked_add(sp.mesh.positions.len())
                .ok_or("posed vertex count overflow")?;
            if total_verts > limits.max_posed_vertices {
                return Err("posed vertex count exceeds RigLimits".into());
            }
            match &pb.mode {
                BindingMode::Rigid {
                    joint_index,
                    joint_name,
                    ..
                } => {
                    if *joint_index >= nj || rig.spec.joints[*joint_index].name != *joint_name {
                        return Err(format!(
                            "rigid binding on '{}' has invalid joint ({joint_index}, '{joint_name}')",
                            pb.part_name
                        ));
                    }
                }
                BindingMode::Weighted {
                    original_vertex_weights,
                } => {
                    if sp.role == Role::ShaderProxy {
                        return Err(format!(
                            "ShaderProxy part '{}' must use Rigid binding",
                            pb.part_name
                        ));
                    }
                    if original_vertex_weights.len() != sp.mesh.positions.len() {
                        return Err(format!(
                            "weighted part '{}' influence count {} != original vertex count {}",
                            pb.part_name,
                            original_vertex_weights.len(),
                            sp.mesh.positions.len()
                        ));
                    }
                    for vw in original_vertex_weights {
                        vw.validate(nj)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Confirm game and master LODs resolve to the exact same rigid joint assignments (`W5-A2`).
    pub fn validate_lod_correspondence(
        &self,
        game_scene: &Scene,
        master_scene: &Scene,
        rig: &ValidatedRig,
        limits: RigLimits,
    ) -> Result<(), String> {
        self.validate(game_scene, rig, limits)?;
        let master_bindings = Self::from_rigid_scene(master_scene, rig)?;
        master_bindings.validate(master_scene, rig, limits)?;
        if self != &master_bindings {
            return Err("game vs master LOD rigid joint binding mismatch".into());
        }
        Ok(())
    }

    /// Expand per-original-vertex weights across UV/normal seam-split GLB vertices (`W5-A2`).
    pub fn expand_weights_for_part(
        &self,
        part_index: usize,
        orig_vertex_indices: &[u32],
    ) -> Result<Vec<VertexWeights>, String> {
        let pb = self
            .parts
            .get(part_index)
            .ok_or("part_index out of bounds in SceneBindings")?;
        match &pb.mode {
            BindingMode::Rigid { joint_index, .. } => {
                let vw = VertexWeights::rigid(*joint_index)?;
                Ok(vec![vw; orig_vertex_indices.len()])
            }
            BindingMode::Weighted {
                original_vertex_weights,
            } => {
                let mut out = Vec::with_capacity(orig_vertex_indices.len());
                for &ovi in orig_vertex_indices {
                    let vw = *original_vertex_weights
                        .get(ovi as usize)
                        .ok_or("orig_vertex_index out of bounds in weighted binding")?;
                    out.push(vw);
                }
                Ok(out)
            }
        }
    }

    pub fn to_json_string(&self) -> String {
        let entries: Vec<String> = self
            .parts
            .iter()
            .map(|p| {
                let role_s = match p.role {
                    Role::Surface => "surface",
                    Role::ShaderProxy => "shader_proxy",
                };
                match &p.mode {
                    BindingMode::Rigid {
                        joint_index,
                        joint_name,
                        source,
                    } => format!(
                        r#"    {{"part":{part},"role":"{role_s}","mode":"rigid","joint_index":{joint_index},"joint":{jn},"source":{src}}}"#,
                        part = json_escape(&p.part_name),
                        jn = json_escape(joint_name),
                        src = json_escape(source),
                    ),
                    BindingMode::Weighted {
                        original_vertex_weights,
                    } => {
                        let vw_s: Vec<String> = original_vertex_weights
                            .iter()
                            .map(|vw| {
                                format!(
                                    r#"{{"joints":[{},{},{},{}],"weights":{}}}"#,
                                    vw.joints[0],
                                    vw.joints[1],
                                    vw.joints[2],
                                    vw.joints[3],
                                    fmt_f32_arr(vw.weights)
                                )
                            })
                            .collect();
                        format!(
                            r#"    {{"part":{part},"role":"{role_s}","mode":"weighted","vertex_count":{},"influences":[{}]}}"#,
                            original_vertex_weights.len(),
                            vw_s.join(","),
                            part = json_escape(&p.part_name),
                        )
                    }
                }
            })
            .collect();

        format!(
            concat!(
                "{{\n",
                r#"  "schema": "armature.bindings.v0.1","#,
                "\n",
                r#"  "fixture": {fixture},"#,
                "\n",
                r#"  "rig_fingerprint": {rfp},"#,
                "\n",
                r#"  "proxy_runtime_note": "visor_void_proxy moves rigidly with 'head'; runtime volumetric shaders sampling rest fire_frame coordinates apply inverse(W_pose_head) to world fragment positions; zero fire geometry emitted.","#,
                "\n",
                r#"  "parts": ["#,
                "\n{entries}\n  ]\n}}\n"
            ),
            fixture = json_escape(&self.fixture_name),
            rfp = json_escape(&self.rig_fingerprint),
            entries = entries.join(",\n"),
        )
    }

    pub fn from_json_str(src: &str, num_joints: usize) -> Result<Self, String> {
        let root = parse_json_bounded(src)?;
        let schema = root.req_str("schema")?.to_string();
        if schema != BINDINGS_SCHEMA_V01 {
            return Err(format!(
                "unsupported bindings schema '{schema}': expected '{BINDINGS_SCHEMA_V01}'"
            ));
        }
        let fixture_name = root.req_str("fixture")?.to_string();
        let rig_fingerprint = root.req_str("rig_fingerprint")?.to_string();
        let arr = root
            .as_obj()?
            .get("parts")
            .ok_or("missing 'parts' in bindings JSON")?
            .as_arr()?;
        let mut parts = Vec::with_capacity(arr.len());
        for pv in arr {
            let part_name = pv.req_str("part")?.to_string();
            let role = match pv.req_str("role")? {
                "surface" => Role::Surface,
                "shader_proxy" => Role::ShaderProxy,
                other => return Err(format!("invalid part role '{other}'")),
            };
            let mode = match pv.req_str("mode")? {
                "rigid" => BindingMode::Rigid {
                    joint_index: pv.req_u32("joint_index")? as usize,
                    joint_name: pv.req_str("joint")?.to_string(),
                    source: pv.req_str("source")?.to_string(),
                },
                "weighted" => {
                    let inf_arr = pv
                        .as_obj()?
                        .get("influences")
                        .ok_or("missing 'influences'")?
                        .as_arr()?;
                    let mut original_vertex_weights = Vec::with_capacity(inf_arr.len());
                    for iv in inf_arr {
                        let iobj = iv.as_obj()?;
                        let j_arr = iobj.get("joints").ok_or("missing joints")?.as_arr()?;
                        let w_arr = iobj.get("weights").ok_or("missing weights")?.as_arr()?;
                        if j_arr.len() != 4 || w_arr.len() != 4 {
                            return Err("JOINTS_0 / WEIGHTS_0 entries must have length 4".into());
                        }
                        let vw = VertexWeights {
                            joints: [
                                j_arr[0].as_u32()? as u8,
                                j_arr[1].as_u32()? as u8,
                                j_arr[2].as_u32()? as u8,
                                j_arr[3].as_u32()? as u8,
                            ],
                            weights: [
                                w_arr[0].as_f64()? as f32,
                                w_arr[1].as_f64()? as f32,
                                w_arr[2].as_f64()? as f32,
                                w_arr[3].as_f64()? as f32,
                            ],
                        };
                        vw.validate(num_joints)?;
                        original_vertex_weights.push(vw);
                    }
                    BindingMode::Weighted {
                        original_vertex_weights,
                    }
                }
                other => return Err(format!("unknown binding mode '{other}'")),
            };
            parts.push(PartBinding {
                part_name,
                role,
                mode,
            });
        }
        Ok(Self {
            schema,
            fixture_name,
            rig_fingerprint,
            parts,
        })
    }
}

/// Linear Blend Skinning (LBS) for position, normal, and Gram-Schmidt re-orthogonalized tangent,
/// preserving mirrored `tangent[3]` (`±1.0`) handedness (`W5-A2`).
///
/// Note on LBS limitations (verified in unit tests):
/// - LBS is NOT volume-preserving: a 50/50 two-bone `90°` bend shrinks midpoint cross-sectional
///   radius by `1 - cos(45°) = 29.29%`, and a `180°` axial twist collapses the 50/50 midpoint to `0` ("candy-wrapper").
pub fn lbs_deform_attributes(
    pos: Vec3,
    normal: Vec3,
    tangent: [f32; 4],
    vw: &VertexWeights,
    skin_matrices: &[Mat4],
) -> (Vec3, Vec3, [f32; 4]) {
    let mut p_acc = [0.0f32; 3];
    let mut n_acc = [0.0f32; 3];
    let mut t_acc = [0.0f32; 3];
    let t_in = [tangent[0], tangent[1], tangent[2]];

    for k in 0..MAX_INFLUENCES {
        let w = vw.weights[k];
        if w <= 0.0 {
            continue;
        }
        let m = &skin_matrices[usize::from(vw.joints[k])];
        let tp = m.transform_point(pos);
        let tn = m.transform_vector(normal);
        let tt = m.transform_vector(t_in);
        for c in 0..3 {
            p_acc[c] += w * tp[c];
            n_acc[c] += w * tn[c];
            t_acc[c] += w * tt[c];
        }
    }

    let n_unit = normalize3(n_acc).unwrap_or(normal);
    let ndott = dot(n_unit, t_acc);
    let t_orth = [
        t_acc[0] - n_unit[0] * ndott,
        t_acc[1] - n_unit[1] * ndott,
        t_acc[2] - n_unit[2] * ndott,
    ];
    let t_unit = normalize3(t_orth).unwrap_or_else(|| {
        if n_unit[2].abs() < 0.9 {
            normalize3(cross([0.0, 0.0, 1.0], n_unit)).unwrap()
        } else {
            normalize3(cross([1.0, 0.0, 0.0], n_unit)).unwrap()
        }
    });
    (p_acc, n_unit, [t_unit[0], t_unit[1], t_unit[2], tangent[3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;
    use std::f32::consts::{FRAC_1_SQRT_2, PI};

    #[test]
    fn weights_sorting_seam_propagation_mirrored_tangent_and_lbs_pinch_collapse() {
        // Deterministic sorting, tie-breaking, and pruning to top 4:
        let vw = VertexWeights::from_influences(
            &[(3, 0.2), (1, 0.2), (2, 0.5), (0, 0.08), (4, 0.02)],
            6,
        )
        .unwrap();
        assert_eq!(vw.joints, [2, 1, 3, 0]);
        assert!((vw.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        // Reject negative, NaN, zero-sum, or out-of-bounds joint:
        assert!(VertexWeights::from_influences(&[(0, -0.1), (1, 1.0)], 4).is_err());
        assert!(VertexWeights::from_influences(&[(0, 0.0), (1, 0.0)], 4).is_err());
        assert!(VertexWeights::from_influences(&[(5, 1.0)], 4).is_err());

        // Analytical LBS 90-degree bend (-29.3% radius pinch) & 180-degree twist midpoint collapse:
        let mid = VertexWeights::from_influences(&[(0, 0.5), (1, 0.5)], 2).unwrap();
        let m0 = Mat4::IDENTITY;
        let m1_bend = Mat4::from_quat_translation(
            quat_from_axis_angle([0.0, 1.0, 0.0], 0.5 * PI).unwrap(),
            [0.0; 3],
        )
        .unwrap();
        let (p90, n90, t90) = lbs_deform_attributes(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
            &mid,
            &[m0, m1_bend],
        );
        let r90 = (p90[0] * p90[0] + p90[2] * p90[2]).sqrt();
        assert!((r90 - FRAC_1_SQRT_2).abs() < 1e-5); // 0.7071068 -> -29.29% loss!
        assert!(dot(n90, [t90[0], t90[1], t90[2]]).abs() < 1e-5);
        assert_eq!(t90[3], -1.0); // Mirrored tangent handedness preserved

        let m1_twist = Mat4::from_quat_translation(
            quat_from_axis_angle([1.0, 0.0, 0.0], PI).unwrap(),
            [0.0; 3],
        )
        .unwrap();
        let (p180, _, _) = lbs_deform_attributes(
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            &mid,
            &[m0, m1_twist],
        );
        let r180 = (p180[1] * p180[1] + p180[2] * p180[2]).sqrt();
        assert!(r180 < 1e-6); // Exact LBS candy-wrapper collapse at 180 deg!
    }
}
