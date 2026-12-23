//! Explicit, deterministic animation retargeting between compatible rigs.
//!
//! Rotations are transferred as rest-relative local deltas. Translation deltas
//! are transferred in the same local-axis/unit contract; only the designated
//! root receives `root_motion_scale`. This is not IK or automatic axis discovery.

use crate::clip::{
    enforce_quat_track_sign_continuity, AnimationSet, ClipDef, JointChannel, ANIMATION_SCHEMA_V01,
};
use crate::math::{dist3, quat_conjugate, quat_mul, quat_normalize_checked};
use crate::rig::{json_escape, RigLimits, ValidatedRig};
use armature_core::Vec3;
use armature_surface::json::parse_json_bounded;
use std::collections::{BTreeMap, BTreeSet};

pub const RETARGET_SCHEMA_V01: &str = "armature.retarget.v0.1";

#[derive(Clone, Debug)]
pub struct RetargetMap {
    joints: BTreeMap<String, String>,
    root_source: String,
    root_motion_scale: f32,
    feet: Vec<String>,
    ground_z: f32,
    contact_tolerance_u: f32,
}

impl RetargetMap {
    pub fn from_json_str(
        src: &str,
        source: &ValidatedRig,
        target: &ValidatedRig,
    ) -> Result<Self, String> {
        let root = parse_json_bounded(src)?;
        let schema = root.req_str("schema")?;
        if schema != RETARGET_SCHEMA_V01 {
            return Err(format!(
                "unsupported retarget schema '{schema}': expected '{RETARGET_SCHEMA_V01}'"
            ));
        }
        let obj = root.as_obj()?;
        for key in obj.keys() {
            if !matches!(
                key.as_str(),
                "schema"
                    | "joints"
                    | "root"
                    | "root_motion_scale"
                    | "feet"
                    | "ground_z"
                    | "contact_tolerance_u"
            ) {
                return Err(format!("unknown retarget field '{key}'"));
            }
        }
        let joint_obj = obj
            .get("joints")
            .ok_or("missing retarget 'joints' object")?
            .as_obj()?;
        let mut joints = BTreeMap::new();
        for (source_name, value) in joint_obj {
            joints.insert(source_name.clone(), value.as_str()?.to_string());
        }
        let root_motion_scale = match obj.get("root_motion_scale") {
            Some(value) => value.as_f64()? as f32,
            None => 1.0,
        };
        let ground_z = match obj.get("ground_z") {
            Some(value) => value.as_f64()? as f32,
            None => 0.0,
        };
        let contact_tolerance_u = match obj.get("contact_tolerance_u") {
            Some(value) => value.as_f64()? as f32,
            None => 0.25,
        };
        let mut feet = Vec::new();
        if let Some(value) = obj.get("feet") {
            for joint in value.as_arr()? {
                feet.push(joint.as_str()?.to_string());
            }
        }
        let map = Self {
            joints,
            root_source: root.req_str("root")?.to_string(),
            root_motion_scale,
            feet,
            ground_z,
            contact_tolerance_u,
        };
        map.validate(source, target)?;
        Ok(map)
    }

    fn validate(&self, source: &ValidatedRig, target: &ValidatedRig) -> Result<(), String> {
        if self.joints.is_empty() || self.joints.len() > source.spec.joints.len() {
            return Err(
                "retarget joint map must be nonempty and no larger than the source rig".into(),
            );
        }
        if source.spec.scale_policy != target.spec.scale_policy {
            return Err("retarget rigs must use the same scale policy".into());
        }
        let mut target_names = BTreeSet::new();
        for (source_name, target_name) in &self.joints {
            let source_index = *source
                .joint_index_by_name
                .get(source_name)
                .ok_or_else(|| format!("unknown source joint '{source_name}'"))?;
            let target_index = *target
                .joint_index_by_name
                .get(target_name)
                .ok_or_else(|| format!("unknown target joint '{target_name}'"))?;
            if !target_names.insert(target_name) {
                return Err(format!("duplicate retarget target joint '{target_name}'"));
            }
            let source_scale = source.spec.joints[source_index].rest_local_scale;
            let target_scale = target.spec.joints[target_index].rest_local_scale;
            if (source_scale - target_scale).abs() > 1e-5 {
                return Err(format!(
                    "rest scale mismatch for '{source_name}' -> '{target_name}'"
                ));
            }
        }
        let root_target = self
            .joints
            .get(&self.root_source)
            .ok_or("retarget root must also appear in 'joints'")?;
        let source_root = source
            .joint_index_by_name
            .get(&self.root_source)
            .ok_or("unknown retarget root source joint")?;
        let target_root = target
            .joint_index_by_name
            .get(root_target)
            .ok_or("unknown retarget root target joint")?;
        if source.spec.joints[*source_root].parent.is_some()
            || target.spec.joints[*target_root].parent.is_some()
        {
            return Err("retarget root joints must both be hierarchy roots".into());
        }
        if !self.root_motion_scale.is_finite() || !(0.0..=16.0).contains(&self.root_motion_scale) {
            return Err("root_motion_scale must be finite and in 0..=16".into());
        }
        if !self.ground_z.is_finite() {
            return Err("ground_z must be finite".into());
        }
        if !self.contact_tolerance_u.is_finite()
            || !(0.0..=1_000_000.0).contains(&self.contact_tolerance_u)
        {
            return Err("contact_tolerance_u must be finite and in 0..=1000000".into());
        }
        if self.feet.len() > target.spec.joints.len() {
            return Err("too many retarget feet".into());
        }
        let mut seen_feet = BTreeSet::new();
        for foot in &self.feet {
            if !target.joint_index_by_name.contains_key(foot) {
                return Err(format!("unknown target foot joint '{foot}'"));
            }
            if !seen_feet.insert(foot) {
                return Err(format!("duplicate target foot joint '{foot}'"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct FootReport {
    pub joint_name: String,
    pub sample_count: u32,
    pub contact_frames: u32,
    pub below_ground_frames: u32,
    pub min_clearance_u: f32,
    pub max_contact_speed_u_per_sec: f32,
}

#[derive(Clone, Debug)]
pub struct ClipRetargetReport {
    pub clip_name: String,
    pub feet: Vec<FootReport>,
}

#[derive(Clone, Debug)]
pub struct RetargetReport {
    pub source_fixture: String,
    pub target_fixture: String,
    pub mapped_joint_count: usize,
    pub root_motion_scale: f32,
    pub ground_z: f32,
    pub contact_tolerance_u: f32,
    pub clips: Vec<ClipRetargetReport>,
}

impl RetargetReport {
    pub fn to_json_string(&self) -> String {
        let clips = self
            .clips
            .iter()
            .map(|clip| {
                let feet = clip
                    .feet
                    .iter()
                    .map(|foot| {
                        format!(
                            concat!(
                                "{{\"joint\":{},\"sample_count\":{},\"contact_frames\":{},",
                                "\"below_ground_frames\":{},\"min_clearance_u\":{:.6},",
                                "\"max_contact_speed_u_per_sec\":{:.6}}}"
                            ),
                            json_escape(&foot.joint_name),
                            foot.sample_count,
                            foot.contact_frames,
                            foot.below_ground_frames,
                            foot.min_clearance_u,
                            foot.max_contact_speed_u_per_sec
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                format!(
                    "{{\"clip\":{},\"feet\":[{}]}}",
                    json_escape(&clip.clip_name),
                    feet
                )
            })
            .collect::<Vec<_>>()
            .join(",\n");
        format!(
            concat!(
                "{{\n",
                "  \"schema\": \"armature.retarget.v0.1\",\n",
                "  \"source_fixture\": {},\n",
                "  \"target_fixture\": {},\n",
                "  \"mapped_joint_count\": {},\n",
                "  \"root_motion_scale\": {:.6},\n",
                "  \"ground_z\": {:.6},\n",
                "  \"contact_tolerance_u\": {:.6},\n",
                "  \"clips\": [\n{}\n  ]\n}}\n"
            ),
            json_escape(&self.source_fixture),
            json_escape(&self.target_fixture),
            self.mapped_joint_count,
            self.root_motion_scale,
            self.ground_z,
            self.contact_tolerance_u,
            clips
        )
    }
}

#[derive(Clone, Debug)]
pub struct Retargeted {
    pub animations: AnimationSet,
    pub report: RetargetReport,
}

struct FootAccumulator {
    joint_name: String,
    joint_index: usize,
    previous: Option<(Vec3, bool)>,
    first: Option<(Vec3, bool)>,
    contact_frames: u32,
    below_ground_frames: u32,
    min_clearance_u: f32,
    max_contact_speed_u_per_sec: f32,
}

pub fn retarget_animations(
    source: &ValidatedRig,
    animations: &AnimationSet,
    target: &ValidatedRig,
    map: &RetargetMap,
    limits: RigLimits,
) -> Result<Retargeted, String> {
    map.validate(source, target)?;
    animations.validate(source, limits)?;
    let source_root = *source
        .joint_index_by_name
        .get(&map.root_source)
        .ok_or("unknown retarget root source joint")?;
    let mut clips = Vec::with_capacity(animations.clips.len());
    for clip in &animations.clips {
        let mut channels = Vec::with_capacity(clip.channels.len());
        for channel in &clip.channels {
            let target_name = map.joints.get(&channel.joint_name).ok_or_else(|| {
                format!(
                    "clip '{}' has unmapped source channel '{}'",
                    clip.name, channel.joint_name
                )
            })?;
            let target_index = *target
                .joint_index_by_name
                .get(target_name)
                .ok_or_else(|| format!("unknown target joint '{target_name}'"))?;
            let source_joint = &source.spec.joints[channel.joint_index];
            let target_joint = &target.spec.joints[target_index];
            let translations = match &channel.translations {
                Some(values) => {
                    let scale = if channel.joint_index == source_root {
                        map.root_motion_scale
                    } else {
                        1.0
                    };
                    let source_rest = source_joint.rest_local_translation;
                    let target_rest = target_joint.rest_local_translation;
                    Some(
                        values
                            .iter()
                            .map(|value| {
                                [
                                    target_rest[0] + (value[0] - source_rest[0]) * scale,
                                    target_rest[1] + (value[1] - source_rest[1]) * scale,
                                    target_rest[2] + (value[2] - source_rest[2]) * scale,
                                ]
                            })
                            .collect(),
                    )
                }
                None => None,
            };
            let rotations = match &channel.rotations {
                Some(values) => {
                    let source_rest = source_joint.rest_local_rotation;
                    let target_rest = target_joint.rest_local_rotation;
                    let mut converted = Vec::with_capacity(values.len());
                    for &value in values {
                        let delta = quat_mul(value, quat_conjugate(source_rest));
                        converted.push(quat_normalize_checked(quat_mul(delta, target_rest))?);
                    }
                    enforce_quat_track_sign_continuity(&mut converted);
                    Some(converted)
                }
                None => None,
            };
            channels.push(JointChannel {
                joint_index: target_index,
                joint_name: target_name.clone(),
                times_sec: channel.times_sec.clone(),
                translations,
                rotations,
            });
        }
        clips.push(ClipDef {
            name: clip.name.clone(),
            fps: clip.fps,
            sample_count: clip.sample_count,
            looping: clip.looping,
            channels,
            events: clip.events.clone(),
        });
    }
    let retargeted = AnimationSet {
        schema: ANIMATION_SCHEMA_V01.to_string(),
        fixture_name: target.spec.fixture_name.clone(),
        rig_fingerprint: target.rig_fingerprint.clone(),
        clips,
    };
    retargeted.validate(target, limits)?;
    let report = build_report(source, target, &retargeted, map)?;
    Ok(Retargeted {
        animations: retargeted,
        report,
    })
}

fn build_report(
    source: &ValidatedRig,
    target: &ValidatedRig,
    animations: &AnimationSet,
    map: &RetargetMap,
) -> Result<RetargetReport, String> {
    let mut clip_reports = Vec::with_capacity(animations.clips.len());
    for clip in &animations.clips {
        let mut accumulators = map
            .feet
            .iter()
            .map(|name| {
                Ok(FootAccumulator {
                    joint_name: name.clone(),
                    joint_index: *target
                        .joint_index_by_name
                        .get(name)
                        .ok_or_else(|| format!("unknown target foot joint '{name}'"))?,
                    previous: None,
                    first: None,
                    contact_frames: 0,
                    below_ground_frames: 0,
                    min_clearance_u: f32::INFINITY,
                    max_contact_speed_u_per_sec: 0.0,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        for frame in 0..clip.sample_count {
            let pose = clip.sample_at_frame(target, frame)?;
            for foot in &mut accumulators {
                let position = pose.world_pose[foot.joint_index].translation();
                let clearance = position[2] - map.ground_z;
                let contact = clearance <= map.contact_tolerance_u;
                foot.min_clearance_u = foot.min_clearance_u.min(clearance);
                if contact {
                    foot.contact_frames += 1;
                }
                if clearance < 0.0 {
                    foot.below_ground_frames += 1;
                }
                if let Some((previous_position, previous_contact)) = foot.previous {
                    if previous_contact && contact {
                        let speed = dist3(previous_position, position) * clip.fps as f32;
                        foot.max_contact_speed_u_per_sec =
                            foot.max_contact_speed_u_per_sec.max(speed);
                    }
                } else {
                    foot.first = Some((position, contact));
                }
                foot.previous = Some((position, contact));
            }
        }
        if clip.looping {
            for foot in &mut accumulators {
                if let (
                    Some((first_position, first_contact)),
                    Some((last_position, last_contact)),
                ) = (foot.first, foot.previous)
                {
                    if first_contact && last_contact {
                        let speed = dist3(last_position, first_position) * clip.fps as f32;
                        foot.max_contact_speed_u_per_sec =
                            foot.max_contact_speed_u_per_sec.max(speed);
                    }
                }
            }
        }
        clip_reports.push(ClipRetargetReport {
            clip_name: clip.name.clone(),
            feet: accumulators
                .into_iter()
                .map(|foot| FootReport {
                    joint_name: foot.joint_name,
                    sample_count: clip.sample_count,
                    contact_frames: foot.contact_frames,
                    below_ground_frames: foot.below_ground_frames,
                    min_clearance_u: foot.min_clearance_u,
                    max_contact_speed_u_per_sec: foot.max_contact_speed_u_per_sec,
                })
                .collect(),
        });
    }
    Ok(RetargetReport {
        source_fixture: source.spec.fixture_name.clone(),
        target_fixture: target.spec.fixture_name.clone(),
        mapped_joint_count: map.joints.len(),
        root_motion_scale: map.root_motion_scale,
        ground_z: map.ground_z,
        contact_tolerance_u: map.contact_tolerance_u,
        clips: clip_reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{quat_from_axis_angle, quat_identity, Quat, ScalePolicy};
    use crate::rig::{JointDef, RigSpec, RIG_SCHEMA_V01};

    fn joint(name: &str, parent: Option<usize>, translation: Vec3, rotation: Quat) -> JointDef {
        JointDef {
            name: name.to_string(),
            parent,
            rest_local_translation: translation,
            rest_local_rotation: rotation,
            rest_local_scale: 1.0,
            limits_deg: None,
            pivot_source: "test".to_string(),
        }
    }

    fn synthetic_rig(target: bool) -> ValidatedRig {
        let rotation = if target {
            quat_from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap()
        } else {
            quat_identity()
        };
        let mut joints = vec![
            joint(
                if target { "master_root" } else { "root" },
                None,
                if target {
                    [10.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 0.0]
                },
                quat_identity(),
            ),
            joint(
                if target { "wrist" } else { "hand" },
                Some(0),
                if target {
                    [0.0, 0.0, 3.0]
                } else {
                    [0.0, 0.0, 2.0]
                },
                rotation,
            ),
        ];
        if target {
            joints.push(joint("ankle", Some(0), [0.0, 0.0, 1.0], quat_identity()));
        }
        RigSpec {
            schema: RIG_SCHEMA_V01.to_string(),
            fixture_name: if target { "target" } else { "source" }.to_string(),
            scale_policy: ScalePolicy::UnitOnly,
            mesh_node_origin: [0.0, 0.0, 0.0],
            surface_topology_fingerprint: "test_surface".to_string(),
            connectivity_fingerprint: "test_connectivity".to_string(),
            joints,
            sockets: Vec::new(),
            part_joint_overrides: BTreeMap::new(),
            allowed_overlap_pairs: Vec::new(),
        }
        .validate(RigLimits::default())
        .unwrap()
    }

    fn source_animations(source: &ValidatedRig) -> AnimationSet {
        let rest = source.spec.joints[1].rest_local_rotation;
        let delta = quat_from_axis_angle([1.0, 0.0, 0.0], 0.5).unwrap();
        let moved = quat_normalize_checked(quat_mul(delta, rest)).unwrap();
        let animations = AnimationSet {
            schema: ANIMATION_SCHEMA_V01.to_string(),
            fixture_name: "source".to_string(),
            rig_fingerprint: source.rig_fingerprint.clone(),
            clips: vec![ClipDef {
                name: "WALK".to_string(),
                fps: 1,
                sample_count: 2,
                looping: false,
                channels: vec![
                    JointChannel {
                        joint_index: 0,
                        joint_name: "root".to_string(),
                        times_sec: vec![0.0, 1.0],
                        translations: Some(vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                        rotations: None,
                    },
                    JointChannel {
                        joint_index: 1,
                        joint_name: "hand".to_string(),
                        times_sec: vec![0.0, 1.0],
                        translations: Some(vec![[0.0, 0.0, 2.0], [0.0, 1.0, 2.0]]),
                        rotations: Some(vec![rest, moved]),
                    },
                ],
                events: Vec::new(),
            }],
        };
        animations.validate(source, RigLimits::default()).unwrap();
        animations
    }

    fn assert_quat_close(actual: Quat, expected: Quat) {
        let dot = actual[0] * expected[0]
            + actual[1] * expected[1]
            + actual[2] * expected[2]
            + actual[3] * expected[3];
        assert!((dot.abs() - 1.0).abs() < 1e-5, "{actual:?} != {expected:?}");
    }

    #[test]
    fn retargets_rest_relative_rotations_root_scale_and_foot_metrics() {
        let source = synthetic_rig(false);
        let target = synthetic_rig(true);
        let animations = source_animations(&source);
        let map = RetargetMap::from_json_str(
            r#"{
                "schema":"armature.retarget.v0.1",
                "joints":{"root":"master_root","hand":"wrist"},
                "root":"root",
                "root_motion_scale":0.5,
                "feet":["ankle"],
                "ground_z":1.0,
                "contact_tolerance_u":0.1
            }"#,
            &source,
            &target,
        )
        .unwrap();
        let result =
            retarget_animations(&source, &animations, &target, &map, RigLimits::default()).unwrap();
        let clip = &result.animations.clips[0];
        assert_eq!(
            clip.channels[0].translations.as_ref().unwrap(),
            &vec![[10.0, 0.0, 0.0], [11.0, 0.0, 0.0]]
        );
        assert_eq!(
            clip.channels[1].translations.as_ref().unwrap(),
            &vec![[0.0, 0.0, 3.0], [0.0, 1.0, 3.0]]
        );
        let target_rest = target.spec.joints[1].rest_local_rotation;
        let delta = quat_from_axis_angle([1.0, 0.0, 0.0], 0.5).unwrap();
        let expected = quat_normalize_checked(quat_mul(delta, target_rest)).unwrap();
        let rotations = clip.channels[1].rotations.as_ref().unwrap();
        assert_quat_close(rotations[0], target_rest);
        assert_quat_close(rotations[1], expected);

        let foot = &result.report.clips[0].feet[0];
        assert_eq!(foot.joint_name, "ankle");
        assert_eq!(foot.contact_frames, 2);
        assert_eq!(foot.below_ground_frames, 0);
        assert!((foot.min_clearance_u - 0.0).abs() < 1e-5);
        assert!((foot.max_contact_speed_u_per_sec - 1.0).abs() < 1e-5);
        let report_json = result.report.to_json_string();
        assert!(report_json.contains("armature.retarget.v0.1"));
        assert!(report_json.contains("\"ankle\""));
        let encoded = result
            .animations
            .to_json_string(&target, RigLimits::default())
            .unwrap();
        AnimationSet::from_json_str(&encoded, &target, RigLimits::default()).unwrap();
    }

    #[test]
    fn rejects_ambiguous_maps_and_unmapped_channels() {
        let source = synthetic_rig(false);
        let target = synthetic_rig(true);
        let animations = source_animations(&source);
        let duplicate = RetargetMap::from_json_str(
            r#"{"schema":"armature.retarget.v0.1","joints":{"root":"master_root","hand":"master_root"},"root":"root"}"#,
            &source,
            &target,
        );
        assert!(duplicate.is_err());
        let bad_scale = RetargetMap::from_json_str(
            r#"{"schema":"armature.retarget.v0.1","joints":{"root":"master_root"},"root":"root","root_motion_scale":-1}"#,
            &source,
            &target,
        );
        assert!(bad_scale.is_err());
        let missing = RetargetMap::from_json_str(
            r#"{"schema":"armature.retarget.v0.1","joints":{"root":"master_root"},"root":"root"}"#,
            &source,
            &target,
        )
        .unwrap();
        assert!(retarget_animations(
            &source,
            &animations,
            &target,
            &missing,
            RigLimits::default()
        )
        .is_err());
        let bad_foot = RetargetMap::from_json_str(
            r#"{"schema":"armature.retarget.v0.1","joints":{"root":"master_root","hand":"wrist"},"root":"root","feet":["missing"]}"#,
            &source,
            &target,
        );
        assert!(bad_foot.is_err());
    }
}
