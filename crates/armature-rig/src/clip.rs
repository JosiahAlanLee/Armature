//! Versioned procedural animation clip contract & evaluator (`armature.animation.v0.1`, `W5-A3`).
//!
//! Frame/time indexing convention:
//! - `sample_count = N` samples at `t_i = i / fps` seconds for `i = 0..N-1`.
//! - Non-looping clips: `duration_sec = (N - 1) / fps`; `t < 0` clamps to `0.0`, `t > duration_sec` clamps to `duration_sec`.
//! - Looping clips: periodic period `period_sec = N / fps`, wrapping `t.rem_euclid(period_sec)` so `t = N / fps`
//!   evaluates cleanly back to frame `0` (interpolating `[N - 1, N]` from sample `N - 1` to sample `0`)
//!   without silently appending a duplicate `(N + 1)`-th gameplay frame.

use crate::math::{finite_vec3, quat_require_unit, quat_slerp_shortest, Mat4, Quat};
use crate::rig::{fmt_f32_arr, json_escape, valid_identifier, RigLimits, ValidatedRig};
use armature_core::Vec3;
use armature_surface::json::{parse_json_bounded, JsonValue};
use std::collections::BTreeSet;

pub const ANIMATION_SCHEMA_V01: &str = "armature.animation.v0.1";

#[derive(Clone, Debug, PartialEq)]
pub struct ClipEvent {
    pub frame: u32,
    pub time_sec: f32,
    pub name: String,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointChannel {
    pub joint_index: usize,
    pub joint_name: String,
    pub times_sec: Vec<f32>,
    pub translations: Option<Vec<Vec3>>,
    pub rotations: Option<Vec<Quat>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClipDef {
    pub name: String,
    pub fps: u32,
    pub sample_count: u32,
    pub looping: bool,
    pub channels: Vec<JointChannel>,
    pub events: Vec<ClipEvent>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimationSet {
    pub schema: String,
    pub fixture_name: String,
    pub rig_fingerprint: String,
    pub clips: Vec<ClipDef>,
}

#[derive(Clone, Debug)]
pub struct SampledPose {
    pub clip_name: String,
    pub requested_time_sec: f32,
    pub effective_time_sec: f32,
    pub local_translations: Vec<Vec3>,
    pub local_rotations: Vec<Quat>,
    pub world_pose: Vec<Mat4>,
    pub skin_matrices: Vec<Mat4>,
}

impl ClipDef {
    /// Non-looping endpoint `(N - 1) / fps` vs looping period `N / fps` in seconds.
    pub fn duration_sec(&self) -> f32 {
        if self.fps == 0 || self.sample_count == 0 {
            return 0.0;
        }
        if self.looping {
            (self.sample_count as f32) / (self.fps as f32)
        } else {
            ((self.sample_count - 1) as f32) / (self.fps as f32)
        }
    }

    pub fn validate(&self, rig: &ValidatedRig, limits: RigLimits) -> Result<(), String> {
        if !valid_identifier(&self.name) {
            return Err(format!("invalid clip identifier '{}'", self.name));
        }
        if self.fps == 0 || self.fps > 1000 {
            return Err(format!("clip '{}': invalid fps {}", self.name, self.fps));
        }
        let n = self.sample_count as usize;
        if n < 2 || n > limits.max_frames_per_clip {
            return Err(format!(
                "clip '{}': sample_count {} outside 2..={}",
                self.name, n, limits.max_frames_per_clip
            ));
        }
        let period = self.duration_sec();
        let mut seen_joints = BTreeSet::new();
        for ch in &self.channels {
            if ch.joint_index >= rig.spec.joints.len()
                || rig.spec.joints[ch.joint_index].name != ch.joint_name
            {
                return Err(format!(
                    "clip '{}' channel joint mismatch ({}, '{}')",
                    self.name, ch.joint_index, ch.joint_name
                ));
            }
            if !seen_joints.insert(ch.joint_index) {
                return Err(format!(
                    "clip '{}' has duplicate channel for joint '{}'",
                    self.name, ch.joint_name
                ));
            }
            if ch.times_sec.len() < 2 || ch.times_sec.len() > limits.max_frames_per_clip {
                return Err(format!(
                    "clip '{}' joint '{}' key count {} invalid",
                    self.name,
                    ch.joint_name,
                    ch.times_sec.len()
                ));
            }
            for (i, &t) in ch.times_sec.iter().enumerate() {
                if !t.is_finite() || t < 0.0 {
                    return Err(format!(
                        "clip '{}' joint '{}' has invalid key time {t}",
                        self.name, ch.joint_name
                    ));
                }
                if i > 0 && t <= ch.times_sec[i - 1] {
                    return Err(format!(
                        "clip '{}' joint '{}' has non-increasing key times ({} <= {})",
                        self.name,
                        ch.joint_name,
                        t,
                        ch.times_sec[i - 1]
                    ));
                }
                if self.looping && t >= period - 1e-6 {
                    return Err(format!(
                        "looping clip '{}' joint '{}' emits sample at/beyond periodic endpoint {period:.6}s (must have N samples in [0, N/fps))",
                        self.name, ch.joint_name
                    ));
                }
            }
            if ch.translations.is_none() && ch.rotations.is_none() {
                return Err(format!(
                    "clip '{}' joint '{}' channel has neither translations nor rotations",
                    self.name, ch.joint_name
                ));
            }
            if let Some(ref tr) = ch.translations {
                if tr.len() != ch.times_sec.len() || !tr.iter().all(|&v| finite_vec3(v)) {
                    return Err(format!(
                        "clip '{}' joint '{}' translation track length/finiteness error",
                        self.name, ch.joint_name
                    ));
                }
            }
            if let Some(ref rot) = ch.rotations {
                if rot.len() != ch.times_sec.len() {
                    return Err(format!(
                        "clip '{}' joint '{}' rotation track length mismatch",
                        self.name, ch.joint_name
                    ));
                }
                for &q in rot {
                    quat_require_unit(q).map_err(|e| {
                        format!("clip '{}' joint '{}': {e}", self.name, ch.joint_name)
                    })?;
                }
            }
        }

        let mut seen_events = BTreeSet::new();
        for ev in &self.events {
            if !valid_identifier(&ev.name) || !seen_events.insert((ev.frame, ev.name.as_str())) {
                return Err(format!(
                    "clip '{}' has invalid or duplicate event '{}'",
                    self.name, ev.name
                ));
            }
            if ev.frame >= self.sample_count {
                return Err(format!(
                    "clip '{}' event '{}' frame {} >= sample_count {}",
                    self.name, ev.name, ev.frame, self.sample_count
                ));
            }
            let expected_t = (ev.frame as f32) / (self.fps as f32);
            if !ev.time_sec.is_finite() || (ev.time_sec - expected_t).abs() > 1e-4 {
                return Err(format!(
                    "clip '{}' event '{}' time_sec {} != frame/fps ({expected_t})",
                    self.name, ev.name, ev.time_sec
                ));
            }
        }
        Ok(())
    }

    pub fn sample_at_time(
        &self,
        rig: &ValidatedRig,
        requested_time_sec: f32,
    ) -> Result<SampledPose, String> {
        if !requested_time_sec.is_finite() {
            return Err("non-finite sample time".into());
        }
        let dur = self.duration_sec();
        let t_eff = if self.looping {
            if dur <= 1e-8 {
                0.0
            } else {
                requested_time_sec.rem_euclid(dur)
            }
        } else {
            requested_time_sec.clamp(0.0, dur)
        };

        let mut local_translations: Vec<Vec3> = rig
            .spec
            .joints
            .iter()
            .map(|j| j.rest_local_translation)
            .collect();
        let mut local_rotations: Vec<Quat> = rig
            .spec
            .joints
            .iter()
            .map(|j| j.rest_local_rotation)
            .collect();

        for ch in &self.channels {
            let times = &ch.times_sec;
            let k_len = times.len();
            let (i0, i1, alpha) = if t_eff <= times[0] {
                (0, 0, 0.0f32)
            } else if t_eff >= times[k_len - 1] {
                if self.looping {
                    // Wrap smoothly across [t_{N-1}, period] -> sample 0!
                    let t_last = times[k_len - 1];
                    let span = (dur - t_last).max(1e-6);
                    (k_len - 1, 0, ((t_eff - t_last) / span).clamp(0.0, 1.0))
                } else {
                    (k_len - 1, k_len - 1, 0.0f32)
                }
            } else {
                let mut seg = 0usize;
                for i in 0..(k_len - 1) {
                    if t_eff >= times[i] && t_eff <= times[i + 1] {
                        seg = i;
                        break;
                    }
                }
                let span = (times[seg + 1] - times[seg]).max(1e-8);
                let a = ((t_eff - times[seg]) / span).clamp(0.0, 1.0);
                (seg, seg + 1, a)
            };

            if let Some(ref tr) = ch.translations {
                let a = tr[i0];
                let b = tr[i1];
                local_translations[ch.joint_index] = [
                    a[0] + (b[0] - a[0]) * alpha,
                    a[1] + (b[1] - a[1]) * alpha,
                    a[2] + (b[2] - a[2]) * alpha,
                ];
            }
            if let Some(ref rot) = ch.rotations {
                local_rotations[ch.joint_index] = quat_slerp_shortest(rot[i0], rot[i1], alpha)?;
            }
        }

        let (world_pose, skin_matrices) =
            rig.evaluate_pose(&local_translations, &local_rotations)?;
        Ok(SampledPose {
            clip_name: self.name.clone(),
            requested_time_sec,
            effective_time_sec: t_eff,
            local_translations,
            local_rotations,
            world_pose,
            skin_matrices,
        })
    }

    pub fn sample_at_frame(&self, rig: &ValidatedRig, frame: u32) -> Result<SampledPose, String> {
        let t = (frame as f32) / (self.fps as f32);
        self.sample_at_time(rig, t)
    }
}

/// Enforce sign continuity along a quaternion track (`dot(q[i-1], q[i]) >= 0`) before serialization/export
/// so external linear/NLERP samplers (including glTF 2.0 `LINEAR` and UZDoom IQM `InterpolateQuat`) never
/// cross antipodal signs (`W5-A3`).
pub fn enforce_quat_track_sign_continuity(track: &mut [Quat]) {
    for i in 1..track.len() {
        let prev = track[i - 1];
        let cur = track[i];
        let d = prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2] + prev[3] * cur[3];
        if d < 0.0 {
            track[i] = [-cur[0], -cur[1], -cur[2], -cur[3]];
        }
    }
}

impl AnimationSet {
    pub fn validate(&self, rig: &ValidatedRig, limits: RigLimits) -> Result<(), String> {
        if self.schema != ANIMATION_SCHEMA_V01 {
            return Err(format!(
                "unsupported animation schema '{}': expected '{ANIMATION_SCHEMA_V01}'",
                self.schema
            ));
        }
        if self.rig_fingerprint != rig.rig_fingerprint {
            return Err("stale animation set: rig_fingerprint mismatch".into());
        }
        if self.clips.is_empty() || self.clips.len() > limits.max_clips {
            return Err(format!(
                "clip count {} outside 1..={}",
                self.clips.len(),
                limits.max_clips
            ));
        }
        let mut names = BTreeSet::new();
        for c in &self.clips {
            if !names.insert(c.name.as_str()) {
                return Err(format!("duplicate clip name '{}'", c.name));
            }
            c.validate(rig, limits)?;
        }
        Ok(())
    }

    pub fn find_clip(&self, name: &str) -> Result<&ClipDef, String> {
        self.clips
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| format!("unknown clip '{name}'"))
    }

    pub fn to_json_string(&self, rig: &ValidatedRig, limits: RigLimits) -> Result<String, String> {
        self.validate(rig, limits)?;
        let clips_json: Vec<String> = self
            .clips
            .iter()
            .map(|c| {
                let ch_json: Vec<String> = c
                    .channels
                    .iter()
                    .map(|ch| {
                        let t_s: Vec<String> =
                            ch.times_sec.iter().map(|t| format!("{t:.6}")).collect();
                        let tr_s = match &ch.translations {
                            Some(v) => {
                                let items: Vec<String> = v.iter().map(|&p| fmt_f32_arr(p)).collect();
                                format!("[{}]", items.join(","))
                            }
                            None => "null".into(),
                        };
                        let rot_s = match &ch.rotations {
                            Some(v) => {
                                let items: Vec<String> = v.iter().map(|&q| fmt_f32_arr(q)).collect();
                                format!("[{}]", items.join(","))
                            }
                            None => "null".into(),
                        };
                        format!(
                            r#"        {{"joint_index":{},"joint":{},"interpolation":"LINEAR_SHORTEST_ARC","times_sec":[{}],"translations":{tr_s},"rotations":{rot_s}}}"#,
                            ch.joint_index,
                            json_escape(&ch.joint_name),
                            t_s.join(",")
                        )
                    })
                    .collect();

                let ev_json: Vec<String> = c
                    .events
                    .iter()
                    .map(|ev| {
                        format!(
                            r#"{{"frame":{},"time_sec":{:.6},"name":{},"note":{}}}"#,
                            ev.frame,
                            ev.time_sec,
                            json_escape(&ev.name),
                            json_escape(&ev.note)
                        )
                    })
                    .collect();

                format!(
                    concat!(
                        "    {{\n",
                        r#"      "name": {name},"#,
                        "\n",
                        r#"      "fps": {fps},"#,
                        "\n",
                        r#"      "sample_count": {sc},"#,
                        "\n",
                        r#"      "duration_sec": {dur:.6},"#,
                        "\n",
                        r#"      "looping": {lp},"#,
                        "\n",
                        r#"      "events": [{evs}],"#,
                        "\n",
                        r#"      "channels": ["#,
                        "\n{chs}\n      ]\n    }}"
                    ),
                    name = json_escape(&c.name),
                    fps = c.fps,
                    sc = c.sample_count,
                    dur = c.duration_sec(),
                    lp = c.looping,
                    evs = ev_json.join(","),
                    chs = ch_json.join(",\n"),
                )
            })
            .collect();

        Ok(format!(
            concat!(
                "{{\n",
                r#"  "schema": "armature.animation.v0.1","#,
                "\n",
                r#"  "fixture": {fixture},"#,
                "\n",
                r#"  "rig_fingerprint": {rfp},"#,
                "\n",
                r#"  "indexing_convention": "N samples at i/fps (i=0..N-1); non-loop end = (N-1)/fps; loop period = N/fps wrapping to frame 0 without duplicate (N+1)th sample; events zero-based","#,
                "\n",
                r#"  "clips": ["#,
                "\n{clips}\n  ]\n}}\n"
            ),
            fixture = json_escape(&self.fixture_name),
            rfp = json_escape(&self.rig_fingerprint),
            clips = clips_json.join(",\n"),
        ))
    }

    pub fn from_json_str(src: &str, rig: &ValidatedRig, limits: RigLimits) -> Result<Self, String> {
        let root = parse_json_bounded(src)?;
        let schema = root.req_str("schema")?.to_string();
        if schema != ANIMATION_SCHEMA_V01 {
            return Err(format!(
                "unsupported animation schema '{schema}': expected '{ANIMATION_SCHEMA_V01}'"
            ));
        }
        let fixture_name = root.req_str("fixture")?.to_string();
        let rig_fingerprint = root.req_str("rig_fingerprint")?.to_string();
        let clips_arr = root
            .as_obj()?
            .get("clips")
            .ok_or("missing 'clips'")?
            .as_arr()?;
        if clips_arr.len() > limits.max_clips {
            return Err("animation JSON exceeds max_clips".into());
        }

        let mut clips = Vec::with_capacity(clips_arr.len());
        for cv in clips_arr {
            let cobj = cv.as_obj()?;
            let name = cv.req_str("name")?.to_string();
            let fps = cv.req_u32("fps")?;
            let sample_count = cv.req_u32("sample_count")?;
            if sample_count as usize > limits.max_frames_per_clip {
                return Err("clip exceeds max_frames_per_clip".into());
            }
            let looping = cobj.get("looping").ok_or("missing looping")?.as_bool()?;

            let mut events = Vec::new();
            if let Some(ev_arr) = cobj.get("events") {
                for ev in ev_arr.as_arr()? {
                    events.push(ClipEvent {
                        frame: ev.req_u32("frame")?,
                        time_sec: ev.req_f64("time_sec")? as f32,
                        name: ev.req_str("name")?.to_string(),
                        note: ev.req_str("note")?.to_string(),
                    });
                }
            }

            let ch_arr = cobj.get("channels").ok_or("missing channels")?.as_arr()?;
            let mut channels = Vec::with_capacity(ch_arr.len());
            for chv in ch_arr {
                let chobj = chv.as_obj()?;
                let joint_index = chv.req_u32("joint_index")? as usize;
                let joint_name = chv.req_str("joint")?.to_string();
                let t_arr = chobj
                    .get("times_sec")
                    .ok_or("missing times_sec")?
                    .as_arr()?;
                if t_arr.len() > limits.max_frames_per_clip {
                    return Err("channel times_sec exceeds max_frames_per_clip".into());
                }
                let times_sec: Result<Vec<f32>, String> =
                    t_arr.iter().map(|v| Ok(v.as_f64()? as f32)).collect();
                let times_sec = times_sec?;

                let translations = match chobj.get("translations") {
                    Some(JsonValue::Null) | None => None,
                    Some(tv) => {
                        let a = tv.as_arr()?;
                        let mut out = Vec::with_capacity(a.len());
                        for item in a {
                            let p = item.as_arr()?;
                            if p.len() != 3 {
                                return Err("translation key must have 3 floats".into());
                            }
                            out.push([
                                p[0].as_f64()? as f32,
                                p[1].as_f64()? as f32,
                                p[2].as_f64()? as f32,
                            ]);
                        }
                        Some(out)
                    }
                };
                let rotations = match chobj.get("rotations") {
                    Some(JsonValue::Null) | None => None,
                    Some(rv) => {
                        let a = rv.as_arr()?;
                        let mut out = Vec::with_capacity(a.len());
                        for item in a {
                            let q = item.as_arr()?;
                            if q.len() != 4 {
                                return Err("rotation key must have 4 floats".into());
                            }
                            out.push([
                                q[0].as_f64()? as f32,
                                q[1].as_f64()? as f32,
                                q[2].as_f64()? as f32,
                                q[3].as_f64()? as f32,
                            ]);
                        }
                        Some(out)
                    }
                };
                channels.push(JointChannel {
                    joint_index,
                    joint_name,
                    times_sec,
                    translations,
                    rotations,
                });
            }

            clips.push(ClipDef {
                name,
                fps,
                sample_count,
                looping,
                channels,
                events,
            });
        }

        let set = Self {
            schema,
            fixture_name,
            rig_fingerprint,
            clips,
        };
        set.validate(rig, limits)?;
        Ok(set)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::build_djinn_upper_body_rig;

    #[test]
    fn nonloop_clamp_negative_time_event_bounds_and_invalid_key_times() {
        let limits = RigLimits::default();
        let (_, _, vrig, _, anims) = build_djinn_upper_body_rig("helmet", limits).unwrap();
        let look = anims.find_clip("LOOK_LEFT").unwrap();
        let p_neg = look.sample_at_time(&vrig, -3.0).unwrap();
        let p_zero = look.sample_at_time(&vrig, 0.0).unwrap();
        let p_far = look.sample_at_time(&vrig, 99.0).unwrap();
        let p_end = look.sample_at_frame(&vrig, 23).unwrap();
        assert!(p_neg.world_pose[4].max_abs_diff(&p_zero.world_pose[4]) < 1e-6);
        assert!(p_far.world_pose[4].max_abs_diff(&p_end.world_pose[4]) < 1e-6);

        let cast = anims.find_clip("CAST_PREP").unwrap();
        assert_eq!(cast.events.len(), 1);
        assert_eq!(cast.events[0].frame, 32);
        assert!((cast.events[0].time_sec - 32.0 / 24.0).abs() < 1e-5);

        // Reject out-of-range event frame and non-increasing key times:
        let mut bad_ev = cast.clone();
        bad_ev.events[0].frame = 48;
        assert!(bad_ev.validate(&vrig, limits).is_err());

        let mut bad_time = look.clone();
        bad_time.channels[0].times_sec[3] = bad_time.channels[0].times_sec[2];
        assert!(bad_time.validate(&vrig, limits).is_err());
    }

    #[test]
    fn animation_json_roundtrip_and_limit_ceiling_rejection() {
        let limits = RigLimits::default();
        let (_, _, vrig, _, anims) = build_djinn_upper_body_rig("helmet_cuirass", limits).unwrap();
        let j1 = anims.to_json_string(&vrig, limits).unwrap();
        let parsed = AnimationSet::from_json_str(&j1, &vrig, limits).unwrap();
        let j2 = parsed.to_json_string(&vrig, limits).unwrap();
        assert_eq!(j1, j2);

        let tiny = RigLimits {
            max_clips: 2,
            ..limits
        };
        assert!(anims.validate(&vrig, tiny).is_err());
    }
}
