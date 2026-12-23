//! Wave 5 procedural rigging, rigid/weighted skinning, 24-fps clip evaluation,
//! dual-BVH 3D triangle clearance, and posed CPU preview pipeline (`armature.rig.v0.1`).

pub mod clip;
pub mod collision;
pub mod fixtures;
pub mod math;
pub mod pose;
pub mod retarget;
pub mod rig;
pub mod skin;

pub use clip::{
    enforce_quat_track_sign_continuity, AnimationSet, ClipDef, ClipEvent, JointChannel,
    SampledPose, ANIMATION_SCHEMA_V01,
};
pub use collision::{
    aabb_dist_sq, bvh_min_distance, closest_point_on_triangle, triangle_triangle_distance,
    PairDistanceResult, TriBvh, MOTION_SCHEMA_V01,
};
pub use fixtures::{
    build_deformable_limb_bundle, build_djinn_upper_body_rig, build_rig_fixture,
    dorsal_lame_compensation_deg,
};
pub use math::{
    dist3, pos_from_glb, pos_to_glb, quat_conjugate, quat_from_axis_angle, quat_identity, quat_mul,
    quat_normalize_checked, quat_rotate_vec3, quat_slerp_shortest, quat_to_glb, Mat4, Quat,
    ScalePolicy,
};
pub use pose::{
    audit_motion_and_write_bundle, clamp_screen_bbox_signed, evaluate_posed_scene,
    render_lit_clay_rgb8, render_posed_atlas_view, transform_surface_for_pose,
    union_six_view_cameras, write_pose_bundle, MotionAuditReport, OptionalAtlasInput,
    PoseBundleOptions, PosedEvaluation, WorstPairRecord, POSE_SCHEMA_V01,
};
pub use retarget::{
    retarget_animations, ClipRetargetReport, FootReport, RetargetMap, RetargetReport, Retargeted,
    RETARGET_SCHEMA_V01,
};
pub use rig::{
    JointDef, JointLimitsDeg, RigLimits, RigSocket, RigSpec, ValidatedRig, RIG_SCHEMA_V01,
};
pub use skin::{
    lbs_deform_attributes, BindingMode, PartBinding, SceneBindings, VertexWeights,
    BINDINGS_SCHEMA_V01, MAX_INFLUENCES,
};

use armature_render::encode::publish_staged_dir;
use std::fs;
use std::path::Path;

/// Atomically publish `rig_manifest.json`, `rig.json`, `bindings.json`, and `animation.json` (`W5-A6`).
pub fn write_rig_bundle(
    out_dir: &Path,
    spec: &RigSpec,
    rig: &ValidatedRig,
    bindings: &SceneBindings,
    anims: &AnimationSet,
    limits: RigLimits,
) -> Result<(), String> {
    let rig_json = spec.to_json_string(limits)?;
    let bind_json = bindings.to_json_string();
    let anim_json = anims.to_json_string(rig, limits)?;
    let total_bytes = rig_json
        .len()
        .saturating_add(bind_json.len())
        .saturating_add(anim_json.len())
        .saturating_add(2048);
    if total_bytes > limits.max_output_bytes {
        return Err("rig bundle exceeds RigLimits.max_output_bytes".into());
    }

    let manifest = format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.rig.v0.1","#,
            "\n",
            r#"  "fixture": {},"#,
            "\n",
            r#"  "rig_fingerprint": {},"#,
            "\n",
            r#"  "joint_count": {},"#,
            "\n",
            r#"  "socket_count": {},"#,
            "\n",
            r#"  "bound_part_count": {},"#,
            "\n",
            r#"  "clip_count": {},"#,
            "\n",
            r#"  "files": ["rig.json", "bindings.json", "animation.json"]"#,
            "\n}}\n"
        ),
        rig::json_escape(&spec.fixture_name),
        rig::json_escape(&rig.rig_fingerprint),
        spec.joints.len(),
        spec.sockets.len(),
        bindings.parts.len(),
        anims.clips.len(),
    );

    publish_staged_dir(out_dir, |stage| {
        fs::write(stage.join("rig_manifest.json"), &manifest).map_err(|e| e.to_string())?;
        fs::write(stage.join("rig.json"), &rig_json).map_err(|e| e.to_string())?;
        fs::write(stage.join("bindings.json"), &bind_json).map_err(|e| e.to_string())?;
        fs::write(stage.join("animation.json"), &anim_json).map_err(|e| e.to_string())?;
        Ok(())
    })
}

pub fn load_rig_bundle(
    rig_dir: &Path,
    limits: RigLimits,
) -> Result<(RigSpec, ValidatedRig, SceneBindings, AnimationSet), String> {
    let read_capped = |name: &str| -> Result<String, String> {
        let p = rig_dir.join(name);
        let meta = fs::metadata(&p)
            .map_err(|e| format!("missing '{name}' in '{}': {e}", rig_dir.display()))?;
        if usize::try_from(meta.len())
            .map_or(true, |n| n > limits.max_working_bytes.min(4 * 1024 * 1024))
        {
            return Err(format!("'{name}' exceeds JSON size limit"));
        }
        fs::read_to_string(&p).map_err(|e| format!("failed reading '{name}': {e}"))
    };
    let spec = RigSpec::from_json_str(&read_capped("rig.json")?, limits)?;
    let vrig = spec.validate(limits)?;
    let bindings = SceneBindings::from_json_str(&read_capped("bindings.json")?, spec.joints.len())?;
    let anims = AnimationSet::from_json_str(&read_capped("animation.json")?, &vrig, limits)?;
    Ok((spec, vrig, bindings, anims))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn djinn_helmet_cuirass_and_deformable_limb_full_motion_and_lod_gates() {
        let limits = RigLimits::default();
        let (game, _spec, vrig, bindings, anims) =
            build_djinn_upper_body_rig("helmet_cuirass", limits).unwrap();
        let master = armature_geometry::helmet_with_cuirass(true).unwrap();

        // LOD correspondence: 58 parts match identically between game and master!
        assert_eq!(bindings.parts.len(), 58);
        bindings
            .validate_lod_correspondence(&game, &master, &vrig, limits)
            .unwrap();

        // Run exact dual-BVH 3D triangle clearance across all 410 poses:
        let rep = audit_motion_and_write_bundle(None, &game, &vrig, &bindings, &anims, 128, limits)
            .unwrap();
        println!(
            "MOTION REPORT: poses={}, inter={}, moving_min={:.6} ({:?}), static_min={:.6} ({:?})",
            rep.evaluated_pose_count,
            rep.intersection_count,
            rep.moving_min_distance,
            rep.worst_moving
                .as_ref()
                .map(|w| (&w.pose_label, &w.part_a, &w.part_b)),
            rep.static_min_distance,
            rep.worst_static.as_ref().map(|w| (&w.part_a, &w.part_b))
        );
        assert_eq!(rep.evaluated_pose_count, 410);
        assert_eq!(rep.intersection_count, 0);
        assert!(
            rep.moving_min_distance >= 0.25,
            "moving_min = {}",
            rep.moving_min_distance
        );
        assert!(
            rep.static_min_distance >= 0.15,
            "static_min = {}",
            rep.static_min_distance
        );

        // Looping IDLE closure: t = 2.0s wraps to t = 0.0s cleanly without 49th sample!
        let idle = anims.find_clip("IDLE").unwrap();
        assert_eq!(idle.sample_count, 48);
        let p0 = idle.sample_at_time(&vrig, 0.0).unwrap();
        let p_end = idle.sample_at_time(&vrig, 2.0).unwrap();
        let p_neg = idle.sample_at_time(&vrig, -0.5).unwrap();
        let p_pos = idle.sample_at_time(&vrig, 1.5).unwrap();
        for j in 0..vrig.spec.joints.len() {
            assert!(p0.world_pose[j].max_abs_diff(&p_end.world_pose[j]) < 1e-5);
            assert!(p_neg.world_pose[j].max_abs_diff(&p_pos.world_pose[j]) < 1e-5);
        }

        // Deformable limb weighted UV-seam inheritance check:
        let (limb_scene, _, limb_rig, limb_bind, limb_anims) =
            build_deformable_limb_bundle(limits).unwrap();
        let (limb_surf, _) = armature_surface::unwrap_scene(
            "deformable_limb",
            &limb_scene,
            &armature_surface::UnwrapConfig {
                atlas_size: 256,
                ..armature_surface::UnwrapConfig::default()
            },
            armature_surface::SurfaceLimits::default(),
        )
        .unwrap();
        let flat_orig = limb_surf
            .flatten_part_for_glb_with_orig_indices(0, &limb_scene.parts[0].mesh, 50_000)
            .unwrap();
        let expanded_vw = limb_bind
            .expand_weights_for_part(0, &flat_orig.orig_vertex_indices)
            .unwrap();
        assert!(flat_orig.flat.positions_glb.len() > limb_scene.parts[0].mesh.positions.len());
        // Duplicate seam vertices sharing the same orig_vertex_index must have bit-identical weights:
        for i in 0..expanded_vw.len() {
            for j in (i + 1)..expanded_vw.len() {
                if flat_orig.orig_vertex_indices[i] == flat_orig.orig_vertex_indices[j] {
                    assert_eq!(expanded_vw[i], expanded_vw[j]);
                }
            }
        }
        for cname in ["BEND_90", "TWIST_172"] {
            let clip = limb_anims.find_clip(cname).unwrap();
            let pose = clip.sample_at_frame(&limb_rig, 23).unwrap();
            evaluate_posed_scene(&limb_scene, &limb_rig, &limb_bind, &pose, limits).unwrap();
        }
    }
}
