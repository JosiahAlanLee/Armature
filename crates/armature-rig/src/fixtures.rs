//! Production upper-body Armored Djinn rig/clip builders (`helmet_cuirass`, `helmet`, `cuirass`)
//! and synthetic two-bone weighted `deformable_limb` sleeve fixture (`W5-A1`..`W5-A4`).

use crate::clip::{
    enforce_quat_track_sign_continuity, AnimationSet, ClipDef, ClipEvent, JointChannel,
    ANIMATION_SCHEMA_V01,
};
use crate::math::{
    quat_from_axis_angle, quat_identity, quat_mul, quat_normalize_checked, ScalePolicy,
};
use crate::rig::{JointDef, JointLimitsDeg, RigLimits, RigSpec, ValidatedRig, RIG_SCHEMA_V01};
use crate::skin::{BindingMode, PartBinding, SceneBindings, VertexWeights, BINDINGS_SCHEMA_V01};
use armature_core::{Material, Mesh, Part, Role, Scene};
use armature_geometry::{
    cuirass, cuirass_sockets, helmet, helmet_sockets, helmet_with_cuirass, socket::Socket,
};
use armature_surface::{scene_connectivity_fingerprint, scene_surface_fingerprint};
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

/// Articulated dorsal-lame counter-pitch rule (`1.05 * |pitch|` when `head_pitch_deg < 0.0`).
#[inline]
pub fn dorsal_lame_compensation_deg(head_pitch_deg: f32) -> f32 {
    if head_pitch_deg < 0.0 {
        1.05 * head_pitch_deg.abs()
    } else {
        0.0
    }
}

fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn yaw_pitch_quat(yaw_deg: f32, pitch_deg: f32) -> crate::math::Quat {
    let qy = quat_from_axis_angle([0.0, 0.0, 1.0], yaw_deg.to_radians()).unwrap();
    let qp = quat_from_axis_angle([0.0, 1.0, 0.0], pitch_deg.to_radians()).unwrap();
    quat_normalize_checked(quat_mul(qy, qp)).unwrap()
}

/// Explicitly documented rest-joined / overlapping part pairs on `cuirass`, `helmet`, and `helmet_cuirass`.
fn djinn_allowed_overlap_pairs(
    include_cuirass: bool,
    include_helmet: bool,
    prefix_cuirass: bool,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if include_cuirass {
        let pfx = if prefix_cuirass { "cuirass_" } else { "" };
        // Cuirass sagittal front/back keels (`chest`, z=49.4..74.6) structurally bridge across the
        // waist ring panels (`spine`, z=48.6..51.8) at rest:
        for k in ["front_keel", "back_keel"] {
            for w in 0..4 {
                let a = format!("{pfx}{k}");
                let b = format!("{pfx}waist_{w}");
                if a <= b {
                    out.push((a, b));
                } else {
                    out.push((b, a));
                }
            }
        }
    }
    if include_helmet {
        // Intentional dorsal shingle hinge overlap between upper and lower rear neck lames (`z = 78.75..79.20`):
        out.push(("neck_guard_lower".into(), "neck_guard_upper".into()));
    }
    out.sort();
    out.dedup();
    out
}

/// Build the 6-joint upper-body `RigSpec` + `SceneBindings` + 6-clip `AnimationSet` for `helmet_cuirass`,
/// `helmet`, or `cuirass`.
pub fn build_djinn_upper_body_rig(
    fixture_name: &str,
    limits: RigLimits,
) -> Result<(Scene, RigSpec, ValidatedRig, SceneBindings, AnimationSet), String> {
    let (game_scene, sockets, has_cuirass, has_helmet, prefix_cuirass): (
        Scene,
        Vec<Socket>,
        bool,
        bool,
        bool,
    ) = match fixture_name {
        "helmet_cuirass" => {
            let mut s = cuirass_sockets();
            s.extend(helmet_sockets());
            (helmet_with_cuirass(false)?, s, true, true, true)
        }
        "helmet" => (helmet(false)?, helmet_sockets(), false, true, false),
        "cuirass" => (cuirass(false)?, cuirass_sockets(), true, false, false),
        other => {
            return Err(format!(
            "no built-in rig for '{other}': built-in rigs are helmet_cuirass, helmet, cuirass and deformable_limb; to rig your own model, give it a 'rig' section in a recipe (docs/recipes.md)"
        ))
        }
    };

    // 6-joint topological parent-first chain:
    //   0: root            [0, 0,  0.00] (world origin)
    //   1: spine           [0, 0, 49.50] (local +49.50 from root -> matches spine_waist socket z=49.50)
    //   2: chest           [0, 0, 63.00] (local +13.50 from spine -> matches chest_core socket z=63.00)
    //   3: neck            [0, 0, 74.50] (local +11.50 from chest -> matches neck_base / neck_collar z=74.50)
    //   4: head            [0, 0, 79.45] (local  +4.95 from neck -> matches head_pivot socket z=79.45)
    //   5: neck_lame_lower [0, 0, 79.20] (local  -0.25 from head -> articulated dorsal hinge top edge)
    let joints = vec![
        JointDef {
            name: "root".into(),
            parent: None,
            rest_local_translation: [0.0, 0.0, 0.0],
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [0.0, 0.0],
                pitch_deg: [0.0, 0.0],
                roll_deg: [0.0, 0.0],
            }),
            pivot_source: "explicit_world_origin".into(),
        },
        JointDef {
            name: "spine".into(),
            parent: Some(0),
            rest_local_translation: [0.0, 0.0, 49.50],
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [-8.0, 8.0],
                pitch_deg: [-4.0, 5.0],
                roll_deg: [-4.0, 4.0],
            }),
            pivot_source: "socket:spine_waist".into(),
        },
        JointDef {
            name: "chest".into(),
            parent: Some(1),
            rest_local_translation: [0.0, 0.0, 13.50], // world z = 63.00
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [-10.0, 10.0],
                pitch_deg: [-5.0, 6.0],
                roll_deg: [-4.0, 4.0],
            }),
            pivot_source: "socket:chest_core".into(),
        },
        JointDef {
            name: "neck".into(),
            parent: Some(2),
            rest_local_translation: [0.0, 0.0, 11.50], // world z = 74.50
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [0.0, 0.0],
                pitch_deg: [0.0, 0.0],
                roll_deg: [0.0, 0.0],
            }),
            pivot_source: "socket:neck_base (strapped_to_chest_for_0.1709u_collar_clearance)"
                .into(),
        },
        JointDef {
            name: "head".into(),
            parent: Some(3),
            rest_local_translation: [0.0, 0.0, 4.95], // world z = 79.45
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [-25.0, 25.0],
                pitch_deg: [-6.0, 6.0],
                roll_deg: [-4.0, 4.0],
            }),
            pivot_source: "socket:head_pivot".into(),
        },
        JointDef {
            name: "neck_lame_lower".into(),
            parent: Some(4),
            rest_local_translation: [0.0, 0.0, -0.25], // world z = 79.20
            rest_local_rotation: quat_identity(),
            rest_local_scale: 1.0,
            limits_deg: Some(JointLimitsDeg {
                yaw_deg: [0.0, 0.0],
                pitch_deg: [0.0, 8.0],
                roll_deg: [0.0, 0.0],
            }),
            pivot_source: "explicit_dorsal_lame_hinge_top_edge_z_79.20".into(),
        },
    ];

    let mut overrides = BTreeMap::new();
    if has_helmet {
        overrides.insert("neck_guard_lower".into(), "neck_lame_lower".into());
    }

    let mut spec = RigSpec {
        schema: RIG_SCHEMA_V01.into(),
        fixture_name: fixture_name.into(),
        scale_policy: ScalePolicy::UnitOnly,
        mesh_node_origin: [0.0, 0.0, 0.0],
        surface_topology_fingerprint: scene_surface_fingerprint(&game_scene),
        connectivity_fingerprint: scene_connectivity_fingerprint(&game_scene),
        joints,
        sockets: Vec::new(),
        part_joint_overrides: overrides,
        allowed_overlap_pairs: djinn_allowed_overlap_pairs(has_cuirass, has_helmet, prefix_cuirass),
    };
    spec.attach_world_sockets(&sockets, limits)?;
    let vrig = spec.validate(limits)?;
    let bindings = SceneBindings::from_rigid_scene(&game_scene, &vrig)?;
    bindings.validate(&game_scene, &vrig, limits)?;

    // Build the 6 deterministic 24-fps upper-body clips (`W5-A3`):
    let fps = 24u32;
    let make_clip = |name: &str,
                     samples: u32,
                     looping: bool,
                     events: Vec<ClipEvent>,
                     eval_fn: &dyn Fn(f32) -> (f32, [f32; 2], [f32; 2])|
     -> ClipDef {
        // eval_fn(u) returns `(chest_breathe_z, chest_yaw_pitch_deg, head_yaw_pitch_deg)`
        let n = samples as usize;
        let denom = if looping {
            samples as f32
        } else {
            (samples - 1) as f32
        };
        let mut times = Vec::with_capacity(n);
        let mut chest_tr = Vec::with_capacity(n);
        let mut chest_rot = Vec::with_capacity(n);
        let mut head_rot = Vec::with_capacity(n);
        let mut lame_rot = Vec::with_capacity(n);

        for i in 0..n {
            let u = (i as f32) / denom;
            times.push((i as f32) / (fps as f32));
            let (dz_chest, [cy, cp], [hy, hp]) = eval_fn(u);
            chest_tr.push([0.0, 0.0, 13.50 + dz_chest]);
            chest_rot.push(yaw_pitch_quat(cy, cp));
            head_rot.push(yaw_pitch_quat(hy, hp));
            let lp = dorsal_lame_compensation_deg(hp);
            lame_rot.push(yaw_pitch_quat(0.0, lp));
        }

        enforce_quat_track_sign_continuity(&mut chest_rot);
        enforce_quat_track_sign_continuity(&mut head_rot);
        enforce_quat_track_sign_continuity(&mut lame_rot);

        ClipDef {
            name: name.into(),
            fps,
            sample_count: samples,
            looping,
            channels: vec![
                JointChannel {
                    joint_index: 2,
                    joint_name: "chest".into(),
                    times_sec: times.clone(),
                    translations: Some(chest_tr),
                    rotations: Some(chest_rot),
                },
                JointChannel {
                    joint_index: 4,
                    joint_name: "head".into(),
                    times_sec: times.clone(),
                    translations: None,
                    rotations: Some(head_rot),
                },
                JointChannel {
                    joint_index: 5,
                    joint_name: "neck_lame_lower".into(),
                    times_sec: times,
                    translations: None,
                    rotations: Some(lame_rot),
                },
            ],
            events,
        }
    };

    let clips = vec![
        // 1. IDLE (48 samples, looping = true, u in [0, 48/48) -> periodic sin(TAU * u) wraps u=1.0 cleanly to u=0.0):
        make_clip("IDLE", 48, true, Vec::new(), &|u| {
            let phase = TAU * u;
            let breathe_z = 0.08 * (1.0 - phase.cos()) * 0.5;
            let chest_pitch = -0.6 * phase.sin();
            let head_yaw = 1.8 * phase.sin();
            let head_pitch = 0.9 * (2.0 * phase).sin();
            (breathe_z, [0.0, chest_pitch], [head_yaw, head_pitch])
        }),
        // 2. LOOK_LEFT (24 samples, non-loop, settles at +25 deg head yaw toward +Y):
        make_clip("LOOK_LEFT", 24, false, Vec::new(), &|u| {
            let s = smoothstep01(u);
            (0.0, [2.0 * s, 0.0], [25.0 * s, -1.5 * (PI * u).sin()])
        }),
        // 3. LOOK_RIGHT (24 samples, non-loop, settles at -25 deg head yaw toward -Y):
        make_clip("LOOK_RIGHT", 24, false, Vec::new(), &|u| {
            let s = smoothstep01(u);
            (0.0, [-2.0 * s, 0.0], [-25.0 * s, -1.5 * (PI * u).sin()])
        }),
        // 4. LOOK_RETURN (24 samples, non-loop, returns from +25 deg left yaw to rest):
        make_clip("LOOK_RETURN", 24, false, Vec::new(), &|u| {
            let s = 1.0 - smoothstep01(u);
            (0.0, [2.0 * s, 0.0], [25.0 * s, 0.0])
        }),
        // 5. GUARD (36 samples, non-loop, defensive thoracic brace + chin tuck preserving aperture):
        make_clip("GUARD", 36, false, Vec::new(), &|u| {
            let s = smoothstep01((u * 1.35).min(1.0));
            (-0.06 * s, [3.0 * s, 2.8 * s], [-6.0 * s, 4.2 * s])
        }),
        // 6. CAST_PREP (48 samples, non-loop, thoracic inhalation + upward -6 deg head pitch; metadata event at frame 32):
        make_clip(
            "CAST_PREP",
            48,
            false,
            vec![ClipEvent {
                frame: 32,
                time_sec: 32.0 / 24.0,
                name: "cast_release_ready".into(),
                note: "Metadata-only ceremonial crest alignment marker; zero attack/fire geometry emitted.".into(),
            }],
            &|u| {
                let windup = if u <= 32.0 / 47.0 {
                    smoothstep01(u / (32.0 / 47.0))
                } else {
                    1.0 - 0.18 * smoothstep01((u - 32.0 / 47.0) / (15.0 / 47.0))
                };
                (0.14 * windup, [0.0, -2.5 * windup], [0.0, -6.0 * windup])
            },
        ),
    ];

    let anims = AnimationSet {
        schema: ANIMATION_SCHEMA_V01.into(),
        fixture_name: fixture_name.into(),
        rig_fingerprint: vrig.rig_fingerprint.clone(),
        clips,
    };
    anims.validate(&vrig, limits)?;

    Ok((game_scene, spec, vrig, bindings, anims))
}

/// Synthetic 2-bone closed hollow/solid cylindrical sleeve (`deformable_limb`) demonstrating
/// weighted LBS deformation, UV-seam split weight inheritance, `-29.3%` `90°` bend pinch, and
/// near-singular `172°` rendered twist ("candy-wrapper") without modifying `armature-geometry` (`W5-A2`).
pub fn build_deformable_limb_bundle(
    limits: RigLimits,
) -> Result<(Scene, RigSpec, ValidatedRig, SceneBindings, AnimationSet), String> {
    let n_ring = 16usize;
    let n_stacks = 12usize;
    let radius = 2.5f32;
    let length = 24.0f32; // z in [0, 24], elbow pivot at z = 12.0

    let mut positions = Vec::with_capacity((n_stacks + 1) * n_ring + 2);
    let mut weights = Vec::with_capacity((n_stacks + 1) * n_ring + 2);

    for si in 0..=n_stacks {
        let z = length * (si as f32) / (n_stacks as f32);
        // Smooth linear blend zone across z in [8.0, 16.0] centered on elbow z = 12.0:
        let w1 = ((z - 8.0) / 8.0).clamp(0.0, 1.0);
        let vw = VertexWeights::from_influences(&[(0, 1.0 - w1), (1, w1)], 2)?;
        for ri in 0..n_ring {
            let a = TAU * (ri as f32) / (n_ring as f32);
            positions.push([radius * a.cos(), radius * a.sin(), z]);
            weights.push(vw);
        }
    }
    let bot_cap_vi = positions.len() as u32;
    positions.push([0.0, 0.0, 0.0]);
    weights.push(VertexWeights::rigid(0)?);
    let top_cap_vi = positions.len() as u32;
    positions.push([0.0, 0.0, length]);
    weights.push(VertexWeights::rigid(1)?);

    let mut triangles = Vec::with_capacity(n_stacks * n_ring * 2 + n_ring * 2);
    for si in 0..n_stacks {
        for ri in 0..n_ring {
            let r_next = (ri + 1) % n_ring;
            let b0 = (si * n_ring + ri) as u32;
            let b1 = (si * n_ring + r_next) as u32;
            let t0 = ((si + 1) * n_ring + ri) as u32;
            let t1 = ((si + 1) * n_ring + r_next) as u32;
            triangles.push([b0, b1, t1]);
            triangles.push([b0, t1, t0]);
        }
    }
    for ri in 0..n_ring {
        let r_next = (ri + 1) % n_ring;
        triangles.push([bot_cap_vi, r_next as u32, ri as u32]);
        let top_base = (n_stacks * n_ring) as u32;
        triangles.push([
            top_cap_vi,
            top_base + (ri as u32),
            top_base + (r_next as u32),
        ]);
    }

    let scene = Scene {
        materials: vec![Material {
            name: "sleeve_alloy".into(),
            base_color: [0.58, 0.44, 0.28, 1.0],
            emissive: [0.0; 3],
            metallic: 0.65,
            roughness: 0.42,
        }],
        parts: vec![Part {
            name: "limb_sleeve".into(),
            material: 0,
            face_materials: Vec::new(),
            role: Role::Surface,
            attachment: Some("upper_limb".into()),
            mesh: Mesh {
                positions,
                triangles,
            },
        }],
    };
    scene.validate(armature_core::Limits::default())?;

    let spec = RigSpec {
        schema: RIG_SCHEMA_V01.into(),
        fixture_name: "deformable_limb".into(),
        scale_policy: ScalePolicy::UnitOnly,
        mesh_node_origin: [0.0, 0.0, 0.0],
        surface_topology_fingerprint: scene_surface_fingerprint(&scene),
        connectivity_fingerprint: scene_connectivity_fingerprint(&scene),
        joints: vec![
            JointDef {
                name: "upper_limb".into(),
                parent: None,
                rest_local_translation: [0.0, 0.0, 0.0],
                rest_local_rotation: quat_identity(),
                rest_local_scale: 1.0,
                limits_deg: None,
                pivot_source: "synthetic_shoulder_origin".into(),
            },
            JointDef {
                name: "forearm".into(),
                parent: Some(0),
                rest_local_translation: [0.0, 0.0, 12.0],
                rest_local_rotation: quat_identity(),
                rest_local_scale: 1.0,
                limits_deg: None,
                pivot_source: "synthetic_elbow_z_12".into(),
            },
        ],
        sockets: Vec::new(),
        part_joint_overrides: BTreeMap::new(),
        allowed_overlap_pairs: Vec::new(),
    };
    let vrig = spec.validate(limits)?;

    let bindings = SceneBindings {
        schema: BINDINGS_SCHEMA_V01.into(),
        fixture_name: "deformable_limb".into(),
        rig_fingerprint: vrig.rig_fingerprint.clone(),
        parts: vec![PartBinding {
            part_name: "limb_sleeve".into(),
            role: Role::Surface,
            mode: BindingMode::Weighted {
                original_vertex_weights: weights,
            },
        }],
    };
    bindings.validate(&scene, &vrig, limits)?;

    // Two clips:
    // 1) BEND_90 (24 samples, bends forearm 0 -> 90 deg around +Y AND translates upper_limb +2.0 u along +X)
    // 2) TWIST_172 (24 samples, twists forearm 0 -> 172 deg around +Z to show LBS candy-wrapper pinch while keeping non-degenerate face areas)
    let fps = 24u32;
    let mut t24 = Vec::with_capacity(24);
    let mut root_tr = Vec::with_capacity(24);
    let mut bend_q = Vec::with_capacity(24);
    let mut twist_q = Vec::with_capacity(24);
    for i in 0..24 {
        let u = (i as f32) / 23.0;
        t24.push((i as f32) / (fps as f32));
        root_tr.push([2.0 * u, 0.0, 0.0]);
        bend_q.push(quat_from_axis_angle(
            [0.0, 1.0, 0.0],
            (90.0 * u).to_radians(),
        )?);
        twist_q.push(quat_from_axis_angle(
            [0.0, 0.0, 1.0],
            (172.0 * u).to_radians(),
        )?);
    }
    enforce_quat_track_sign_continuity(&mut bend_q);
    enforce_quat_track_sign_continuity(&mut twist_q);

    let anims = AnimationSet {
        schema: ANIMATION_SCHEMA_V01.into(),
        fixture_name: "deformable_limb".into(),
        rig_fingerprint: vrig.rig_fingerprint.clone(),
        clips: vec![
            ClipDef {
                name: "BEND_90".into(),
                fps,
                sample_count: 24,
                looping: false,
                channels: vec![
                    JointChannel {
                        joint_index: 0,
                        joint_name: "upper_limb".into(),
                        times_sec: t24.clone(),
                        translations: Some(root_tr),
                        rotations: None,
                    },
                    JointChannel {
                        joint_index: 1,
                        joint_name: "forearm".into(),
                        times_sec: t24.clone(),
                        translations: None,
                        rotations: Some(bend_q),
                    },
                ],
                events: Vec::new(),
            },
            ClipDef {
                name: "TWIST_172".into(),
                fps,
                sample_count: 24,
                looping: false,
                channels: vec![JointChannel {
                    joint_index: 1,
                    joint_name: "forearm".into(),
                    times_sec: t24,
                    translations: None,
                    rotations: Some(twist_q),
                }],
                events: Vec::new(),
            },
        ],
    };
    anims.validate(&vrig, limits)?;

    Ok((scene, spec, vrig, bindings, anims))
}

pub fn build_rig_fixture(
    fixture_name: &str,
    limits: RigLimits,
) -> Result<(Scene, RigSpec, ValidatedRig, SceneBindings, AnimationSet), String> {
    if fixture_name == "deformable_limb" {
        build_deformable_limb_bundle(limits)
    } else {
        build_djinn_upper_body_rig(fixture_name, limits)
    }
}
