use super::*;
use armature_core::Limits;
use armature_geometry::validate::validate_closed_solid;
use std::path::Path;

#[test]
fn mirror_copies_preserve_positive_volume_and_panel_material_regions() {
    let json = r#"{
      "schema": "armature.recipe.v0.1",
      "name": "mirror_pectoral_test",
      "detail": {
        "game": { "steps": 6, "across": 8 },
        "master": { "steps": 12, "across": 16 }
      },
      "materials": [
        { "name": "striated_muscle", "base_color": [0.42, 0.11, 0.09, 1.0], "roughness": 0.72 },
        { "name": "sinew_fascia", "base_color": [0.72, 0.66, 0.58, 1.0], "roughness": 0.58 },
        { "name": "ossified_bone", "base_color": [0.68, 0.64, 0.54, 1.0], "roughness": 0.78 }
      ],
      "parts": [
        {
          "name": "pectoral_pair",
          "material": "striated_muscle",
          "shapes": [
            {
              "muscle_sheet": {
                "origin_line": [[3.2, 1.0, 68.0], [3.8, 0.8, 62.0], [3.5, 1.2, 56.0]],
                "insertion_line": [[1.6, 9.2, 65.5], [1.4, 9.4, 62.0]],
                "thickness": [0.28, 1.35],
                "peak_at": 0.42,
                "arch": 0.95,
                "lobes": 4,
                "groove_depth": 0.34,
                "steps": "steps",
                "across": "across"
              },
              "copies": {
                "mirror": { "origin": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "keep_original": true }
              }
            }
          ]
        },
        {
          "name": "costal_plates",
          "material": "ossified_bone",
          "shapes": [
            {
              "panel_materials": { "name": "rib_shield", "front": "sinew_fascia", "rim": "ossified_bone" },
              "panel_shell": {
                "boundary": [[2.5, 2.0, 54.0], [2.5, 7.0, 54.0], [2.2, 6.5, 50.0], [2.2, 2.0, 50.0]],
                "thickness": 0.45,
                "bevel": 0.10
              },
              "copies": { "mirror": {} }
            }
          ]
        }
      ]
    }"#;

    let recipe = Recipe::from_json_str(json).unwrap();
    for master in [false, true] {
        let scene = recipe.build_scene(master).unwrap();
        scene.validate(Limits::default()).unwrap();
        let pec_rep = validate_closed_solid(&scene.parts[0].mesh, 100_000, 200_000).unwrap();
        assert_eq!(
            pec_rep.component_count, 2,
            "keep_original mirror must emit L+R solids"
        );
        assert!(
            (pec_rep.bounds_min[1] + pec_rep.bounds_max[1]).abs() < 1e-4,
            "bilateral Y bounds must be symmetric: {:?}..{:?}",
            pec_rep.bounds_min,
            pec_rep.bounds_max
        );

        let plate = &scene.parts[1];
        let plate_rep = validate_closed_solid(&plate.mesh, 100_000, 200_000).unwrap();
        assert_eq!(plate_rep.component_count, 2);
        let runs: Vec<_> = plate
            .material_runs()
            .map(|(_, m)| scene.materials[m].name.as_str())
            .collect();
        assert_eq!(
            runs,
            [
                "sinew_fascia--costal_plates--rib_shield--front",
                "ossified_bone",
                "ossified_bone--costal_plates--rib_shield--rim",
                "sinew_fascia--costal_plates--rib_shield--front",
                "ossified_bone",
                "ossified_bone--costal_plates--rib_shield--rim",
            ]
        );
    }
}

#[test]
fn span_chain_tendon_locks_and_driven_belly_joint_bulge_on_flexion() {
    let json = r#"{
      "schema": "armature.recipe.v0.1",
      "name": "driven_biceps_probe",
      "detail": {
        "game": { "steps": 16, "seg": 12 },
        "master": { "steps": 28, "seg": 20 }
      },
      "materials": [
        { "name": "striated_muscle", "base_color": [0.45, 0.12, 0.10, 1.0], "roughness": 0.70 }
      ],
      "parts": [
        {
          "name": "biceps_brachii",
          "material": "striated_muscle",
          "attachment": "upper_arm",
          "span_tendons": [0.15, 0.15],
          "span_chain": [
            { "joint": "upper_arm", "anchor": [2.0, 0.0, 28.0] },
            { "joint": "biceps_belly", "anchor": [3.2, 0.0, 18.0] },
            { "joint": "forearm", "anchor": [1.8, 0.0, 6.0] }
          ],
          "shapes": [
            {
              "muscle_belly": {
                "origin": [2.0, 0.0, 28.0],
                "via": [[3.1, 0.0, 18.0]],
                "insertion": [1.8, 0.0, 6.0],
                "radius": [1.45, 1.15],
                "peak_at": 0.44,
                "tendon_ends": [0.14, 0.18],
                "belly_bulge": 0.50,
                "heads": 2,
                "head_split": [0.65, 0.15],
                "steps": "steps",
                "segments": "seg",
                "up": [1.0, 0.0, 0.0]
              }
            }
          ]
        }
      ],
      "rig": {
        "joints": [
          { "name": "root", "pivot": [0.0, 0.0, 0.0] },
          { "name": "upper_arm", "parent": "root", "pivot": [0.0, 0.0, 30.0] },
          {
            "name": "biceps_belly",
            "parent": "upper_arm",
            "pivot": [3.1, 0.0, 18.0],
            "driven": {
              "source": "forearm",
              "axis": [0.0, 1.0, 0.0],
              "angles_deg": [0.0, -60.0],
              "offset": [1.40, 0.0, 1.10]
            }
          },
          { "name": "forearm", "parent": "upper_arm", "pivot": [0.0, 0.0, 14.0] }
        ],
        "clips": [
          {
            "name": "CURL",
            "fps": 24,
            "frames": 13,
            "tracks": [
              { "joint": "forearm", "axis": [0.0, 1.0, 0.0], "keys": [[0, 0.0], [12, -60.0]] }
            ]
          }
        ]
      }
    }"#;

    let recipe = Recipe::from_json_str(json).unwrap();
    assert!(recipe.has_weighted_spans());
    let limits = RigLimits::default();
    let (scene, _spec, vrig, bindings, anims) = recipe.rig_bundle(limits).unwrap();

    // Verify proximal tendon vertices (`z >= 26.5`) lock 100% to `upper_arm` (joint 1)
    // and distal tendon vertices (`z <= 7.5`) lock 100% to `forearm` (joint 3):
    let BindingMode::Weighted {
        ref original_vertex_weights,
    } = bindings.parts[0].mode
    else {
        panic!("expected weighted binding on biceps_brachii");
    };
    let mut saw_prox = false;
    let mut saw_dist = false;
    let mut saw_belly = false;
    for (pos, vw) in scene.parts[0]
        .mesh
        .positions
        .iter()
        .zip(original_vertex_weights.iter())
    {
        if pos[2] >= 26.8 {
            assert_eq!(vw.joints[0], 1);
            assert!(
                (vw.weights[0] - 1.0).abs() < 1e-5,
                "proximal tendon should lock: {vw:?}"
            );
            saw_prox = true;
        } else if pos[2] <= 7.2 {
            assert_eq!(vw.joints[0], 3);
            assert!(
                (vw.weights[0] - 1.0).abs() < 1e-5,
                "distal tendon should lock: {vw:?}"
            );
            saw_dist = true;
        } else if (pos[2] - 18.0).abs() < 0.8 {
            assert_eq!(
                vw.joints[0], 2,
                "mid-belly should be dominated by biceps_belly joint"
            );
            assert!(vw.weights[0] > 0.85, "mid-belly weight={vw:?}");
            saw_belly = true;
        }
    }
    assert!(saw_prox && saw_dist && saw_belly);

    // Evaluate rest (frame 0) vs peak flexion (frame 12) and verify radial +X bulge displacement:
    let clip = &anims.clips[0];
    let p_rest = armature_rig::evaluate_posed_scene(
        &scene,
        &vrig,
        &bindings,
        &clip.sample_at_frame(&vrig, 0).unwrap(),
        limits,
    )
    .unwrap();
    let p_flex = armature_rig::evaluate_posed_scene(
        &scene,
        &vrig,
        &bindings,
        &clip.sample_at_frame(&vrig, 12).unwrap(),
        limits,
    )
    .unwrap();

    let max_x_rest = p_rest.posed_scene.parts[0]
        .mesh
        .positions
        .iter()
        .filter(|p| (p[2] - 18.0).abs() < 2.5)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let max_x_flex = p_flex.posed_scene.parts[0]
        .mesh
        .positions
        .iter()
        .filter(|p| (p[2] - 19.1).abs() < 2.5)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_x_flex > max_x_rest + 1.15,
        "driven biceps_belly should bulge +X on flexion: rest={max_x_rest}, flex={max_x_flex}"
    );
}

#[test]
fn ecorche_arm_example_recipe_passes_dual_lod_rig_and_motion_audit() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes/ecorche_arm.json");
    let recipe = Recipe::load(&path).unwrap();
    assert!(recipe.has_weighted_spans());

    let game = recipe.build_scene(false).unwrap();
    let master = recipe.build_scene(true).unwrap();
    game.validate(Limits::default()).unwrap();
    master.validate(Limits::default()).unwrap();
    for (label, sc) in [("game", &game), ("master", &master)] {
        for p in &sc.parts {
            validate_closed_solid(&p.mesh, 250_000, 400_000)
                .unwrap_or_else(|e| panic!("{label} part '{}' failed solid check: {e}", p.name));
        }
    }

    let limits = RigLimits::default();
    let (_scene, spec, vrig, bindings, anims) = recipe.rig_bundle(limits).unwrap();
    bindings.validate(&game, &vrig, limits).unwrap();
    let master_bindings = recipe.bindings_for_scene(&master, &vrig).unwrap();
    master_bindings.validate(&master, &vrig, limits).unwrap();

    let report = armature_rig::audit_motion_and_write_bundle(
        None, &game, &vrig, &bindings, &anims, 128, limits,
    )
    .unwrap();
    assert_eq!(
        report.intersection_count, 0,
        "unexpected intersections: {:?}",
        report.worst_moving
    );
    assert!(
        report.moving_min_distance >= 0.25,
        "moving_min={}",
        report.moving_min_distance
    );
    assert_eq!(spec.fixture_name, "ecorche_arm");
}

#[test]
fn musculature_recipe_validation_rejects_conflicting_or_bad_inputs() {
    let bad_both = r#"{
      "schema":"armature.recipe.v0.1","name":"bad_span",
      "materials":[{"name":"muscle","base_color":[0.4,0.1,0.1]}],
      "parts":[{"name":"m","material":"muscle","attachment":"a","span_to":"b",
        "span_chain":[{"joint":"a","anchor":[0,0,0]},{"joint":"b","anchor":[0,0,10]}],
        "shapes":[{"muscle_belly":{"origin":[0,0,0],"insertion":[0,0,10],"radius":1.0}}]}]
    }"#;
    let err = Recipe::from_json_str(bad_both).unwrap_err();
    assert!(err.contains("span_chain"), "{err}");

    let bad_self_drive = r#"{
      "schema":"armature.recipe.v0.1","name":"bad_drv",
      "materials":[{"name":"muscle","base_color":[0.4,0.1,0.1]}],
      "parts":[{"name":"m","material":"muscle","attachment":"a",
        "shapes":[{"muscle_belly":{"origin":[0,0,0],"insertion":[0,0,10],"radius":1.0}}]}],
      "rig":{
        "joints":[
          {"name":"root","pivot":[0,0,0]},
          {"name":"a","parent":"root","pivot":[0,0,5],"driven":{"source":"a","axis":[0,1,0],"angles_deg":[0,45],"offset":[1,0,0]}}
        ],
        "clips":[{"name":"C","fps":24,"frames":4,"tracks":[{"joint":"a","axis":[0,1,0],"keys":[[0,0],[3,20]]}]}]
      }
    }"#;
    let err2 = Recipe::from_json_str(bad_self_drive).unwrap_err();
    assert!(err2.contains("cannot drive itself"), "{err2}");
}
