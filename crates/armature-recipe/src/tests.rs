use super::*;
use armature_core::Limits;
use armature_geometry::validate::validate_closed_solid;
use std::path::PathBuf;

fn example(name: &str) -> Recipe {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/recipes")
        .join(name);
    Recipe::load(&p).unwrap_or_else(|e| panic!("{e}"))
}

fn tri_counts(s: &Scene) -> (usize, usize) {
    let mut out = (0, 0);
    for p in &s.parts {
        match p.role {
            Role::Surface => out.0 += p.mesh.triangles.len(),
            Role::ShaderProxy => out.1 += p.mesh.triangles.len(),
        }
    }
    out
}

#[test]
fn example_recipes_build_closed_deterministic_scenes() {
    for name in ["cage_lamp.json", "lever_switch.json"] {
        let r = example(name);
        for master in [false, true] {
            let s = r.build_scene(master).unwrap();
            s.validate(Limits::default()).unwrap();
            for p in &s.parts {
                validate_closed_solid(&p.mesh, 250_000, 400_000)
                    .unwrap_or_else(|e| panic!("{name} part {} failed: {e}", p.name));
            }
            assert_eq!(
                s,
                r.build_scene(master).unwrap(),
                "{name} not deterministic"
            );
        }
        for sk in r.sockets() {
            sk.validate().unwrap();
        }
    }
}

#[test]
fn cage_lamp_recipe_matches_the_hand_written_dogfood_fixture() {
    // Triangle counts of the Rust `cage_lamp` fixture this recipe replaced (11-30 dogfood).
    let r = example("cage_lamp.json");
    assert_eq!(tri_counts(&r.build_scene(false).unwrap()), (3756, 188));
    assert_eq!(tri_counts(&r.build_scene(true).unwrap()), (21428, 1532));
    assert_eq!(r.build_scene(false).unwrap().parts.len(), 10);
}

#[test]
fn lever_switch_rig_samples_the_hinge() {
    let r = example("lever_switch.json");
    let (scene, spec, vrig, bindings, anims) = r.rig_bundle(RigLimits::default()).unwrap();
    assert_eq!(spec.joints.len(), 2);
    assert_eq!(spec.joints[1].rest_local_translation, [3.1, 0.0, 1.0]);
    assert_eq!(bindings.parts.len(), scene.parts.len());
    assert_eq!(anims.clips.len(), 3);
    let throw = anims.clips.iter().find(|c| c.name == "THROW_ON").unwrap();
    assert_eq!(throw.sample_count, 24);
    let q = throw.channels[0].rotations.as_ref().unwrap()[14];
    // 150 degrees about +Y: q = (0, sin 75, 0, cos 75) up to sign.
    assert!(
        (q[1].abs() - 75f32.to_radians().sin()).abs() < 1e-4,
        "{q:?}"
    );
    let rattle = anims.clips.iter().find(|c| c.name == "RATTLE").unwrap();
    assert!(rattle.looping);
    assert_eq!(vrig.spec.fixture_name, "lever_switch");
}

#[test]
fn errors_name_the_offending_field() {
    let base = r#"{"schema":"armature.recipe.v0.1","name":"t",
        "materials":[{"name":"iron","base_color":[0.1,0.1,0.1]}],
        "parts":[{"name":"p","material":"iron","shapes":[
            {"lathe":{"origin":[0,0,0],"axis":[1,0,0],"stations":[[0,1],[1,1]],"segments":8}}]}]}"#;
    let ok = Recipe::from_json_str(base).unwrap();
    assert!(ok.build_scene(false).is_ok());
    let e = ok.rig_bundle(RigLimits::default()).unwrap_err();
    assert!(e.contains("no 'rig' section"), "{e}");

    let cases = [
        (
            base.replace("\"segments\":8", "\"segmnets\":8"),
            "unknown key 'segmnets'",
        ),
        (
            base.replace("\"material\":\"iron\"", "\"material\":\"tin\""),
            "no material named 'tin'",
        ),
        (
            base.replace("\"segments\":8", "\"segments\":\"ring\""),
            "detail key 'ring'",
        ),
        (base.replace("v0.1", "v9"), "recipe.schema"),
        (
            base.replace("[[0,1],[1,1]]", "[[1,1],[0,1]]"),
            "s strictly increasing",
        ),
    ];
    for (src, want) in cases {
        let err = Recipe::from_json_str(&src)
            .and_then(|r| r.build_scene(false).map(|_| ()))
            .unwrap_err();
        assert!(err.contains(want), "expected '{want}' in: {err}");
    }
    let e = Recipe::from_json_str(&base.replace("\"segments\":8", "\"segments\":8.5")).unwrap_err();
    assert!(e.contains("parts[0].shapes[0].lathe.segments"), "{e}");
}
