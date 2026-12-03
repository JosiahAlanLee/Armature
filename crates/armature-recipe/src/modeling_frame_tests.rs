use super::*;

const LEAF: &str = include_str!("../../../examples/recipes/framed_skirt.json");

#[test]
fn moving_a_frame_keeps_the_pane_came_and_hinge_aligned() {
    let before = Recipe::from_json_str(LEAF).unwrap();
    let after = Recipe::from_json_str(&LEAF.replace("[8, -2, 14]", "[3, 1, 18]")).unwrap();
    let a = before.build_scene(false).unwrap();
    let b = after.build_scene(false).unwrap();
    for (part_a, part_b) in a.parts.iter().zip(&b.parts) {
        assert_eq!(part_a.mesh.triangles, part_b.mesh.triangles);
        for (p, q) in part_a.mesh.positions.iter().zip(&part_b.mesh.positions) {
            for ((q, p), delta) in q.iter().zip(p).zip([-5.0, 3.0, 4.0]) {
                assert!((q - p - delta).abs() < 1e-4);
            }
        }
    }
    let rig = after.rig.as_ref().unwrap();
    assert_eq!(rig.joints[1].pivot, [3.0, 1.0, 18.0]);
    let axis = rig.clips[0].tracks[0].axis.unwrap();
    assert!((axis[0] + std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert!((axis[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    after.rig_bundle(RigLimits::default()).unwrap();
}

#[test]
fn bad_frame_references_and_collinear_axes_fail_early() {
    let bad = LEAF.replacen("\"frame\": \"leaf\"", "\"frame\": \"unknown\"", 1);
    assert!(Recipe::from_json_str(&bad)
        .unwrap_err()
        .contains("unknown frame"));
    let bad = LEAF.replace("[1, 1, 0]", "[0, 0, 1]");
    assert!(Recipe::from_json_str(&bad)
        .unwrap_err()
        .contains("must not be parallel"));
}
