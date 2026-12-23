# Animation retargeting

`armature retarget` copies clips between two validated rig bundles with an
explicit `armature.retarget.v0.1` joint map. It writes a complete target rig
bundle (`rig.json`, `bindings.json`, `animation.json`, and its manifest) plus
`retarget.json` with per-foot contact and clearance metrics.

```sh
armature retarget target_fixture out/retargeted \
  --source-rig out/source-rig \
  --target-rig out/target-rig \
  --map retarget-map.json
armature validate-rig target_fixture --rig out/retargeted
armature check-motion target_fixture out/retargeted-motion --rig out/retargeted
```

The target fixture argument must match the target bundle. The source and target
may be the same bundle for an identity/round-trip check. The existing
`check-motion` command performs the dual-BVH triangle clearance audit on the
retargeted result; `retarget.json` itself reports joint-level ground clearance,
not mesh collision clearance.

## Map contract

```json
{
  "schema": "armature.retarget.v0.1",
  "joints": {
    "source_root": "target_root",
    "source_spine": "target_spine",
    "source_hand_L": "target_wrist_L"
  },
  "root": "source_root",
  "root_motion_scale": 0.75,
  "feet": ["target_foot_L", "target_foot_R"],
  "ground_z": 0.0,
  "contact_tolerance_u": 0.25
}
```

- `joints` maps source joint names to target joint names. Every source channel
  must be mapped; mapped joints without channels remain at their target rest
  pose. Source and target names must exist, target names must be unique, and
  mapped rest scales and rig scale policies must match.
- `root` names a source joint in `joints`. Both corresponding joints must be
  hierarchy roots. `root_motion_scale` defaults to 1 and accepts 0 through 16;
  zero removes root translation deltas for an in-place clip.
- `feet` contains target joint names to measure. It defaults to empty.
  `ground_z` defaults to 0 and `contact_tolerance_u` to 0.25 map units.
- Unknown fields, duplicate feet, invalid scales, and non-finite values are
  rejected. JSON input is bounded by the existing rig JSON limits.

## Transfer rules and limits

For each rotation key, the implementation computes the source local delta
`Qsource * inverse(Qsource_rest)` and applies it to the target rest rotation.
Quaternion sign continuity is enforced before serialization. Translation keys
are transferred as offsets from source rest to target rest. Only the designated
root offset is multiplied by `root_motion_scale`; non-root offsets are unscaled.
Clip names, frame rates, sample counts, loop flags, key times, and events are
preserved.

This is a deterministic local-space transfer, not IK, foot locking, or automatic
axis/unit discovery. Source and target joint local axes and units must be
compatible. Different rest orientations are preserved through the rest-relative
rotation rule, but mirrored skeletons, changed hierarchy semantics, props, and
contact correction require an explicit authoring pass. Review the generated
motion and run `check-motion` before using it in an asset.

## Foot report

For every clip and requested target foot, `retarget.json` records:

- `contact_frames`: samples whose world Z clearance is at or below the contact
  tolerance (including below-ground samples).
- `below_ground_frames`: samples with negative world Z clearance.
- `min_clearance_u`: minimum world joint-origin Z minus `ground_z`.
- `max_contact_speed_u_per_sec`: largest adjacent-frame joint-origin speed while
  both samples are in contact. Looping clips also measure the last-to-first
  wrap. This is a foot-slide diagnostic, not an automatic correction.

The report uses joint origins, not the lowest skinned vertex or shoe sole.
Choose foot joints and ground/contact values that represent the asset, and
inspect rendered poses for sole penetration that a joint-origin metric cannot
detect.
