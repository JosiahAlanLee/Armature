# Wave 5 — Articulation, Skinning, Pose Verification & Animated GLB Report

**Starting baseline SHA:** `0641f1d0a1567c990aee192a7c81a86e5a8dd7ff` (merged [PR #7](https://github.com/JosiahAlanLee/Armature/pull/7) post-Wave-4 `2048²` peak-RSS hardening, CI run [`46347285540`](https://github.com/JosiahAlanLee/Armature/actions/runs/46347285540) 6/6 green across Ubuntu, macOS, and Windows on `1.75.0` and `stable`).

## 1. Architecture & Articulation Contracts (`W5-A1`–`W5-A5`)

Wave 5 introduces a dedicated zero-dependency workspace crate `crates/armature-rig` (`edition = "2021"`, `rust-version = "1.75"`, `std` only) plus an opt-in `armature_export::glb_animated` exporter and five CLI subcommands (`rig`, `validate-rig`, `animate`, `pose`, `check-motion`). All frozen paths — `crates/armature-core/**`, `crates/armature-geometry/**`, `docs/scene-contract.md`, `docs/wave*-brief.md`, `armature_export::glb()`, and `armature_export::glb_textured()` — remain completely untouched.

### Narrow Existing-Crate Hooks

1. `crates/armature-surface`: Added `FlattenedGlbPartWithOrig` and `flatten_part_for_glb_with_orig_indices` (`src/contract.rs`, `src/lib.rs`) alongside `flatten_part_for_glb`, mapping every UV/normal/tangent-split render vertex back to its exact `orig_pos_idx` so skinning `JOINTS_0` and `WEIGHTS_0` transfer losslessly across split vertices.
2. `crates/armature-render`: Added `decode_rgb8_atlas_png` and allowlisted `rig_manifest.json`, `pose_manifest.json`, and `motion_manifest.json` as protected bundle ownership markers in `src/encode.rs`.

### Versioned Schemas & Coordinate Conventions

- **Rig Bundle (`rig_manifest.json` & `rig.json` — `armature.rig.v0.1`, `bindings.json` — `armature.bindings.v0.1`, `animation.json` — `armature.animation.v0.1`)**:
  - Joint trees are validated strictly topological parent-first (`parent < joint_idx`, acyclic, unique joint names, `<= 128` joints, unit rest quaternions `||q|| = 1`, positive rest scales, finite values).
  - Rest-space `Socket` attachments (`armature.sockets.v0.1`) convert **once** into parent-joint-local space (`T_local = M_joint_rest^-1 * T_socket_world`) and evaluate at pose time as `M_joint_posed * T_local` (`max_socket_drift = 7.66e-6 u <= 1e-4 u` across all `410` poses; never re-derived from posed triangle centroids).
  - Rigid bindings (`BindingKind::Rigid`) assign `[joint_idx, 0, 0, 0]` and `[1.0, 0.0, 0.0, 0.0]` identically across `game` and `master` LODs by `part.name` (`58/58` parts on `helmet_cuirass`), including `Role::ShaderProxy` (`visor_void_proxy` attached to `head`, moving with `visor_cavity` while staying excluded from `Role::Surface` baking/AO/emission and preserving deterministic cylindrical `TEXCOORD_0` + `extras.fire_frame`).
  - Weighted linear-blend skinning (`BindingKind::Skinned`, exercised by built-in `deformable_limb`) enforces `<= 4` sorted influences per vertex (`u16` joint indices, `f32` weights summing to `1.0 ± 1e-5`), transforms normals by `(M_skin_3x3^-1)^T`, and re-orthogonalizes `TANGENT.xyz` against the posed normal while preserving `tangent.w`.
- **World-to-GLB 2.0 Change of Basis (`[x, z, -y]`, `det = +1`)**:
  - `B = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]` maps Armature `+X` forward, `+Y` left, `+Z` up into glTF 2.0 `+X`, `+Y` up, `-Z`:
    - Translation: `t_glb = [tx, tz, -ty]`
    - Quaternion similarity (`R_glb = B R_world B^T`): `q_glb = [qx, qz, -qy, qw]`
    - Scale: `s_glb = [sx, sz, sy]`
    - Inverse bind matrices: `IBM_glb = B_4 * (M_world_rest)^-1 * B_4^-1` (column-major `MAT4`)
  - Every `armature animate` invocation runs an **independent GLB binary parser and skinning evaluator** (`verify_animated_glb_pose_reconstruction`) that reads the emitted `.glb` JSON + `BIN` buffers back from scratch, reconstructs joint hierarchies, `inverseBindMatrices`, `JOINTS_0`, `WEIGHTS_0`, and clip keyframe tracks (with shortest-arc quaternion sign continuity), and verifies `recon_err <= 1e-3 u` against the world-space CPU pose evaluator (`0.00e0 u` max discrepancy on both `helmet_cuirass` and `deformable_limb`).

## 2. Armored Djinn Upper-Body Rig, Clips & 3D Clearance (`W5-A4`–`W5-A6`)

### Joint Tree, Rest-Joined Pairs & Dorsal-Lame Hinge (`helmet_cuirass`)

- **Joint Hierarchy (`6` joints)**:
  - `0: root` (`[0.00, 0.00, 0.00]`) -> `1: spine` (`[0.00, 0.00, 49.50]`, yaw `[-8°, +8°]`, pitch `[-6°, +6°]`, roll `[-4°, +4°]`) -> `2: chest` (`[0.00, 0.00, 63.00]`, yaw `[-6°, +6°]`, pitch `[-6°, +6°]`, roll `[-4°, +4°]`) -> `3: neck` (`[0.00, 0.00, 74.50]`, rigidly strapped `[0°, 0°]` to `chest`) -> `4: head` (`[0.00, 0.00, 79.45]`, yaw `[-25°, +25°]`, pitch `[-6°, +6°]`, roll `[-8°, +8°]`) -> `5: neck_lame_lower` (`[0.00, 0.00, 79.20]`, child of `head` at `z_local = -0.25 u`, pitch `[0°, +8°]`).
- **Exact 3D Triangle-to-Triangle Clearance vs Vertex Sampling**:
  - `crates/armature-rig/src/collision.rs` implements a dual-BVH exact 3D triangle-to-triangle minimum distance and edge-triangle piercing solver (explicitly `continuous_ccd_claimed: false`, auditing sampled keyframes, midpoints, and envelope corners across `410` poses).
  - Exact 3D triangle distance reveals that the static gorget-to-pauldron seam (`gorget_shoulder_lame_L` on `neck` vs `cuirass_front_L_shell` on `chest`) sits at **`0.170905 u`** (`>= 0.15 u` static non-allowed clearance gate, `intersecting = false`), tighter than Wave 3's `0.4531 u` vertex-only sample because the closest witness points lie on triangle edges/interiors (`[3.4709, 9.2015, 74.3738]` vs `[3.5066, 9.2950, 74.5123]`). Strapping the gorget (`neck`) rigidly to `chest` keeps this seam invariant.
  - Under combined `±25°` yaw and `-6°` upward pitch, `neck_guard_lower` (`part_joint_overrides["neck_guard_lower"] = "neck_lame_lower"`) articulates outward by `1.05 * |pitch|` when `pitch < 0`, holding **all moving non-allowed pairs >= `0.437249 u`** (`>= 0.25 u` moving clearance gate; worst pair `neck_guard_upper` vs `gorget_back_frame` at `ENVELOPE:yaw_-25_pitch_-6`) with **`0` unexpected intersections**.
  - Explicit rest-joined structural contacts (`cuirass_{front,back}_keel` with `cuirass_waist_0..3`, and the shingled hinge pair `neck_guard_lower` / `neck_guard_upper`) are declared in `allowed_overlap_pairs` rather than globally relaxed.

### Six 24-FPS Clips (`armature.animation.v0.1`)

| Clip | Loop | Frames @ 24 fps | Duration | Key Motion & Loop/Event Semantics |
|---|---|---:|---:|---|
| `IDLE` | `true` | `48` (`0..47`) | `2.0000 s` | Subtle chest breathing + head micro-drift; loop closes `frame 47 -> frame 0` over `[0, 48/24)` without a duplicate 49th sample (`loop_pos_delta = 0.00e0 u`). |
| `LOOK_LEFT` | `false` | `24` (`0..23`) | `0.9583 s` | Smooth cubic-eased head yaw `0° -> +25°` (`+Y` left) with slight chest lead. |
| `LOOK_RIGHT` | `false` | `24` (`0..23`) | `0.9583 s` | Symmetric head yaw `0° -> -25°` (`-Y` right). |
| `LOOK_RETURN` | `false` | `24` (`0..23`) | `0.9583 s` | Settle return `+25° -> 0°` back to neutral rest. |
| `GUARD` | `false` | `36` (`0..35`) | `1.4583 s` | Defensive torso brace (`spine`/`chest` forward pitch) + protective chin tuck (`head +5.2°` pitch). |
| `CAST_PREP` | `false` | `48` (`0..47`) | `1.9583 s` | Torso coil + upward head pitch (`-5.5°` with `neck_lame_lower` dorsal hinge compensation); records metadata event `cast_release_ready` at `frame = 32` (`1.333333 s`). |

## 3. Null Run / UZDoom Engine Ingestion Audit (`W5-A7`)

Direct code inspection of [JosiahAlanLee/uzdoom-nullrun](https://github.com/JosiahAlanLee/uzdoom-nullrun) @ `51445d4e514b02f52f902cea073ec181814df4e2` establishes the exact downstream contract (without modifying `uzdoom-nullrun` from this repo):

1. **Model Importer Dispatch ([`src/common/models/model.cpp`](https://github.com/JosiahAlanLee/uzdoom-nullrun/blob/main/src/common/models/model.cpp) L134–215)**: `FindModel` (L134) checks `.iqm` (L161) and `"INTERQUAKEMODEL\0"` magic (L207), supporting `.iqm`, `.md3`, `.md2`, `.dmd`, `.3d`, `.obj`, and `.kvx` voxels. **No native `.glb`/`.gltf` loader exists in `uzdoom-nullrun`.** Wave 5 animated `.glb` assets are valid glTF 2.0 deliverables for external tooling and visual QA, while in-engine skeletal playback requires an offline **GLB 2.0 -> IQM v2** converter (`MODELDEF` + ZScript actor frame mapping) in a future integration step.
2. **IQM v2 Skeletal Constraints ([`src/common/models/models_iqm.cpp`](https://github.com/JosiahAlanLee/uzdoom-nullrun/blob/main/src/common/models/models_iqm.cpp) L81, L187, L360–515, L669–691)**:
   - Requires `"INTERQUAKEMODEL\0"` v2 header (L81) and strict parent-first joint ordering (`else if (joint.Parent >= i)` rejected at L187 — matched directly by `armature.rig.v0.1`).
   - Hardware skinning reads `IQM_BLENDINDEXES` (`4 × u8`) and `IQM_BLENDWEIGHTS` (`4 × u8` normalized `0..255`, L360/364/485/515) — matched directly by Armature's `<= 4` influences/vertex (`<= 128` joints fits `u8`).
   - Frame blending uses shortest-arc sign-flipped quaternion NLERP (`InterpolateQuat` at L669, applied at L691) — matched by Armature's antipodal quaternion sign canonicalization across adjacent keys.
3. **Fragment Normal-Map Handedness ([`wadsrc/static/shaders/glsl/main.fp`](https://github.com/JosiahAlanLee/uzdoom-nullrun/blob/main/wadsrc/static/shaders/glsl/main.fp) L616–656)**: UZDoom discards vertex tangents and computes screen-space UV cotangent frames (`cotangent_frame` at L616) with `#define WITH_NORMALMAP_GREEN_UP` (L638, `map.y = -map.y` at L650/654). Live asymmetric bevel lighting verification inside a running Null Run map remains open alongside IQM v2 conversion.

## 4. Verification & Benchmark Telemetry (`W5-A7`)

Verified offline (`--locked --offline`) on Linux `x86_64` under **both** `rustc 1.75.0` and `rustc stable`:
- **`51/51` workspace unit & integration tests passing** (`6` `armature-cli` + `1` `armature-core` + `3` `armature-export` + `10` `armature-geometry` + `16` `armature-render` + `8` `armature-rig` + `7` `armature-surface`).
- **`0` warnings** under `cargo clippy -p armature-geometry -p armature-render -p armature-surface -p armature-rig -p armature-export -p armature-cli --no-deps --all-targets --locked --offline -- -D warnings` and clean `cargo fmt --check`.
- **Static GLB Byte Identity**: All four static Linux `x86_64` GLB outputs match their Wave 1–4 SHA-256 digests byte-for-byte (`cuirass` `159,168 B` `741c612773c5882a0f1c50f82330ce4726ac3f37362ffa13cb9d3aa23b8c481d`; `cuirass --master` `725,032 B` `9a1f0f60d8cc7c0a2bfaca07f6c40959695f6e3f2c985738e1a7ab22d678dd66`; `helmet` `173,376 B` `4f6b4ba4082b6b5961c0d1817b197dc5644560a7357dee22b64e1ba73387a9de`; `helmet --master` `830,148 B` `1bfe97ab7eb562b5ac3112eb1cb15bfbc63a5d031f2da5daf79afbc3fc34ac68`).

### Release Performance & Peak RSS (`<= 256 MiB` Budget)

| Stage / Command | Wall Time | Peak RSS | Key Verified Telemetry |
|---|---:|---:|---|
| `unwrap helmet_cuirass --size 2048` | `0.872 s` | `111.44 MiB` | `489` charts, `8 px` pad (`4` safe mips), `L2 = 1.0369` |
| `bake helmet_cuirass` (`2048²`) | `11.294 s` | `130.52 MiB` | `1,017,146 / 1,023,382` valid texels (`99.39%`) |
| `reproject helmet_cuirass` (`2048²`) | `2.249 s` | `211.38 MiB` | `406,883` observed px, `seam_MAE` `0.00495 -> 0.00060` |
| `rig helmet_cuirass` | `0.014 s` | `10.29 MiB` | `6` joints, `7` sockets, `58` parts, `6` clips (deterministic SHA-256) |
| `validate-rig helmet_cuirass` (`game` / `--master`) | `0.029 s` / `0.164 s` | `10.44 MiB` / `10.26 MiB` | `58/58` LOD-shared parts, `edge_drift = 0.00e0`, `socket_drift = 0.00e0 u` |
| `animate helmet_cuirass` (untextured) | `0.032 s` | `10.40 MiB` | `671,620 B`, `recon_err = 0.00e0 u`, deterministic SHA-256 `5c395ed4...` |
| `animate helmet_cuirass --surface` (`2048²`) | `0.184 s` | `22.83 MiB` | `3,756,572 B`, `recon_err = 0.00e0 u`, deterministic SHA-256 `3054b6f7...` |
| `pose helmet_cuirass --clip LOOK_LEFT --frame 12 --size 512` | `0.259 s` | `18.95 MiB` | 6-view posed render, `edge_drift = 1.38e-5`, `socket_drift = 6.14e-8 u` |
| `check-motion helmet_cuirass` (`410` poses) | `2.226 s` | `13.54 MiB` | `0` intersections, `moving_min = 0.4372 u`, `static_min = 0.1709 u` |
| `animate deformable_limb` (weighted LBS) | `0.002 s` | `10.20 MiB` | `2` joints, `2` clips, `18,916 B`, `recon_err = 0.00e0 u` |
