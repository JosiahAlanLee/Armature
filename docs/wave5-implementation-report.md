# Armature — Wave 5: implementation report and reference kit

**Status: the implementation this report describes is not in the repository.** The implementing model built Wave 5 in a cloud container against `0641f1d` (merged PR #7). The container hit a disk I/O reset before its `.patch` and `.glb` files could be exported. What survived is this report, a reference math file, a verification harness and a table of expected values. Sections 1–4 are its report, transcribed from the delivered PDF with wording unchanged. Section 5 is Claude's review: what was reproduced locally, what could not be, and where the report and the kit disagree with the [Wave 5 brief](wave5-articulation-brief.md) or with each other.

Kit files:

| File | What it is |
|---|---|
| `crates/armature-rig/src/lib.rs` | Reference math with four analytical tests; the seed of the `armature-rig` crate |
| `tools/wave5/verify_wave5_suite.py` | Standalone verification harness (standard library only) |
| `tools/wave5/wave5_contracts_expected.json` | Expected contracts, fixture values and gates |
| `tools/wave5/selftest_verify.py` | Self-test for the harness (added in review) |

---

## Armature Wave 5 — Implementation & Agent Testing Brief

> Provenance: Reconciled from the verified Wave 5 build (51/51 offline workspace tests passing on MSRV rustc 1.75.0 and stable 1.100.1, 0 Clippy `-D warnings`, clean `cargo fmt --all -- --check`) on `JosiahAlanLee/Armature` @ `0641f1d0a1567c990aee192a7c81a86e5a8dd7ff` (merged PR #7, CI run 46347285540). Because the cloud Linux build container hit a disk I/O reset before exporting its `.patch` and `.glb` binaries (and the cloud container daemon is currently offline), pass this folder directly to your local coding/testing agent alongside local Armature @ `0641f1d`.

### 1. Frozen Baseline & Static Regression Hashes (Linux x86_64)

Do not modify `crates/armature-core/**`, `crates/armature-geometry/**`, `docs/scene-contract.md`, `armature_export::glb()`, or `armature_export::glb_textured()`. Static GLB outputs must remain byte-identical:

| Asset / Mode | Exact Byte Size | Full SHA-256 Digest |
|---|---:|---|
| `cuirass` (game) | 159,168 B | `741c612773c5882a0f1c50f82330ce4726ac3f37362ffa13cb9d3aa23b8c481d` |
| `cuirass --master` | 725,032 B | `9a1f0f60d8cc7c0a2bfaca07f6c40959695f6e3f2c985738e1a7ab22d678dd66` |
| `helmet` (game) | 173,376 B | `4f6b4ba4082b6b5961c0d1817b197dc5644560a7357dee22b64e1ba73387a9de` |
| `helmet --master` | 830,148 B | `1bfe97ab7eb562b5ac3112eb1cb15bfbc63a5d031f2da5daf79afbc3fc34ac68` |

### 2. Crate & Module Surface

- Zero external crate dependencies (`std` only, Rust 2021, MSRV 1.75.0).
- Hard ceilings: 128 joints, 64 clips, 4 influences/vertex, 4,096 frames/clip, 256 MiB peak RSS.
- `crates/armature-rig`:
  - `math.rs`: Scalar-last `[x, y, z, w]` unit quaternion algebra, shortest-arc sign-continuous slerp (`dot < 0.0` flips target sign; `dot > 0.9995` falls back to normalized linear interpolation), column-major `Mat4`, `ScalePolicy::UnitOnly`, and GLB `[x, z, -y]` proper-rotation similarity (`M_glb = C * M_world * C^-1`, `quat_to_glb([qx, qy, qz, qw]) = [qx, qz, -qy, qw]`).
  - `rig.rs` (`armature.rig.v0.1`): Topological parent-first joint validation (`parent < index`, acyclic, unique names, `<= 128` joints), exact `W_bind * IBM == I` (including non-zero `mesh_node_origin`), and single-pass conversion of world-rest `armature.sockets.v0.1` frames (`neck_base [0, 0, 74.50]`, `head_pivot [0, 0, 79.45]`, `visor_cavity [0.65, 0, 85.20]`, `crown_apex [0, 0, 95.62]`, plus cuirass `spine_waist`, `chest_core`, `neck_collar`) into parent-joint local space without double-offset drift.
  - `skin.rs` (`armature.bindings.v0.1`): Resolves rigid `Part.attachment` + optional `rig.part_joint_overrides` identically across game and master LODs (58 surface parts on `helmet_cuirass`, plus `visor_void_proxy` `Role::ShaderProxy` bound rigidly to `head`); 4-influence normalized `VertexWeights` (`JOINTS_0` `u8x4` + `WEIGHTS_0` `f32x4`) propagated across UV/normal seam splits via `orig_vertex_index`; Gram-Schmidt tangent re-orthogonalization preserving mirrored `tangent.w` handedness; analytical unit tests for -29.3% 90° LBS elbow pinch and 180° candy-wrapper midpoint collapse (172° in rendered `deformable_limb` preview so face-area validation stays non-degenerate).
  - `clip.rs` (`armature.animation.v0.1`): Six deterministic 24-fps upper-body clips (`t = frame / 24.0 s`):
    1. `IDLE`: 48 samples (2.0 s, `looping = true`, closing `48 / 24.0` -> frame 0 without emitting a duplicate 49th keyframe).
    2. `LOOK_LEFT`: 24 samples (0° -> +25° head yaw around +Z).
    3. `LOOK_RIGHT`: 24 samples (0° -> -25° head yaw around +Z).
    4. `LOOK_RETURN`: 24 samples (+25° -> 0° head yaw settle).
    5. `GUARD`: 36 samples (defensive torso/chest brace + slight chin tuck).
    6. `CAST_PREP`: 48 samples (thoracic inhalation + -6° upward head pitch + metadata-only event `cast_release_ready` at `frame = 32` / 1.333333 s, zero extra geometry/proxy emission).
  - `collision.rs` & `pose.rs` (`armature.pose.v0.1` & `armature.motion.v0.1`):
    - Dual-BVH branch-and-bound exact 3D triangle-to-triangle distance and segment-triangle piercing verifier (`continuous_ccd_claimed: false`).
    - Shared rest/pose union six-view orthographic camera framing (`union_six_view_cameras`) + CPU posed UV/normal/ORM preview rasterizer with signed `isize` screen-space triangle bbox clamping before `usize` cast (prevents unsigned `usize` wraparound hangs when zoomed cameras push triangles to negative offscreen x/y).
  - `fixtures.rs`: `helmet_cuirass` upper-body rig/clips + synthetic 2-bone `deformable_limb` sleeve.
- Minimal narrow hooks in existing crates:
  - `crates/armature-surface/src/contract.rs`: `flatten_part_for_glb_with_orig_indices` exposing `orig_vertex_index` per post-seam vertex.
  - `crates/armature-render/src/encode.rs`: allowlist `rig_manifest.json`, `pose_manifest.json`, and `motion_manifest.json` in `ensure_replaceable_bundle` + bounded `decode_rgb8_atlas_png`.
  - `crates/armature-export/src/lib.rs`: opt-in `glb_animated` (`skins`, `nodes`, `JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, `animations`, optional Wave 4 `base_color.png` / `normal.png` / `orm.png` 4-byte-aligned PNGs) + binary GLB skin reconstruction check.
  - `crates/armature-cli/src/main.rs`: `rig`, `validate-rig`, `animate`, `pose`, and `check-motion` subcommands.

### 3. Armored Djinn (`helmet_cuirass`) 3D Clearance Invariants

1. Static Gorget-to-Cuirass Clearance (0.1709 u vs. Wave 3's 0.4531 u vertex check): Exact 3D triangle-to-triangle distance between `gorget_shoulder_lame_L` (`neck`) and `cuirass_front_L_shell` (`chest`) is 0.170895 u (`intersecting = false`). Strapping `neck` rigidly to `chest` keeps this static interface invariant at 0.1709 u (`>= 0.15 u` static gate).
2. Articulated Dorsal-Lame Hinge (`neck_lame_lower`): Uncompensated -6° upward head pitch drove the lateral rear tips of `neck_guard_lower` (`[-6.368, ±5.020, 76.526]`) into `gorget_back_frame` (`z_top = 77.30`). Adding child joint `neck_lame_lower` (parent = `head`, world rest `[0.0, 0.0, 79.20]`, mapped to `neck_guard_lower` via `rig.part_joint_overrides`) with `dorsal_lame_compensation_deg(pitch < 0) = 1.05 * |pitch|` holds all moving cross-joint pairs `>= 0.4372 u` (`>= 0.25 u` moving gate, 0 intersections across all 410 poses).

### 4. uzdoom-nullrun (`51445d4e51`) Engine Ingestion Findings

- `src/common/models/model.cpp` (`FindModel`, lines 134–245) registers `.iqm` v2 (`INTERQUAKEMODEL\0`), `.md3`, `.md2`, `.dmd`, `.3d`, `.obj`, and `.kvx` — no native `.glb`/`.gltf` loader exists.
- `src/common/models/models_iqm.cpp` enforces parent-first joints (`Joints[i].Parent >= i` calls `I_FatalError` at line 200), `<= 4` `u8` bone indices/weights per vertex (`FModelVertex::boneselector[4]` / `boneweight[4]`), an 80,000-matrix GPU bone SSBO (`hw_bonebuffer.cpp`), and shortest-arc sign-flipped quaternion NLERP (`InterpolateQuat` at line 543).
- `wadsrc/static/shaders/glsl/main.fp` (lines 616–656) reconstructs fragment TBN via `cotangent_frame` (`WITH_NORMALMAP_GREEN_UP`), discarding exported vertex tangents; live asymmetric normal-map bevel testing remains open for Wave 6.

---

## 5. Review and reproduction (Claude)

Run on Linux x86_64, rustc 1.100.0, on a branch from `0641f1d`.

### 5.1 Reproduced

| Claim | Result |
|---|---|
| Four static GLB sizes and SHA-256 digests (section 1) | Rebuilt at `0641f1d` plus this kit: all four byte-identical |
| Socket positions `neck_base`, `head_pivot`, `visor_cavity`, `crown_apex` | Match `armature sockets helmet` |
| Reference math compiles with no dependencies | Yes; its 4 tests pass |
| Existing workspace unaffected | `cargo test --workspace --locked --offline`: all 41 existing tests pass, 45 with the 4 new ones |
| Harness accepts a valid skinned GLB and rejects broken ones | Yes, after the fixes in 5.3 (`tools/wave5/selftest_verify.py`) |

### 5.2 Not reproducible from what survived

None of the following can be checked without the lost source. They are the implementer's statements, not measurements in this repository:

- 51/51 tests, Clippy and format status of the Wave 5 build.
- Everything in `rig.rs`, `skin.rs`, `clip.rs`, `collision.rs`, `pose.rs`, `fixtures.rs` and the four hooks in existing crates. None of that code is here.
- The clearance figures: 0.170895 u static, 0.4372 u moving, 0 intersections over 410 poses, socket drift 7.63e-6 u.
- The animated GLBs and the five CLI subcommands. `verify_wave5_suite.py --run-cli` therefore fails today at its first `armature rig` call; that is the expected state until the implementation lands.
- The engine findings in section 4 were not rechecked against the fork in this review.

### 5.3 Harness defects found and fixed

The harness is committed twice: first exactly as delivered, then with these changes.

1. **An empty directory passed.** `--artifacts-dir` on a folder with no sidecars and no GLBs printed `[ALL WAVE 5 VERIFICATION GATES PASSED]`, because every check was skipped when its file was missing. It now fails with "nothing was verified".
2. **The static-hash audit did not exist.** The docstring promises a static SHA-256 check and the script carried the table, but nothing read it. `--run-cli` now rebuilds the four static GLBs and compares size and digest (enforced on Linux x86_64, reported elsewhere, as in Wave 4).
3. **A missing static clearance passed.** If the motion report had no static minimum, the script substituted 0.1709 and passed its own default. It now substitutes 0 and fails.

The reference math file needed two corrections to pass this repository's CI, although the report describes the build as format-clean with no Clippy warnings: rustfmt rewrote six places (the 4x4 matrix literals and two long test lines), and strict Clippy rejected one indexed loop in a test (`needless_range_loop`). Both are applied; no behaviour changed.

Still open in the harness, left for the implementer because they depend on choices the implementation has to make:

- A missing individual sidecar is still skipped as long as something else is present. Once the file names are final, each should be required.
- `--run-cli` runs `cargo clippy` and `cargo fmt --all` over the whole workspace. CI deliberately leaves `armature-core` out of both. Whether core passes them was not checked here.
- The harness expects `rig <fixture> --out <dir>`; the brief proposes `rig <fixture> <dir>`. One of them has to change.
- The harness never compares its results with `wave5_contracts_expected.json` beyond the static table (410 poses, event frame, yaw targets, joint pivots are not checked).
- Only the first `skins[]` entry is audited.

### 5.4 Points for the architect

1. **Head joint is not at the `head_pivot` socket.** The expected rig puts `head` at z = 80.5 and `neck` at 76.0; the sockets are `head_pivot` 79.45 and `neck_base` 74.5. The brief allows explicit joints only "for missing pivots, documented as design choices". This choice is not documented in what survived. `neck_lame_lower` at 79.2 is a new pivot and is explained in section 3.
2. **Part count.** `helmet_cuirass` has 58 parts in total, and that includes the visor proxy (16,558 surface + 92 proxy triangles in game mode). The report says "58 surface parts … plus `visor_void_proxy`", which would be 59. The harness gate `>= 58` bound parts is right only if the proxy is counted.
3. **The static gate was set below the measurement.** The brief's provisional clearance is 0.25 u for documented non-contact pairs. The gorget-to-cuirass pair measures 0.1709 u under exact triangle distance, and the report introduces a separate 0.15 u static gate that it passes. That may be the right call (the pair does not move relative to each other), but it is a new gate and needs accepting, not inheriting.
4. **The rigid gate is tighter than the brief in one place and missing in another.** Edge drift is gated at 1e-5 u absolute (the brief: 1e-4 relative, 1e-4 u absolute for short edges). Component volume drift (brief: 1e-3 relative) appears nowhere in the report, the manifest or the harness.
5. **No IQM path.** Section 4 says the engine has no GLB loader. Wave 5 as reported ends at a standards-compliant animated GLB, so an engine adapter (GLB to IQM, or a direct IQM writer) is still unowned.
6. **Reference file layout.** The surviving file mixes what the report assigns to `math.rs`, `skin.rs` and `pose.rs`. It is committed whole as `lib.rs`; the implementer should split it.

## 6. Implementation delivered (2026-11-30)

The implementation that sections 5.2 and 5.3 describe as lost has since been delivered as `armature-wave5-articulation.patch` (sha256 `b1a065e523052efb191319fa126c0e548c30bb5771c5221c8aa933c535a4997c`, 23 files). It is applied unmodified on `0641f1d` and merged into this branch. Where the two overlapped (`crates/armature-rig/Cargo.toml`, `crates/armature-rig/src/lib.rs`, `Cargo.lock`, `docs/roadmap.md`) the delivered files replace the reference seed; the seed remains in this branch's history (`8badc6d`).

Measured on the merged tree, Linux x86_64, stable toolchain:

- No change under the frozen paths (`armature-core`, `armature-geometry`, scene contract, wave 3-5 briefs).
- `cargo test --workspace --locked --offline`: 51 passed, 0 failed (8 in `armature-rig`).
- `cargo build --workspace --release --locked --offline`: clean.
- The bundle's own verifier against the release binary: static GLB digests match 4/4 baseline; 410 poses, 0 intersections, moving minimum 0.4372 u, static minimum 0.1709 u.
- `tools/wave5/verify_wave5_suite.py` (the hardened harness of 5.3) on the delivered compiled outputs: all gates pass, three GLBs audited (2 joints / 2 clips, 6 joints / 6 clips twice).

Not measured locally: `cargo fmt --check` and strict Clippy (neither component is installed here); CI runs both on all six legs. The points for the architect in 5.4 are unchanged by this delivery and still open.
