# Armature — Wave 5: Articulation, skinning and animation

Implementation: Gemini / Carbon. Review and reproduction: Claude, then independent GPT clean checkout. Architecture: Matrix. Merge approval: repository owner.

## 1. Baseline and scope

Begin from the merged Wave 4 PR #7 (record the exact merged SHA). This brief is added to that PR after the part-aware reprojection and material-safe baking corrections. Verify the final Wave 4 CI run, not the earlier green run alone. Read docs/scene-contract.md, docs/geometry-wave3.md, docs/surface-wave4.md and docs/wave4-surface-brief.md.

Objective: build an offline CPU-first articulation and animation pipeline that can move the existing hollow Djinn helmet, gorget and cuirass without changing their rest geometry, UVs, materials or shader coordinates. The first production-oriented fixture is a **partial upper-body armor assembly**, not a full creature. The torso/head fixture is sufficient to validate the rig architecture. Full limbs and locomotion are follow-up production work; use a synthetic articulated leg or arm for skinning and IK tests.

Main risk: the original geometry is a modular suit of armor, not a continuous deformable humanoid. Treating it as a generic soft-skinned body would collapse plate thickness and negative space. Rigid transforms are the default for this fixture. A separate genuinely deformable test mesh demonstrates weighted skinning.

Keep zero third-party dependencies, Rust 2021/MSRV 1.75, locked offline builds, existing geometry and conditioning APIs and existing static/textured export paths. No runtime Blender/Python/GPU or network requirement. No GUI, full physics engine, arbitrary external GLB import, retopology, new diffusion inference or edits to Null Run/Leviathan. Avoid mandatory changes to existing Scene, Mesh, Part or SurfaceMeshSet fields. The engine's animation capabilities must be confirmed from the actual fork before claiming compatibility.

## 2. W5-A1 — Rig and transform contract

Add an isolated armature-animation or armature-rig crate with a versioned representation (proposed armature.rig.v0.1). Store named joints in stable topological order, optional parent, rest-local translation and normalized rotation quaternion, and explicit positive scale policy (prefer unit scale in Wave 5). Use right-handed +X forward, +Y left, +Z up and map units. Define quaternion order [x,y,z,w], transform multiplication order, parent/local composition and column-major GLB matrices. Distinguish joint rest-local transforms, world rest transforms, pose-local transforms, inverse bind matrices and socket frames. Root origin remains consistent with the assembled fixture; no implicit rescale or recenter.

- Build world transforms parent-first; calculate inverse bind transforms from validated world bind matrices. At bind pose all skin matrices equal identity in the mesh coordinate system. Document handling of mesh node transform; prefer identity mesh nodes with world-rest vertices for first implementation.
- Reject duplicate/empty identifiers, nonexistent or forward parents, cycles, nonfinite transforms, zero-norm quaternions, unsupported scale/shear and invalid socket frames before allocation or evaluation. Validate skeleton and geometry fingerprints, stable part identities and joint references.
- Use the existing socket sidecar: neck_base [0,0,74.50], head_pivot [0,0,79.45], visor_cavity [0.65,0,85.20], crown_apex [0,0,95.62]. These are world-rest socket positions, not local translations. Convert to parent-local once; no double translation. Use explicit joint definitions for missing pivots, documented as design choices.
- Tests: parent-child chain, arbitrary rotation and inverse, identity rest pose, nonzero mesh origin, invalid hierarchy, quaternion normalization, deterministic serialization and GLB axis-conversion equivalence.

## 3. W5-A2 — Rigid parts and weighted deformation

Represent rigid attachments explicitly via existing Part.attachment names mapped to validated joints. A rigid Surface part must move by a single joint transform; no changes to internal distances, thickness or volume (within numerical tolerance). Independent moving plate pivots may be added via an explicit fixture rig mapping rather than changing existing part attachment metadata. Keep every joint used by the rig stable across game/master.

For deformable meshes, implement per-original-vertex influences with four joints maximum for the first GLB path. Store finite nonnegative normalized weights; deterministic sorting/ties, reject invalid joints/zero sum, document any pruning. Seam-expanded render vertices inherit influences from their original vertex index; hard normals and UV seams must not change deformation. Expose linear blend skinning (LBS), transforming normals correctly under supported rigid joint matrices and re-orthogonalizing tangents. Do not silently call LBS volume-preserving: demonstrate limitations with a weighted bend/twist test. Optional dual-quaternion or corrective work is a separately measured extension, not required for Wave 5. No scale animation for rigid parts.

- Rigid proxy follows its assigned joint exactly; retain visor_cavity rest frame, cylindrical UVs and object-space shader metadata; document whether shader needs inverse pose transform at runtime. Keep proxy separate from armor material, skin/bake/conditioning calculations. No emitted fire.
- Test rigid distance/volume preservation throughout clips, exact weights on duplicate vertices, bind identity, synthetic two-bone deformable strip with known analytic result and a bend revealing collapse if present, invalid weights, mirrored tangent case, no unexpected seam separation.

## 4. W5-A3 — Clip representation and evaluation

Define armature.animation.v0.1 with named clips, explicit sample rate, integer frame count, duration convention, loop flag, joint-local channels and optional event metadata. Choose and document frame indexing: propose N samples at times i/fps, i=0..N-1; nonloop end at (N-1)/fps; for looping clips use explicit periodic endpoint at N/fps with pose matching frame zero, without silently adding gameplay frames. Events use zero-based frame indices and stay outside engine-specific damage logic. Export actual seconds, not frame indices. Require strictly increasing key times, finite values and normalized rotations; use shortest-arc quaternion interpolation, sign continuity and documented interpolation. Prefer LINEAR translation/rotation and constant unit scale. Explicit rest defaults for absent channels; deterministic sampling at arbitrary time, loop wrap, clamp nonloop and negative-time behavior. Avoid Euler interpolation and interpolation across quaternion antipodes.

For the first upper-body rig propose 24 fps:
| Clip | Samples | Loop | Purpose |
|---|---:|---|---|
| IDLE | 48 | yes | almost stationary armor, slight chest and head motion |
| LOOK_LEFT | 24 | no | turn head toward +Y, settle at +25° yaw |
| LOOK_RIGHT | 24 | no | turn toward -Y, settle at -25° yaw |
| LOOK_RETURN | 24 | no | return from documented left pose to rest |
| GUARD | 36 | no | deliberate cervical and small torso movement, preserve opening |
| CAST_PREP | 48 | no | ceremonial head/torso gesture; metadata event at frame 32 only, no attack or effect simulation |

These are design proposals, not existing full-body game-code clip requirements. Do not recycle the old R2 animation names/counts as an engine contract. Keep movements within measured clearance, and document any clip/pivot changes. Include sample poses at first/middle/last and loop closure. Synthetic two-joint animation test must exercise both translation and rotation. Optional generic clip import via small validated JSON can follow the internal format; no general scripting system.

Tests: bind-only, missing channels, exact key sampling, interpolation midpoints, antipodal quaternions, loop closure, nonloop clamp, event boundaries, repeated output, invalid times and allocation limits.

## 5. W5-A4 — Posed geometry, collision and previews

Build a CPU pose evaluator yielding a derived posed scene while leaving source geometry, UV atlas and fingerprints intact. Existing renderer may consume posed geometry for opt-in preview only; do not use pose-dependent geometry to invalidate rest-space surface sidecars. Reuse existing six-view cameras with shared rest/pose union bounds when comparing poses, and label pose/time metadata. Textured previews should transform existing corner normals/tangents and use the same atlas; do not re-unwrap per pose. Proxy diagnostics opt-in; default surface passes exclude it.

For each sampled pose and selected interpolated times, test:
- all rigid part edge lengths and component volumes, plus absence of NaN/degenerate triangles;
- neck/gorget/helmet/cuirass clearance, including yaw +/-25 degrees and pitch +/-6 degrees as initial Wave 3 design range;
- bounds and opening silhouette, no sudden plate popping, no blocked facial aperture or proxy detachment;
- distinguish intentional overlapping lames/joins from unexpected penetration using explicit allowed pairs. Vertex distance alone is not proof of collision-free surfaces. Implement bounded triangle-distance/intersection checks for relevant part pairs with AABB broad phase, or report approximation and false-negative cases; do not claim continuous collision detection from discrete poses. Do not require every mechanically joined part pair to be separated.
- report worst offending frame, pair, distance/penetration, and visual contact sheet from actual geometry. No geometry alteration to pass a motion test without reporting it. Document head/gorget clearance limits and adjust motion envelope rather than compress plate geometry.

Proposed rigid tolerance: max relative edge-length drift <=1e-4 (absolute allowance 1e-4 map u for short edges); relative component volume drift <=1e-3 on valid closed parts, evaluated in stable local coordinates; socket drift <=1e-4 u. Provisional clearance >=0.25 u for previously documented noncontact part pairs, subject to actual triangle-level validation and documented intentional joins. Sample at least every animation key plus inter-key midpoints for the production fixture.

## 6. W5-A5 — Animated GLB export and engine contract

Keep armature_export::glb and glb_textured outputs unchanged when animation not requested. Add an opt-in animated GLB export API accepting validated rig, influences, clips, optional existing surface bundle and proxy inclusion policy. Use a proper rotation C=[x,z,-y] consistently for positions, normals, tangents, joint translations and orientations (R_g=C R_w C^-1), inverse bind matrices and animation channels. Preserve glTF UV convention and texture bindings, part names, attachment extras and shader fire frame metadata. Do not conflate UV-derived tangent sign with coordinate handedness.

- Support standard glTF 2.0 skins, nodes, joints, JOINTS_0 (unsigned byte/short as appropriate), WEIGHTS_0 (float or explicitly normalized supported encoding), inverseBindMatrices (MAT4 float, column-major), animations.samplers/channels, correct accessor counts/types/bounds/alignment and node hierarchy. Include all ancestors; indices in JOINTS_0 index skin.joints, not arbitrary global node numbers. Keep mesh nodes and joint hierarchy consistent so bind geometry is not double transformed. Either implement rigid parts as one-weight skin or explicit rigid node attachment with correct local rest transform; choose one documented default and test equivalence, no mixing that breaks importer. Prefer one-weight skin for consistency, subject to actual engine support.
- Inverse bind and pose validation in a separate independent GLB parser/check script or standard validator. Reconstruct evaluated vertices from exported skin/accessors and compare with internal evaluator at known frames. Test nontrivial parent rotation and transformed normal. Check one-way metadata and texture provenance across UV seam splitting. Export both textured and untextured animated forms if practical; do not require textures for animation tests.
- Inspect the exact UZDoom fork/importer and document support for GLB skins/animation names, sampling, vertex weights, joint limit, texture/normal convention, proxies and animation control. Record repo commit/source paths. If unsupported, still produce standards-compliant GLB and describe engine adapter separately; do not modify game repo. A live engine test and Blender inspection are external acceptance steps; no simulated claim of runtime compatibility.
- Keep normal-map convention review from Wave 4 explicitly open: UZDoom derivative frames versus exported tangents and green-channel sign require an asymmetric directional test. Do not change the Wave 4 convention silently.

## 7. W5-A6 — CLI and bounded execution

Proposed interfaces (finalize help/documentation before implementation):
```sh
armature rig helmet_cuirass out/djinn-rig
armature animate helmet_cuirass out/djinn-anim.glb --rig out/djinn-rig
armature animate helmet_cuirass out/djinn-textured-anim.glb --rig out/djinn-rig --surface out/combined-surface
armature pose helmet_cuirass out/pose-check --rig out/djinn-rig --clip LOOK_LEFT --frame 12
armature validate-rig helmet_cuirass --rig out/djinn-rig
armature check-motion helmet_cuirass out/motion-report --rig out/djinn-rig
```
Use existing fixture registry; no breaking changes to condition, compare, unwrap, bake, reproject, sockets or build. For combined surface output, use its own matching UV/bake/texture bundle, never concatenate independently packed helmet/cuirass atlases without remapping. Support small atlas or untextured smoke if combined 2K budget is insufficient.

Set explicit limits for joints, influences, clips, channels, samples, posed vertices, GLB bytes, collision candidates and output size. Use checked arithmetic before allocating; proposed ceilings 128 joints, 64 clips, 4 influences, 4096 frames/clip, 256 MiB working-buffer budget with configurable override. Stream previews one pose/view at a time, do not retain entire clip geometry or render buffers. Validate stale rig/geometry/surface bindings before touching output. Preserve safe publication and foreign directory refusal from prior waves; never silently overwrite candidate files. Use deterministic stable order and same-target byte repeatability; cross-platform floating point differences reported, not mistaken for failures.

## 8. W5-A7 — Acceptance matrix

| Requirement | Evidence |
|---|---|
| Rest preservation | existing cuirass and helmet static GLBs and default conditioning unchanged on same target; posed bind vertices agree |
| Rig math | analytical transform tests and independent GLB skin reconstruction |
| Rigid articulation | all designated armor and proxy parts preserve shape and follow named joints |
| Weighted deformation | synthetic two-joint strip/limb; explicit limitations and seam duplicate weights |
| Motion safety | clearance report with actual geometry pairs, sampled frames, failure location and pose sheets |
| Animation | six named clips, fps/frame/event semantics, loop and interpolation checks |
| Export | GLB structural validation plus independent decoded pose comparison, texture preservation if supplied |
| Portability | cargo test/build --workspace --locked --offline; fmt and strict Clippy on touched crates; all Linux/macOS/Windows stable and 1.75 CI legs, report skipped ones |
| Determinism | same-target repeated animated GLB, rig and report byte comparison |
| Engine | source inspection with exact commit; distinguish actual UZDoom/Blender test from remaining external work |
| Resource budgets | record wall time, peak RSS, file size, joint/vertex/clip counts and rejected limit tests |

Deliver reproducible command sequences, small representative previews, game/master rig correspondence, animated GLBs and rig/clip metadata, motion contact sheets, known limitations and performance report. Do not commit large generated bundles. Report metrics from actual runs, including any Wave 4 coverage or RSS changes due to part-aware fixes. Reviewers should test a deliberately malformed rig and invalid material/part reprojection regression in addition to happy paths.

Wave 5 merge gate: architecture review, independent tests, and owner approval. A full Djinn with arms, legs, footsteps, attacks and shader runtime is not implied by this partial assembly. After this wave, complete modular creature construction and production animation in an asset-specific follow-up, then consider Wave 6 scripting/GUI/distribution separately.
