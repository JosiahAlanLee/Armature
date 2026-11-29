# Gemini work package R1 — CPU orthographic rasterizer

Branch from the reviewed foundation. Own crates/armature-render and renderer-specific tests; avoid simultaneous edits to core. CLI integration follows review.

Inputs: armature_core::Scene, validated against Limits. Render one view at a time from explicit camera parameters (world center, orthonormal right/up/toward-camera basis, pixel size, width/height). Use a common fixed scale and center across six views; report actual camera metadata. Front camera toward +X, back -X, left +Y, right -Y, top +Z, bottom -Z. Camera basis should be right = up × toward_camera, corrected up = toward_camera × right, with explicit top/bottom up hint. Image x increases right, y decreases up.

Outputs from exactly the same visibility/depth test:
- linear depth in map units (define origin and sign; background mask separate), float buffer;
- world-space geometric unit normals (document encoding to PNG);
- material ID as u32 (0 background, index+1 foreground, lossless);
- silhouette mask;
- optional flat-shaded color.

Use pixel centers, deterministic edge/tie rule, explicit clipping and bounded allocations, no GPU/Blender. ShaderProxy excluded unless explicitly requested. Pixel output encoding can be separate from rasterizer; pure Rust PNG library may be evaluated with pinned/vendor dependencies. Don't normalize depth per view silently. No postprocessing that misaligns passes.

Tests: overlapping triangles, winding, clipping, shared edges, exact depth and ID, proxy exclusion, six camera orientations, deterministic repeated output, bounded oversized requests. Benchmark 512² and 1024² on cuirass, report CPU/memory/compiler/OS. Validate zero unexpected holes on simple closed fixture. Keep renderer API simple; no egui or GPU in R1.

Acceptance: cargo test --workspace; one conditioning set for each of six cameras, metadata sufficient for reprojecting texture candidates; report performance and known limitations.
