# Armature development roadmap

## Completed baseline
- Wave 1 (PR #1): static scene contract v0.1, bounded parametric shells, structural cuirass, GLB export, CPU renderer.
- Wave 2 (PR #2): CLI conditioning and comparison, bounded codecs, memory budgets, diffusion-compatible passes, CI configuration.
- PR #3: protected bundle publication, concurrent staging reservation, comparison output budgets. Linux and Apple Silicon local verification documented; cancelled CI runs are not passing evidence; Windows verification outstanding.
- Wave 3 (PR #4, PR #5): reusable modeling kernel (lofts, parallel-transport sweeps, variable-thickness shells, true recessed panels, `armature.sockets.v0.1`), hollow Armored Djinn `helmet` + gorget + `visor_void_proxy` fixture, regression evidence ([report](geometry-wave3.md)).
- Wave 4 (PR #6, PR #7): `armature.surface.v0.1` normal/tangent/UV contract, UV charts and deterministic 2K packing, BVH master-to-game baking, `PPM P6` diffusion reprojection with `material_tile` fallback and seam repair, textured GLB 2.0 export, and `2048²` peak-RSS hardening ([brief](wave4-surface-brief.md), [report](surface-wave4.md)).

## Current / Next
- **Wave 5 — Articulation:** [implementation brief](wave5-articulation-brief.md) and [implementation report](articulation-wave5.md). Versioned `armature.rig.v0.1` / `bindings.v0.1` / `animation.v0.1` / `pose.v0.1` / `motion.v0.1` contracts, rigid armor and `visor_void_proxy` attachments, weighted LBS skinning (`deformable_limb`), dual-BVH 3D triangle clearance audit (`410` poses, `0` unexpected intersections), animated GLB 2.0 export with independent pose reconstruction verification, and `uzdoom-nullrun` IQM v2 engine ingestion audit.
- **Authoring (2026-11-30 dogfood follow-up):** `armature.recipe.v0.1` JSON recipes accepted by every CLI command, recipe rigs (joints, hinge/offset clips) through `rig`/`animate`/`pose`/`check-motion`, public lathe and circle/ellipse helpers, owned socket strings, `--metres` GLB export, material-family procedural tiles ([guide](recipes.md)).
- Wave 6 — Engine bridge, usability, and distribution: GLB 2.0 -> IQM v2 + `MODELDEF` converter for `uzdoom-nullrun`, live asymmetric normal-map lighting check, recipe extensions (more shape kinds, booleans, multi-axis tracks), optional GUI, and prebuilt offline binaries.

Maintenance can proceed separately: external GLB import/comparison, cross-platform CI runner verification. No library adoption without a reproducible test, license review and memory/performance measurements. No Blender runtime dependency. Do not change Null Run or Leviathan from this repo.
