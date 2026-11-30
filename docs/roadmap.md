# Armature development roadmap

## Completed baseline
- Wave 1 (PR #1): static scene contract v0.1, bounded parametric shells, structural cuirass, GLB export, CPU renderer.
- Wave 2 (PR #2): CLI conditioning and comparison, bounded codecs, memory budgets, diffusion-compatible passes, CI configuration.
- PR #3: protected bundle publication, concurrent staging reservation, comparison output budgets. Linux and Apple Silicon local verification documented; cancelled CI runs are not passing evidence; Windows verification outstanding.
- Wave 3 (PR #4, PR #5): reusable modeling kernel (lofts, parallel-transport sweeps, variable-thickness shells, true recessed panels, `armature.sockets.v0.1`), hollow Armored Djinn `helmet` + gorget + `visor_void_proxy` fixture, regression evidence ([report](geometry-wave3.md)).

## Current / Next
- **Wave 4 — Surface pipeline:** [implementation assignment](wave4-surface-brief.md) and [implementation report](surface-wave4.md). Explicit `armature.surface.v0.1` normal/tangent/UV contract, UV charts and deterministic 2K packing, BVH master-to-game baking, `PPM P6` diffusion reprojection with `material_tile` fallback and seam repair, textured GLB 2.0 export, and stale-stage PID recovery diagnostics.
- **Wave 5 — Articulation:** [implementation brief](wave5-articulation-brief.md). Versioned rig/clip contract, rigid armor and shader-proxy attachments, weighted skinning, pose evaluation and clearance checks, animated GLB export and upper-body Djinn fixture. The first implementation was lost before export; the surviving reference kit and its review are in the [implementation report](wave5-implementation-report.md).
- Wave 6 — Usability and distribution: scripting, optional GUI, prebuilt offline binaries and broader portability.

Maintenance can proceed separately: external GLB import/comparison, cross-platform CI runner verification. No library adoption without a reproducible test, license review and memory/performance measurements. No Blender runtime dependency. Do not change Null Run or Leviathan from this repo.
