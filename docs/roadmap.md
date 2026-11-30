# Armature development roadmap

## Completed baseline
- Wave 1 (PR #1): static scene contract v0.1, bounded parametric shells, structural cuirass, GLB export, CPU renderer.
- Wave 2 (PR #2): CLI conditioning and comparison, bounded codecs, memory budgets, diffusion-compatible passes, CI configuration.
- PR #3: protected bundle publication, concurrent staging reservation, comparison output budgets. Linux and Apple Silicon local verification documented; cancelled CI runs are not passing evidence; Windows verification outstanding.

## Next
- **Wave 3 — Modeling kernel:** [implementation assignment and acceptance criteria](wave3-geometry-brief.md). Lofting, sweeps, variable-thickness shells, true recessed panels, attachment metadata/proxy volumes, helmet and gorget fixture, regression evidence. Preserve cuirass baseline.
- **Wave 4 — Surface pipeline:** [implementation assignment and acceptance criteria](wave4-surface-brief.md). Explicit normals/UV schema, baking, diffusion projection, seam checks and material integration. External GLB import/geometry comparison to be scoped independently.
- Wave 5 — Articulation: named joint transforms, rigid and weighted skin, clips, clearance and collision checks.
- Wave 6 — Usability and distribution: scripting, optional GUI, prebuilt offline binaries and broader portability.

Maintenance can proceed separately: staging recovery, structural manifest validation, CI verification. No library adoption without a reproducible test, license review and memory/performance measurements. No Blender runtime dependency. Do not change Null Run or Leviathan from this repo.
