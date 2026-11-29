# Foundation milestones

1. Static scene contract, bounded shell construction, structural Cuirass 01 port, GLB export, tests (this PR; compile validation pending).
2. Gemini R1 CPU renderer and conditioning passes. Independent task; see renderer-handoff.
3. Geometry: ornamental inlays, molding sweeps, capped lofts, robust booleans evaluated behind an interface; add actual Cuirass 01 silhouette/size regression and shader proxies. Helmet prototype follows.
4. UVs and normals, baking, diffusion projection and seam checks; independent of shader effects.
5. Skeleton, named attachment transforms, rigid and weighted skin, clips, collision/clearance tests.
6. CLI scripts, optional GUI, cross-platform prebuilt releases, offline distribution. No GPU requirement.

No library adoption without a small reproducible test, license review and memory/performance measurements. No Blender runtime dependency. Do not change Null Run or Leviathan from this repo.
