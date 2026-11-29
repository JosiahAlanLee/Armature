# Scene contract v0.1 (proposed freeze for renderer handoff)

- Right-handed, X forward, Y left, Z up, map units; the Null Run profile uses 32 units/m. No implicit rescaling. Mesh positions are world-space at rest. Export uses [x,z,-y] (Y-up, X-forward), matching the existing Cuirass 01 GLB convention.
- Triangles are outward CCW when seen from outside. Indices are u32, local to the mesh. No assumed welded topology across parts. Mesh parts have stable, unique ASCII identifiers, one material index, role Surface or ShaderProxy, and optional attachment identifier. Attachments are metadata only.
- Material base color is linear RGBA; metallic and roughness in [0,1]. Material order is stable and ID = index + 1; zero denotes background. Renderer must not reassign IDs. Shader proxies excluded by default.
- Static contract only: no UVs, vertex normals, transforms, skin, or animation yet. Derive flat normals by cross product; do not assume smooth surfaces. Future normals and per-corner UVs require explicit schema revision.
- Validate before rendering or export. Reject invalid indices, degenerate/nonfinite geometry, duplicate names, excessive counts. Edge incidence plus signed volume is a useful check for closed shells, not proof of manifoldness or no intersections.
- Determinism: stable part/face order, no randomized maps or unseeded procedural noise. Byte repeatability on same build target; cross-platform floating point trig may vary.
- Renderer must depend only on armature-core. No renderer -> geometry/export dependencies except dev dependencies for fixtures.
