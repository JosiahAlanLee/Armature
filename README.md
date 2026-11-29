# Armature

Headless, CPU-first procedural asset compiler for articulated game assets. Initial development fixture: Null Run's Armored Djinn cuirass.

## Foundation (draft)

Dependency-free Rust workspace; static scene validation, sealed parametric shells, structural cuirass fixture and GLB 2.0 export. This is not yet a production modeler or a complete cuirass port. No runtime Python, Blender or GPU needed.

```sh
cargo test --workspace --offline
cargo run -p armature-cli --offline -- validate cuirass
cargo run -p armature-cli --offline -- build cuirass cuirass.glb
cargo run -p armature-cli --offline -- build cuirass cuirass-master.glb --master
cargo build --release --offline
```

The master flag changes tessellation of structural panels, not ornamentation. GLB currently contains positions, triangles, PBR factors and named node metadata only. Normals, UVs, shader proxy meshes, skeletons and clips are not implemented. Build and integration verification pending.

- [Scene contract](docs/scene-contract.md)
- [Gemini renderer handoff](docs/renderer-handoff.md)
- [Roadmap](docs/roadmap.md)

No license selected yet; repository owner to decide.
