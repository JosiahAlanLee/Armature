# Armature

Headless, CPU-first procedural asset compiler for articulated game assets. Initial development fixture: Null Run's Armored Djinn cuirass.

## Workspace & Wave 2 CLI

Dependency-free Rust workspace (`edition = "2021"`, `rust-version = "1.75"`) providing static scene validation, sealed parametric shells, GLB 2.0 export, six-view orthographic CPU conditioning, and shared-camera geometry comparison. No runtime Python, Blender, network, or GPU required.

```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
cargo run -p armature-cli --release --offline -- validate cuirass
cargo run -p armature-cli --release --offline -- build cuirass out/cuirass.glb
cargo run -p armature-cli --release --offline -- build cuirass out/cuirass-master.glb --master
cargo run -p armature-cli --release --offline -- condition cuirass out/game --size 1024
cargo run -p armature-cli --release --offline -- condition cuirass out/master --size 1024 --master --camera-normals --material-masks
cargo run -p armature-cli --release --offline -- compare cuirass out/compare --size 1024
```

Fixtures are constructed procedurally in memory (arbitrary GLB import is not yet implemented). `--master` increases structural shell tessellation (`39,584` vs `8,152` triangles); ornamentation, UVs, vertex normals, skeletons, and animation clips remain scheduled for subsequent milestones. `condition` and `compare` render one view at a time within a configurable working-buffer budget (`128 MiB` default via `--max-memory-mib`). Use a new or empty output directory, or an existing Armature bundle with only files listed in its manifest.

- [Scene contract v0.1](docs/scene-contract.md)
- [Original renderer handoff (R1)](docs/renderer-handoff.md)
- [Renderer R1 baseline notes](docs/renderer-r1.md)
- [Renderer Wave 2 pipeline & acceptance report](docs/renderer-wave2.md)
- [Wave 3 geometry implementation brief](docs/wave3-geometry-brief.md) (planned)
- [Roadmap](docs/roadmap.md)

No license selected yet; repository owner to decide.
