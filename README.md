# Armature

Headless, CPU-first procedural asset compiler for articulated game assets. Built-in fixtures: Null Run's Armored Djinn `cuirass`, hollow `helmet` + gorget + shader proxy, and combined `helmet_cuirass` alignment assembly.

## Workspace & Wave 3 CLI

Dependency-free Rust workspace (`edition = "2021"`, `rust-version = "1.75"`) providing reusable procedural geometry primitives (lofts, parallel-transport sweeps, variable-thickness shells, cutout recesses, socket sidecars), GLB 2.0 export, six-view orthographic CPU conditioning, and shared-camera LOD comparison. No runtime Python, Blender, network, or GPU required.

```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
./target/release/armature validate cuirass --master
./target/release/armature validate helmet --master
./target/release/armature build helmet out/helmet.glb
./target/release/armature build helmet out/helmet-master.glb --master
./target/release/armature build helmet out/helmet-proxy.glb --proxies-only
./target/release/armature sockets helmet out/helmet-sockets.json
./target/release/armature condition helmet out/helmet-game --size 1024 --camera-normals --material-masks
./target/release/armature condition helmet out/helmet-master --size 1024 --master --camera-normals --material-masks
./target/release/armature condition helmet out/helmet-proxy --size 512 --include-shader-proxies
./target/release/armature compare helmet out/helmet-compare --size 1024
```

Fixtures are constructed procedurally in memory (arbitrary GLB import is not yet implemented; see `docs/geometry-wave3.md` for Wave 3 kernel architecture, tolerances, and `helmet` acceptance metrics). `--master` increases shell, sweep, and loft tessellation while preserving gross volume and material IDs; UVs, vertex normals, skeletons, and animation clips remain scheduled for subsequent milestones. `condition` and `compare` render one view at a time within a configurable working-buffer budget (`128 MiB` default via `--max-memory-mib`). Use a new or empty output directory, or an existing Armature bundle with only files listed in its manifest.

- [Scene contract v0.1](docs/scene-contract.md)
- [Original renderer handoff (R1)](docs/renderer-handoff.md)
- [Renderer R1 baseline notes](docs/renderer-r1.md)
- [Renderer Wave 2 pipeline & acceptance report](docs/renderer-wave2.md)
- [Wave 3 geometry implementation brief](docs/wave3-geometry-brief.md) (planned)
- [Roadmap](docs/roadmap.md)

No license selected yet; repository owner to decide.
