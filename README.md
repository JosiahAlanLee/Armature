# Armature

Headless, CPU-first procedural asset, surface, and articulation compiler for articulated game assets. Built-in fixtures: Null Run's Armored Djinn `cuirass`, hollow `helmet` + gorget + shader proxy, combined `helmet_cuirass` upper-body assembly, and weighted-skinning `deformable_limb`.

## Workspace & Wave 5 CLI

Dependency-free Rust workspace (`edition = "2021"`, `rust-version = "1.75"`) providing reusable procedural geometry primitives, six-view orthographic CPU conditioning, shared-camera LOD comparison, `armature.surface.v0.1` UV chart unwrapping, master-to-game BVH baking, visibility-aware diffusion reprojection (with seamless per-material tile fallback and 3D seam repair), `armature.rig.v0.1` skeletons/bindings/clips, dual-BVH 3D motion clearance verification, and static/textured/animated GLB 2.0 export. No runtime Python, Blender, network, or GPU required.

```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
./target/release/armature validate helmet --master
./target/release/armature build helmet out/helmet.glb
./target/release/armature condition helmet out/helmet-cond --size 512 --camera-normals --material-masks
./target/release/armature compare helmet out/helmet-compare --size 1024
./target/release/armature unwrap helmet out/helmet-uv --size 2048
./target/release/armature bake helmet out/helmet-bake --uv out/helmet-uv --ray-distance 0.5
./target/release/armature reproject helmet out/helmet-surface --uv out/helmet-uv --bake out/helmet-bake --emit-oracle out/helmet-cands --oracle-size 512
./target/release/armature build helmet out/helmet-textured.glb --surface out/helmet-surface
./target/release/armature rig helmet_cuirass out/djinn-rig
./target/release/armature validate-rig helmet_cuirass --rig out/djinn-rig
./target/release/armature animate helmet_cuirass out/djinn-animated.glb --rig out/djinn-rig
./target/release/armature pose helmet_cuirass out/djinn-pose --rig out/djinn-rig --clip LOOK_LEFT --frame 12 --size 512
./target/release/armature check-motion helmet_cuirass out/djinn-motion --rig out/djinn-rig
```

Fixtures are constructed procedurally in memory (arbitrary GLB import is not yet implemented). Untextured `build` preserves Wave 1–3 per-target GLB byte identity; `--surface <dir>` opts into `POSITION`/`NORMAL`/`TANGENT`/`TEXCOORD_0` and embedded `image/png` BaseColor/Normal/ORM maps; `animate` opts into glTF 2.0 `skins`, `JOINTS_0`/`WEIGHTS_0`, and `animations` (`256 MiB` default surface/rig working budget via `--max-memory-mib`).

- [Scene contract v0.1](docs/scene-contract.md)
- [Original renderer handoff (R1)](docs/renderer-handoff.md)
- [Renderer R1 baseline notes](docs/renderer-r1.md)
- [Renderer Wave 2 pipeline & acceptance report](docs/renderer-wave2.md)
- [Wave 3 geometry implementation brief](docs/wave3-geometry-brief.md) & [Wave 3 report](docs/geometry-wave3.md)
- [Wave 4 surface implementation brief](docs/wave4-surface-brief.md) & [Wave 4 report](docs/surface-wave4.md)
- [Wave 5 articulation implementation brief](docs/wave5-articulation-brief.md) & [Wave 5 report](docs/articulation-wave5.md)
- [Roadmap](docs/roadmap.md)

No license selected yet; repository owner to decide.
