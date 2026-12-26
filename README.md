# Armature

Headless, CPU-first procedural asset, surface, and articulation compiler for articulated game assets. Built-in fixtures: Null Run's Armored Djinn `cuirass`, hollow `helmet` + gorget + shader proxy, combined `helmet_cuirass` upper-body assembly, and weighted-skinning `deformable_limb`.

## Workspace & Wave 5 CLI

Dependency-free Rust workspace (`edition = "2021"`, `rust-version = "1.75"`) providing reusable procedural geometry primitives, six-view orthographic CPU conditioning, shared-camera LOD comparison, `armature.surface.v0.1` UV chart unwrapping, master-to-game BVH baking, visibility-aware diffusion reprojection (with seamless per-material tile fallback and 3D seam repair), `armature.rig.v0.1` skeletons/bindings/clips, dual-BVH 3D motion clearance verification, and static, textured and animated GLB 2.0 export, and animated IQM v2 export. No runtime Python, Blender, network, or GPU required.

```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
./target/release/armature validate helmet --master
./target/release/armature build helmet out/helmet.glb
./target/release/armature preview helmet out/helmet.png
./target/release/armature condition helmet out/helmet-cond --size 512 --camera-normals --material-masks
./target/release/armature compare helmet out/helmet-compare --size 1024
./target/release/armature unwrap helmet out/helmet-uv --size 2048
./target/release/armature bake helmet out/helmet-bake --uv out/helmet-uv --ray-distance 0.5
./target/release/armature reproject helmet out/helmet-surface --uv out/helmet-uv --bake out/helmet-bake --emit-oracle out/helmet-cands --oracle-size 512
./target/release/armature build helmet out/helmet-textured.glb --surface out/helmet-surface
./target/release/armature rig helmet_cuirass out/djinn-rig
./target/release/armature validate-rig helmet_cuirass --rig out/djinn-rig
./target/release/armature retarget helmet_cuirass out/djinn-retargeted --source-rig out/source-rig --target-rig out/djinn-rig --map retarget-map.json
./target/release/armature animate helmet_cuirass out/djinn-animated.glb --rig out/djinn-rig
./target/release/armature pose helmet_cuirass out/djinn-pose --rig out/djinn-rig --clip LOOK_LEFT --frame 12 --size 512
./target/release/armature check-motion helmet_cuirass out/djinn-motion --rig out/djinn-rig
```

Your own assets: write an `armature.recipe.v0.1` JSON file and pass its path wherever a command takes `<fixture>` ([recipe guide](docs/recipes.md)). Two examples ship in `examples/recipes/`: a caged bulkhead wall lamp, and a rigged wall throw switch that runs through `rig`, `animate` and `check-motion`:

```sh
./target/release/armature build examples/recipes/cage_lamp.json out/lamp.glb --metres
./target/release/armature rig examples/recipes/lever_switch.json out/switch-rig
./target/release/armature check-motion examples/recipes/lever_switch.json out/switch-motion --rig out/switch-rig
./target/release/armature animate examples/recipes/lever_switch.json out/switch.glb --rig out/switch-rig --metres
```

Look at what you made with `preview`, which draws a lit perspective picture in a second or two with shadows, reflections and see-through glass. It takes any fixture or recipe, plain or textured, at rest or in a clip:

```sh
./target/release/armature preview examples/recipes/cage_lamp.json out/lamp.png
./target/release/armature preview examples/recipes/leaded_glass.json out/turntable.png --turntable 8
./target/release/armature preview examples/recipes/lever_switch.json out/throw.png --clip THROW_ON
./target/release/armature preview examples/recipes/lever_switch.json out/pin.png --focus pivot_pin
```

Built-in fixtures are constructed procedurally in memory. Armature-generated GLBs are written in map units (32 u = 1 m); `--metres` on `build` and `animate` wraps the scene in one scaled node for glTF tools that expect metres. Untextured `build` preserves Wave 1–3 per-target GLB byte identity; `--surface <dir>` opts into `POSITION`/`NORMAL`/`TANGENT`/`TEXCOORD_0` and embedded `image/png` BaseColor/Normal/ORM maps; `animate` opts into glTF 2.0 `skins`, `JOINTS_0`/`WEIGHTS_0`, and `animations` (`256 MiB` default surface/rig working budget via `--max-memory-mib`).

## IQM v2 for UZDoom

```sh
armature rig recipe.json out/rig
armature animate recipe.json out/native.iqm --rig out/rig --format iqm
armature glb2iqm input.glb out/converted.iqm --fps 24
armature glb2iqm input.glb --list
armature glb2iqm z-up.glb out/z-up.iqm --up z
armature glb2iqm input.glb out/walk.iqm --clip WALK
```

Native IQM uses Armature's +X-forward, Z-up map units (32 units per metre).
The `.iqm` suffix also selects the format. Native meshes use the material name
with a `.png` extension for the engine skin. With `--surface <dir>`, surface
meshes store the atlas UVs and reference `base_color.png` by default. Use
`--atlas-skin <filename>` when packaging the atlas under another name. Place
the referenced skins where the engine can resolve them.

`glb2iqm` reads the default GLB scene. The default `--up y` converts
`[x, y, z]` to `[x, -z, y]`. With `--up z`, the source axes pass through
and unit scaling still applies. Authored node transforms apply in both modes.
When Z is less than half the largest horizontal extent, the converter warns
and reports the posed scene extents in the source axes. It uses Armature's declared map-unit scale when present, otherwise 32 units per
metre. Set `--map-units-per-unit` to override the multiplier for a particular
asset, including `--map-units-per-unit 1` for an unmarked GLB authored in map
units. The CLI prints the Z span across the exported poses in map units and
metres and warns outside 8–2000 map units. `--list` prints the resampled clips,
exported joints and posed bounding box without writing a file. `--clip NAME`
selects one exact clip name for export or listing. The converter uses triangle lists, strips or fans, and handles embedded
geometry accessors with byte strides, sparse overrides and normalized weights.
Material skin references come from the base-color image filename, or the
material name with a `.png` extension. Package the images separately. IQM
stores one UV set with the incoming V value and four byte-normalized weights.
The converter warns when it drops morphs, additional UV sets or influences,
and other vertex attributes.

Animations are baked at a fixed rate. Non-looping clips hold the endpoint if it
falls between ticks. Armature loop metadata is respected when present and
valid. UZDoom may interpolate between the baked frames. Both commands read back
the generated IQM and print the maximum posed-vertex error per clip at sampled
frames. Collapsed transforms with shear, required glTF extensions and external
geometry buffers are rejected. The output skeleton can contain up to 256
joints, including any generated rigid mesh joints.

- [Scene contract v0.1](docs/scene-contract.md)
- [Original renderer handoff (R1)](docs/renderer-handoff.md)
- [Renderer R1 baseline notes](docs/renderer-r1.md)
- [Renderer Wave 2 pipeline & acceptance report](docs/renderer-wave2.md)
- [Wave 3 geometry implementation brief](docs/wave3-geometry-brief.md) & [Wave 3 report](docs/geometry-wave3.md)
- [Wave 4 surface implementation brief](docs/wave4-surface-brief.md) & [Wave 4 report](docs/surface-wave4.md)
- [Wave 5 articulation implementation brief](docs/wave5-articulation-brief.md) & [Wave 5 report](docs/articulation-wave5.md)
- [Recipes: authoring assets in JSON](docs/recipes.md)
- [Animation retargeting and foot reports](docs/retargeting.md)
- [Roadmap](docs/roadmap.md)

Armature is licensed under the [BSD 3-Clause License](LICENSE).
