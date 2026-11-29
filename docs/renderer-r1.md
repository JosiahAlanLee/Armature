# Renderer R1 — Isolated CPU Orthographic Rasterizer (`armature-render`)

Implements `docs/renderer-handoff.md` against `docs/scene-contract.md` v0.1 with zero external crate dependencies (`armature-render` depends solely on `armature-core`, with `armature-geometry` in `[dev-dependencies]` for fixtures and examples).

## Camera & Projection Contract

- **World space**: Right-handed, `+X` forward, `+Y` left, `+Z` up, map units (`32 units/m` in Null Run).
- **Explicit basis**: `right = normalize(up_hint × toward_camera)`, `up = normalize(toward_camera × right)`.
- **Six cardinal views** (`CardinalView::ALL`):
  - `front`: `toward_camera = [+1, 0, 0]`, `up_hint = [0, 0, +1]` (`right = [0, +1, 0]`, `up = [0, 0, +1]`)
  - `back`: `toward_camera = [-1, 0, 0]`, `up_hint = [0, 0, +1]` (`right = [0, -1, 0]`, `up = [0, 0, +1]`)
  - `left`: `toward_camera = [0, +1, 0]`, `up_hint = [0, 0, +1]` (`right = [-1, 0, 0]`, `up = [0, 0, +1]`)
  - `right`: `toward_camera = [0, -1, 0]`, `up_hint = [0, 0, +1]` (`right = [+1, 0, 0]`, `up = [0, 0, +1]`)
  - `top`: `toward_camera = [0, 0, +1]`, `up_hint = [-1, 0, 0]` (`right = [0, +1, 0]`, `up = [-1, 0, 0]`)
  - `bottom`: `toward_camera = [0, 0, -1]`, `up_hint = [+1, 0, 0]` (`right = [0, +1, 0]`, `up = [+1, 0, 0]`)
- **Common framing**: `six_view_cameras` shares identical `center`, `pixel_size`, `sensor_distance`, `near`, and `far` across all six views.
- **Image sampling & reprojection**:
  - Top-left origin, `px` increases right (`0..width`), `py` increases down (`0..height`, so image `y` decreases up), sampled at pixel centers `(px + 0.5, py + 0.5)`.
  - `sensor_origin = center + sensor_distance * toward_camera`.
  - `u = ((px + 0.5) - 0.5 * width) * pixel_size`, `v = (0.5 * height - (py + 0.5)) * pixel_size`.
  - `world_point = sensor_origin + u * right + v * up - depth * toward_camera`.

## Conditioning Pass Encodings (Single Visibility Test)

All passes are written inside the same visibility/depth update (`d < depth_buf[pix]`):

1. **Linear depth (`<view>_depth.f32`)**: Raw little-endian IEEE-754 `f32` buffer in map units (`depth = dot(sensor_origin - p, toward_camera)`). Origin `0.0` lies on `sensor_origin`, increasing positively along `-toward_camera`. Background is `+Infinity` (masked separately by `<view>_silhouette.png`). Never normalized per view.
2. **World-space flat normals (`<view>_normal_world.png`)**: 8-bit RGBA PNG. Outward CCW cross-product unit normal `n = normalize((b - a) × (c - a))` encoded as `RGB = round(clamp(0.5 * n + 0.5, 0.0, 1.0) * 255.0)`, `A = 255` on foreground; `[0, 0, 0, 0]` on background.
3. **Material ID (`<view>_material_id.png`)**: Lossless 8-bit RGBA PNG storing exact little-endian `u32` bytes `[b0, b1, b2, b3]` (`0` background, `material_index + 1` foreground; never reassigned). Round-trip verified via `encode::decode_material_id_png`.
4. **Silhouette mask (`<view>_silhouette.png`)**: 8-bit grayscale PNG (`0` background, `255` foreground).
5. **Flat-shaded color (`<view>_flat_color.png`)**: Optional deterministic camera-locked flat-shaded preview converting linear `Material::base_color` irradiance to sRGB (`A = 0` on background).
6. **Manifest (`conditioning_manifest.json`)**: Full material table, per-view camera matrices/extents, foreground depth ranges, and exact reprojection formulas.

## Determinism, Edge Rule & Clipping

- **Shared-edge watertightness**: Projected edge functions sort endpoints lexicographically before evaluating in `f64` so opposite half-edges satisfy `w(q, p, m) == -w(p, q, m)` bit-identically, paired with the exact top-left fill rule (`dy > 0 || (dy == 0 && dx < 0)`).
- **Explicit clipping**: Canonical-endpoint 3D Sutherland-Hodgman polygon clipping against `[near, far]` depth planes prior to 2D viewport bounding-box clamping.
- **Tie rule**: Strict `d < best_depth` resolves exact coplanar ties deterministically to the earliest `(part_index, triangle_index)` in `Scene::parts`.
- **Bounds**: `RenderLimits` enforces checked `width * height <= max_pixels` and `armature_core::Limits` scene validation prior to allocation.

## Known R1 Limitations

- Orthographic projection only (no perspective camera in R1).
- Flat per-triangle geometric normals only per `scene-contract.md` v0.1 (no smooth vertex normals, UVs, skinning, or shader effects).
- Single-threaded raster loop by design for deterministic simplicity and ~28 MiB streaming RSS at `1024×1024`.
- Pure-Rust PNG encoder uses fixed-Huffman LZ77 (`BTYPE = 01`) with `None`/`Sub`/`Up` row filtering rather than dynamic-Huffman/Paeth compression.
- `armature-cli` subcommand wiring is left separate per `docs/renderer-handoff.md` (*"CLI integration follows review"*); invoke the standalone conditioning/benchmark harness via `cargo run --release --offline -p armature-render --example cuirass_r1`.

## Verified Benchmarks & Foundation Check (2026-11-29)

- **Environment**: Linux 6.12.105+ `x86_64` (`Intel(R) Xeon(R) Platinum 8481C`, 2 vCPUs, 7.8 GiB RAM), `rustc 1.100.1 (20ddd0171 2026-11-25)` / LLVM 23.1.5, `--release` (`lto = "thin"`, `codegen-units = 1`), `--offline`.
- **Foundation (`matrix/foundation` @ `aa9426c`)**: `RUSTFLAGS="-D warnings" cargo test --workspace --offline` and `cargo build --release --offline` pass with 0 compiler warnings; exported `cuirass.glb` (`159,168` B, `8,152` tris) and `cuirass-master.glb` (`725,032` B, `39,584` tris) pass glTF 2.0 chunk, alignment, index-range, and `[x, z, -y]` bounds checks (note: `armature-geometry/src/lib.rs:47` `fn panel` triggers `clippy::too_many_arguments` at 8/7 args under strict clippy).
- **Cuirass rasterization & streaming conditioning export (`cuirass_r1`)**:
  - `cuirass` (`master = false`, `22` parts, `4,120` vertices, `8,152` tris):
    - `512×512` (6 views): `45.82 ms` total (`7.64 ms/view`)
    - `1024×1024` (6 views): `148.05 ms` total (`24.67 ms/view`); full 6-view raster + PNG/f32/JSON disk write `615.71 ms`; streaming peak RSS (`VmHWM`) `41.22 MiB`
  - `cuirass --master` (`master = true`, `22` parts, `19,836` vertices, `39,584` tris):
    - `512×512` (6 views): `65.90 ms` total (`10.98 ms/view`)
    - `1024×1024` (6 views): `172.64 ms` total (`28.77 ms/view`); full 6-view raster + PNG/f32/JSON disk write `658.91 ms`; streaming peak RSS (`VmHWM`) `41.78 MiB`
