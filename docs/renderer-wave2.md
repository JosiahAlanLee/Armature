# Renderer Wave 2 — CLI Integration, Diffusion Conditioning & Geometry Comparison

- **Branch**: `gemini/wave2-render-pipeline`
- **Base (`origin/main`)**: `b75c1af03e90f58d67811fdd3aacb0aab5f5fb12` (merged PR #1; zero intervening changes to `docs/scene-contract.md` v0.1, `armature-core`, `armature-geometry`, or `armature-export`)
- **Dependency & ownership boundary**: `armature-cli -> armature-render -> armature-core` (`armature-geometry` in `[dev-dependencies]` of `armature-render` only; zero runtime crates.io dependencies; `armature-core`, `armature-geometry`, and `armature-export` untouched)

## 1. CLI Interface & Atomic Output Policy (`W2-R1`)

`armature` constructs procedural fixtures in memory (arbitrary GLB import is not part of Wave 2) and exposes four subcommands:

```sh
armature validate cuirass [--master]
armature build cuirass <output.glb> [--master]
armature condition cuirass <out_dir> [--size <px>] [--master] [--include-shader-proxies] \
    [--no-flat-color] [--no-material-palette] [--no-depth-gray16] [--depth-range <scene|clip>] \
    [--camera-normals] [--material-masks | --material-mask-ids <id,id,...>] [--max-memory-mib <mib>]
armature compare cuirass <out_dir> [--size <px>] [--framing <union|reference>] \
    [--include-shader-proxies] [--no-diff-masks] [--max-memory-mib <mib>]
```

- **Pre-flight validation**: Arguments, scene validity (`Scene::validate`, closed positive-volume `Role::Surface` shells), mask IDs, and aggregate memory/output byte budgets are checked before allocating raster buffers or touching `<out_dir>`.
- **Staging & overwrite policy (`publish_staged_dir`)**. Each output reserves a sibling staging directory named `.armature_stage_<name>`. The manifest is written last. A destination must be new, empty, or an Armature bundle containing only regular files named in its manifest. A successful rerun replaces the bundle and removes obsolete passes. If publication fails after moving the previous bundle, Armature attempts to restore it. If restoration fails, the error gives the preserved backup path. Paths naming files, `.`, `..`, `/`, or an ancestor of the working directory are rejected.

## 2. Bounded Memory Accounting & Codec Hardening (`W2-R2`)

- **Working-buffer & output budgets (`RenderLimits`, `estimate_working_set_bytes`)**:
  - Default `max_working_bytes`: `128 MiB` (`134,217,728` B), configurable via `--max-memory-mib <mib>` or `RenderLimits::with_max_working_bytes`.
  - The default `max_output_bytes` is `512 MiB` and scales to `max(512 MiB, 4 * max_working_bytes)` for larger jobs. Conditioning and comparison check their encoded pass bounds and a 64 KiB manifest allowance before rendering.
  - Pre-allocation checked arithmetic sums concurrently retained `RenderPass` buffers (`P * 25` B with `flat_color`, `P * 21` B without) plus peak single-pass encoder staging, PNG scanline filter buffers, `256 KiB` LZ77 hash tables, and worst-case `9/8` fixed-Huffman output bounds.
  - At `1024×1024`, streaming six-view conditioning estimates `~37.8 MiB` working memory (fits comfortably inside `128 MiB`), whereas `render_six_views` retaining all six `1024²` views (`150.0 MiB`) or a `4096²` single view (`>400 MiB`) is rejected upfront with an actionable diagnostic unless a higher budget is explicitly passed.
  - Note: `max_working_bytes` bounds estimated raster/encoder heap buffers, distinct from total OS process RSS (`VmHWM` includes binary text, stack, and allocator arenas; measured at `36.7–42.7 MiB` for `1024²` streaming runs on Linux `x86_64`).
- **Hardened `decode_material_id_png_with_limits` (`DecodeLimits`)**:
  - Supports the Armature non-interlaced RGBA8 stored/fixed-Huffman DEFLATE subset only (not a general-purpose PNG decoder).
  - Enforces `max_width`, `max_height`, `max_pixels`, `max_compressed_bytes`, and `max_decompressed_bytes` prior to allocation, requires `IHDR` first/unique and `IEND` last with zero trailing bytes, validates every chunk CRC-32 and cumulative `IDAT` size, caps initial output capacity at `64 KiB`, and checks `hard_cap` before every literal, stored block, and LZ77 back-reference expansion alongside `Adler-32` and exact scanline byte length.

## 3. Conditioning Products & Manifest v0.2 (`W2-R3`)

All v0.1 data products retain their exact filenames and encodings (`<view>_depth.f32`, `<view>_normal_world.png`, `<view>_material_id.png`, `<view>_silhouette.png`, optional `<view>_flat_color.png`). Note that `<view>_material_id.png` packs raw little-endian `u32` bytes `[b0, b1, b2, b3]` into RGBA8 (`b3 == 0` for IDs `< 2^24`), so consumers must read raw unpremultiplied channels rather than alpha-compositing it.

Wave 2 adds four separately named, pixel-aligned conditioning products from the exact same visibility winner:

1. **Opaque material palette (`<view>_material_palette.png`, `RGB8`, enabled by default)**: Background `0` maps to `[16, 18, 22]` (`#101216`). Foreground IDs `1..=16` use a curated high-contrast palette and IDs `>= 17` use a deterministic 3D plastic-constant HSV sequence with explicit collision verification (tested collision-free through `4,096` materials). `conditioning_manifest.json` maps each material's exact `id` to `palette_rgb` and `palette_hex`.
2. **Shared-range diffusion depth (`<view>_depth_gray16.png`, big-endian `Gray16`, enabled by default)**: Uses one shared `[min_depth, max_depth]` range across all six views (`shared_scene_bounds` by default, or `shared_camera_clip`), never silently normalized per view. Background (`silhouette == 0`) is `0`; foreground (`silhouette == 255`) maps linearly to `1..=65535` with **near = bright (`65535` at `min_depth`)** and **far = dark (`1` at `max_depth`)**. Reconstruction for `q in 1..=65535`: `depth = reconstruct_offset + reconstruct_scale * q`, with `max_abs_quantization_error = 0.5 * (span / 65534.0) + max_depth * f32::EPSILON` recorded in `depth_gray16_quantization`. Raw `<view>_depth.f32` remains authoritative.
3. **Opaque camera-space normal preview (`<view>_normal_camera.png`, `RGB8`, opt-in via `--camera-normals`)**: Maps `R = +right`, `G = +up`, `B = +toward_camera` via `round(clamp(0.5 * c + 0.5, 0.0, 1.0) * 255.0)` on foreground and `[128, 128, 255]` on background. World-space `<view>_normal_world.png` is unchanged.
4. **Streaming grayscale material masks (`<view>_mask_mat_<id>_<name>.png`, `Gray8`, opt-in via `--material-masks` or `--material-mask-ids`)**: `255` where `material_id == id`, `0` elsewhere, streamed one reusable single-channel buffer at a time (`max_material_masks = 64` default).

Retained (`write_conditioning_set_with_options`) and streaming (`render_and_write_conditioning`) writers share a single consolidated `build_conditioning_manifest_json` implementation (`schema: "armature.conditioning.v0.2"`, `compatible_with: "armature.conditioning.v0.1"`), tested for byte-for-byte output equivalence.

## 4. Shared-Camera Geometry Comparison (`W2-R4`)

`armature_render::compare` renders `reference` and `candidate` scenes with identical six-view cameras derived from either `FramingPolicy::UnionBounds` (default) or `FramingPolicy::ReferenceBounds`, rejecting any `RenderPass` pair whose camera or dimensions differ:

- **Empty-mask policy (`OverlapStatus`)**:
  - `both_empty` (`union_pixels == 0`): `silhouette_iou = null`, `depth_* = null`.
  - `disjoint` (`union_pixels > 0`, `intersection_pixels == 0`): `silhouette_iou = 0.0`, `depth_* = null` (distinguishes non-overlapping geometry from zero depth error).
  - `overlapping` (`intersection_pixels > 0`): exact `silhouette_iou`, signed `area_diff_pixels` / `area_diff_map_units2`, and `depth_mae`, `depth_rmse`, `depth_max_abs_err` over jointly occupied foreground pixels.
- **Out-of-frame reporting**: Per-view `viewport_outside_vertices` and `depth_clipped_vertices` are recorded for both scenes (`any_out_of_frame` at summary level).
- **Difference masks (`<view>_diff_mask.png`, `RGB8`)**: `[16, 18, 22]` background, `[64, 196, 120]` overlap, `[232, 92, 74]` reference-only, `[78, 148, 242]` candidate-only.

### Measured Game (`8,152` tris) vs Master (`39,584` tris) Cuirass (`1024×1024`, `union_bounds`)

| View | Silhouette IoU | Ref Pixels | Cand Pixels | Area Diff (px) | Joint Depth MAE (map u) |
|---|---:|---:|---:|---:|---:|
| `front` | 0.998513 | 536,064 | 536,618 | +554 | 0.027857 |
| `back` | 0.998513 | 536,064 | 536,618 | +554 | 0.023049 |
| `left` | 0.993734 | 311,451 | 312,462 | +1,011 | 0.027032 |
| `right` | 0.993734 | 311,451 | 312,462 | +1,011 | 0.027032 |
| `top` | 0.987858 | 281,352 | 283,820 | +2,468 | 0.057755 |
| `bottom` | 0.987858 | 281,352 | 283,820 | +2,468 | 0.051166 |
| **Summary** | **0.993368 (mean) / 0.987858 (min)** | — | — | **+6,066** | **0.033112** (`max = 24.13` on 1-px chord edges) |

## 5. Portability, Benchmarks & Interoperability Evidence (`W2-R5`)

- **Host & toolchains executed**: Linux `6.12.105+` `x86_64` (`Intel(R) Xeon(R) Platinum 8481C`, 2 vCPUs, 7.8 GiB RAM), verified with **both** MSRV `rustc 1.75.0 (82e1608df 2023-12-21)` and stable `rustc 1.100.1 (20ddd0171 2026-11-25)` using committed v3 `Cargo.lock` (`--locked --offline`).
- **Secondary platforms**: `.github/workflows/ci.yml` defines offline matrix jobs for `ubuntu-latest` (`x86_64`), `macos-14` (`aarch64` Apple Silicon), and `windows-latest` (`x86_64`) across `stable` and `1.75.0`. macOS and Windows jobs were not executed locally on this Linux host and await GitHub Actions runner execution.
- **Formatting & Clippy status**:
  - `cargo fmt -p armature-render -p armature-cli -- --check` and `cargo clippy -p armature-render -p armature-cli --no-deps --all-targets --locked --offline -- -D warnings` pass with **0 diffs and 0 warnings**.
  - Pre-existing untouched foundation notes: `crates/armature-geometry/src/lib.rs:47` (`fn panel` has 8/7 args under `clippy::too_many_arguments`), and `armature-core`, `armature-geometry`, and `armature-export` retain their compact foundation formatting so this branch introduces zero whitespace conflicts against parallel geometry work.

### Benchmark Comparison (Same Host, `--release --offline`, 6 Views Streaming)

| Workload | Prior R1 Report | R1 Live Rerun (`b75c1af`) | Wave 2 (`gemini/wave2-render-pipeline`) | Delta vs R1 Rerun |
|---|---:|---:|---:|---:|
| Game (`8,152` tris) `512²` raster | 45.82 ms | 45.60 ms | 42.06 ms | -7.8% |
| Game (`8,152` tris) `1024²` raster | 148.05 ms | 146.20 ms | 140.57 ms | -3.9% |
| Game `1024²` R1 5-pass export + RSS | 615.71 ms / 41.22 MiB | 606.88 ms / 41.23 MiB | 575.99 ms / 36.74 MiB | -5.1% time / -10.9% RSS |
| Master (`39,584` tris) `512²` raster | 65.90 ms | 65.77 ms | 62.13 ms | -5.5% |
| Master (`39,584` tris) `1024²` raster | 172.64 ms | 170.61 ms | 165.81 ms | -2.8% |
| Master `1024²` R1 5-pass export + RSS | 658.91 ms / 41.78 MiB | 650.07 ms / 41.77 MiB | 715.28 ms / 37.26 MiB | +10.0% time / -10.8% RSS |
| Master `1024²` full 11-pass Wave 2 (67 files) | — | — | 1294.22 ms / 38.24 MiB | (`raster=167.8`, `R1_enc=496.9`, `W2_enc=503.4`, `IO=77.4` ms) |

- **External interoperability check**: Independently verified all 67 conditioning files (`out/master`) and 7 comparison files (`out/compare_game_vs_master`) using Python 3 stdlib (`json`, `struct`, `zlib` chunk CRC-32 & `IHDR` verification) plus `Pillow` (`PIL.Image`) and `NumPy`: exact `u32` IDs round-tripped from raw RGBA channels, `RGB8` palette & camera-normal previews decoded as 3-channel opaque `RGB`, `Gray16` depth reconstructed across all `2,265,800` foreground pixels with max error `0.0002131` map units (within the manifest's `f32`-inclusive error bound), and repeated runs into separate directories matched byte-for-byte (`diff -r` exit `0`).

## 6. Known Limitations & Wave 2 Task Acceptance Checklist

- **Known limitations**: CLI builds procedural fixtures in memory only (no external GLB loader yet); orthographic projection and flat per-triangle cross-product normals only per `scene-contract.md` v0.1; PNG decoder intentionally restricted to non-interlaced RGBA8 stored/fixed DEFLATE for `material_id` verification; macOS/Windows CI workflows await GitHub runner execution.
- [x] **W2-R1 CLI integration**: `armature condition` & `armature compare` wired with streaming execution, proxy support (verified on synthetic `ShaderProxy` fixture), atomic staging, stale-file removal, and negative CLI tests.
- [x] **W2-R2 Bounded rendering & codec hardening**: Checked working-set/output byte budgets (`128 MiB` default) enforced on single, retained-six-view, streaming, and comparison paths; bounded panic-free `decode_material_id_png_with_limits` tested against zip-bombs, huge headers, bad back-references, CRC/Adler corruption, and truncation.
- [x] **W2-R3 Diffusion-friendly outputs**: Preserved all v0.1 files while adding opaque `RGB8` palette, shared-range lossless `Gray16` depth, optional opaque `RGB8` camera normals, streaming `Gray8` material masks, and unified `armature.conditioning.v0.2` manifest.
- [x] **W2-R4 Geometry comparison**: Shared-framing (`union_bounds` / `reference_bounds`) comparison API + CLI with explicit `both_empty`/`disjoint`/`overlapping` policy, out-of-frame vertex reporting, lossless `RGB8` diff masks, and game-vs-master Cuirass 01 measurements.
- [x] **W2-R5 Portability, CI & benchmarks**: Zero runtime dependencies, v3 `Cargo.lock` verified under MSRV `1.75.0` and stable `1.100.1`, `.github/workflows/ci.yml` added, separated raster/encode/IO + RSS benchmarks recorded, and external Python/Pillow interoperability verified.
