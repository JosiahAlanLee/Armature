# Wave 4 — Surface Pipeline, Baking, Diffusion Reprojection & Textured GLB Report

**Starting baseline SHA:** `255c6e17223bd52cdc2db8b8560e909d39d7865c` (merged [PR #6](https://github.com/JosiahAlanLee/Armature/pull/6), Wave 4 brief & review notes on top of Wave 3 [PR #5](https://github.com/JosiahAlanLee/Armature/pull/5) @ `814715cdbbe3b834e5ba589f116c9aaca296dcba`).

## 1. Architecture & Surface Contract (`armature.surface.v0.1`)

Wave 4 introduces `crates/armature-surface` (depending only on `armature-core` and `armature-render`, zero external crates, Rust 2021, MSRV `1.75.0`) and an opt-in `glb_textured` path in `crates/armature-export`, leaving `armature-core` public structs, `armature-geometry` meshes, conditioning/comparison `v0.2` schemas, and the legacy `armature_export::glb()` byte stream completely untouched.

### Coordinate, UV, Normal-Map & Engine Tangent Conventions (`W4-S1`, `11.4`, `11.5`)

- **UV Space (`TEXCOORD_0`)**: Top-left image origin `(0, 0)` with `+u` right in `[0, 1]` and `+v` down in `[0, 1]`, matching glTF 2.0 scanline order (`row = floor(v * H)`).
- **Normal-Map Y & Engine Tangent Basis (`11.4`)**: Direct inspection of [uzdoom-nullrun](https://github.com/JosiahAlanLee/uzdoom-nullrun) (`src/common/rendering/i_modelvertexbuffer.h` and `wadsrc/static/shaders/glsl/main.fp`) confirms that UZDoom's `FModelVertex` stores only `(x, y, z, u, v, packedNormal)` (no vertex tangents) and reconstructs tangents per fragment via UV derivatives (`cotangent_frame`) with `#define WITH_NORMALMAP_GREEN_UP` (`map.y = -map.y`) and `#define WITH_NORMALMAP_UNSIGNED` (`map * 255/127 - 128/127`). Armature therefore uses an explicit **non-MikkTSpace UV-derivative Gram-Schmidt basis** shared identically between the UV baker and `glb_textured`:
  - `T = normalize(orth(+dP/du, N))`, `B_up = tangent.w * (N × T)` aligned with `-dP/dv` (**OpenGL `+Y` up**, matching both glTF 2.0 and the diffusion-side normal tiles), and **neutral flat normal = linear RGB8 `[128, 128, 255]`** (`0.0` exact horizontal offset under `255/127` decoding).
  - Mirrored UV charts (`tangent.w == -1.0`) are rejected by default (`SmoothingPolicy::allow_mirrored_charts = false`) and supported behind explicit opt-in in unit tests.
- **Smoothing & Seam Splitting (`W4-S1`)**: Interior-corner-angle-weighted normals weld only within connected manifold smooth groups (`crease_angle_deg = 46.0°` default), splitting cleanly across part/material boundaries, non-manifold edges, and creases without splitting smooth normals across cylindrical UV seams (`split_at_uv_seams = false`). `flatten_part_for_glb` duplicates render vertices strictly when `(pos_idx, uv, normal, tangent)` tuples differ and applies the proper `[x, z, -y]` (`det = +1`) rotation to `POSITION`, `NORMAL`, and `TANGENT.xyz`.
- **Cryptographic Fingerprinting**: Pure-Rust RFC 6234 SHA-256 (`armature_surface::hash`) binds every `unwrap`, `bake`, and `surface` bundle to `scene_surface_fingerprint` (referenced `Role::Surface` materials + exact positions + connectivity) and `uv_fingerprint`, rejecting stale or mismatched bundles before work.
- **`Role::ShaderProxy` Stable Fire Frame (`11.5`)**: `visor_void_proxy` stays completely outside `Role::Surface` atlas allocation, AO/normal baking, and emission maps, while exporting deterministic cylindrical `[0, 1]²` `TEXCOORD_0` coordinates (`u` azimuth around `+X`, `v` elevation along `+Z`) and `extras.fire_frame` (`socket: "visor_cavity"`, `world_pivot: [0.65, 0, 85.2]`, `glb_pivot: [0.65, 85.2, 0]`) for the external drifting-noise fire shader.

## 2. UV Unwrapping, Baking & Reprojection Design (`W4-S2`–`W4-S4`, `11.2`, `11.3`)

- **UV Chart Segmentation & Packing (`W4-S2`)**: Smooth normal-cone BFS (`dot(n_tri, n_seed) >= 0.46`) partitions each `Role::Surface` part into quasi-developable patches projected onto right-handed metric tangent planes, recursively bisecting any patch that fails flip-free (`det < 0` in top-left UV) or 2D Sutherland-Hodgman positive-area overlap checks. Importance weights (`1.22×` on inlays/brow/portal/sternum, `1.00×` on primary armor, `0.72×` on pocket floors) scale charts into a deterministic Skyline packer with **`8 px` per-side padding at `2048²`** (`16 px` inter-island clearance, `4` safe mip levels; `4 px` at `1024²`, `2 px` at `512²`). Shared triangle edges yield zero intersection area and are not misclassified as overlaps.
- **Master-to-Game BVH Baker (`W4-S3`)**: Median-split AABB BVH over master `Role::Surface` triangles (`Role::ShaderProxy` excluded) casts bidirectional rays (`|t| <= 0.50 u` default, `--ray-distance`) requiring exact `part.name` correspondence and `dot(n_master_geom, n_low_geom) >= 0.35` (`--min-normal-cos`), preventing cross-portal, cross-material, and thin-wall opposite-face hits. Bakes linear RGB8 tangent normals, raw `height.f32` + scaled `height_gray16.png`, `bake_validity.png`, `bake_incompatible.png`, and 12-ray Fibonacci hemisphere AO in the `R` channel of `orm.png` (`G = roughness`, `B = metallic`), followed by chart-confined Voronoi gutter dilation.
- **Candidate Interchange, `N·L` Audit, Tile Fallback & Seam Repair (`W4-S4`, `11.2`, `11.3`)**:
  - Accepts lossless `PPM P6` (`RGB8`) and raw `.rgb8` via `armature.candidates.v0.1` (`candidates.json`). External PNG candidates convert outside Armature in one Pillow call:
    ```python
    from PIL import Image
    Image.open("front.png").convert("RGB").save("front_albedo.ppm", format="PPM")
    ```
    Conditioning palette colors govern classic CLIP-guided init brightness (`r = 0.999`) and act as base-albedo anchors.
  - Per view, `compute_ndotl_shading_correlation` measures foreground luminance correlation against `max(0, N_cam · L)` across 6 directional probes (`baked_shading_flagged` when `|r| >= 0.45`).
  - Back-projection enforces exact `f32` linear depth consistency, foreground silhouette, matching `material_id`, and a `3×3` discontinuity guard across silhouettes, material borders, and the `11.88 u` hollow helmet portal cliff. High-disagreement views (`L1 > 0.12`) use order-independent dominant-view selection rather than muddy averaging.
  - Unobserved/occluded texels (`CoverageClass::MaterialTileFallback = 2`, amber in `coverage_palette.png`) are filled via smooth rest-space triplanar projection (`|n|^4` blend) of per-material seamless tiles (`--candidates` `material_tiles` or `--procedural` tile-only mode) and are **never** counted as `observed` (`4/5`).
  - Shared 3D smooth edges split across UV charts within the same material undergo bounded `3 px` inward sparse consensus feathering (`base_color_pre_repair.png` vs `base_color.png`).

### External candidate registration

Generate the game-mesh conditioning inputs with `armature condition helmet input/conditioning --size 512 --surface-source`. Keep the original `conditioning_manifest.json` beside or below the directory holding `candidates.json`. The manifest records the receiving surface fingerprint and the projection cameras. Bind the candidate manifest to its exact bytes with SHA-256. For example:

```json
{
  "schema": "armature.candidates.v0.1",
  "fixture": "helmet",
  "topology_fingerprint": "<copy from conditioning_manifest.json>",
  "conditioning_manifest": "conditioning/conditioning_manifest.json",
  "conditioning_manifest_sha256": "<SHA-256 of the conditioning manifest file>",
  "views": [
    {
      "view": "front",
      "image": "front_albedo.ppm",
      "format": "ppm",
      "color_space": "srgb",
      "width": 512,
      "height": 512
    }
  ]
}
```

Declare each view by the source view name. The source camera is authoritative. An optional inline camera must agree with it. Keep the same pixel grid through diffusion and export. The manifest records camera and geometry provenance. A dimension-preserving image edit that moves the subject within the frame requires external alignment review.

Use a dedicated `--emit-oracle` directory. The oracle stages its files and accepts a new directory, an empty directory, or an earlier oracle bundle with its generated ownership manifest. Existing candidate directories without that marker are refused. Keep edited inputs in a separate candidate directory.

The reprojection buffer estimate reserves the atlas and retained bake maps before loading candidates, then accounts for RGB images, depth, normals, material IDs, silhouettes, and tiles. Textured GLB export checks the three atlas dimensions and validates their PNG chunks, checksums, and scanlines using Armature's non-interlaced RGB8 stored/fixed DEFLATE subset.

## 3. Acceptance Evidence & Production `2048²` Telemetry (`W4-S7`, `11.1`, `11.6`)

Verified offline (`--locked --offline`) on Linux `6.12.105+` `x86_64` (`Intel(R) Xeon(R) Platinum 8481C`, 2 vCPUs, `7.8 GiB` RAM) under **both** `rustc 1.75.0 (82e1608df 2023-12-21)` and `rustc 1.100.1 (20ddd0171 2026-11-25)`: **`38/38` workspace unit and integration tests pass** (`0` warnings under strict `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check`). Local Apple Silicon and Windows legs were not executed in this Linux sandbox; CI cancelled runs are not treated as passing.

### Per-Platform Legacy Untextured GLB Hashes (`11.1` — 100% Unchanged)

| Fixture | Bytes | Linux `x86_64` SHA-256 (verified `255c6e1` & Wave 4) | Apple Silicon `aarch64` SHA-256 (recorded in `11.1`) |
|---|---:|---|---|
| `cuirass.glb` | `159,168` | `741c612773c5882a0f1c50f82330ce4726ac3f37362ffa13cb9d3aa23b8c481d` | `b36677d1…56a3d2e` |
| `cuirass-master.glb` | `725,032` | `9a1f0f60d8cc7c0a2bfaca07f6c40959695f6e3f2c985738e1a7ab22d678dd66` | `052d28bd…b21072c` |
| `helmet.glb` | `173,376` | `4f6b4ba4082b6b5961c0d1817b197dc5644560a7357dee22b64e1ba73387a9de` | per-target trig float baseline |
| `helmet-master.glb` | `830,148` | `1bfe97ab7eb562b5ac3112eb1cb15bfbc63a5d031f2da5daf79afbc3fc34ac68` | per-target trig float baseline |

Unchanged `cuirass` `1024²` conditioning runtime is `1.185 s` (`34.62 MiB` peak RSS vs `1.12 s` Wave 3 baseline — `+5.8%`, well within the `25%` investigation threshold).

### `2048²` Production Surface Metrics (`helmet` & `cuirass`, `512²` 6-View Oracle + Tile Fallback)

| Metric | `helmet` (`2048²`, `pad = 8 px`) | `cuirass` (`2048²`, `pad = 8 px`) |
|---|---:|---:|
| UV islands / positive-area overlaps | `283` / **`0`** | `206` / **`0`** |
| Safe mip levels / subpixel faces | `4` / `0` | `4` / `0` |
| Atlas occupied UV fraction | `0.245` (`1,027,367` chart px + `732,872` gutter px) | `0.287` (`1,203,077` chart px) |
| Mean texels / map unit (`min..max`) | `18.69` (`13.6..23.1`) | `16.74` (`12.2..20.8`) |
| Sander `L2` stretch (`mean / max`) | **`1.0509`** / `1.41` | **`1.0273`** / `1.34` |
| Master->game valid bake texels | **`1,016,287 / 1,027,367` (`98.92%`)** | **`1,199,084 / 1,203,077` (`99.67%`)** |
| Bake rejected / ray misses | `9,594` / `1,486` | `2,236` / `1,757` |
| Observed texels (`6 × 512²` views) | `562,039` (`54.71%`) | `505,316` (`42.00%`) |
| `procedural_fallback:material_tile` px | `463,642` (`45.13%`) | `695,139` (`57.78%`) |
| Grazing/step rejected fallback px | `1,686` (`0.16%`) | `2,622` (`0.22%`) |
| `source_pixels_per_texel` (`512² -> 2K`) | `0.7969` mean (`0.4952..1.5705`) | `0.8614` mean |
| 3D seam linear-RGB MAE (`before -> after`) | **`0.00455 -> 0.00028`** (`-93.8%`) | **`0.00204 -> 0.00033`** (`-83.8%`) |
| Seam-expanded GLB vertices (`orig -> exp`) | `4,253` surf -> `7,023` (`7,299` w/ proxy) | `4,160` -> `6,462` |
| Textured GLB size (Linux SHA-256 prefix) | `2,609,700 B` (`369aa787…`) | `2,244,948 B` (`7365d2bf…`) |
| Stage wall times (`unwrap / bake / reproj / glb`) | `0.82 s / 11.26 s / 2.27 s / 0.04 s` | `0.77 s / 9.62 s / 2.25 s / 0.03 s` |
| Stage peak RSS (`unwrap / bake / reproj / glb`) | **`109.6 / 122.2 / 254.3 / 12.1 MiB`** (`<= 256 MiB`) | **`109.2 / 121.4 / 250.7 / 10.7 MiB`** (`<= 256 MiB`) |

- **Lower-coverage bake breakdown (`helmet`)**: All 28 primary structural, molding, and inlay parts achieve `>= 98.76%` valid master hits. The only parts below `95%` are the 7 thin recessed pocket floors (`facemask_cheek_floor_L/R` `79.1–79.3%`, `temple_recess_floor_L/R` `80.4–80.6%`, `gorget_front/back_floor` `80.5%`, `brow_recess_floor` `84.1%`), where curved game-vs-master chord shift along the `0.26–0.28 u` perimeter wall rightly triggers `min_normal_cos = 0.35` rejection (`701–1,401` px) instead of baking `90°` corner artifacts.
- **Reprojection footprint note (`11.3`)**: Projecting `512²` whole-fixture orthos into a `2048²` shared atlas yields `0.495–0.533` source pixels per atlas texel on `1.22×`-weighted inlays (`gorget_front_inlay`, `brow_recess_frame`, `facemask_cheek_inlay_L/R`), visibly quantifying the `~1.4×` linear upsampling of `512²` diffusion views at `2K`.
- **Independent GLB Verification & Scope Limits**: `helmet-textured.glb`, `helmet-textured-surfaces.glb`, and `cuirass-textured.glb` were independently parsed and decoded in Python (`struct` + `json` + `numpy` + Pillow `libpng`), confirming 4-byte chunk alignment, valid index bounds, unit orthogonal `(NORMAL, TANGENT)` frames, `[1, 1, 1, 1]` PBR material factors (no double-multiplied `baseColorFactor`), valid `2048×2048` embedded PNGs, and `visor_void_proxy`'s `visor_cavity` `fire_frame`. Blender `5.2.3` macOS import and live UZDoom runtime shader tests remain external review steps on the owner's Apple Silicon / Linux workstations.

### Matrix review corrections (pending independent execution)

Reprojection now requests an opt-in per-pixel scene part ID from the same depth winner as the existing material, normal and silhouette buffers. Center, discontinuity checks and bilinear taps require both the expected material and part identity. Legacy render passes and conditioning encodings are unchanged. The additional 4 bytes/pixel are charged to the rendering and retained-source budgets. A close, same-material two-plate regression exercises a hidden part within the normal depth tolerance. Strict master baking now requires matching part AND material identity (material name resolved in the master table), with rejection and reordered-material regression cases. Rerun the production telemetry after these changes; prior coverage and memory figures above describe the original implementation, not new measurements.
