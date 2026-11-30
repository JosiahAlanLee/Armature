# Wave 3 — Modeling Kernel & Armored Djinn Helmet Acceptance Report

**Starting baseline SHA:** `6c83e3002dd0c1c5bfd24e3d4cb6c928f9519bf7` ([PR #3](https://github.com/JosiahAlanLee/Armature/pull/3), merged Wave 2 + protected output directory & comparison budget hardening), aligned with open specification [PR #4](https://github.com/JosiahAlanLee/Armature/pull/4) (`e85cfe94807dc7232b16548a565f7d1ac24957eb`).
**Design provenance:** New procedural architectural armor design created directly from the Wave 3 design brief (`docs/wave3-geometry-brief.md`), not a photogrammetric or image-traced match to external concept art.

## 1. Architecture & Ownership Summary

Wave 3 promotes `crates/armature-geometry` from a single bespoke cuirass generator into a deterministic, zero-dependency procedural modeling kernel while preserving `armature-core`, `armature-export`, `armature-render`, scene contract v0.1 (`+X` forward, `+Y` left, `+Z` up, `32 units/m`, GLB `[x, z, -y]`), and conditioning/comparison schema v0.2 unchanged:

- **`loft` (`W3-G1`)**: Planar 3D `Section3D` rings (`CCW` in local `(u, v)` with explicit right-handed normal `u × v`), automatic cyclic seam alignment minimizing chord twist, separated open longitudinal tube (`loft_open_tube`) vs validated strictly-convex cap triangulation (`triangulate_convex_cap`, `loft_solid`), and closed annular lofts (`loft_hollow_solid`). Rejects non-finite coordinates, duplicate seam points, `< 3` vertices, reversed/CW winding, concave end caps, collapsed rings, and vertex/triangle budget overflows prior to allocation.
- **`sweep` (`W3-G2`)**: Rotation-minimizing (parallel-transport) frame propagation along 3D polylines (`build_open_sweep_frames`) avoiding Frenet-Serret flips across S-bend inflections, paired with `sweep_capped`, `sweep_capped_tapered`, and smooth holonomy-distributed `sweep_closed_loop`. Includes convex architectural profiles (`profile_rect`, `profile_beveled_rect`, `profile_rounded_rect`, `profile_pointed_crest`) and path helpers (`path_pointed_arch`, `path_elliptical_rib`) without redundant straight-segment subdivision. Rejects zero-length segments (`< 1e-5 u`), sharp reversals (`cos θ < -0.25`), collinear `up_hint` vectors, and concave/non-finite profiles.
- **`shell` & `validate` (`W3-G3`)**: Explicit separation between `ShellOffsetMode::NormalOffset` (`normal_offset_shell`, offsetting along finite-difference unit surface normals with positive surface-Jacobian inversion checks) and `ShellOffsetMode::ProfileOffset` (`profile_offset_shell`, offsetting along analytic radial/profile directions). Both modes support periodic azimuth seams (`periodic_u = true`, no duplicated seam vertices) and boolean parameter-domain cutouts (`cell_active(i, j)`) with automatically sealed inner/outer boundary rims. `validate.rs` checks finite positions, index bounds, and non-degenerate area before invoking `signed_volume`, verifies 2-manifold single-cycle vertex links (`is_vertex_manifold`), and enforces positive oriented volume on every connected component (`validate_closed_solid`).
- **`recess` (`W3-G4`)**: Parameter-domain recessed panel assemblies (`build_profile_recessed_panel`) governed by `RecessClearancePolicy` (`recess_depth`, `inlay_thickness`, `back_clearance > 0`, `floor_thickness`, `lateral_uv_margin`). Every recess cuts a real window through the outer frame, places a separate closed pocket floor behind the window with `0.10–0.14 u` non-coplanar air clearance (preventing backing pokethrough and coplanar Z-fighting), and nests a distinct-material closed inlay inside the pocket. Reusable motifs include `build_pointed_arch_recess_motif` and `build_stepped_border_molding`.
- **`socket` (`W3-G5`) & `fixtures` (`W3-G7`)**: Versioned `armature.sockets.v0.1` rest-space attachment socket manifest (`sockets_manifest_json`, identical across game/master and recording both Armature world and GLB `[x, z, -y]` transforms), material-order-preserving `filter_scene_by_role`, and declarative `FIXTURES` registry (`cuirass`, `helmet`, `helmet_cuirass`) wired into `armature-cli` (`validate`, `build` with `--proxies-only`/`--surfaces-only`, `sockets`, `condition`, `compare`).

### Explicit Geometric Tolerances & Unchecked Self-Intersection Scope

| Parameter / Guard | Constant / Policy | Behavior |
|---|---|---|
| Minimum distinct point / segment length | `1e-5 u` | Rejects repeated ring vertices and zero-length sweep segments |
| Convexity / collinearity floor | `cross_z > 1e-6` | Rejects concave or collinear vertices on capped loft/sweep profiles |
| Sweep sharp-turn reversal floor | `dot(t0, t1) >= -0.25` | Rejects near-180° path reversals (`> ~104.5°` turn per step) |
| Triangle double-area floor | `\|e1 × e2\| > 1e-11` | Rejects zero-area degenerate faces before volume evaluation |
| Per-component signed volume floor | `volume > 1e-8 u³` | Rejects inverted or collapsed connected components |
| Recess backing air clearance | `0.10–0.14 u` | Separates inset inlay back face from pocket floor & outer rim |

**Scope limit on self-intersection detection:** `closed_edges()`, `is_vertex_manifold()`, and per-component positive `signed_volume()` guarantee topological 2-manifold closure and outward orientation, and `normal_offset_shell` checks local discrete Jacobian shrinkage against curvature collapse, **but they do not perform global `O(N²)` triangle-triangle spatial intersection queries**. Intentional mechanical overlaps between separate closed armor parts (such as swept arch moldings seated `0.10–0.20 u` into outer frames or shingled gorget shoulder lames overlapping front/back plates) are documented design joins, whereas unintended inter-assembly collisions (`helmet` vs `gorget` vs `cuirass`) are verified via explicit 3D distance clearance tests.

## 2. Armored Djinn `helmet` Fixture Specification (`W3-G6`)

The `helmet` fixture (`crates/armature-geometry/src/helmet.rs`) models an Act II Armored Djinn hollow Timurid/ogival bronze helmet, articulated rear neck lames, layered gorget, turquoise-ceramic and deep-cobalt recessed inlays, and an interior `Role::ShaderProxy` cavity volume:

- **Envelope & World Alignment** (no export recentering; seated directly over `cuirass` `z = 48.69..75.38 u`):
  - Renderable surface bounds (game): `[-8.9800, -11.3752, 73.7919]` to `[8.5783, 11.3752, 95.8618]` (`depth = 17.56 u <= 22 u`, `width = 22.75 u <= 24 u`, `crown = 95.86 u <= 96 u`).
  - Renderable surface bounds (master): `[-8.9800, -11.3752, 73.7898]` to `[8.5783, 11.3752, 95.8676]` (`depth = 17.56 u <= 22 u`, `width = 22.75 u <= 24 u`, `crown = 95.87 u <= 96 u`).
  - Cranial shell & finial span: `z = 79.45..95.87 u` (`attachment = "head"`, 24 parts: 23 `Role::Surface` + 1 `Role::ShaderProxy`).
  - Gorget assembly span: `z = 73.79..78.34 u` (`attachment = "neck"`, 12 `Role::Surface` parts).
- **Hollow Cranial Shell & Wall Thickness Samples**:
  - `helmet_dome_shell` uses `profile_offset_shell` (`periodic_u = true`) with smooth `C²` entasis-to-ogive radii `helmet_dome_radii(z)` and spatially varying thickness `t(v) = 1.05 - 0.23 v`: `1.050 u` at base rim (`z = 79.45 u`), `0.935 u` at portal apex (`z = 88.55 u`), and `0.820 u` at crown oculus (`z = 94.90 u`).
  - Explicit parameter-domain cutout (`±36°` azimuth, `v < 0.50`) creates a genuine faceless pointed-lancet opening exposing concave interior bronze walls (no face, no eyes, no dark filler plate).
- **Part, Role & Material Breakdown (`36` parts identical in order, role, material, and attachment across game/master)**:
  - `Role::Surface` (`35` parts): **`8,406` game triangles** (`<= 12,000` ceiling) / **`44,646` master triangles** (`<= 100,000` ceiling).
    - Material `0` (`bronze`): `28` parts, `7,474` game / `40,294` master triangles (`helmet_dome_shell`, `crown_cupola_finial`, 7 cutout recess frames + 7 pocket floors, `helmet_medial_crest`, `portal_arch_molding`, `brow_cornice_molding_L/R`, `neck_guard_upper/lower`, `gorget_throat_collar`, `gorget_collar_molding`, `gorget_shoulder_lame_L/R`, `gorget_rim_molding_L/R`).
    - Material `1` (`ceramic`): `4` parts, `536` game / `2,504` master triangles (`brow_ceramic_inlay`, `temple_ceramic_inlay_L/R`, `gorget_front_inlay`).
    - Material `2` (`cobalt`): `3` parts, `396` game / `1,848` master triangles (`facemask_cheek_inlay_L/R`, `gorget_back_inlay`).
  - `Role::ShaderProxy` (`1` part, `visor_void_proxy`, material `3` `void_proxy`, `attachment = "head"`): **`92` game / `332` master triangles** (`<= 1,000` ceiling), signed volume `249.36 u³` (game) / `258.15 u³` (master), nested inside `z = 80.85..90.60 u` with `>= 0.95 u` radial clearance from all inner bronze walls.
  - Total scene signed volume across all 35 surface components: `813.06 u³` (game) / `816.70 u³` (master).
- **Clearances & Intentional Mechanical Joins**:
  - **Rest-pose `gorget` vs `cuirass` clearance**: Minimum 3D vertex distance across overlapping `z in [73.0, 76.2]` is **`0.4531 u`** (`>= 0.25 u` gate; zero unintended intersection over Cuirass 01's `75.38 u` clavicle peaks).
  - **Cervical articulation clearance**: `0.55 u` vertical gap between `gorget_throat_collar` top (`78.90 u` / molding `78.34 u`) and `helmet_dome_shell` rim (`79.45 u`); verified collision-free (`min_dist >= 0.25 u`) across illustrative `±25°` yaw and `±6°` pitch rotations about `head_pivot = [0, 0, 79.45]`.
  - **Intentional mechanical joins**: `crown_cupola_finial` seats `0.55 u` into the top oculus of `helmet_dome_shell`; `helmet_medial_crest`, `portal_arch_molding`, and `brow_cornice_molding_L/R` key `0.15–0.22 u` into outer bronze frames; `gorget_shoulder_lame_L/R` shingle `0.10 rad` beneath `gorget_front_frame` and `gorget_back_frame` with `0.34 u` radial offset.

### Attachment Sockets (`armature.sockets.v0.1`)

| Socket | Attachment | World Position `[x, y, z]` (`u`) | GLB Position `[x, z, -y]` (`u`) | Purpose |
|---|---|---|---|---|
| `neck_base` | `neck` | `[0.00, 0.00, 74.50]` | `[0.00, 74.50, 0.00]` | Gorget seating reference above upper cuirass collar |
| `head_pivot` | `head` | `[0.00, 0.00, 79.45]` | `[0.00, 79.45, 0.00]` | Cervical yaw/pitch clearance pivot |
| `visor_cavity` | `head` | `[0.65, 0.00, 85.20]` | `[0.65, 85.20, 0.00]` | Interior cranial void anchor for external shader experiments |
| `crown_apex` | `head` | `[0.00, 0.00, 95.62]` | `[0.00, 95.62, 0.00]` | Top cupola finial reference within `96 u` envelope |

## 3. LOD Comparison, Regression Evidence & Benchmarks (`W3-G7`)

### `helmet` Game vs Master Comparison (`1024²`, Shared Union Framing, Proxies Excluded)

All provisional `W3-G7` targets (`mean IoU >= 0.98`, `min IoU >= 0.95`, `depth MAE <= 0.10 u`, zero out-of-frame vertices) pass with wide margin:

- **Aggregate Summary**: `mean_silhouette_iou = 0.995406`, `min_silhouette_iou = 0.991783`, `global_depth_mae = 0.050960 u`, `any_out_of_frame = false`.
- **Unquantized `f32` Depth Error Distribution (`2,506,526` joint foreground pixels)**:
  - Global `p50 = 0.021389 u`, **`p95 = 0.095459 u`**, `p99 = 0.340368 u`, `max = 11.880785 u`.
  - **Smooth interior (`2,355,939` px, `94.0%`, `> 2 px` from silhouette or `> 1 u` internal depth steps)**: **`MAE = 0.030704 u`**.
  - **Grazing silhouette / hollow-portal step boundary (`150,587` px, `6.0%`)**: `MAE = 0.367869 u`. The `11.88 u` max-error outlier in `front` (and `10.18–11.02 u` in `bottom`/`top`) occurs on single grazing pixels along the curved pointed-arch portal rim and cervical bore where master curvature shifts the chord by `< 0.5 px`, causing one ray to hit the outer bronze rim while the other passes through the open portal onto the concave inner wall `~11.9 u` behind it.

| View | Silhouette IoU | Depth MAE (`u`) | Interior MAE (`u`) | `p50` (`u`) | `p95` (`u`) | `p99` (`u`) | Max (`u`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `front` | `0.998472` | `0.053554` | `0.030564` | `0.019979` | `0.105965` | `0.276743` | `11.880785` |
| `back` | `0.998472` | `0.038033` | `0.028821` | `0.023212` | `0.078908` | `0.193409` | `6.293562` |
| `left` | `0.995179` | `0.031854` | `0.029886` | `0.021446` | `0.087432` | `0.164890` | `2.871840` |
| `right` | `0.995179` | `0.031767` | `0.029740` | `0.021159` | `0.086287` | `0.183264` | `2.871614` |
| `top` | `0.991783` | `0.068808` | `0.034025` | `0.023823` | `0.103876` | `0.528025` | `11.021469` |
| `bottom` | `0.993351` | `0.078916` | `0.030676` | `0.018576` | `0.123873` | `1.414283` | `10.177110` |

### Non-Regression & Host Benchmark Evidence

- **Host & Toolchains Verified**: Linux `6.12.105+` `x86_64` (`Intel(R) Xeon(R) Platinum 8481C`, 2 vCPUs, `7.8 GiB` RAM); `rustc 1.75.0 (82e1608df 2023-12-21)` (exact MSRV) and `rustc 1.100.1 (20ddd0171 2026-11-25)` (`stable`), `31/31` workspace unit/integration tests + `clippy --all-targets -- -D warnings` + `rustfmt --check` passing offline (`--locked --offline`). macOS and Windows GitHub Actions legs were not executed in this local Linux sandbox.
- **`cuirass` Bit-for-Bit Non-Regression**:
  - `cuirass.glb` (`159,168 B`): SHA-256 `741c612773c5882a0f1c50f82330ce4726ac3f37362ffa13cb9d3aa23b8c481d` (**100% identical** to `6c83e30`).
  - `cuirass-master.glb` (`725,032 B`): SHA-256 `9a1f0f60d8cc7c0a2bfaca07f6c40959695f6e3f2c985738e1a7ab22d678dd66` (**100% identical** to `6c83e30`).
  - `cuirass` `1024²` conditioning (`1.12 s`) and comparison (`0.44 s`, `mean IoU = 0.993368`, `depth MAE = 0.033112 u`) match the Wave 2 baseline with zero regression.
- **`helmet` Timings, Sizes & Peak RSS**:
  - `build helmet` (game `173,376 B`, `0.025 s`; master `830,148 B`, `0.128 s`; proxy-only `2,588 B`, `0.017 s`).
  - `condition helmet --size 1024 --master --camera-normals --material-masks`: `1.33 s` wall time, **`35.57 MiB` peak RSS** (`36,420 KiB`, within `128 MiB` default budget).
  - `compare helmet --size 1024`: `0.55 s` wall time, **`48.38 MiB` peak RSS** (`49,540 KiB`), verified byte-identical across repeat invocations.
