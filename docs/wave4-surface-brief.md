# Armature — Wave 4: Surface pipeline

**Implementation handoff:** Gemini / Carbon  
**Independent review:** Claude  
**Independent clean-checkout verification:** fresh GPT thread  
**Architecture:** Matrix  
**Merge:** repository owner approval  
**Repository:** https://github.com/JosiahAlanLee/Armature  
**Verified repository baseline:** `814715cdbbe3b834e5ba589f116c9aaca296dcba` (merged PR #5)

## 1. Objective

Turn Armature's closed, articulated-ready geometry into texture-ready game assets. Provide a reproducible CPU-only path from procedural geometry to UV charts, corner normals, tangent frames, master-to-game baking, multi-view texture reprojection, and a textured GLB. Use the hollow Djinn helmet/gorget and existing cuirass as the production test cases. The resulting atlas, not the individual diffusion images, must be the persistent surface representation.

The major risk is mistaking visually convincing six-view diffusion outputs for a coherent 3D material. Orthographic views leave recessed, interior, and occluded surfaces unobserved; generated views may disagree in lighting, ornament and material. The pipeline must explicitly measure these disagreements and coverage gaps rather than hide them. Geometry remains authoritative; the diffusion model supplies surface appearance, not geometry, topology or lighting baked into albedo.

This is an Act II development task, not an Act I release blocker. No external diffusion inference, Blender, GPU or Python runtime dependency is required. The owner's local hardware can generate candidate images independently. Wave 4 must work with deterministic synthetic test images before real generated textures enter the workflow.

## 2. Baseline and boundaries

Read before implementation:

- [Merged Wave 3 PR #5](https://github.com/JosiahAlanLee/Armature/pull/5)
- [Wave 3 implementation report](https://github.com/JosiahAlanLee/Armature/blob/814715cdbbe3b834e5ba589f116c9aaca296dcba/docs/geometry-wave3.md)
- [Scene contract v0.1](https://github.com/JosiahAlanLee/Armature/blob/814715cdbbe3b834e5ba589f116c9aaca296dcba/docs/scene-contract.md)
- [Wave 2 renderer report](https://github.com/JosiahAlanLee/Armature/blob/814715cdbbe3b834e5ba589f116c9aaca296dcba/docs/renderer-wave2.md)

PR #5 reports 31 passing tests on Linux, and the Wave 3 report records Linux MSRV/stable verification. These are reported results, not a new independent test by the author of this brief. Reproduce the baseline on the actual working checkout before changes. Record exact starting SHA; if main advances, review intervening changes rather than blindly applying patches.

| Fixture | Game surface triangles | Master surface triangles | Proxy triangles game/master |
|---|---:|---:|---:|
| cuirass | 8,152 | 39,584 | none |
| helmet (including gorget) | 8,406 | 44,646 | 92 / 332 |

Helmet baseline (1024², proxies excluded): mean silhouette IoU 0.995406, minimum 0.991783, mean joint depth error 0.050960 u, p95 0.095459 u; isolated depth jumps up to 11.88 u at portal boundaries. The latter are especially relevant when matching master and game surfaces. Do not use an unconstrained closest hit near a hollow rim.

Preserve the following:

- Rust 2021, MSRV 1.75, locked offline builds, zero third-party crates as default. If a dependency becomes necessary (e.g., robust PNG decode), submit a separate rationale, license, audit, size and portability evidence; do not silently introduce it. A small explicit raw image interchange format is acceptable for the first pass.
- Right-handed +X forward, +Y left, +Z up; map units, 32 u/m for Null Run; GLB conversion `[x,z,-y]` without rescaling. Keep socket names, world positions, part names, attachment metadata, role and material order.
- Existing `build`, `validate`, `sockets`, `condition`, `compare`, role filtering, output directory protection, conditioning schema v0.2 and geometry-only export behavior. Keep old `cuirass` GLB hashes unchanged on the reference target with the same build configuration. Do not retessellate or alter fixture geometry merely to make UVs easier.
- Shader proxies remain separate closed geometry, not atlas consumers or bake occluders, and are excluded by default. No emission baked into textures; the fire stays in the separate shader pipeline.
- Scope out rigging, animation, GUI, arbitrary external mesh import, general CSG, a full image editor, neural texture inference, and production engine shader implementation. No edits to Null Run or Leviathan.

## 3. W4-S1 — Explicit surface attribute contract

Introduce a versioned surface representation (proposed `armature.surface.v0.1`), preferably a separate `armature-surface` crate depending on `armature-core`. Preserve existing public geometry structs and topology. Do not add mandatory UV or normal fields to every `Mesh` and break previous clients. Extend the exporter through an opt-in surface export API.

- Store per-corner attributes keyed by stable part identity and triangle/corner order: UV0, shading normal, chart ID, and tangent frame as applicable. Geometric normals remain available independently. Validate association against a deterministic topology/geometry fingerprint and fixture/version; never silently accept stale attributes after geometry changes.
- Define a deterministic flattening/remap step for the GLB index stream. Duplicate vertices only when their complete attributes differ (UV seams, hard normals, tangent handedness), preserving triangle winding, position and part metadata. Validate geometric topology on the original indexed mesh, not on seam-split render vertices.
- Support hard edges and smooth curvature with explicit policies: split at material/part boundaries, nonmanifold boundaries, selected shell rim/cap/profile seams, and configurable crease angles; do not average across disconnected components. Use angle- or area-weighted normals, documenting weighting. Provide a way for procedural primitives to supply semantic smoothing/seam hints without changing the old geometry outputs; fallback must be deterministic.
- Tangent basis must be derived from UV derivatives and the shading normal; orthogonalize and normalize, record sign in tangent.w. Handle mirrored charts deliberately (prefer no mirroring initially); report degenerate UV derivatives rather than emit NaN. Transform normals and tangents to GLB coordinates with the same proper rotation as positions. Document UV/image origin and tangent-space normal Y convention; test with asymmetric directional detail, not only flat normals. If not MikkTSpace, explicitly state that and ensure the baker and exporter use the identical basis and interpolation convention.
- Validate count bounds, indices, finite attributes, unit normals, perpendicular tangents, valid handedness, chart identities, and absence of zero-area UV triangles. Return errors rather than panic on malformed inputs. Bound seam-expanded counts and total buffer size before allocation.

Tests: planar quad, hard cube (six distinct face normals), smooth cylinder with UV seam, mirrored chart or rejection, degenerate UV, disconnected nearby surfaces, stale topology metadata, asymmetric tangent-space bump under known axis conversion. Assert original geometry is unchanged.

## 4. W4-S2 — UV chart construction and deterministic atlas packing

Implement a bounded, inspectable UV workflow for the existing geometry family. Prefer semantic parameterization for lofts, sweeps, shells and recessed panels; use planar charts where appropriate. A deterministic chart segmentation/projection fallback may handle unsupported faces, but must report its distortion. Do not write a generalized global conformal solver just to satisfy this wave.

- Preserve true openings, separate inside/outside shell charts and rim charts; distinguish face surround, inlays, recessed pocket floor, interior dome and gorget. Place seams on plausible construction boundaries. Do not collapse all hidden surfaces into zero-area UVs or overlap shells. Avoid chart mirroring/stacking unless explicitly supported and validated.
- Default one shared atlas per fixture, game mesh at 2048²; support 512² and 1024² tests. Optional master UVs for diagnostics only; master geometry supplies bake rays and need not have a UV atlas. Allow a documented per-assembly atlas choice if packing combined helmet/cuirass becomes inefficient; do not silently change the chosen layout.
- Allocate chart scale by world surface area with adjustable importance (e.g., visible brow/portal versus hidden backing). Report texels/map-unit, occupied fraction, chart count, area and stretch distortion statistics (define measure), and worst charts. Do not claim an arbitrary utilization threshold means artistic quality.
- Pack with deterministic placement, padding, and no overlaps, using checked dimensions and counts. Provisional padding: at least 8 texels per island side at 2048² (4 at 1024², 2 at 512²), including dilated gutter, and no out-of-bounds chart. Report effective safe mip range. Provide optional checker texture with distinct axes and numbering to reveal flips/stretch.
- Output chart/part/material ID maps, UV coverage map and atlas layout manifest. Distinguish true chart coverage from dilated gutters. Detect positive-area UV overlaps (including shared atlas across parts), not merely duplicate bounding boxes. Test raster coverage separately from geometric overlap; shared triangle edges must not be counted as overlaps. For small islands, report subpixel/uncovered faces explicitly.

Tests: planar area, cylinder seams, closed/open shell charts, independent material components, concave trim, narrow chart, overflow and impossible pack, deterministic layout, overlap detector (intentional overlap must fail), padding at all supported sizes. Test that game fixture triangle counts and material IDs stay stable.

## 5. W4-S3 — Master-to-game geometry baking

Build a CPU-only UV-space baker, using the game UV mesh as receiver and master geometry as source. First implement a correct, bounded triangle acceleration structure (e.g., BVH with deterministic split/tie rules). Brute force is acceptable for tiny unit tests only; avoid O(atlas_pixels × master_triangles) for production.

- For each covered texel, use triangle barycentrics to reconstruct rest-space position, geometric normal and interpolated tangent frame. Trace bounded rays in both normal directions or a documented cage, choosing compatible master hits based on semantic part/component identity, distance and orientation. For existing helmet/curiass the shared part names provide a useful correspondence. Do not jump across ribs, across the portal, from ceramic to bronze, or from inner wall to outer wall. Record rejected and missing samples; no unbounded nearest fallback.
- Expose maximum ray distance in map units and a surface-normal agreement threshold; record both. Start with a conservative 0.5 u bound and configurable per-part override if evidence warrants. This is a proposed starting value, not a measured optimum. The default must not bridge separate thin surfaces. For a texel with no safe hit, use neutral normal / zero displacement and mark invalid.
- Bake tangent-space normal (RGB8 linear data), signed height/displacement diagnostics (raw f32 or explicitly scaled 16-bit), hit validity, source distance and part mismatch diagnostics. Bake an optional deterministic local ambient-occlusion map using bounded rays and deterministic directions; AO must remain separate from albedo. No high-poly normal or AO baking against shader proxies. Do not fabricate fine sculpted detail absent from the master.
- Keep high-to-low baking separate from texture reprojection. Normals, roughness and metallic remain data maps, not sRGB images. If the fixture's master differs only in tessellation, a largely neutral bake is acceptable and expected.
- Dilation must stay within island ownership and padding; normal gutters renormalized as needed. Do not bleed unrelated inlays, metal or cavity faces. Record source and fallback coverage before dilation, not after.

Tests: identical plane (neutral normal), known analytic slope, embossed or beveled synthetic master detail, mirrored tangent basis or rejected input, ray miss, opposite thin wall, different material/part hit rejection, no proxy contribution, deterministic BVH hit ties, budget rejection. Check decoded normal angle against expected values (suggest <= 2 degrees on analytic interior samples). Report actual helmet hit rate by part and material; target >= 95% valid on sufficiently sampled game surface texels, with every lower-coverage region shown. Do not mark invalid texels as successful.

## 6. W4-S4 — Diffusion image reprojection and seam reconciliation

Use Wave 2 geometry-derived conditioning and camera/depth metadata as the interchange contract with the local diffusion experiment. No model-specific API or inference implementation. Provide a candidate input bundle format and a documented round trip.

### Input contract

- Reference exact fixture, LOD, geometry fingerprint and source conditioning manifest, camera identity, image dimensions, declared color space and channel semantics. Candidate images must correspond pixel-for-pixel to the specified camera; no crop, resize, rotation, or warp unless explicitly represented in a supported transform. Reject mismatches. Require geometry depth and silhouette generated from the same receiver geometry (or explicitly identified compatible master with measured tolerances). Do not use a separate independently normalized depth image for visibility.
- Define a simple lossless image format that can be decoded safely offline. Prefer RGB8 PPM P6 or raw RGB8/RGBA8 plus bounded versioned metadata for external candidate exchange initially; existing internal PNG decoder only supports a restricted subset and must not be advertised as a general diffusion PNG decoder. Provide a documented external conversion example using Pillow if useful (optional, not an Armature runtime requirement). No silently discarded alpha or gamma.
- Candidates are base-color proposals; generated shading/specular highlights are not physically measured material channels. Start with albedo-only diffusion input. Derive roughness/metallic from explicit artist settings/material IDs unless supplied with documented provenance. Do not infer physically correct PBR values from arbitrary RGB.

### Visibility-aware reconstruction

For each receiver atlas sample, project position into candidate cameras using the exact Wave 2 pixel-center convention. Accept a contribution only if in view, front-facing enough, silhouette foreground, depth-consistent and matching appropriate material/part where available. Add an optional part-ID conditioning pass (stable IDs from part order with mapping, not material IDs) if needed; preserve existing v0.2 outputs and place extension metadata in a new opt-in schema or sidecar. Use linear depth f32, not quantized gray16, for acceptance. Handle discontinuities by checking neighboring depth/ID, rejecting grazing/occlusion-boundary samples, and using documented tolerance in world units plus pixel footprint. Do not bilinearly blend across silhouette/material boundaries.

Blend accepted colors in linear space with deterministic weights for viewing angle, visibility confidence, distance to edges, and optional per-view weights. Record contribution count, best source view, coverage, disagreement and confidence. Use robust statistics or dominant-view selection when generated views are substantially inconsistent; do not silently average incompatible architectural motifs into a muddy texture. No reliance on camera order for arbitrary preference. Support additional explicit oblique/interior camera candidates as an optional extension; six cardinal views alone are not sufficient to observe the interior.

### Missing areas and seams

- Distinguish unobserved surfaces from rejected/inconsistent samples. Fill with material-specific neutral base color or explicitly labeled procedural fallback; never project from the wrong side. Make coverage/disagreement maps available before fill and after padding. No invented content counted as observed.
- Compare texels on corresponding 3D seam edges (including hard-normal splits where same material continues). Measure color discontinuity in linear RGB, and normal continuity where the surface is intended smooth. Do not smooth over intentional ceramic/bronze boundaries or over geometric hard edges.
- Provide bounded seam repair (e.g., weighted consensus at matched seam samples within same material, local feathering in chart space) and island-aware dilation. Keep a raw pre-repair atlas for comparison, report metrics before/after, and cap repair radius. Preserve fine geometry-aligned patterns; report if disagreement needs a new source image rather than forced repair.
- Add re-rendered textured previews from original views plus at least two held-out oblique views. A CPU textured preview can be a new small opt-in raster path using perspective-free barycentric UV interpolation and texture sampling; do not replace existing flat geometry passes. Interior/section preview must reveal fallback surfaces.

### Deterministic oracle before real diffusion

Generate candidate images from an analytic rest-space color function with distinct asymmetric motifs, and matching synthetic depth/IDs from the actual geometry. Verify reconstructed atlas colors against analytic truth, not against the same projection routine alone. Then intentionally inject contradictory views, occluded patches, a cropped/misaligned candidate, and a material mismatch. Show that failures are flagged, occluded surfaces remain unobserved, and no geometry changes. Provisional gate: on high-confidence interior texels with a valid source, mean absolute per-channel linear RGB error <= 0.03 for a smooth analytic test at documented resolution; report p95, coverage by part/material, and seam error. Do not require impossible full coverage from six views. Real diffusion outputs are optional evidence only; no claim of visual consistency without held-out review.

## 7. W4-S5 — Texture packaging and GLB export

Add an opt-in textured GLB export path while preserving the legacy `glb()` code path and bytes. Export standard glTF 2.0 `POSITION`, `NORMAL`, `TANGENT` and `TEXCOORD_0` with consistent accessor counts and index bounds. Embed PNG textures in aligned GLB bufferViews with correct MIME type, textures, samplers and PBR material bindings. Keep existing names, roles, sockets and geometry units/axes. Separate shader proxies as before; no texture allocation for them. Document how multiple semantic materials share an atlas without double-applying material factors.

Output maps:

| Map | Encoding / semantics |
|---|---|
| Base color | RGB/RGBA PNG, sRGB, lighting-free candidate or labeled fallback |
| Normal | RGB PNG, linear tangent space, neutral = approximately (128,128,255) |
| ORM | RGB PNG, linear: R AO, G roughness, B metallic; defaults explicit |
| Height | optional diagnostic, signed f32 or mapped 16-bit with scale/offset |
| Coverage, charts, confidence, disagreement | diagnostic data, not material textures |

Use glTF metallicRoughnessTexture G/B channels and occlusionTexture R; avoid multiplying the intended atlas color twice by baseColorFactor. Normal strength defaults explicit; no emission. If export includes vertex tangent basis not matching a standard consumer, document and verify in a real loader. Validate GLB chunks, buffer alignment, accessors, indices, image decodability, material binding, transformed positions and tangent handedness using an independent validator/loader where available. No engine compatibility claim without UZDoom runtime test.

## 8. W4-S6 — CLI, budgets and reproducibility

Proposed CLI shape (may refine with documented rationale, preserve existing commands):

```sh
armature unwrap helmet out/helmet-uv --size 2048
armature bake helmet out/helmet-bake --size 2048 --ray-distance 0.5
armature reproject helmet out/helmet-surface --uv out/helmet-uv --candidates input/candidates.json
armature build helmet out/helmet-textured.glb --surfaces-only --surface out/helmet-surface
```

`unwrap` produces chart metadata and diagnostic maps; `bake` must either reuse explicitly supplied UVs or deterministically regenerate identical UVs and check fingerprints. Define the bundle composition contract so `reproject`/export can combine a geometry bake and projected base color without losing either; e.g., explicit `--bake` input. `build --surface` must reject missing or stale assets, not quietly export untextured geometry. Include a no-diffusion procedural material path for full smoke testing. Support `cuirass` and `helmet`; combined fixture useful but not mandatory for a single atlas. Reject unsupported options and resolutions before work.

- Preserve 128 MiB default Wave 2 render working-buffer budget; introduce explicit checked surface working and output budgets (proposed 256 MiB default for streaming 2K surface processing; configurable, not a hard RSS guarantee). Account for topology expansion, UV charts, BVH, receiver samples, candidate images, atlas channels, accumulator/coverage buffers, gutters and encoders. Stream views/channels/tiles or reduce resolution if budget insufficient; never silently increase budget or lower resolution. Distinguish estimated buffers from measured process RSS. Keep 512² test path inexpensive.
- Use bounded allocations, checked arithmetic, deterministic ordering and documented float tolerances. Limit externally supplied image bytes, decompression/scanlines if applicable, dimensions and metadata lengths. Reject malformed data without panics or path traversal. Prefer explicit inputs and versioned manifest; no arbitrary write paths from manifest content.
- Reuse and harden PR #3 staging/publication safety. Surface bundles need their own structurally validated manifest schema and output allowlist; do not weaken existing directory protection or delete unrelated files. Preserve previous complete output on ordinary failure. Include actionable stale-stage recovery instructions; never automatically delete a preserved backup. Separate unrelated renderer maintenance if necessary.
- Document same-target byte repeatability; floating-point cross-platform results may differ within stated tolerances. Keep large generated files out of git. Include fixtures, small synthetic input generators, tests and reproducible commands instead.

## 9. W4-S7 — Acceptance and verification matrix

Run baseline and post-change checks:

```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
cargo fmt --check # at minimum touched crates; report pre-existing differences separately
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
```

If pre-existing workspace lint failures occur, report them separately; require clean touched crates. Verify Rust 1.75.0 and stable on Linux; Apple Silicon and Windows if available, otherwise explicitly report unverified legs. CI cancelled is not passing. Add a small 256/512² end-to-end CI surface smoke test with no GPU or external images. Do not change repository-wide formatting just to remove old warnings.

| Gate | Required evidence |
|---|---|
| Legacy regression | 31 baseline tests still pass plus new tests; unchanged fixture geometry/role/material/socket semantics and same-target legacy GLB output; existing conditioning/compare output behavior |
| UV validity | No positive-area overlaps, zero invalid/out-of-range UVs, documented padding and seam policy; report tiny/subpixel charts and distortion |
| Normal/tangent correctness | Analytic hard/smooth/seam/axis tests; matching bake/export basis; finite, normalized orthogonal frames within tolerance |
| Baking | Analytic signed slope/normal tests, thin-wall and proxy exclusion, validity/distances and missed-region maps |
| Reprojection | Synthetic oracle and deliberately bad input tests; coverage/disagreement maps, before/after seam metrics, held-out views |
| Export | Textured GLB parses, embeds correct maps and attributes, stable material names and sockets; independent loader/validator evidence where available |
| Resource limits | Oversized/malformed inputs rejected before allocation/publication, default 2K target measured or explained, no data loss on failed output |
| Determinism | Repeat commands into separate directories; compare bytes on same target; record hashes and versions |
| Artistic check | Cuirass and helmet show continuous materials across views, distinct ornament, no false fire or blocked openings; interior and rim seam inspection |

Record per fixture: UV island count, atlas occupancy, texel density distribution, distortion, overlap/padding failures, expanded vertex count, bake hits/rejections/misses, projection coverage/disagreement by part, seam error pre/post, actual map formats, GLB bytes, build/bake/reproject/encode times and peak RSS. Compare unchanged cuirass raster time against Wave 2/3 baseline; investigate >25% regression on equivalent workload. Do not apply the old raster runtime to new baking workloads. Record host/compiler/flags and warm/cold runs. If 2K cannot fit within the proposed budget, report exact estimate, measured requirement and feasible streaming plan rather than claim success.

Deliverable bundle (outside git): helmet and cuirass textured GLBs, original game/master GLBs or reproducible commands, 2K base/normal/ORM maps, UV checker/chart masks, bake validity/distance maps, coverage/disagreement/seam maps, source candidate manifest and synthetic candidates, re-rendered six orthos plus held-out oblique and interior/section views, timing/validation report and exact reproduction commands. Include a small 512² test bundle if full outputs are unwieldy. Real diffusion material experiment can follow separately on owner's hardware. No generated images necessary for core acceptance.

## 10. Review and scope control

Gemini: implement surface pipeline in coherent commits; report what is supported, what is approximate, what failed and what is deferred. Claude: independently test and inspect the actual mesh/atlas, tangent and texture interoperability, projection near the open helmet portal, output safety, MSRV and offline builds. Fresh GPT: clean checkout of exact review/merged SHA, no silent repairs, report reproduction commands and artifacts. Owner decides merge.

Stop after a verified static textured asset pipeline. Preserve original procedural geometry as authority. Wave 5 will introduce skeleton transforms, rigid attachments, weighted skin, articulation and clips; do not conflate UV seam splits with physical disconnected parts or rig joints. Optional future work: external GLB import, advanced unwrap, MikkTSpace-compatible tangents, general image codecs, multi-atlas optimization, sophisticated photometric correction, and GPU acceleration if evidence supports it.

**Design choices requiring review:** 2K default atlas; 8-texel padding at 2K; provisional 0.5 u bake ray distance and 95% valid bake target; 0.03 analytic reprojection error target; 256 MiB surface-buffer default; optional raw/PPM candidate interchange to retain zero dependencies. These are engineering starting points, not established properties of the current geometry or diffusion pipeline. Revise with evidence and explicit notes. No runtime tests were performed in preparing this specification.

## 11. Review notes (Claude: Apple Silicon verification and the diffusion side)

Added before merge of this specification. These refine sections 2–9; where a note conflicts with the text above, the note is a proposal for Matrix to accept or reject, not a silent change.

### 11.1 Platform and verification facts from Waves 2–3

- **Legacy hashes are per target.** On Apple Silicon (macOS 15.6, rustc 1.100.0, release, at `814715c`) the cuirass GLBs are byte-identical before and after Wave 3, but they hash differently from the values in `docs/geometry-wave3.md`: game `b36677d1…56a3d2e`, master `052d28bd…b21072c` (Linux values `741c6127…`, `9a1f0f60…`). "Unchanged on the reference target" (section 2) should name the target, and Wave 4 regression evidence should record one hash per platform rather than one global value. Cross-platform comparisons should use the documented tolerances, as section 8 already allows.
- **The macos-14 CI legs were cancelled on PR #3 and PR #5** (all four macOS jobs each time), so they have never passed in CI. Until the cause is found (runner availability or a concurrency group cancelling in-progress runs are the usual suspects), Apple Silicon evidence comes from local runs. Rust 1.75.0 is not installed on the Mac used so far; the MSRV leg there needs a toolchain download and is otherwise unverified.
- **Stale staging after a killed run** (seen on PR #3): `kill -9` mid-render leaves `.armature_stage_<name>`, and every later run into that destination fails with `File exists (os error 17)`. Section 8's recovery instructions should cover this case specifically: name the directory to remove in the error, or record the owner PID in the stage and reclaim it when that process is gone. The same applies to the new surface bundles.
- **Independent loader:** Blender 5.2.3 is available on the Mac as an import validator (object/triangle counts, non-manifold edges, material names, and for Wave 4 UV/normal/tangent attributes and embedded images). It is evidence only, never a runtime dependency, consistent with section 2.

### 11.2 Material-tile mode as the fill, not neutral color

Six cardinal views cannot see the helmet interior, recess floors, the gorget's underside or the faces between ribs (section 6 says so). For a game asset, a neutral fill there will read as untextured. The local diffusion pipeline already produces a better fallback: **seamless, tileable material tiles per material ID** (bronze, glazed ceramic, cobalt enamel, mosaic, cloth), generated once and lighting-free by construction, and already fitted to the R2 Djinn draft by box-projecting each part into its material's tile.

Proposal:

1. Allow `reproject` to take an optional per-material tile set (one square seamless image per material, in the same interchange format as candidates) and fill **unobserved** texels by sampling it in world/rest space (triplanar or box projection at a declared texels-per-unit), blended across projection seams within the same material only.
2. Label these texels as `procedural_fallback: material_tile` in the coverage map, never as observed, exactly as section 6 requires for any fill.
3. Optionally allow a "tile-only" path (no view candidates at all) for full smoke tests and for parts that need no unique ornament. This is also the cheapest way to get variants (enamel colors, wear) without re-running reprojection.

This keeps the atlas as the persistent representation (section 1) while making the six-view projection responsible only for what it can see well: ornament, inlays and unique features.

### 11.3 Candidate images: what the diffusion side will actually deliver

- **Brightness comes from the conditioning palette.** Measured on 92 images of the classic CLIP-guided sampler: output mean brightness equals the init image's mean brightness (r = 0.999), regardless of prompt or skip. Candidates conditioned on `flat_color`/`material_palette` therefore inherit the palette's luminance, so the palette is effectively the albedo control. Worth stating in the input contract so palette values are chosen as intended albedo, not as a debugging color key.
- **Candidates will contain baked shading.** Even with "flat orthographic" prompting, generated views include lighting cues. Section 6 already treats candidates as base-color proposals; a cheap diagnostic would make this measurable: per view, the correlation between candidate luminance and `N·L` from the camera-normal pass for a few light directions. A high correlation flags baked lighting before it reaches the atlas.
- **Resolution:** the classic sampler is strongest at 512² per view; at 1024² it loses detail (flat results in local tests). A 512² view of the helmet does not carry 2048²-atlas detail. Please report **source pixels per atlas texel** per part (the reprojection footprint), so an atlas that is mostly upsampled views is visible as such. Conditioning at `--size 512` must stay supported for candidate generation.
- **Interchange:** PPM/raw RGB8 is fine. The diffusion side will convert from PNG with Pillow, outside Armature, and supply the manifest fields section 6 requires.
- **Consistency between views** is a diffusion-side responsibility. Using the same prompt, seed and noise policy per view helps but won't guarantee agreement, so the disagreement maps in section 6 are the right gate.

### 11.4 Normals, tangents and the engine

- Section 4 lets the basis be non-MikkTSpace if documented. Before choosing, please confirm **how UZDoom obtains tangents for models**: from the file, or recomputed at load. If it recomputes them with its own convention, the baker must match that convention, or normal maps will shade wrongly in game despite passing every Armature test. No engine-compatibility claim, as section 7 says, but the test should target the engine's basis rather than an internal one.
- Normal maps from the diffusion tiles (derived from luminance on the diffusion side) are tangent-space with +Y up (OpenGL). Please state the expected normal-map Y convention in the export documentation so the two sides match.

### 11.5 The fire pipeline still needs to reach the proxies

Section 2 correctly keeps emission out of the atlas and proxies out of atlas allocation. The separate fire shader still needs **a stable coordinate frame on the shader proxies**: either a simple deterministic UV set on proxies (cylindrical/box, outside the main atlas) or a documented object-space frame (pivot, axes, units) per proxy, exported with names that match the socket metadata (e.g., `visor_cavity`). The local fire is driven by drifting noise in that frame with total emission held constant per frame, so it needs no texture from Armature, only coordinates that don't change between builds.

### 11.6 Suggested additions to the acceptance matrix (section 9)

| Gate | Addition |
|---|---|
| Determinism | Record legacy and new hashes per platform (Linux, Apple Silicon, Windows), not one global value |
| Reprojection | Report source pixels per atlas texel per part; label `material_tile` fallback separately from observed and neutral |
| Export | Import the textured GLB in an independent loader on at least two platforms; check UV, normal and tangent attributes and embedded images |
| Resource limits | Killed-run recovery: a stale stage directory yields an actionable error that names it |
| Fire hand-off | Proxies export with a stable, documented coordinate frame (UVs or object space) and socket-matching names |
