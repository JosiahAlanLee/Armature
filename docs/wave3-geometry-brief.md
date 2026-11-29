# Wave 3 — Geometry kernel and Armored Djinn helmet

**Assignment:** Gemini/Carbon implements; Claude independently reviews, tests and submits the implementation PR; fresh GPT verifier reproduces tests on a clean checkout; owner approves merge. Matrix owns this design specification. Start from the merged Wave 2 baseline `6c83e3002dd0c1c5bfd24e3d4cb6c928f9519bf7` or the later merge of this documentation-only PR. Record exact starting SHA. Do not merge implementation without approval.

## Purpose and boundaries

Armature must become a reusable model construction tool rather than an expanding collection of bespoke mesh generators. The first new fixture is the hollow, architectural helmet and separate gorget for Null Run's Armored Djinn (Act II). The original structural cuirass remains a regression fixture. This wave is not on the Act I release critical path. Favor shape quality, predictable topology and reproducibility over expedient ornament count.

Keep Rust 2021, MSRV 1.75, zero external crates, offline locked builds, CPU-first design, static scene contract v0.1 and existing conditioning schema v0.2. No Blender/Python/GPU runtime dependency. No changes to Null Run or Leviathan. No new network dependency, GUI, scripting language, skinning, texture generation, UV schema, arbitrary GLB import or general-purpose CSG library in this wave. Avoid speculative abstractions. Preserve renderer/export formats, axes, role behavior and existing CLI defaults.

Primary ownership: armature-geometry (new modules and fixture registry), narrow CLI wiring, docs and tests. Keep renderer/core/export edits isolated and justified by a demonstrated need. Do not change the public Scene/Part/Mesh struct fields in this wave. Attachments are metadata strings, not a rig.

## W3-G1 — Generalized profile lofts

Create reusable, documented functions for connecting ordered planar cross-sections in 3D. Specify winding, seam alignment, corresponding sample counts, local section frame and interpolation. Support closed rings, capped solid lofts and explicitly open/uncapped intermediate surfaces only when not exported as closed solid parts. Support taper, asymmetric section profiles and shifted section centers. Use deterministic cap triangulation (convex-only with validation is acceptable; reject unsupported concave caps rather than fan-triangulate incorrectly). Do not create duplicated seam vertices or degenerate tip rings. Separate cap topology from longitudinal tessellation. Check counts and budgets before allocations, finite coordinates, repeated samples, minimum ring size, zero thickness and inconsistent winding. Report unsupported input as Result errors, not panics.

Tests: analytical rectangular prism volume and bounds, tapered polygon loft, nonuniform section spacing, reversed winding, invalid ring/cap, budget overflow, repeatability. Positive oriented volume and closed edge incidence for solids. State what self-intersection cases are not detected.

## W3-G2 — Profile sweeps and architectural moldings

Sweep a 2D closed profile along an ordered 3D path using a stable frame (parallel transport or equivalent, with documented initial normal and roll convention). Support curved paths, rounded-rectangle or beveled profiles, and explicit capped ends. Reject zero-length segments, near reversals and obvious invalid frames. Define closed-path behavior and seam continuity; if deferred, reject closed paths explicitly. Do not silently imply arbitrary concave/self-intersecting profiles work. Include named helpers for arch paths, border moldings and ribs. Avoid frame flips at inflections and excessive tessellation at straight sections. Treat thickness and radius in map units.

Tests: straight sweep analytic volume, quarter arc, S-bend/inflection, mirrored path, sharp turn/reversal rejection, invalid profiles and bounds; assert frames remain orthonormal and connected surface winding consistent. Render an arch and curved molding test fixture.

## W3-G3 — Variable-thickness shells and mesh validation

Extend the existing sealed-grid approach with reusable parametric shell functions. Distinguish normal-offset thickness from radial/profile offset; document exact meaning and supported domains. Use bounded finite positive thickness, matched grids and sealed boundary rims, including the periodic seam where supported. Provide explicit holes through parameter-domain boundaries for the helmet opening, not a filled mesh concealed by a black material. Reject thickness inversions/collapsed sections where detectable. Return errors for nonfinite samples, invalid indices, degenerate faces, unsupported seam cases and excessive subdivisions. Validate before invoking signed_volume on untrusted meshes. Add per-connected-component positive volume and vertex-manifold checks for generated solids where feasible; do not claim global self-intersection validation from edge incidence. Keep intentional mechanical overlaps distinct from invalid mesh topology.

Tests: constant and varying shell thickness, periodic seam, open aperture with sealed inner/outer rim, invalid/negative thickness, extreme input and deterministic builds. Document geometric tolerances.

## W3-G4 — Recessed panels and relief

Implement geometry-driven recessed inlays, stepped/rounded borders and raised relief using parametric panel regions, profile sweeps and lofts. A recess must exist in the backing geometry: an inset colored plate on top of an uncut surface is not a recess. Closed separate material components are acceptable; no coplanar competing faces or visible backing pokethrough. Define clearance policy and inspect cross-sections. No general boolean implementation required: bounded parameter-domain cutouts are preferred. If evaluating a CSG approach, make it a separately documented prototype and do not require it for acceptance.

Tests: simple inset panel with known recess depth, rim clearance and distinct visible material ID; sectional render or sampled cross-section showing backing, cavity and insert. Demonstrate at least two reusable ornamental motifs (pointed arch and stepped/beveled molding). Use actual geometry, not baked illustration.

## W3-G5 — Attachment metadata and shader volumes

Use existing Part.attachment for stable names (head, neck, chest as applicable). Add fixture-specific socket metadata (rest-space position and orthonormal basis) in a separate versioned JSON sidecar or geometry module, not by changing core structs. Specify coordinate system, units and GLB transform. Preserve identity between game/master. Distinguish attachment names from animated joint transforms. Export shader proxy as named closed volume with Role::ShaderProxy and a separate material; optionally provide a proxy-only GLB. Default conditioning excludes proxies from both framing and visibility; opt-in includes them. Do not export active fire, emissive textures, particle simulations or a shader implementation. Verify proxy lies inside intended cavity within explicitly documented clearances; visible flame is an external Python shader experiment. Test that excluding proxies leaves surface geometry and all default pass data identical to equivalent surface-only scene (compare relevant buffers, not manifest material table). Demonstrate proxy opt-in from CLI.

## W3-G6 — First production-oriented fixture: helmet + gorget

Add `helmet` fixture, with game and master generated from identical construction parameters and semantic component names. Separate assemblies for helmet shell, facemask surround, crest/brow, architectural moldings, ceramic inlays, optional rear neck protection and overlapping gorget segments. Empty faceless opening, no eyes/face/human tissue; bronze, turquoise ceramic, cobalt accents; physically thick layered plates with real negative space. Aim for a convincing architectural silhouette and restrained but deliberate geometric ornament, not stacked boxes or a robot. No rendered flames. Preserve the 96-unit full-body design envelope and the structural cuirass z-span (~49–76 u). Proposed design envelope (not a measured reference): helmet crown at z <= 96, helmet shell roughly z 79–96, gorget ~73–81, combined width <= 24 u, depth <= 22 u. Use +X forward, +Y left, Z up, world-space map units, origin consistent with full-body fixture; no recentering on export. Document chosen dimensions, neck clearance, planned articulation, and deviations. Include a combined helmet+cuirass alignment preview; intentional overlaps documented, check helmet/gorget/chest for unintended intersection in rest pose and a small illustrative head-turn clearance sample (not a rig).

Proposed triangle ceilings: helmet+gorget surface game 12,000, master 100,000; shader proxies reported separately and <= 1,000 combined. Stay within existing scene Limits. These are first-assembly budgets, not a final whole-character allocation. If a ceiling prevents artistic quality, report evidence and request revision, do not silently exceed. Master adds controlled detail/curvature without changing gross volume. Preserve material order/name semantics between game and master and stable names for shared parts. Include a genuinely recessed arch or ceramic panel; visible inner walls at aperture. No diffusion-generated source of geometry. No external reference image assumed present in repo; use this design brief, clearly label output as a new design, not a measured match to original art.

## W3-G7 — Regression fixtures, CLI and evidence

Keep existing `cuirass` fixture unchanged (22 parts, 8,152 game / 39,584 master triangles; preserve material IDs and same-target output determinism). Introduce a small fixture registry in geometry/CLI instead of adding separate hard-coded branches for every command. Support validate/build/condition/compare for helmet with existing flag behavior; compare game vs master on shared cameras. Optionally provide combined alignment fixture or example, without changing existing cuirass output. Unknown fixture returns a useful error. Ensure protected output directory and comparison budgets from PR #3 remain intact.

Required deliverables:
- game/master helmet GLBs; six actual geometry views and 1024-square conditioning bundles (depth, normals, palette, silhouette, flat color, selected masks); compare report/diff masks; combined alignment and at least two sectional or oblique construction previews from actual geometry, not generated concept art. Keep bulky outputs outside git; provide reproducible commands and artifacts separately, small representative preview if useful.
- Record bounds, counts by role/material, connected components, validation, signed volume per component, thickness samples, socket coordinates, and intentional overlaps. Inspect front, back, side, top, bottom and sections for faceting, open seams, self-overlap and blocked opening. State limits of tests.
- Provisional game/master targets at 1024² shared framing: mean silhouette IoU >= 0.98, min >= 0.95; joint foreground depth MAE <= 0.10 u, no out-of-frame vertices. Compare with proxy excluded by default. Report per-view stats, max and ideally p95/p99 depth error or edge/interior breakdown; if adding renderer metrics would expand scope, calculate with a separate analysis script. Document outliers and visual review. These targets measure LOD agreement, not fidelity to external concept art; passing is insufficient if helmet looks wrong.
- Add unit tests for each primitive and negative inputs; integration tests for CLI fixture selection, validation, determinism, proxy exclusion and comparison. Pin baseline metrics or compare against recorded values with explicit tolerance. Use `cargo test --workspace --locked --offline`, `cargo build --workspace --release --locked --offline`, and fmt/strict Clippy on touched crates. Avoid unrelated formatting churn; separate any existing lint fixes. Run stable and 1.75.0 on Linux; macOS/Windows if available. Report skipped/failed legs; do not claim cancelled CI passed. Update CI smoke checks with a small helmet render/compare if feasible. Record compiler/OS, geometry build time, raster+encode time, peak RSS where available and output size. Report benchmark regressions vs Wave 2 baseline; 25% slowdown on unchanged cuirass prompts investigation, not an automatic rejection.

Example acceptance commands (after implementation):
```sh
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
armature validate cuirass
armature validate cuirass --master
armature validate helmet
armature validate helmet --master
armature build helmet out/helmet.glb
armature build helmet out/helmet-master.glb --master
armature condition helmet out/helmet-game --size 1024 --camera-normals --material-masks
armature condition helmet out/helmet-master --size 1024 --master --camera-normals --material-masks
armature condition helmet out/helmet-proxy --size 512 --include-shader-proxies
armature compare helmet out/helmet-compare --size 1024
```
Use the built binary at `target/release/armature` if not on PATH. Check repeat output into separate directories with byte comparison on the same target.

## Parallel maintenance (separate small PR or separate commits)

Do not conflate these with geometry acceptance: improve stale staging-directory diagnostics with safe recovery guidance (never automatically delete preserved previous output); replace brittle manifest filename string extraction with bounded structural validation or strictly validated generated manifest grammar; Windows/MSRV CI evidence; pin third-party Actions to reviewed immutable revisions if possible. Consider safe GLB output replacement policy separately. Do not change existing bundles or silently delete user data. No new dependency without approval.

## Review gate

Gemini submits implementation, test evidence, example outputs, known limitations and a short design rationale. Claude independently checks geometry and publication regressions, malformed input, offline MSRV builds and actual mesh renders. Fresh GPT tests the exact merged/review SHA from a clean checkout without silently fixing failures. Owner decides merge. Next wave (not this assignment): UVs/normals and baking, texture reprojection/seams, then articulation/rigging. General CSG, sophisticated sculpting and GUI remain optional future work.
