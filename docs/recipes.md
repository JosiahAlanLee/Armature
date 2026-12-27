# Recipes (`armature.recipe.v0.1`)

A recipe is a JSON file that describes an asset with the same kernel the built-in fixtures use, so
you can model, texture, rig and export something new without writing Rust or rebuilding Armature.
Every CLI command that takes `<fixture>` also takes a recipe path:

```sh
armature validate examples/recipes/cage_lamp.json
armature build examples/recipes/cage_lamp.json out/lamp.glb --metres
armature unwrap examples/recipes/cage_lamp.json out/lamp-uv --size 2048
armature bake examples/recipes/cage_lamp.json out/lamp-bake --uv out/lamp-uv
armature reproject examples/recipes/cage_lamp.json out/lamp-surface --uv out/lamp-uv --bake out/lamp-bake --procedural
armature build examples/recipes/cage_lamp.json out/lamp-textured.glb --surface out/lamp-surface

armature rig examples/recipes/lever_switch.json out/switch-rig
armature check-motion examples/recipes/lever_switch.json out/switch-motion --rig out/switch-rig
armature animate examples/recipes/lever_switch.json out/switch.glb --rig out/switch-rig --metres
```

While you work on a recipe, look at it:

```sh
armature preview my_lamp.json out/look.png                       # one three-quarter view
armature preview my_lamp.json out/around.png --turntable 6       # all the way round
armature preview my_lamp.json out/latch.png --focus latch        # close up on one part
armature preview my_lamp.json out/open.png --clip OPEN           # the clip as a sheet of frames
armature preview my_lamp.json out/final.png --surface out/lamp-surface
```

`--clip` reads the recipe's own rig, so there is no `rig` step to run first. A material whose
`base_color` alpha is below 1 is see-through here and in both the plain and textured GLB.

The CLI loads the file once and then refers to the asset by the recipe's `name`, so manifests
from one stage (`unwrap`, `bake`, `rig`, ...) match the next stage as long as you pass the same
recipe. A recipe may not reuse a built-in fixture name.

Four worked examples (plus focused feature studies) live in `examples/recipes/`:

- `cage_lamp.json`: a caged bulkhead wall lamp (back box, turned fitter, hollow glass globe, swept
  wire cage, bent conduit, screws, a glow `shader_proxy`). It reproduces the hand-written Rust
  fixture from the 2026-11-30 dogfood exactly (same triangle counts at both detail levels).
- `lever_switch.json`: a wall throw switch with a two-joint rig and three clips. Its first draft
  failed `check-motion` (the lever tail passed 0.04 u from the box); moving the pivot out fixed it.
- `fungal_limb.json`: an articulated shuttering limb driven by spanning `fascicle_bundle`
  musculature (`span_to` 2-bone LBS weights) and colonized via deterministic `surface_scatter`.
- `ecorche_arm.json`: an anatomical mob forequarter and upper limb using `muscle_belly`,
  `muscle_sheet`, bilateral `copies.mirror`, tendon-locked `span_chain` weights, and pose-driven
  `biceps_belly_L` / `triceps_belly_L` flexion bulge joints.

## Conventions

- Map units (Null Run: 32 u = 1 m), `+X` forward, `+Y` left, `+Z` up, right-handed.
- Every shape must come out as a closed, positive-volume solid. Shapes in one part may overlap
  (a rib buried in a boss is fine); parts may overlap too.
- Names (recipe, materials, parts, sockets, joints) are 1-128 ASCII letters, digits, `_` or `-`.
- Unknown keys are errors, and every error names the field (`parts[3].shapes[0].lathe.segments`).
- Files are capped at 4 MiB.

## Top level

```json
{
  "schema": "armature.recipe.v0.1",
  "name": "cage_lamp",
  "summary": "optional text",
  "detail": { "game": { "ring": 16 }, "master": { "ring": 48 } },
  "materials": [ ... ],
  "parts": [ ... ],
  "sockets": [ ... ],
  "rig": { ... }
}
```

`detail` holds named counts for the two levels of detail. Anywhere a count is expected you can
write a number (`"segments": 12`) or a detail key (`"segments": "ring"`); `game` and `master` must
define the same keys. `build`/`validate` use `game` unless `--master` is given; `compare` and `bake`
use both.

### Modeling frames

Use a named rest-space frame to edit a pane, its came and its hinge together.
For example, the following frame places the local X axis diagonally in the
world XY plane, with local Z up.

```json
"frames": {
  "leaf": {"origin": [8, -2, 14], "x": [1, 1, 0], "up": [0, 0, 1]}
}
```

Set `"frame": "leaf"` on each part or socket and on the hinge joint. Shape
coordinates and joint pivots in those entries are local to the frame. When a
track's axis or translation keys are also local, set `frame` on the track
itself. Frame axes are normalized and made orthogonal, with no scaling or
reflection. Surface scatter continues to use world-space hosts.

See [framed_skirt.json](../examples/recipes/framed_skirt.json). Change only
its frame origin to move both pane and lead geometry with their hinge.

### Reference overlays

```sh
armature reference examples/recipes/framed_skirt.json study.svg --sheet study.json
armature reference examples/recipes/framed_skirt.json posed.svg --sheet study.json --clip SWING --frame 6
```

`study.json` supplies the paths, scale and alignment for two reference PNGs.
`origin` is the image pixel corresponding to world origin, measured from
the top-left. Front looks from +X with +Y to the right. Side looks from -Y
with +X to the right. The SVG embeds both images and overlays visible
model edges in cyan. Optional landmark lines connect a yellow reference point
to a cyan model point. `joint` pins follow the evaluated joint in a posed
overlay, or resolve to its recipe pivot in the rest overlay. Use `point`
instead for a stationary model-space landmark.

```json
{
  "front": {
    "image": "front.png", "origin": [240, 540], "pixels_per_unit": 5,
    "landmarks": [{"pixel": [230, 470], "joint": "hinge"}]
  },
  "side": {
    "image": "side.png", "origin": [180, 540], "pixels_per_unit": 5,
    "landmarks": [{"pixel": [220, 470], "point": [8, -2, 14]}]
  }
}
```

### Materials

```json
{ "name": "cast_iron", "base_color": [0.09, 0.085, 0.08, 1.0], "metallic": 0.85, "roughness": 0.62 }
```

`base_color` is linear RGB or RGBA in `0..1`; `metallic` defaults to 0 and `roughness` to 0.8.
Optional `emissive` is linear RGB in `0..1` and defaults to `[0, 0, 0]`.
Armature adds this term to condition and pose previews and writes it as glTF
`emissiveFactor` for static and animated exports. It remains separate from
the shared surface atlas. This is a material channel with no bloom, light
sources, transparency, or proxy geometry.

The procedural texture fallback (`reproject --procedural`, and texels no candidate view covers)
picks a pattern from words in the material name:

| Words in the name | Pattern |
|---|---|
| `glass` | faint waviness with an embedded square wire mesh |
| `paint`, `lacquer` | orange peel with chipped patches |
| `iron`, `steel`, `metal`, `wire`, `rivet`, `zinc`, `chrome` | mottling with fine pitting |
| `rubber`, `tar`, `bitumen`, `felt` | fine even grain |
| `wood`, `timber`, `plank` | warped grain stripes |
| `stone`, `brick`, `concrete`, `plaster`, `masonry` | speckle and mottling |
| `striated_muscle` (exact base material name) | warped longitudinal myofibril bands with sarcomere cross-grain |
| `sinew_tendon`, `ossified_bone` (exact base material names) | taut collagen fibrils with mineral micropores |
| anything else | the original bronze brush pattern (`ceramic` and `cobalt` keep theirs) |

### Parts

```json
{ "name": "fitter", "material": "cast_iron", "role": "surface", "attachment": "root",
  "shapes": [ { "lathe": { ... } } ] }
```

`role` is `surface` (default) or `shader_proxy` (an invisible volume for an engine effect, like
the lamp's glow). `attachment` defaults to `root`; when the recipe has a rig it must name a joint. Optional
`span_to` (`"span_to": "forearm"`) and `span_anchors` (`[[x0, y0, z0], [x1, y1, z1]]`) assign
smooth Hermite 2-bone LBS weights between `attachment` and `span_to` so spanning tendons and
fascicle bellies stretch cleanly across joints (`surface` parts only). For muscles crossing three or
more joints (or routing through a pose-driven belly bulge joint), supply `"span_chain": [{"joint":
"upper_arm", "anchor": [1.8, 12.6, 66.2]}, {"joint": "biceps_belly_L", "anchor": [2.9, 12.6, 53.5]},
{"joint": "forearm", "anchor": [1.6, 12.6, 37.5]}]` (`2..=16` stations; omitted anchors default to
joint rest pivots). Optional `"span_tendons": [origin_frac, insertion_frac]` (`0.0..=0.45` each)
locks the proximal and distal tendon ends at `100%` bone weight so all elastic stretch concentrates
in the fleshy mid-belly. A part's shapes (and their copies) are merged into one mesh.

### Shapes

Each shape has exactly one of the kinds below, plus optional `copies`.

**`lathe`**: a solid of revolution. `stations` are `[s, r]`: distance along `axis` from `origin`,
and radius there; `s` must strictly increase and `r` must be positive.

```json
{ "lathe": { "origin": [1.75, 0, 0], "axis": [1, 0, 0], "up": [0, 0, 1],
             "stations": [[0, 3.45], [0.45, 3.45], [0.75, 3.1]],
             "segments": "ring", "subdivisions": 1 } }
```

`up` (optional) is any vector not parallel to the axis; it only fixes where the ring seam starts.

**`lathe_shell`**: a hollow shell of revolution, open at both ends with sealed rims (globes,
shades, sleeves). `wall` is the radial thickness and must be smaller than every radius; `steps` is
rows per span between stations.

```json
{ "lathe_shell": { "origin": [0, 0, 0], "axis": [1, 0, 0], "wall": 0.18,
                   "meridian": [ { "ellipse": { "centre": 5.69, "radii": [3.5, 3.6],
                                                "from_deg": 52.3, "to_deg": 163.9, "steps": "globe_v" } } ],
                   "segments": "globe_u", "steps": 1 } }
```

**`loft`**: a capped solid through planar sections (each `origin`, `normal`, optional `up`,
`profile`). End profiles must be convex.

```json
{ "loft": { "sections": [
    { "origin": [0, 0, 0], "normal": [1, 0, 0], "up": [0, 0, 1],
      "profile": { "rounded_rect": [8, 10, 1.4], "corner_segments": "corner" } },
    { "origin": [1.8, 0, 0], "normal": [1, 0, 0], "up": [0, 0, 1],
      "profile": { "rounded_rect": [7.4, 9.4, 1.1], "corner_segments": "corner" } } ] } }
```

Section profiles are 2D in the section's frame: `u` is `up × normal`, `v` is `up`.

**`sweep`**: a convex profile swept along a path with rotation-minimising frames. `up` must not be
parallel to the path's start; `roll_deg` turns the profile; `closed: true` makes a ring (a full
360° arc repeats its start point, which is dropped automatically).

```json
{ "sweep": { "path": [ [0.9, 0, 5.2], [0.9, 0, 12],
                       { "arc": { "centre": [-0.7, 0, 12], "u": [1, 0, 0], "v": [0, 0, 1],
                                  "radius": 1.6, "from_deg": 0, "to_deg": 90, "steps": "bend" } },
                       [-1.7, 0, 13.6] ],
             "profile": { "circle": 0.5, "segments": "pipe" }, "up": [0, 1, 0] } }
```

**`fascicle_bundle`**: a tensioned anatomical or mycelial muscle/tendon bundle between `origin` and
`insertion` (with optional `via` guide points, fusiform `belly_bulge`, parabolic `-Z` `sag`,
`strands`, and `twist_turns`). At `game` detail it builds a single unified envelope solid (one UV
chart); at `master` detail it builds `strands` helically wound closed hyphal tubes plus a recessed
core so `armature bake` transfers strand crevices and ambient occlusion onto the game hull.

```json
{ "fascicle_bundle": { "origin": [2.2, 0, 28.5], "via": [[3.3, 0, 17.5]],
                       "insertion": [2.0, 0, 5.5], "radius": 1.15, "belly_bulge": 0.38,
                       "sag": 0.0, "strands": 4, "twist_turns": 1.75,
                       "steps": "fascicle_steps", "segments": "fascicle_seg", "up": [1, 0, 0] } }
```

**`muscle_belly`**: a sculpted skeletal muscle solid along a Catmull-Rom path (`origin`, optional
`via`, `insertion`). `radius` is either one radius or `[width_u, thickness_v]` for strap vs deep
bellies; `peak_at` (`0.15..=0.85`, default `0.50`) shifts peak mass proximally (calf, forearm) or
distally; `tendon_ends` (`[orig, ins]`, default `[0.12, 0.12]`) and `tendon_taper` (`[0.42, 0.38]`)
shape flattened aponeurotic tendon necks; `arch` bows along `+v_axis`; `heads` (`1..=4`) and
`head_split` (`[origin_split, insertion_split]`) form bicipital/tricipital inter-head sulci; and
`inscriptions` (`0..=8`) with `inscription_depth` carve transverse tendinous intersections (rectus
abdominis, myomeres). Both detail levels emit one closed solid; `master` carves deeper septa and
longitudinal myofibril striations for normal/AO baking.

```json
{ "muscle_belly": { "origin": [1.8, 12.6, 66.2], "via": [[2.85, 12.6, 53.5]],
                    "insertion": [1.6, 12.6, 37.5], "radius": [1.58, 1.24],
                    "peak_at": 0.45, "tendon_ends": [0.14, 0.18], "belly_bulge": 0.52,
                    "heads": 2, "head_split": [0.68, 0.16],
                    "steps": "muscle_steps", "segments": "muscle_seg", "up": [1, 0, 0] } }
```

**`muscle_sheet`**: a broad convergent, fan, or multipennate muscle sheet spanning from a skeletal
`origin_line` (`2..=64` points, Catmull-Rom smoothed when 3+) to an `insertion_line` (`2..=64`
points), such as pectoralis major, latissimus dorsi, trapezius, deltoid, gluteus maximus, or
serratus digitations. `thickness` is `[edge_tendon, belly_peak]` (or one scalar); `peak_at`
(`0.15..=0.85`) locates peak thickness; `arch` bows the sheet over underlying ribcages or joints
along `outward` (optional orientation vector); and `lobes` (`1..=24`) with `groove_depth` sculpt
radiating compartments (`master` adds high-frequency myofibril striations).

```json
{ "muscle_sheet": { "origin_line": [[2.2, 1.4, 69.2], [2.9, 1.3, 64.2], [2.5, 1.6, 54.5]],
                    "insertion_line": [[1.5, 11.8, 64.2], [1.3, 11.9, 60.4]],
                    "thickness": [0.34, 1.65], "peak_at": 0.42, "arch": 1.35,
                    "outward": [1, 0.2, 0], "lobes": 4, "groove_depth": 0.36,
                    "steps": "sheet_steps", "across": "sheet_across" } }
```

**`surface_scatter`**: deterministic `SplitMix64` area-weighted blue-noise colony growth seated
onto one or more earlier parts (`on_parts`), filtered by `min_spacing`, `min_normal_up` against
`growth_up`, and optional `bounds` (`[min_xyz, max_xyz]`). Sample anchors and random scales stay
identical between `game` and `master` LODs; `motif` is either `polypore_shelf` (`width`, `reach`,
`thickness`) or `lichen_nodule` (`radius`, `height_scale`).

```json
{ "surface_scatter": { "on_parts": ["upper_strut"], "seed": 152, "count": 5,
                       "min_spacing": 2.4, "min_normal_up": -0.25,
                       "bounds": [[-0.95, 1.75, 17], [0.95, 2.35, 30.5]],
                       "segments": "scatter_seg",
                       "motif": { "polypore_shelf": { "width": [1.8, 2.8],
                                                      "reach": [1.5, 2.4], "thickness": 0.95 } } } }
```

### Profiles

| Profile | Fields |
|---|---|
| `{"circle": r, "segments": n}` | circle of radius `r` |
| `{"ellipse": [rx, ry], "segments": n}` | ellipse |
| `{"rect": [w, h]}` | rectangle |
| `{"rounded_rect": [w, h, r], "corner_segments": n}` | rounded rectangle |
| `{"beveled_rect": [w, h, c]}` | chamfered rectangle |
| `{"points": [[u, v], ...]}` | any counter-clockwise ring (convex where the kind needs it) |

### Station and path generators

Station lists (`stations`, `meridian`) mix explicit `[s, r]` items with elliptical arcs:
`{"ellipse": {"centre": c, "radii": [a, b], "from_deg": t0, "to_deg": t1, "steps": n}}` gives
`s = c - a cos t`, `r = b sin t` (0° is the near pole, 90° the equator, 180° the far pole).

Paths mix explicit `[x, y, z]` points with arcs:
`{"arc": {"centre": c, "u": U, "v": V, "radius": r | "radii": [a, b], "from_deg": t0, "to_deg": t1, "steps": n}}`
gives `c + a cos t U + b sin t V`. Repeated points where items meet are merged.

### Copies

```json
"copies": { "rotate": { "axis": [1, 0, 0], "origin": [0, 0, 0], "count": 6, "start_deg": 30 } }
"copies": { "translate": [[0, 0, 0], [0, -5.8, 0], [0, 0, -7.8]] }
"copies": { "mirror": { "origin": [0, 0, 0], "normal": [0, 1, 0], "keep_original": true } }
```

`rotate` makes `count` copies (`step_deg` defaults to `360 / count`); `translate` makes one copy
per offset (include `[0, 0, 0]` or start at 0° to keep the original). `mirror` reflects across the
plane `(origin, normal)` (defaults `[0, 0, 0]` and sagittal `[0, 1, 0]`, `keep_original: true`),
reversing triangle winding on the reflected copy so signed volume and panel region assignments stay
valid. Copies share the same part and its skinning setup. Use separate parts for left and right
limbs that need to follow different joints.

### Sockets

```json
{ "name": "light_origin", "attachment": "root", "position": [5.69, 0, 0],
  "forward": [1, 0, 0], "left": [0, 1, 0], "up": [0, 0, 1], "description": "..." }
```

Axes default to `+X`, `+Y`, `+Z` and must be a right-handed orthonormal basis.

## Rig

A rig makes the asset work with `rig`, `validate-rig`, `animate`, `pose` and `check-motion`. Parts
are bound rigidly to the joint named by their `attachment`.

```json
"rig": {
  "joints": [ { "name": "root", "pivot": [0, 0, 0] },
              { "name": "lever", "parent": "root", "pivot": [3.1, 0, 1.0],
                "limits_deg": { "pitch": [0, 150] } } ],
  "allowed_overlaps": [ ["lever_arm", "pivot_pin"] ],
  "clips": [
    { "name": "THROW_ON", "fps": 24, "frames": 24,
      "tracks": [ { "joint": "lever", "axis": [0, 1, 0],
                    "keys": [[0, 0], [14, 150], [18, 143], [23, 146]], "ease": "smooth" } ],
      "events": [ { "frame": 14, "name": "contact_made", "note": "Lever reaches the ON stop." } ] } ] }
```

- Joints are listed parents first; `pivot` is the rest position in world space. Rest rotations are
  identity.
- A track rotates its joint about `axis` (world and joint frames agree at rest) by the keyed angle
  in degrees, and/or moves it by `offset_keys` (`[frame, [dx, dy, dz]]`). Keys are held flat
  outside their range; `ease` is `smooth` (default) or `linear`.
- Give a joint several tracks to turn it about several axes in one clip, each with its own keys
  and ease (a hip that swings and splays, a head that turns and nods). They apply in the order
  listed, each about its own fixed axis in the parent joint's frame: for a head, list the nod
  first and the turn second. Offsets from several tracks add up. `driven` helpers read the summed
  angle about their `axis`.
- `frames` is the sample count. A `looping` clip samples frames `0..frames-1` and may key frame
  `frames` to close the loop.
- `allowed_overlaps` lists part pairs that touch by design (a pin through a lever). Everything else
  must keep the motion audit's clearance (0.15 u at rest, 0.25 u while moving).
- `limits_deg` is recorded in the rig contract for engines and tools; clips are not clamped to it.
- Optional `driven` on a joint (`{"source": "forearm", "axis": [0, 1, 0], "angles_deg": [0, -62],
  "offset": [1.15, 0, 1.25], "rotate_axis": [0, 1, 0], "rotate_deg": -10}`) automatically samples a
  translation or rotation channel from a non-driven source joint's authored angle projected onto
  `axis`. The source contributes zero degrees in a clip without a rotation track. An explicit
  track on the helper overrides the generated channel for that clip. The resulting channels can
  drive muscle bulges and reduce bending pinch in GLB 2.0 and IQM v2.

## Units

GLBs are written in map units by default, which glTF tools read as metres, so a 10 u lamp arrives
10 m tall. `build` and `animate` take `--metres` (32 u per metre) or `--unit-scale <u_per_unit>`:
the scene is placed under one `armature_units` node with that scale and `asset.extras.units` is
updated. Vertex, skin, joint and animation data are untouched, so pose verification still runs on
the map-unit data.

## Kernel helpers used by recipes

The same building blocks are public in `armature-geometry` for Rust users:
`lathe_solid`, `lathe_shell`, `profile_circle`, `profile_ellipse` and `merge_meshes`, alongside the
existing lofts, sweeps and shells.

### Panel shell

A shape can contain `"panel_shell": {"boundary": [[0,0,0],[8,0,0],[8,6,0],[0,6,0]], "thickness": 0.5}`.
The boundary is a simple 3D polyline of 3 to 256 points with an implicit closing edge. It can be
concave and can have depth as long as its projection along the winding normal stays simple.
Winding selects the front. Thickness is symmetric along that axis, between 0.001 and 64 map units.

Optional `bevel` insets the face and bevels both rims. It must be below half the thickness and
leave the inset boundary simple. Optional signed `relief` raises or slumps the interior while
keeping the rim fixed. An optional two-point `midline` biases the relief toward that segment.
Optional `chips` takes `seed`, positive `depth`, and `chance` (default 1). Selected edges receive
a seeded notch, capped relative to their length. Use a shallower depth or bevel for tight corners.

The faces and rim form one indexed solid. The unwrap can keep broad planar faces together.
See [leaded_glass.json](../examples/recipes/leaded_glass.json).

### Named panel materials

Add `panel_materials` beside `panel_shell` to assign declared material names
to the front, back, or rim independently. The rim includes bevels and the
edge wall. Omitted regions retain the shape's resolved material, including
its optional tint. Panel names must be unique within their part.

```json
{
  "panel_materials": {"name": "mantle", "front": "glass", "back": "iron", "rim": "iron"},
  "panel_shell": {"boundary": [[0,0,0],[8,0,0],[7,6,0],[0,4,0]], "thickness": 0.5}
}
```

Each explicit assignment has a distinct ID named
`<material>--<part>--<panel>--<region>`. Copies of a shape share these IDs.
The assignment keeps the declared material's PBR properties and adds no
geometry. The front follows the authored boundary winding.

Run `condition --material-masks` to inspect the material palette, the
per-material masks and their IDs in `conditioning_manifest.json`. After
`reproject`, use `coverage_palette.png` and the manifest's coverage legend
to distinguish observed areas, tile fallback and rejected samples. For meshes with
face overrides, the surface manifest also reports `material_coverage` by 1-based
conditioning material ID. When
supplying external `material_tiles.by_material`, use the explicit IDs listed
in the conditioning manifest. Several IDs can point at the same tile file.

See [panel_regions.json](../examples/recipes/panel_regions.json).

### Guided strip

A `guided_strip` takes two guides, `left` and `right`, each a polyline of 2 to 256 3D points,
and `thickness` in map units (0.001 to 64). Author the guides in the same direction.
Their station counts can differ. The strip pairs them by normalized arc length and retains
the stations from both curves. `across` selects 2 to 64 width subdivisions (default 8)
and can reference a detail-table count. The shell thickness follows the sampled local normal.

Optional `taper: [start, end]` scales the width about the strip center at the two ends
(default `[1,1]`, factors from 0.01 to 4). The optional `lap` object extends either side
by its `left` or `right` width in map units. A `lift` raises the extended tips along the local
surface normal. Position adjacent strips so the flange overlaps the neighboring strip.
Optional `ragged: {"seed": 12, "depth": 0.8}` recesses samples at both ends by seeded amounts
bounded by the end spans. Use thinner sections or less lift for tight curvature. Local folds
are rejected. Check clearance between distant spans when wrapping a strip tightly.

See the hood and robe forms in [leaded_glass.json](../examples/recipes/leaded_glass.json).

### Came network

Use a `came_network` shape in a part with its own lead material. Two source forms are available:

- `{"panels": ["wing"], "radius": 0.4, "normal": [1,0,0]}` reads the authored borders of all
  panel shells in the named parts. Shared segments are emitted once, and a vertex on the
  middle of a neighboring border splits that border for matching. Use `"include_boundary": true`
  to also lead the perimeter. Pane bevels and chips do not move these authored centerlines.
  The lead and panes must share a rigid attachment. For copied panels, give explicit edges.
- `{"vertices": [[0,0,0],[4,0,0],[4,3,0]], "edges": [[0,1],[1,2]], "radius": 0.4}`
  uses zero-based vertex indices, welds coincident points, and ignores repeated edges.

`normal` (default `[0,0,1]`) defines the direction of the lead's thickness. The square profile
extends one `radius` (0.001 to 64 map units) on either side of the centerline and to either side
of the pane plane. It follows centerline depth across faceted panes. Junctions share cap
vertices with their incident branches and open ends are sealed. Supply one connected graph
with clear projected spacing, or split disconnected regions into separate shapes. Crossing
or overlapping leadwork and radii that consume the distance between junctions are rejected.

See [leaded_glass.json](../examples/recipes/leaded_glass.json).

### UV chart merging

Chart merging is an unwrap build option. The recipe and its meshes stay the same.

```sh
armature unwrap examples/recipes/leaded_glass.json out/leaded_glass_uv --size 512 --padding 2 --chart-merge-angle 165
```

`--chart-merge-angle` is the maximum angle in degrees between neighboring face normals, in
`[0,180)`. The original unwrap remains the default. Enabled unwrap joins eligible planar and
near-planar surfaces when projection is injective. Small connected trim components of up to 64
triangles can unfold along eligible edges into one metric net when it fits without flips or
overlaps. Repeated copies get unique atlas space and the requested gutters. Charts that fail
unfolding fall back to planar segmentation. Charts are oriented to reduce unused bounding area.

### Tight packing

`armature unwrap <fixture> <out_dir> --tight` packs the charts' real shapes instead of their
bounding boxes. Small charts settle inside the rings and arches of large ones, and every chart
may be turned. The padding is unchanged. The example recipes gain 10% to 41% in texels per map
unit at the same atlas size, and unwrap takes about a second.

The boxed layout remains the default, because textures painted for one layout don't fit another.
Pass the tight bundle to `bake`, `reproject` and `build` as usual.

The unwrap manifest reports area-weighted texels per map unit for each part and measured
small-island occupancy. A small island has an unpadded packed bounding area of at most 64
square texels, and its occupancy is its UV triangle area divided by the entire atlas area.

### Shape tint and material variants

Add `tint` beside the shape kind and `copies`. It is a linear RGB multiplier in
`0..=1` applied to the part material's base color. It preserves alpha, roughness,
metallic, and emissive. Copies inherit the same tint. A part can contain tinted and
untinted shapes while retaining its name, mesh node, joint binding, and collision identity.

```json
{"material_variant":"amber","tint":[1,0.56,0.24],
 "panel_shell":{"boundary":[[0,0,0],[8,0,0],[8,6,0],[0,6,0]],"thickness":0.5}}
```

Optional `material_variant` gives the tint a reusable name within its base material.
Another shape using that base can reference `"material_variant":"amber"` anywhere
in the recipe. Conflicting definitions and undefined references are errors. A generated
name such as `glass--variant-amber` is the material name in render manifests, artist tile
maps, and GLB. Tint-only variants get a deterministic ID from the RGB values. The
resulting ID must fit the existing 128-character material-name limit. These keys apply
to surface parts. Textured GLBs use atlas color, and each material retains its own
emission. This is pigment variation for the existing material pipeline.
