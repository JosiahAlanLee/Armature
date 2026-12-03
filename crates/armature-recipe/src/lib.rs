//! `armature.recipe.v0.1`: describe an asset in a JSON file instead of Rust.
//!
//! A recipe lists materials, parts built from kernel shapes (lathe, lathe shell, loft, sweep,
//! each with optional rotational or translated copies), rest-space sockets, game/master detail
//! tables, and an optional rigid rig (joints, hinge-style keyframed clips). The CLI accepts a
//! recipe path anywhere it accepts a built-in fixture name. See `docs/recipes.md`.

use armature_core::{Material, Mesh, Part, Role, Scene, Vec3};
use armature_geometry::came::{came_network, panel_borders, CameGraph};
use armature_geometry::loft::{loft_solid, Section3D};
use armature_geometry::panel::{panel_shell_with_faces, EdgeChips, PanelShell};
use armature_geometry::socket::Socket;
use armature_geometry::strip::{guided_strip, GuidedStrip, RaggedEnds, StripLap};
use armature_geometry::sweep::{
    profile_beveled_rect, profile_rect, profile_rounded_rect, sweep_capped, sweep_closed_loop,
};
use armature_geometry::{
    fascicle_bundle, lathe_shell, lathe_solid, merge_meshes, profile_circle, profile_ellipse,
    surface_scatter, FascicleSpec, ScatterMotif, SurfaceScatterSpec,
};
use armature_rig::{
    enforce_quat_track_sign_continuity, quat_from_axis_angle, AnimationSet, BindingMode, ClipDef,
    ClipEvent, JointChannel, JointDef, JointLimitsDeg, PartBinding, Quat, RigLimits, RigSpec,
    ScalePolicy, SceneBindings, ValidatedRig, VertexWeights, ANIMATION_SCHEMA_V01,
    BINDINGS_SCHEMA_V01, RIG_SCHEMA_V01,
};
use armature_surface::json::{parse_json_bounded, JsonValue};
use armature_surface::{scene_connectivity_fingerprint, scene_surface_fingerprint};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const RECIPE_SCHEMA_V01: &str = "armature.recipe.v0.1";
/// Largest recipe file accepted.
pub const MAX_RECIPE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_COUNT: usize = 4096;

type Obj = BTreeMap<String, JsonValue>;

#[cfg(test)]
mod modeling_frame_tests;

/// Everything the CLI needs from a rig-capable source.
pub type RigBundle = (Scene, RigSpec, ValidatedRig, SceneBindings, AnimationSet);

// ---------------------------------------------------------------------------------------------
// Small JSON helpers with path-qualified errors and unknown-key rejection.

fn obj<'a>(v: &'a JsonValue, at: &str) -> Result<&'a Obj, String> {
    v.as_obj().map_err(|_| format!("{at}: expected an object"))
}
fn arr<'a>(v: &'a JsonValue, at: &str) -> Result<&'a [JsonValue], String> {
    v.as_arr().map_err(|_| format!("{at}: expected an array"))
}
fn num(v: &JsonValue, at: &str) -> Result<f32, String> {
    let x = v.as_f64().map_err(|_| format!("{at}: expected a number"))?;
    if !x.is_finite() || x.abs() > 1.0e6 {
        return Err(format!("{at}: number out of range"));
    }
    Ok(x as f32)
}
fn string(v: &JsonValue, at: &str) -> Result<String, String> {
    Ok(v.as_str()
        .map_err(|_| format!("{at}: expected a string"))?
        .to_string())
}
fn vec3(v: &JsonValue, at: &str) -> Result<Vec3, String> {
    let a = arr(v, at)?;
    if a.len() != 3 {
        return Err(format!("{at}: expected [x, y, z]"));
    }
    Ok([num(&a[0], at)?, num(&a[1], at)?, num(&a[2], at)?])
}
fn pair(v: &JsonValue, at: &str) -> Result<[f32; 2], String> {
    let a = arr(v, at)?;
    if a.len() != 2 {
        return Err(format!("{at}: expected a pair [a, b]"));
    }
    Ok([num(&a[0], at)?, num(&a[1], at)?])
}
fn req<'a>(o: &'a Obj, key: &str, at: &str) -> Result<&'a JsonValue, String> {
    o.get(key).ok_or_else(|| format!("{at}: missing '{key}'"))
}
fn check_keys(o: &Obj, allowed: &[&str], at: &str) -> Result<(), String> {
    for k in o.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!(
                "{at}: unknown key '{k}' (expected one of: {})",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}
fn identifier(s: &str, at: &str) -> Result<(), String> {
    if s.is_empty()
        || s.len() > 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "{at}: '{s}' must be 1-128 ASCII letters, digits, '_' or '-'"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Typed recipe.

/// A count that is either literal or a key into the active detail table (`game` or `master`).
#[derive(Clone, Debug, PartialEq)]
pub enum Count {
    Lit(usize),
    Key(String),
}

impl Count {
    fn parse(v: &JsonValue, at: &str) -> Result<Self, String> {
        if let Ok(s) = v.as_str() {
            return Ok(Self::Key(s.to_string()));
        }
        let x = v
            .as_f64()
            .map_err(|_| format!("{at}: expected an integer or a detail key"))?;
        if x.fract() != 0.0 || !(1.0..=MAX_COUNT as f64).contains(&x) {
            return Err(format!("{at}: count must be an integer in 1..={MAX_COUNT}"));
        }
        Ok(Self::Lit(x as usize))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Profile {
    Circle(f32, Count),
    Ellipse([f32; 2], Count),
    Rect([f32; 2]),
    RoundedRect([f32; 3], Count),
    BeveledRect([f32; 3]),
    Points(Vec<[f32; 2]>),
}

/// A meridian station list item: an explicit `[s, r]` or an elliptical arc generator.
#[derive(Clone, Debug, PartialEq)]
pub enum StationItem {
    At([f32; 2]),
    /// `s = centre - a cos t`, `r = b sin t`, `t` from `from_deg` to `to_deg` (0 = near pole).
    Ellipse {
        centre: f32,
        radii: [f32; 2],
        from_deg: f32,
        to_deg: f32,
        steps: Count,
    },
}

/// A path item: an explicit point or an elliptical arc `c + a cos t u + b sin t v`.
#[derive(Clone, Debug, PartialEq)]
pub enum PathItem {
    At(Vec3),
    Arc {
        centre: Vec3,
        u: Vec3,
        v: Vec3,
        radii: [f32; 2],
        from_deg: f32,
        to_deg: f32,
        steps: Count,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SectionSpec {
    pub origin: Vec3,
    pub normal: Vec3,
    pub up: Vec3,
    pub profile: Profile,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CameSource {
    Explicit(CameGraph),
    Panels {
        parts: Vec<String>,
        include_boundary: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ShapeKind {
    PanelShell(PanelShell),
    CameNetwork {
        source: CameSource,
        normal: Vec3,
        radius: f32,
    },
    GuidedStrip {
        spec: GuidedStrip,
        across: Count,
    },
    Lathe {
        origin: Vec3,
        axis: Vec3,
        up: Vec3,
        stations: Vec<StationItem>,
        segments: Count,
        subdivisions: Count,
    },
    LatheShell {
        origin: Vec3,
        axis: Vec3,
        up: Vec3,
        meridian: Vec<StationItem>,
        wall: f32,
        segments: Count,
        steps: Count,
    },
    Loft {
        sections: Vec<SectionSpec>,
        subdivisions: Count,
    },
    Sweep {
        path: Vec<PathItem>,
        profile: Profile,
        up: Vec3,
        roll_deg: f32,
        closed: bool,
    },
    FascicleBundle {
        origin: Vec3,
        insertion: Vec3,
        via: Vec<Vec3>,
        radius: f32,
        belly_bulge: f32,
        sag: f32,
        strands: usize,
        twist_turns: f32,
        steps: Count,
        segments: Count,
        up: Vec3,
    },
    SurfaceScatter {
        on_parts: Vec<String>,
        seed: u64,
        count: usize,
        min_spacing: f32,
        min_normal_up: f32,
        bounds: Option<[Vec3; 2]>,
        growth_up: Vec3,
        segments: Count,
        motif: ScatterMotif,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Copies {
    /// `count` copies rotated about `axis` through `origin`, starting at `start_deg`.
    Rotate {
        origin: Vec3,
        axis: Vec3,
        count: usize,
        start_deg: f32,
        step_deg: f32,
    },
    /// One copy per offset.
    Translate(Vec<Vec3>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub kind: ShapeKind,
    pub panel_materials: Option<PanelMaterials>,
    pub copies: Option<Copies>,
    pub tint: Option<Vec3>,
    pub material_variant: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PanelMaterials {
    pub name: String,
    /// Overrides in triangle order: front, back, rim.
    pub regions: [Option<String>; 3],
}

const PANEL_REGIONS: [&str; 3] = ["front", "back", "rim"];

#[derive(Clone, Debug, PartialEq)]
pub struct PartSpec {
    pub name: String,
    pub material: usize,
    pub role: Role,
    pub attachment: String,
    /// Optional insertion joint for 2-bone Hermite LBS spanning musculature/cords (`Wave 6`).
    pub span_to: Option<String>,
    /// Optional world-space `[origin_anchor, insertion_anchor]` overriding joint pivots for weight ramp.
    pub span_anchors: Option<[Vec3; 2]>,
    pub shapes: Vec<Shape>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackSpec {
    pub joint: String,
    pub axis: Option<Vec3>,
    /// `(frame, degrees)` keys for the rotation about `axis`.
    pub angle_keys: Vec<(f32, f32)>,
    /// `(frame, offset)` keys added to the joint's rest translation.
    pub offset_keys: Vec<(f32, Vec3)>,
    pub smooth: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClipSpec {
    pub name: String,
    pub fps: u32,
    pub frames: u32,
    pub looping: bool,
    pub tracks: Vec<TrackSpec>,
    pub events: Vec<ClipEvent>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointSpec {
    pub name: String,
    pub parent: Option<String>,
    pub pivot: Vec3,
    pub limits_deg: Option<JointLimitsDeg>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RigRecipe {
    pub joints: Vec<JointSpec>,
    pub allowed_overlaps: Vec<(String, String)>,
    pub clips: Vec<ClipSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    pub name: String,
    pub summary: String,
    pub detail_game: BTreeMap<String, usize>,
    pub detail_master: BTreeMap<String, usize>,
    pub materials: Vec<Material>,
    pub parts: Vec<PartSpec>,
    pub sockets: Vec<Socket>,
    pub rig: Option<RigRecipe>,
}

// ---------------------------------------------------------------------------------------------
// Parsing.

fn parse_profile(v: &JsonValue, at: &str) -> Result<Profile, String> {
    let o = obj(v, at)?;
    let seg = |o: &Obj, key: &str| -> Result<Count, String> {
        o.get(key)
            .map(|c| Count::parse(c, &format!("{at}.{key}")))
            .unwrap_or_else(|| Err(format!("{at}: missing '{key}'")))
    };
    if let Some(r) = o.get("circle") {
        check_keys(o, &["circle", "segments"], at)?;
        return Ok(Profile::Circle(
            num(r, &format!("{at}.circle"))?,
            seg(o, "segments")?,
        ));
    }
    if let Some(r) = o.get("ellipse") {
        check_keys(o, &["ellipse", "segments"], at)?;
        return Ok(Profile::Ellipse(
            pair(r, &format!("{at}.ellipse"))?,
            seg(o, "segments")?,
        ));
    }
    if let Some(r) = o.get("rect") {
        check_keys(o, &["rect"], at)?;
        return Ok(Profile::Rect(pair(r, &format!("{at}.rect"))?));
    }
    let three = |r: &JsonValue, k: &str| -> Result<[f32; 3], String> {
        let p = format!("{at}.{k}");
        let a = arr(r, &p)?;
        if a.len() != 3 {
            return Err(format!("{p}: expected [width, height, size]"));
        }
        Ok([num(&a[0], &p)?, num(&a[1], &p)?, num(&a[2], &p)?])
    };
    if let Some(r) = o.get("rounded_rect") {
        check_keys(o, &["rounded_rect", "corner_segments"], at)?;
        return Ok(Profile::RoundedRect(
            three(r, "rounded_rect")?,
            seg(o, "corner_segments")?,
        ));
    }
    if let Some(r) = o.get("beveled_rect") {
        check_keys(o, &["beveled_rect"], at)?;
        return Ok(Profile::BeveledRect(three(r, "beveled_rect")?));
    }
    if let Some(r) = o.get("points") {
        check_keys(o, &["points"], at)?;
        let pts = arr(r, &format!("{at}.points"))?
            .iter()
            .enumerate()
            .map(|(i, p)| pair(p, &format!("{at}.points[{i}]")))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Profile::Points(pts));
    }
    Err(format!(
        "{at}: profile must be one of circle, ellipse, rect, rounded_rect, beveled_rect, points"
    ))
}

fn parse_stations(v: &JsonValue, at: &str) -> Result<Vec<StationItem>, String> {
    arr(v, at)?
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let at = format!("{at}[{i}]");
            if item.as_arr().is_ok() {
                return Ok(StationItem::At(pair(item, &at)?));
            }
            let o = obj(item, &at)?;
            check_keys(o, &["ellipse"], &at)?;
            let e = obj(req(o, "ellipse", &at)?, &format!("{at}.ellipse"))?;
            let at = format!("{at}.ellipse");
            check_keys(e, &["centre", "radii", "from_deg", "to_deg", "steps"], &at)?;
            Ok(StationItem::Ellipse {
                centre: num(req(e, "centre", &at)?, &at)?,
                radii: pair(req(e, "radii", &at)?, &at)?,
                from_deg: num(req(e, "from_deg", &at)?, &at)?,
                to_deg: num(req(e, "to_deg", &at)?, &at)?,
                steps: Count::parse(req(e, "steps", &at)?, &format!("{at}.steps"))?,
            })
        })
        .collect()
}

fn parse_path(v: &JsonValue, at: &str) -> Result<Vec<PathItem>, String> {
    arr(v, at)?
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let at = format!("{at}[{i}]");
            if item.as_arr().is_ok() {
                return Ok(PathItem::At(vec3(item, &at)?));
            }
            let o = obj(item, &at)?;
            check_keys(o, &["arc"], &at)?;
            let a = obj(req(o, "arc", &at)?, &format!("{at}.arc"))?;
            let at = format!("{at}.arc");
            check_keys(
                a,
                &[
                    "centre", "u", "v", "radius", "radii", "from_deg", "to_deg", "steps",
                ],
                &at,
            )?;
            let radii = match (a.get("radius"), a.get("radii")) {
                (Some(r), None) => {
                    let r = num(r, &at)?;
                    [r, r]
                }
                (None, Some(r)) => pair(r, &at)?,
                _ => return Err(format!("{at}: give exactly one of 'radius' or 'radii'")),
            };
            Ok(PathItem::Arc {
                centre: vec3(req(a, "centre", &at)?, &at)?,
                u: vec3(req(a, "u", &at)?, &at)?,
                v: vec3(req(a, "v", &at)?, &at)?,
                radii,
                from_deg: num(req(a, "from_deg", &at)?, &at)?,
                to_deg: num(req(a, "to_deg", &at)?, &at)?,
                steps: Count::parse(req(a, "steps", &at)?, &format!("{at}.steps"))?,
            })
        })
        .collect()
}

fn default_up(axis: Vec3) -> Vec3 {
    // Any vector well away from the axis: +Z unless the axis is mostly vertical.
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if l > 0.0 && (axis[2] / l).abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn parse_u64_seed(v: &JsonValue, at: &str) -> Result<u64, String> {
    let x = v
        .as_f64()
        .map_err(|_| format!("{at}: expected a non-negative integer seed"))?;
    if !x.is_finite() || x.fract() != 0.0 || !(0.0..=9_007_199_254_740_991.0).contains(&x) {
        return Err(format!(
            "{at}: seed must be an exact integer in 0..=9007199254740991"
        ));
    }
    Ok(x as u64)
}

fn parse_scatter_motif(v: &JsonValue, at: &str) -> Result<ScatterMotif, String> {
    let o = obj(v, at)?;
    if let Some(ps) = o.get("polypore_shelf") {
        check_keys(o, &["polypore_shelf"], at)?;
        let at = format!("{at}.polypore_shelf");
        let po = obj(ps, &at)?;
        check_keys(po, &["width", "reach", "thickness"], &at)?;
        return Ok(ScatterMotif::PolyporeShelf {
            width: pair(req(po, "width", &at)?, &format!("{at}.width"))?,
            reach: pair(req(po, "reach", &at)?, &format!("{at}.reach"))?,
            thickness: po
                .get("thickness")
                .map(|t| num(t, &format!("{at}.thickness")))
                .unwrap_or(Ok(0.85))?,
        });
    }
    if let Some(ln) = o.get("lichen_nodule") {
        check_keys(o, &["lichen_nodule"], at)?;
        let at = format!("{at}.lichen_nodule");
        let lo = obj(ln, &at)?;
        check_keys(lo, &["radius", "height_scale"], &at)?;
        return Ok(ScatterMotif::LichenNodule {
            radius: pair(req(lo, "radius", &at)?, &format!("{at}.radius"))?,
            height_scale: lo
                .get("height_scale")
                .map(|h| num(h, &format!("{at}.height_scale")))
                .unwrap_or(Ok(0.75))?,
        });
    }
    Err(format!(
        "{at}: motif must contain 'polypore_shelf' or 'lichen_nodule'"
    ))
}

fn point_list(v: &JsonValue, at: &str) -> Result<Vec<Vec3>, String> {
    arr(v, at)?
        .iter()
        .enumerate()
        .map(|(i, point)| vec3(point, &format!("{at}[{i}]")))
        .collect()
}

fn optional_num(o: &Obj, key: &str, at: &str, default: f32) -> Result<f32, String> {
    o.get(key)
        .map_or(Ok(default), |value| num(value, &format!("{at}.{key}")))
}

fn parse_panel_shell(o: &Obj, at: &str) -> Result<PanelShell, String> {
    check_keys(
        o,
        &[
            "boundary",
            "thickness",
            "bevel",
            "relief",
            "midline",
            "chips",
        ],
        at,
    )?;
    let midline = o
        .get("midline")
        .map(|v| {
            point_list(v, &format!("{at}.midline"))?
                .try_into()
                .map_err(|_| format!("{at}.midline: expected two points"))
        })
        .transpose()?;
    let chips = o
        .get("chips")
        .map(|v| {
            let at = format!("{at}.chips");
            let b = obj(v, &at)?;
            check_keys(b, &["seed", "depth", "chance"], &at)?;
            Ok::<_, String>(EdgeChips {
                seed: parse_u64_seed(req(b, "seed", &at)?, &at)?,
                depth: num(req(b, "depth", &at)?, &at)?,
                chance: optional_num(b, "chance", &at, 1.0)?,
            })
        })
        .transpose()?;
    Ok(PanelShell {
        boundary: point_list(req(o, "boundary", at)?, &format!("{at}.boundary"))?,
        thickness: num(req(o, "thickness", at)?, at)?,
        bevel: optional_num(o, "bevel", at, 0.0)?,
        relief: optional_num(o, "relief", at, 0.0)?,
        midline,
        chips,
    })
}

fn parse_shape(v: &JsonValue, at: &str) -> Result<Shape, String> {
    let o = obj(v, at)?;
    let kinds = [
        "panel_shell",
        "came_network",
        "guided_strip",
        "lathe",
        "lathe_shell",
        "loft",
        "sweep",
        "fascicle_bundle",
        "surface_scatter",
    ];
    let present: Vec<&str> = kinds
        .iter()
        .copied()
        .filter(|k| o.contains_key(*k))
        .collect();
    if present.len() != 1 {
        return Err(format!(
            "{at}: a shape needs exactly one of {}",
            kinds.join(", ")
        ));
    }
    check_keys(
        o,
        &[
            present[0],
            "copies",
            "tint",
            "material_variant",
            "panel_materials",
        ],
        at,
    )?;
    let panel_materials = o
        .get("panel_materials")
        .map(|v| {
            let context = format!("{at}.panel_materials");
            if present[0] != "panel_shell" {
                return Err(format!("{context}: requires a panel_shell"));
            }
            let o = obj(v, &context)?;
            check_keys(o, &["name", "front", "back", "rim"], &context)?;
            let name = string(req(o, "name", &context)?, &context)?;
            identifier(&name, &context)?;
            let mut regions = [None, None, None];
            for (key, region) in PANEL_REGIONS.into_iter().zip(&mut regions) {
                if let Some(v) = o.get(key) {
                    let name = string(v, &context)?;
                    identifier(&name, &context)?;
                    *region = Some(name);
                }
            }
            if regions.iter().all(Option::is_none) {
                return Err(format!("{context}: provide at least one region material"));
            }
            Ok(PanelMaterials { name, regions })
        })
        .transpose()?;
    let tint = o
        .get("tint")
        .map(|v| vec3(v, &format!("{at}.tint")))
        .transpose()?;
    if tint.is_some_and(|c| c.iter().any(|f| !(0.0..=1.0).contains(f))) {
        return Err(format!(
            "{at}.tint: expected linear RGB multipliers in 0..=1"
        ));
    }
    let material_variant = o
        .get("material_variant")
        .map(|v| {
            let at = format!("{at}.material_variant");
            let name = string(v, &at)?;
            identifier(&name, &at)?;
            Ok::<_, String>(name)
        })
        .transpose()?;
    let at_k = format!("{at}.{}", present[0]);
    let b = obj(&o[present[0]], &at_k)?;
    let at = at_k.as_str();
    let count_or = |key: &str, default: usize| -> Result<Count, String> {
        b.get(key)
            .map(|c| Count::parse(c, &format!("{at}.{key}")))
            .unwrap_or(Ok(Count::Lit(default)))
    };
    let kind = match present[0] {
        "panel_shell" => ShapeKind::PanelShell(parse_panel_shell(b, at)?),
        "came_network" => {
            let source = if let Some(names) = b.get("panels") {
                check_keys(b, &["panels", "include_boundary", "normal", "radius"], at)?;
                let parts: Vec<_> = arr(names, at)?
                    .iter()
                    .map(|v| {
                        let name = string(v, at)?;
                        identifier(&name, at)?;
                        Ok(name)
                    })
                    .collect::<Result<_, String>>()?;
                if parts.is_empty() || parts.iter().collect::<BTreeSet<_>>().len() != parts.len() {
                    return Err(format!("{at}: panels must list unique part names"));
                }
                CameSource::Panels {
                    parts,
                    include_boundary: b.get("include_boundary").map_or(Ok(false), |v| {
                        v.as_bool()
                            .map_err(|_| format!("{at}.include_boundary: expected a boolean"))
                    })?,
                }
            } else {
                check_keys(b, &["vertices", "edges", "normal", "radius"], at)?;
                let vertices = point_list(req(b, "vertices", at)?, &format!("{at}.vertices"))?;
                let edges = arr(req(b, "edges", at)?, at)?
                    .iter()
                    .map(|e| {
                        let ends = arr(e, at)?;
                        if ends.len() != 2 {
                            return Err(format!("{at}.edges: each edge needs two vertex indices"));
                        }
                        let index = |end: &JsonValue| {
                            let n = end
                                .as_f64()
                                .map_err(|_| format!("{at}.edges: expected an integer index"))?;
                            if n >= 0.0 && n < vertices.len() as f64 && n.fract() == 0.0 {
                                Ok(n as usize)
                            } else {
                                Err(format!("{at}.edges: expected a zero-based vertex index"))
                            }
                        };
                        Ok([index(&ends[0])?, index(&ends[1])?])
                    })
                    .collect::<Result<_, String>>()?;
                CameSource::Explicit(CameGraph { vertices, edges })
            };
            ShapeKind::CameNetwork {
                source,
                normal: b.get("normal").map_or(Ok([0., 0., 1.]), |v| vec3(v, at))?,
                radius: num(req(b, "radius", at)?, at)?,
            }
        }
        "guided_strip" => {
            check_keys(
                b,
                &[
                    "left",
                    "right",
                    "thickness",
                    "across",
                    "taper",
                    "lap",
                    "ragged",
                ],
                at,
            )?;
            let lap = b
                .get("lap")
                .map(|v| {
                    let at = format!("{at}.lap");
                    let l = obj(v, &at)?;
                    check_keys(l, &["left", "right", "lift"], &at)?;
                    Ok::<_, String>(StripLap {
                        left: optional_num(l, "left", &at, 0.0)?,
                        right: optional_num(l, "right", &at, 0.0)?,
                        lift: optional_num(l, "lift", &at, 0.0)?,
                    })
                })
                .transpose()?
                .unwrap_or_default();
            let ragged = b
                .get("ragged")
                .map(|v| {
                    let at = format!("{at}.ragged");
                    let r = obj(v, &at)?;
                    check_keys(r, &["seed", "depth"], &at)?;
                    Ok::<_, String>(RaggedEnds {
                        seed: parse_u64_seed(req(r, "seed", &at)?, &at)?,
                        depth: num(req(r, "depth", &at)?, &at)?,
                    })
                })
                .transpose()?;
            ShapeKind::GuidedStrip {
                across: count_or("across", 8)?,
                spec: GuidedStrip {
                    left: point_list(req(b, "left", at)?, &format!("{at}.left"))?,
                    right: point_list(req(b, "right", at)?, &format!("{at}.right"))?,
                    thickness: num(req(b, "thickness", at)?, at)?,
                    across: 8,
                    taper: b
                        .get("taper")
                        .map_or(Ok([1.0, 1.0]), |v| pair(v, &format!("{at}.taper")))?,
                    lap,
                    ragged,
                },
            }
        }
        "lathe" => {
            check_keys(
                b,
                &[
                    "origin",
                    "axis",
                    "up",
                    "stations",
                    "segments",
                    "subdivisions",
                ],
                at,
            )?;
            let axis = vec3(req(b, "axis", at)?, at)?;
            ShapeKind::Lathe {
                origin: vec3(req(b, "origin", at)?, at)?,
                up: b
                    .get("up")
                    .map(|u| vec3(u, at))
                    .unwrap_or(Ok(default_up(axis)))?,
                axis,
                stations: parse_stations(req(b, "stations", at)?, &format!("{at}.stations"))?,
                segments: Count::parse(req(b, "segments", at)?, &format!("{at}.segments"))?,
                subdivisions: count_or("subdivisions", 1)?,
            }
        }
        "lathe_shell" => {
            check_keys(
                b,
                &[
                    "origin", "axis", "up", "meridian", "wall", "segments", "steps",
                ],
                at,
            )?;
            let axis = vec3(req(b, "axis", at)?, at)?;
            ShapeKind::LatheShell {
                origin: vec3(req(b, "origin", at)?, at)?,
                up: b
                    .get("up")
                    .map(|u| vec3(u, at))
                    .unwrap_or(Ok(default_up(axis)))?,
                axis,
                meridian: parse_stations(req(b, "meridian", at)?, &format!("{at}.meridian"))?,
                wall: num(req(b, "wall", at)?, &format!("{at}.wall"))?,
                segments: Count::parse(req(b, "segments", at)?, &format!("{at}.segments"))?,
                steps: count_or("steps", 1)?,
            }
        }
        "loft" => {
            check_keys(b, &["sections", "subdivisions"], at)?;
            let sections = arr(req(b, "sections", at)?, &format!("{at}.sections"))?
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let at = format!("{at}.sections[{i}]");
                    let so = obj(s, &at)?;
                    check_keys(so, &["origin", "normal", "up", "profile"], &at)?;
                    let normal = vec3(req(so, "normal", &at)?, &at)?;
                    Ok(SectionSpec {
                        origin: vec3(req(so, "origin", &at)?, &at)?,
                        up: so
                            .get("up")
                            .map(|u| vec3(u, &at))
                            .unwrap_or(Ok(default_up(normal)))?,
                        normal,
                        profile: parse_profile(req(so, "profile", &at)?, &format!("{at}.profile"))?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            ShapeKind::Loft {
                sections,
                subdivisions: count_or("subdivisions", 1)?,
            }
        }
        "sweep" => {
            check_keys(b, &["path", "profile", "up", "roll_deg", "closed"], at)?;
            ShapeKind::Sweep {
                path: parse_path(req(b, "path", at)?, &format!("{at}.path"))?,
                profile: parse_profile(req(b, "profile", at)?, &format!("{at}.profile"))?,
                up: vec3(req(b, "up", at)?, &format!("{at}.up"))?,
                roll_deg: b.get("roll_deg").map(|r| num(r, at)).unwrap_or(Ok(0.0))?,
                closed: b
                    .get("closed")
                    .map(|c| {
                        c.as_bool()
                            .map_err(|_| format!("{at}.closed: expected true/false"))
                    })
                    .unwrap_or(Ok(false))?,
            }
        }
        "fascicle_bundle" => {
            check_keys(
                b,
                &[
                    "origin",
                    "insertion",
                    "via",
                    "radius",
                    "belly_bulge",
                    "sag",
                    "strands",
                    "twist_turns",
                    "steps",
                    "segments",
                    "up",
                ],
                at,
            )?;
            let origin = vec3(req(b, "origin", at)?, &format!("{at}.origin"))?;
            let insertion = vec3(req(b, "insertion", at)?, &format!("{at}.insertion"))?;
            let via = match b.get("via") {
                None => Vec::new(),
                Some(vv) => arr(vv, &format!("{at}.via"))?
                    .iter()
                    .enumerate()
                    .map(|(i, p)| vec3(p, &format!("{at}.via[{i}]")))
                    .collect::<Result<Vec<_>, _>>()?,
            };
            let strands = match b.get("strands") {
                None => 3usize,
                Some(sv) => match Count::parse(sv, &format!("{at}.strands"))? {
                    Count::Lit(n) if (2..=16).contains(&n) => n,
                    _ => return Err(format!("{at}.strands: expected an integer in 2..=16")),
                },
            };
            let axis_guess = [
                insertion[0] - origin[0],
                insertion[1] - origin[1],
                insertion[2] - origin[2],
            ];
            ShapeKind::FascicleBundle {
                origin,
                insertion,
                via,
                radius: num(req(b, "radius", at)?, &format!("{at}.radius"))?,
                belly_bulge: b
                    .get("belly_bulge")
                    .map(|x| num(x, &format!("{at}.belly_bulge")))
                    .unwrap_or(Ok(0.28))?,
                sag: b
                    .get("sag")
                    .map(|x| num(x, &format!("{at}.sag")))
                    .unwrap_or(Ok(0.0))?,
                strands,
                twist_turns: b
                    .get("twist_turns")
                    .map(|x| num(x, &format!("{at}.twist_turns")))
                    .unwrap_or(Ok(1.25))?,
                steps: count_or("steps", 16)?,
                segments: Count::parse(req(b, "segments", at)?, &format!("{at}.segments"))?,
                up: b
                    .get("up")
                    .map(|u| vec3(u, &format!("{at}.up")))
                    .unwrap_or(Ok(default_up(axis_guess)))?,
            }
        }
        _ => {
            check_keys(
                b,
                &[
                    "on_parts",
                    "seed",
                    "count",
                    "min_spacing",
                    "min_normal_up",
                    "bounds",
                    "growth_up",
                    "segments",
                    "motif",
                ],
                at,
            )?;
            let on_parts = arr(req(b, "on_parts", at)?, &format!("{at}.on_parts"))?
                .iter()
                .enumerate()
                .map(|(i, pv)| {
                    let s = string(pv, &format!("{at}.on_parts[{i}]"))?;
                    identifier(&s, &format!("{at}.on_parts[{i}]"))?;
                    Ok(s)
                })
                .collect::<Result<Vec<_>, String>>()?;
            if on_parts.is_empty() || on_parts.len() > 64 {
                return Err(format!("{at}.on_parts: expected 1..=64 part names"));
            }
            let count = match Count::parse(req(b, "count", at)?, &format!("{at}.count"))? {
                Count::Lit(n) if (1..=512).contains(&n) => n,
                _ => return Err(format!("{at}.count: expected an integer in 1..=512")),
            };
            let bounds = match b.get("bounds") {
                None => None,
                Some(bv) => {
                    let ba = arr(bv, &format!("{at}.bounds"))?;
                    if ba.len() != 2 {
                        return Err(format!("{at}.bounds: expected [min_xyz, max_xyz]"));
                    }
                    Some([
                        vec3(&ba[0], &format!("{at}.bounds[0]"))?,
                        vec3(&ba[1], &format!("{at}.bounds[1]"))?,
                    ])
                }
            };
            ShapeKind::SurfaceScatter {
                on_parts,
                seed: parse_u64_seed(req(b, "seed", at)?, &format!("{at}.seed"))?,
                count,
                min_spacing: num(req(b, "min_spacing", at)?, &format!("{at}.min_spacing"))?,
                min_normal_up: b
                    .get("min_normal_up")
                    .map(|x| num(x, &format!("{at}.min_normal_up")))
                    .unwrap_or(Ok(-1.0))?,
                bounds,
                growth_up: b
                    .get("growth_up")
                    .map(|u| vec3(u, &format!("{at}.growth_up")))
                    .unwrap_or(Ok([0.0, 0.0, 1.0]))?,
                segments: Count::parse(req(b, "segments", at)?, &format!("{at}.segments"))?,
                motif: parse_scatter_motif(req(b, "motif", at)?, &format!("{at}.motif"))?,
            }
        }
    };
    let at_shape = at.rsplit_once('.').map(|x| x.0).unwrap_or(at);
    let copies = match o.get("copies") {
        None => None,
        Some(c) => {
            let at = format!("{at_shape}.copies");
            let co = obj(c, &at)?;
            if let Some(r) = co.get("rotate") {
                check_keys(co, &["rotate"], &at)?;
                let at = format!("{at}.rotate");
                let ro = obj(r, &at)?;
                check_keys(
                    ro,
                    &["origin", "axis", "count", "start_deg", "step_deg"],
                    &at,
                )?;
                let count = match Count::parse(req(ro, "count", &at)?, &format!("{at}.count"))? {
                    Count::Lit(n) if n <= 512 => n,
                    _ => return Err(format!("{at}.count: expected an integer in 1..=512")),
                };
                Some(Copies::Rotate {
                    origin: ro
                        .get("origin")
                        .map(|v| vec3(v, &at))
                        .unwrap_or(Ok([0.0; 3]))?,
                    axis: vec3(req(ro, "axis", &at)?, &at)?,
                    count,
                    start_deg: ro
                        .get("start_deg")
                        .map(|v| num(v, &at))
                        .unwrap_or(Ok(0.0))?,
                    step_deg: ro
                        .get("step_deg")
                        .map(|v| num(v, &at))
                        .unwrap_or(Ok(360.0 / count as f32))?,
                })
            } else if let Some(t) = co.get("translate") {
                check_keys(co, &["translate"], &at)?;
                let offs = arr(t, &format!("{at}.translate"))?
                    .iter()
                    .enumerate()
                    .map(|(i, v)| vec3(v, &format!("{at}.translate[{i}]")))
                    .collect::<Result<Vec<_>, _>>()?;
                if offs.is_empty() || offs.len() > 512 {
                    return Err(format!("{at}.translate: expected 1..=512 offsets"));
                }
                Some(Copies::Translate(offs))
            } else {
                return Err(format!("{at}: expected 'rotate' or 'translate'"));
            }
        }
    };
    Ok(Shape {
        kind,
        panel_materials,
        copies,
        tint,
        material_variant,
    })
}

fn parse_detail(v: Option<&JsonValue>, which: &str) -> Result<BTreeMap<String, usize>, String> {
    let mut out = BTreeMap::new();
    let Some(v) = v else { return Ok(out) };
    let at = format!("detail.{which}");
    for (k, c) in obj(v, &at)? {
        identifier(k, &at)?;
        match Count::parse(c, &format!("{at}.{k}"))? {
            Count::Lit(n) => {
                out.insert(k.clone(), n);
            }
            Count::Key(_) => return Err(format!("{at}.{k}: detail values must be integers")),
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct ModelingFrame {
    origin: Vec3,
    axes: [Vec3; 3],
}

impl ModelingFrame {
    fn direction(self, [x, y, z]: Vec3) -> Vec3 {
        std::array::from_fn(|i| self.axes[0][i] * x + self.axes[1][i] * y + self.axes[2][i] * z)
    }

    fn point(self, p: Vec3) -> Vec3 {
        let d = self.direction(p);
        std::array::from_fn(|i| self.origin[i] + d[i])
    }

    fn apply_shape(self, shape: &mut Shape) -> Result<(), String> {
        let point = |p: &mut Vec3| *p = self.point(*p);
        let direction = |v: &mut Vec3| *v = self.direction(*v);
        match &mut shape.kind {
            ShapeKind::PanelShell(panel) => {
                panel.boundary.iter_mut().for_each(point);
                if let Some(line) = &mut panel.midline {
                    line.iter_mut().for_each(point);
                }
            }
            ShapeKind::CameNetwork { source, normal, .. } => {
                if let CameSource::Explicit(graph) = source {
                    graph.vertices.iter_mut().for_each(point);
                }
                direction(normal);
            }
            ShapeKind::GuidedStrip { spec, .. } => {
                spec.left.iter_mut().for_each(point);
                spec.right.iter_mut().for_each(point);
            }
            ShapeKind::Lathe {
                origin, axis, up, ..
            }
            | ShapeKind::LatheShell {
                origin, axis, up, ..
            } => {
                point(origin);
                direction(axis);
                direction(up);
            }
            ShapeKind::Loft { sections, .. } => {
                for section in sections {
                    point(&mut section.origin);
                    direction(&mut section.normal);
                    direction(&mut section.up);
                }
            }
            ShapeKind::Sweep { path, up, .. } => {
                for item in path {
                    match item {
                        PathItem::At(p) => point(p),
                        PathItem::Arc { centre, u, v, .. } => {
                            point(centre);
                            direction(u);
                            direction(v);
                        }
                    }
                }
                direction(up);
            }
            ShapeKind::FascicleBundle {
                origin,
                insertion,
                via,
                up,
                ..
            } => {
                point(origin);
                point(insertion);
                via.iter_mut().for_each(point);
                direction(up);
            }
            ShapeKind::SurfaceScatter { .. } => {
                return Err("surface_scatter uses world-space host geometry and cannot use a modeling frame".into());
            }
        }
        match &mut shape.copies {
            Some(Copies::Translate(offsets)) => offsets.iter_mut().for_each(direction),
            Some(Copies::Rotate { origin, axis, .. }) => {
                point(origin);
                direction(axis);
            }
            None => {}
        }
        Ok(())
    }
}

fn parse_frames(value: Option<&JsonValue>) -> Result<BTreeMap<String, ModelingFrame>, String> {
    let Some(value) = value else {
        return Ok(BTreeMap::new());
    };
    obj(value, "frames")?
        .iter()
        .map(|(name, value)| {
            let at = format!("frames.{name}");
            identifier(name, &at)?;
            let o = obj(value, &at)?;
            check_keys(o, &["origin", "x", "up"], &at)?;
            let normalize = |v: Vec3| {
                let length = armature_core::dot(v, v).sqrt();
                (length.is_finite() && length > 1e-6).then(|| v.map(|v| v / length))
            };
            let x = normalize(vec3(req(o, "x", &at)?, &at)?)
                .ok_or_else(|| format!("{at}.x: expected a nonzero direction"))?;
            let up = normalize(vec3(req(o, "up", &at)?, &at)?)
                .ok_or_else(|| format!("{at}.up: expected a nonzero direction"))?;
            let y = normalize(armature_core::cross(up, x))
                .ok_or_else(|| format!("{at}: x and up must not be parallel"))?;
            let z = armature_core::cross(x, y);
            Ok((
                name.clone(),
                ModelingFrame {
                    origin: vec3(req(o, "origin", &at)?, &at)?,
                    axes: [x, y, z],
                },
            ))
        })
        .collect()
}

fn modeling_frame(
    object: &Obj,
    frames: &BTreeMap<String, ModelingFrame>,
    at: &str,
) -> Result<Option<ModelingFrame>, String> {
    object
        .get("frame")
        .map(|value| {
            let name = string(value, &format!("{at}.frame"))?;
            frames
                .get(&name)
                .copied()
                .ok_or_else(|| format!("{at}.frame: unknown frame '{name}'"))
        })
        .transpose()
}

fn parse_rig(v: &JsonValue, frames: &BTreeMap<String, ModelingFrame>) -> Result<RigRecipe, String> {
    let at = "rig";
    let o = obj(v, at)?;
    check_keys(o, &["joints", "allowed_overlaps", "clips"], at)?;
    let joints = arr(req(o, "joints", at)?, "rig.joints")?
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let at = format!("rig.joints[{i}]");
            let jo = obj(j, &at)?;
            check_keys(jo, &["name", "parent", "pivot", "limits_deg", "frame"], &at)?;
            let name = string(req(jo, "name", &at)?, &at)?;
            identifier(&name, &at)?;
            let limits_deg = match jo.get("limits_deg") {
                None => None,
                Some(l) => {
                    let at = format!("{at}.limits_deg");
                    let lo = obj(l, &at)?;
                    check_keys(lo, &["yaw", "pitch", "roll"], &at)?;
                    let g = |k: &str| lo.get(k).map(|v| pair(v, &at)).unwrap_or(Ok([0.0, 0.0]));
                    Some(JointLimitsDeg {
                        yaw_deg: g("yaw")?,
                        pitch_deg: g("pitch")?,
                        roll_deg: g("roll")?,
                    })
                }
            };
            let pivot = vec3(req(jo, "pivot", &at)?, &at)?;
            let frame = modeling_frame(jo, frames, &at)?;
            Ok(JointSpec {
                name,
                parent: jo.get("parent").map(|p| string(p, &at)).transpose()?,
                pivot: frame.map_or(pivot, |frame| frame.point(pivot)),
                limits_deg,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let allowed_overlaps = match o.get("allowed_overlaps") {
        None => Vec::new(),
        Some(a) => arr(a, "rig.allowed_overlaps")?
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let at = format!("rig.allowed_overlaps[{i}]");
                let pa = arr(p, &at)?;
                if pa.len() != 2 {
                    return Err(format!("{at}: expected [part_a, part_b]"));
                }
                let (a, b) = (string(&pa[0], &at)?, string(&pa[1], &at)?);
                Ok(if a <= b { (a, b) } else { (b, a) })
            })
            .collect::<Result<Vec<_>, String>>()?,
    };
    let clips = arr(req(o, "clips", at)?, "rig.clips")?
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let at = format!("rig.clips[{i}]");
            let co = obj(c, &at)?;
            check_keys(
                co,
                &["name", "fps", "frames", "looping", "tracks", "events"],
                &at,
            )?;
            let name = string(req(co, "name", &at)?, &at)?;
            let int = |k: &str| -> Result<u32, String> {
                match Count::parse(req(co, k, &at)?, &format!("{at}.{k}"))? {
                    Count::Lit(n) => Ok(n as u32),
                    Count::Key(_) => Err(format!("{at}.{k}: expected an integer")),
                }
            };
            let tracks = arr(req(co, "tracks", &at)?, &format!("{at}.tracks"))?
                .iter()
                .enumerate()
                .map(|(t, tr)| {
                    let at = format!("{at}.tracks[{t}]");
                    let to = obj(tr, &at)?;
                    check_keys(
                        to,
                        &["joint", "axis", "keys", "offset_keys", "ease", "frame"],
                        &at,
                    )?;
                    let keys = |k: &str| -> Result<Vec<(f32, JsonValue)>, String> {
                        match to.get(k) {
                            None => Ok(Vec::new()),
                            Some(v) => arr(v, &format!("{at}.{k}"))?
                                .iter()
                                .enumerate()
                                .map(|(n, kv)| {
                                    let at = format!("{at}.{k}[{n}]");
                                    let ka = arr(kv, &at)?;
                                    if ka.len() != 2 {
                                        return Err(format!("{at}: expected [frame, value]"));
                                    }
                                    Ok((num(&ka[0], &at)?, ka[1].clone()))
                                })
                                .collect(),
                        }
                    };
                    let angle_keys = keys("keys")?
                        .into_iter()
                        .map(|(f, v)| Ok((f, num(&v, &format!("{at}.keys"))?)))
                        .collect::<Result<Vec<_>, String>>()?;
                    let mut offset_keys = keys("offset_keys")?
                        .into_iter()
                        .map(|(f, v)| Ok((f, vec3(&v, &format!("{at}.offset_keys"))?)))
                        .collect::<Result<Vec<_>, String>>()?;
                    let mut axis = to.get("axis").map(|a| vec3(a, &at)).transpose()?;
                    if let Some(frame) = modeling_frame(to, frames, &at)? {
                        axis = axis.map(|axis| frame.direction(axis));
                        for (_, offset) in &mut offset_keys {
                            *offset = frame.direction(*offset);
                        }
                    }
                    if angle_keys.is_empty() && offset_keys.is_empty() {
                        return Err(format!("{at}: needs 'keys' (with 'axis') or 'offset_keys'"));
                    }
                    if !angle_keys.is_empty() && axis.is_none() {
                        return Err(format!("{at}: rotation 'keys' need an 'axis'"));
                    }
                    for ks in [
                        angle_keys.iter().map(|k| k.0).collect::<Vec<_>>(),
                        offset_keys.iter().map(|k| k.0).collect(),
                    ] {
                        if ks.windows(2).any(|w| w[1] <= w[0]) {
                            return Err(format!("{at}: key frames must strictly increase"));
                        }
                    }
                    let smooth = match to.get("ease").map(|e| string(e, &at)).transpose()? {
                        None => true,
                        Some(e) if e == "smooth" => true,
                        Some(e) if e == "linear" => false,
                        Some(e) => return Err(format!("{at}.ease: '{e}' is not smooth or linear")),
                    };
                    Ok(TrackSpec {
                        joint: string(req(to, "joint", &at)?, &at)?,
                        axis,
                        angle_keys,
                        offset_keys,
                        smooth,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            let fps = int("fps")?;
            let events = match co.get("events") {
                None => Vec::new(),
                Some(e) => arr(e, &format!("{at}.events"))?
                    .iter()
                    .enumerate()
                    .map(|(n, ev)| {
                        let at = format!("{at}.events[{n}]");
                        let eo = obj(ev, &at)?;
                        check_keys(eo, &["frame", "name", "note"], &at)?;
                        let f = num(req(eo, "frame", &at)?, &format!("{at}.frame"))?;
                        if f.fract() != 0.0 || f < 0.0 {
                            return Err(format!("{at}.frame: expected a whole frame number"));
                        }
                        let frame = f as u32;
                        Ok(ClipEvent {
                            frame,
                            time_sec: frame as f32 / fps.max(1) as f32,
                            name: string(req(eo, "name", &at)?, &at)?,
                            note: eo
                                .get("note")
                                .map(|n| string(n, &at))
                                .unwrap_or(Ok(String::new()))?,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?,
            };
            Ok(ClipSpec {
                name,
                fps,
                frames: int("frames")?,
                looping: co
                    .get("looping")
                    .map(|l| {
                        l.as_bool()
                            .map_err(|_| format!("{at}.looping: expected true/false"))
                    })
                    .unwrap_or(Ok(false))?,
                tracks,
                events,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(RigRecipe {
        joints,
        allowed_overlaps,
        clips,
    })
}

impl Recipe {
    /// Parse and check a recipe document (structure, names and references; geometry is
    /// checked when it is built).
    pub fn from_json_str(src: &str) -> Result<Self, String> {
        let doc = parse_json_bounded(src)?;
        let o = obj(&doc, "recipe")?;
        check_keys(
            o,
            &[
                "schema",
                "name",
                "summary",
                "detail",
                "frames",
                "materials",
                "parts",
                "sockets",
                "rig",
            ],
            "recipe",
        )?;
        let schema = string(req(o, "schema", "recipe")?, "recipe.schema")?;
        if schema != RECIPE_SCHEMA_V01 {
            return Err(format!(
                "recipe.schema: expected '{RECIPE_SCHEMA_V01}', found '{schema}'"
            ));
        }
        let name = string(req(o, "name", "recipe")?, "recipe.name")?;
        identifier(&name, "recipe.name")?;
        let summary = o
            .get("summary")
            .map(|s| string(s, "recipe.summary"))
            .unwrap_or(Ok(String::new()))?;
        let (detail_game, detail_master) = match o.get("detail") {
            None => (BTreeMap::new(), BTreeMap::new()),
            Some(d) => {
                let dobj = obj(d, "detail")?;
                check_keys(dobj, &["game", "master"], "detail")?;
                let g = parse_detail(dobj.get("game"), "game")?;
                let m = parse_detail(dobj.get("master"), "master")?;
                if g.keys().ne(m.keys()) {
                    return Err("detail: 'game' and 'master' must define the same keys".into());
                }
                (g, m)
            }
        };

        let mut materials = Vec::new();
        let mut mat_index = BTreeMap::new();
        for (i, m) in arr(req(o, "materials", "recipe")?, "materials")?
            .iter()
            .enumerate()
        {
            let at = format!("materials[{i}]");
            let mo = obj(m, &at)?;
            check_keys(
                mo,
                &["name", "base_color", "metallic", "roughness", "emissive"],
                &at,
            )?;
            let mname = string(req(mo, "name", &at)?, &at)?;
            identifier(&mname, &at)?;
            let bc = arr(req(mo, "base_color", &at)?, &format!("{at}.base_color"))?;
            if bc.len() != 3 && bc.len() != 4 {
                return Err(format!(
                    "{at}.base_color: expected [r, g, b] or [r, g, b, a]"
                ));
            }
            let mut base_color = [1.0f32; 4];
            for (k, c) in bc.iter().enumerate() {
                base_color[k] = num(c, &format!("{at}.base_color"))?;
            }
            let unit = |k: &str, d: f32| -> Result<f32, String> {
                mo.get(k)
                    .map(|v| num(v, &format!("{at}.{k}")))
                    .unwrap_or(Ok(d))
            };
            let emissive = mo
                .get("emissive")
                .map(|v| vec3(v, &format!("{at}.emissive")))
                .transpose()?
                .unwrap_or([0.0; 3]);
            if emissive.iter().any(|v| !(0.0..=1.0).contains(v)) {
                return Err(format!("{at}.emissive: channels must be in 0..=1"));
            }
            mat_index.insert(mname.clone(), materials.len());
            materials.push(Material {
                name: mname,
                base_color,
                emissive,
                metallic: unit("metallic", 0.0)?,
                roughness: unit("roughness", 0.8)?,
            });
        }
        if materials.is_empty() {
            return Err("materials: at least one material is required".into());
        }

        let frames = parse_frames(o.get("frames"))?;
        let mut parts = Vec::new();
        for (i, p) in arr(req(o, "parts", "recipe")?, "parts")?.iter().enumerate() {
            let at = format!("parts[{i}]");
            let po = obj(p, &at)?;
            check_keys(
                po,
                &[
                    "name",
                    "material",
                    "role",
                    "attachment",
                    "span_to",
                    "span_anchors",
                    "frame",
                    "shapes",
                ],
                &at,
            )?;
            let pname = string(req(po, "name", &at)?, &at)?;
            identifier(&pname, &at)?;
            let mref = string(req(po, "material", &at)?, &at)?;
            let material = *mat_index
                .get(&mref)
                .ok_or_else(|| format!("{at}.material: no material named '{mref}'"))?;
            let role = match po
                .get("role")
                .map(|r| string(r, &at))
                .transpose()?
                .as_deref()
            {
                None | Some("surface") => Role::Surface,
                Some("shader_proxy") => Role::ShaderProxy,
                Some(r) => return Err(format!("{at}.role: '{r}' is not surface or shader_proxy")),
            };
            let attachment = po
                .get("attachment")
                .map(|a| string(a, &at))
                .unwrap_or(Ok("root".to_string()))?;
            identifier(&attachment, &format!("{at}.attachment"))?;
            let mut shapes = arr(req(po, "shapes", &at)?, &format!("{at}.shapes"))?
                .iter()
                .enumerate()
                .map(|(k, s)| parse_shape(s, &format!("{at}.shapes[{k}]")))
                .collect::<Result<Vec<_>, _>>()?;
            if shapes.is_empty() {
                return Err(format!("{at}.shapes: at least one shape is required"));
            }
            let span_to = match po.get("span_to") {
                None => None,
                Some(sv) => {
                    let s = string(sv, &format!("{at}.span_to"))?;
                    identifier(&s, &format!("{at}.span_to"))?;
                    if role == Role::ShaderProxy {
                        return Err(format!(
                            "{at}.span_to: shader_proxy parts must remain rigidly attached"
                        ));
                    }
                    if s == attachment {
                        return Err(format!(
                            "{at}.span_to: must name a different joint than 'attachment'"
                        ));
                    }
                    Some(s)
                }
            };
            let span_anchors = match po.get("span_anchors") {
                None => None,
                Some(av) => {
                    if span_to.is_none() {
                        return Err(format!("{at}.span_anchors: requires 'span_to'"));
                    }
                    let aa = arr(av, &format!("{at}.span_anchors"))?;
                    if aa.len() != 2 {
                        return Err(format!(
                            "{at}.span_anchors: expected [origin_xyz, insertion_xyz]"
                        ));
                    }
                    Some([
                        vec3(&aa[0], &format!("{at}.span_anchors[0]"))?,
                        vec3(&aa[1], &format!("{at}.span_anchors[1]"))?,
                    ])
                }
            };
            let mut span_anchors = span_anchors;
            if let Some(frame) = modeling_frame(po, &frames, &at)? {
                for (i, shape) in shapes.iter_mut().enumerate() {
                    frame
                        .apply_shape(shape)
                        .map_err(|err| format!("{at}.shapes[{i}]: {err}"))?;
                }
                if let Some(points) = &mut span_anchors {
                    *points = points.map(|p| frame.point(p));
                }
            }
            parts.push(PartSpec {
                name: pname,
                material,
                role,
                attachment,
                span_to,
                span_anchors,
                shapes,
            });
        }
        if parts.is_empty() {
            return Err("parts: at least one part is required".into());
        }
        {
            let mut built_names = BTreeSet::new();
            for (pi, p) in parts.iter().enumerate() {
                for (si, s) in p.shapes.iter().enumerate() {
                    if let ShapeKind::SurfaceScatter { on_parts, .. } = &s.kind {
                        for host in on_parts {
                            if !built_names.contains(host) {
                                return Err(format!(
                                    "parts[{pi}].shapes[{si}].surface_scatter.on_parts: '{}' must name an earlier part in 'parts'",
                                    host
                                ));
                            }
                        }
                    }
                }
                built_names.insert(p.name.clone());
            }
        }

        let mut sockets = Vec::new();
        if let Some(s) = o.get("sockets") {
            for (i, sv) in arr(s, "sockets")?.iter().enumerate() {
                let at = format!("sockets[{i}]");
                let so = obj(sv, &at)?;
                check_keys(
                    so,
                    &[
                        "name",
                        "attachment",
                        "position",
                        "forward",
                        "left",
                        "up",
                        "description",
                        "frame",
                    ],
                    &at,
                )?;
                let mut sock = Socket {
                    name: string(req(so, "name", &at)?, &at)?,
                    attachment: so
                        .get("attachment")
                        .map(|a| string(a, &at))
                        .unwrap_or(Ok("root".to_string()))?,
                    position: vec3(req(so, "position", &at)?, &at)?,
                    forward: so
                        .get("forward")
                        .map(|v| vec3(v, &at))
                        .unwrap_or(Ok([1.0, 0.0, 0.0]))?,
                    left: so
                        .get("left")
                        .map(|v| vec3(v, &at))
                        .unwrap_or(Ok([0.0, 1.0, 0.0]))?,
                    up: so
                        .get("up")
                        .map(|v| vec3(v, &at))
                        .unwrap_or(Ok([0.0, 0.0, 1.0]))?,
                    description: so
                        .get("description")
                        .map(|d| string(d, &at))
                        .unwrap_or(Ok(String::new()))?,
                };
                if let Some(frame) = modeling_frame(so, &frames, &at)? {
                    sock.position = frame.point(sock.position);
                    sock.forward = frame.direction(sock.forward);
                    sock.left = frame.direction(sock.left);
                    sock.up = frame.direction(sock.up);
                }
                sock.validate().map_err(|e| format!("{at}: {e}"))?;
                sockets.push(sock);
            }
        }
        let rig = o
            .get("rig")
            .map(|rig| parse_rig(rig, &frames))
            .transpose()?;
        let r = Self {
            name,
            summary,
            detail_game,
            detail_master,
            materials,
            parts,
            sockets,
            rig,
        };
        r.check_detail_keys()?;
        Ok(r)
    }

    /// Read and parse a recipe file (at most 4 MiB).
    pub fn load(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.len() > MAX_RECIPE_BYTES {
            return Err(format!(
                "{}: recipe larger than {MAX_RECIPE_BYTES} bytes",
                path.display()
            ));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn check_detail_keys(&self) -> Result<(), String> {
        let mut used = BTreeSet::new();
        let mut note = |c: &Count| {
            if let Count::Key(k) = c {
                used.insert(k.clone());
            }
        };
        let note_profile = |p: &Profile, note: &mut dyn FnMut(&Count)| match p {
            Profile::Circle(_, c) | Profile::Ellipse(_, c) | Profile::RoundedRect(_, c) => note(c),
            _ => {}
        };
        for p in &self.parts {
            for s in &p.shapes {
                match &s.kind {
                    ShapeKind::PanelShell(_) | ShapeKind::CameNetwork { .. } => {}
                    ShapeKind::GuidedStrip { across, .. } => note(across),
                    ShapeKind::Lathe {
                        stations,
                        segments,
                        subdivisions,
                        ..
                    } => {
                        note(segments);
                        note(subdivisions);
                        for st in stations {
                            if let StationItem::Ellipse { steps, .. } = st {
                                note(steps);
                            }
                        }
                    }
                    ShapeKind::LatheShell {
                        meridian,
                        segments,
                        steps,
                        ..
                    } => {
                        note(segments);
                        note(steps);
                        for st in meridian {
                            if let StationItem::Ellipse { steps, .. } = st {
                                note(steps);
                            }
                        }
                    }
                    ShapeKind::Loft {
                        sections,
                        subdivisions,
                    } => {
                        note(subdivisions);
                        for sec in sections {
                            note_profile(&sec.profile, &mut note);
                        }
                    }
                    ShapeKind::Sweep { path, profile, .. } => {
                        note_profile(profile, &mut note);
                        for it in path {
                            if let PathItem::Arc { steps, .. } = it {
                                note(steps);
                            }
                        }
                    }
                    ShapeKind::FascicleBundle {
                        steps, segments, ..
                    } => {
                        note(steps);
                        note(segments);
                    }
                    ShapeKind::SurfaceScatter { segments, .. } => {
                        note(segments);
                    }
                }
            }
        }
        for k in used {
            if !self.detail_game.contains_key(&k) {
                return Err(format!(
                    "detail key '{k}' is used but not defined in detail.game/master"
                ));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Building.

    fn count(&self, c: &Count, master: bool) -> usize {
        match c {
            Count::Lit(n) => *n,
            Count::Key(k) => {
                let t = if master {
                    &self.detail_master
                } else {
                    &self.detail_game
                };
                t[k] // checked at parse time
            }
        }
    }

    fn profile(&self, p: &Profile, master: bool) -> Result<Vec<[f32; 2]>, String> {
        match p {
            Profile::Circle(r, c) => profile_circle(*r, self.count(c, master)),
            Profile::Ellipse([rx, ry], c) => profile_ellipse(*rx, *ry, self.count(c, master)),
            Profile::Rect([w, h]) => profile_rect(*w, *h),
            Profile::RoundedRect([w, h, r], c) => {
                profile_rounded_rect(*w, *h, *r, self.count(c, master))
            }
            Profile::BeveledRect([w, h, c]) => profile_beveled_rect(*w, *h, *c),
            Profile::Points(p) => Ok(p.clone()),
        }
    }

    fn stations(&self, items: &[StationItem], master: bool) -> Vec<[f32; 2]> {
        let mut out: Vec<[f32; 2]> = Vec::new();
        let mut push = |p: [f32; 2]| {
            if out.last().map_or(true, |q| {
                (q[0] - p[0]).abs() > 1e-6 || (q[1] - p[1]).abs() > 1e-6
            }) {
                out.push(p);
            }
        };
        for it in items {
            match it {
                StationItem::At(p) => push(*p),
                StationItem::Ellipse {
                    centre,
                    radii: [a, b],
                    from_deg,
                    to_deg,
                    steps,
                } => {
                    let n = self.count(steps, master);
                    for i in 0..=n {
                        let t = (from_deg + (to_deg - from_deg) * i as f32 / n as f32).to_radians();
                        push([centre - a * t.cos(), b * t.sin()]);
                    }
                }
            }
        }
        out
    }

    fn path(&self, items: &[PathItem], master: bool) -> Vec<Vec3> {
        let mut out: Vec<Vec3> = Vec::new();
        let mut push = |p: Vec3| {
            if out.last().map_or(true, |q| {
                (q[0] - p[0]).abs() + (q[1] - p[1]).abs() + (q[2] - p[2]).abs() > 1e-5
            }) {
                out.push(p);
            }
        };
        for it in items {
            match it {
                PathItem::At(p) => push(*p),
                PathItem::Arc {
                    centre,
                    u,
                    v,
                    radii: [a, b],
                    from_deg,
                    to_deg,
                    steps,
                } => {
                    let n = self.count(steps, master);
                    for i in 0..=n {
                        let t = (from_deg + (to_deg - from_deg) * i as f32 / n as f32).to_radians();
                        let (c, s) = (a * t.cos(), b * t.sin());
                        push([
                            centre[0] + c * u[0] + s * v[0],
                            centre[1] + c * u[1] + s * v[1],
                            centre[2] + c * u[2] + s * v[2],
                        ]);
                    }
                }
            }
        }
        out
    }

    fn build_shape(
        &self,
        shape: &Shape,
        built_parts: &[Part],
        master: bool,
    ) -> Result<(Vec<Mesh>, usize), String> {
        let mut panel_face_count = 0;
        let mesh = match &shape.kind {
            ShapeKind::PanelShell(spec) => {
                let (mesh, count) = panel_shell_with_faces(spec)?;
                panel_face_count = count;
                mesh
            }
            ShapeKind::CameNetwork {
                source,
                normal,
                radius,
            } => match source {
                CameSource::Explicit(graph) => came_network(graph, *normal, *radius)?,
                CameSource::Panels {
                    parts,
                    include_boundary,
                } => {
                    let mut boundaries = Vec::new();
                    for name in parts {
                        let part = self
                            .parts
                            .iter()
                            .find(|p| p.name == *name)
                            .ok_or_else(|| format!("unknown came panel part '{name}'"))?;
                        let start = boundaries.len();
                        for shape in &part.shapes {
                            if let ShapeKind::PanelShell(spec) = &shape.kind {
                                if shape.copies.is_some() {
                                    return Err(format!("came panel part '{name}' uses copies; supply explicit edges"));
                                }
                                boundaries.push(spec.boundary.as_slice());
                            }
                        }
                        if boundaries.len() == start {
                            return Err(format!("came panel part '{name}' has no panel shells"));
                        }
                    }
                    let graph = panel_borders(&boundaries, *include_boundary)?;
                    came_network(&graph, *normal, *radius)?
                }
            },
            ShapeKind::GuidedStrip { spec, across } => {
                let mut spec = spec.clone();
                spec.across = self.count(across, master);
                guided_strip(&spec)?
            }
            ShapeKind::Lathe {
                origin,
                axis,
                up,
                stations,
                segments,
                subdivisions,
            } => lathe_solid(
                *origin,
                *axis,
                *up,
                &self.stations(stations, master),
                self.count(segments, master),
                self.count(subdivisions, master),
            )?,
            ShapeKind::LatheShell {
                origin,
                axis,
                up,
                meridian,
                wall,
                segments,
                steps,
            } => lathe_shell(
                *origin,
                *axis,
                *up,
                &self.stations(meridian, master),
                *wall,
                self.count(segments, master),
                self.count(steps, master),
            )?,
            ShapeKind::Loft {
                sections,
                subdivisions,
            } => {
                let secs = sections
                    .iter()
                    .map(|s| {
                        Section3D::new(s.origin, s.normal, s.up, self.profile(&s.profile, master)?)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                loft_solid(&secs, self.count(subdivisions, master))?
            }
            ShapeKind::Sweep {
                path,
                profile,
                up,
                roll_deg,
                closed,
            } => {
                let mut pts = self.path(path, master);
                let prof = self.profile(profile, master)?;
                if *closed {
                    // A full-circle arc repeats its start point; a closed loop lists it once.
                    if pts.len() > 3 {
                        let (a, b) = (pts[0], pts[pts.len() - 1]);
                        if (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 1e-4 {
                            pts.pop();
                        }
                    }
                    sweep_closed_loop(&pts, &prof, *up, roll_deg.to_radians())?
                } else {
                    sweep_capped(&pts, &prof, *up, roll_deg.to_radians())?
                }
            }
            ShapeKind::FascicleBundle {
                origin,
                insertion,
                via,
                radius,
                belly_bulge,
                sag,
                strands,
                twist_turns,
                steps,
                segments,
                up,
            } => fascicle_bundle(
                &FascicleSpec {
                    origin: *origin,
                    insertion: *insertion,
                    via: via.clone(),
                    radius: *radius,
                    belly_bulge: *belly_bulge,
                    sag: *sag,
                    strands: *strands,
                    twist_turns: *twist_turns,
                    steps: self.count(steps, master),
                    ring_segments: self.count(segments, master),
                    up_hint: *up,
                },
                master,
            )?,
            ShapeKind::SurfaceScatter {
                on_parts,
                seed,
                count,
                min_spacing,
                min_normal_up,
                bounds,
                growth_up,
                segments,
                motif,
            } => {
                let mut host_refs = Vec::with_capacity(on_parts.len());
                for hname in on_parts {
                    let hp = built_parts
                        .iter()
                        .find(|bp| &bp.name == hname)
                        .ok_or_else(|| format!("surface_scatter: missing host part '{hname}'"))?;
                    host_refs.push(&hp.mesh);
                }
                surface_scatter(
                    &host_refs,
                    &SurfaceScatterSpec {
                        seed: *seed,
                        count: *count,
                        min_spacing: *min_spacing,
                        min_normal_up: *min_normal_up,
                        bounds: *bounds,
                        growth_up: *growth_up,
                        segments: self.count(segments, master),
                        motif: motif.clone(),
                    },
                    master,
                )?
            }
        };
        let meshes = match &shape.copies {
            None => vec![mesh],
            Some(Copies::Translate(offs)) => offs
                .iter()
                .map(|o| Mesh {
                    positions: mesh
                        .positions
                        .iter()
                        .map(|p| [p[0] + o[0], p[1] + o[1], p[2] + o[2]])
                        .collect(),
                    triangles: mesh.triangles.clone(),
                })
                .collect(),
            Some(Copies::Rotate {
                origin,
                axis,
                count,
                start_deg,
                step_deg,
            }) => {
                let mut out = Vec::with_capacity(*count);
                for k in 0..*count {
                    let q = quat_from_axis_angle(
                        *axis,
                        (start_deg + step_deg * k as f32).to_radians(),
                    )?;
                    out.push(Mesh {
                        positions: mesh
                            .positions
                            .iter()
                            .map(|p| {
                                let r = armature_rig::quat_rotate_vec3(
                                    q,
                                    [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]],
                                );
                                [r[0] + origin[0], r[1] + origin[1], r[2] + origin[2]]
                            })
                            .collect(),
                        triangles: mesh.triangles.clone(),
                    });
                }
                out
            }
        };
        Ok((meshes, panel_face_count))
    }

    fn shape_material_name(&self, part: &PartSpec, shape: &Shape) -> Option<String> {
        let base = &self.materials[part.material].name;
        if let Some(name) = &shape.material_variant {
            Some(format!("{base}--variant-{name}"))
        } else {
            shape.tint.map(|tint| {
                let [r, g, b] = tint.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
                format!("{base}--tint-{r:08x}{g:08x}{b:08x}")
            })
        }
    }

    fn region_name(part: &PartSpec, panel: &PanelMaterials, region: &str, base: &str) -> String {
        format!("{base}--{}--{}--{region}", part.name, panel.name)
    }

    fn scene_materials(&self) -> Result<(Vec<Material>, BTreeMap<String, usize>), String> {
        let mut definitions = BTreeMap::new();
        let mut references = BTreeSet::new();
        let base_names: BTreeSet<_> = self.materials.iter().map(|m| m.name.as_str()).collect();
        for part in &self.parts {
            for shape in &part.shapes {
                let Some(name) = self.shape_material_name(part, shape) else {
                    continue;
                };
                if part.role != Role::Surface {
                    return Err(format!(
                        "part '{}': shape tints require a surface part",
                        part.name
                    ));
                }
                identifier(&name, "generated material variant ID")?;
                if base_names.contains(name.as_str()) {
                    return Err(format!(
                        "material variant '{name}' conflicts with a declared material"
                    ));
                }
                if let Some(tint) = shape.tint {
                    let def = (part.material, tint);
                    if definitions
                        .insert(name.clone(), def)
                        .is_some_and(|previous| previous != def)
                    {
                        return Err(format!("material variant '{name}' has conflicting tints"));
                    }
                } else {
                    references.insert(name);
                }
            }
        }
        for name in references {
            if !definitions.contains_key(&name) {
                return Err(format!("material variant '{name}' has no tint definition"));
            }
        }
        let mut materials = self.materials.clone();
        let mut indices = BTreeMap::new();
        for (name, (base, tint)) in definitions {
            let mut material = self.materials[base].clone();
            material.name.clone_from(&name);
            for (c, multiplier) in material.base_color.iter_mut().zip(tint) {
                *c *= multiplier;
            }
            indices.insert(name, materials.len());
            materials.push(material);
        }
        for part in &self.parts {
            let mut named_panels = BTreeSet::new();
            for panel in part
                .shapes
                .iter()
                .filter_map(|s| s.panel_materials.as_ref())
            {
                if part.role != Role::Surface {
                    return Err(format!(
                        "part '{}': panel materials require a surface part",
                        part.name
                    ));
                }
                if !named_panels.insert(&panel.name) {
                    return Err(format!(
                        "part '{}': duplicate panel name '{}'",
                        part.name, panel.name
                    ));
                }
                for (region, base) in PANEL_REGIONS.into_iter().zip(&panel.regions) {
                    let Some(base) = base else { continue };
                    let mut material = self
                        .materials
                        .iter()
                        .find(|m| &m.name == base)
                        .cloned()
                        .ok_or_else(|| {
                            format!("panel '{}': unknown {region} material '{base}'", panel.name)
                        })?;
                    material.name = Self::region_name(part, panel, region, base);
                    identifier(&material.name, "generated panel region material ID")?;
                    if base_names.contains(material.name.as_str())
                        || indices
                            .insert(material.name.clone(), materials.len())
                            .is_some()
                    {
                        return Err(format!(
                            "duplicate generated panel material '{}'",
                            material.name
                        ));
                    }
                    materials.push(material);
                }
            }
        }
        Ok((materials, indices))
    }

    /// Build the scene at game (`master = false`) or master detail.
    pub fn build_scene(&self, master: bool) -> Result<Scene, String> {
        let (materials, variants) = self.scene_materials()?;
        let mut parts = Vec::with_capacity(self.parts.len());
        for p in &self.parts {
            let mut meshes = Vec::new();
            let mut face_materials = Vec::new();
            let has_variant = p.shapes.iter().any(|s| {
                s.tint.is_some() || s.material_variant.is_some() || s.panel_materials.is_some()
            });
            for (i, s) in p.shapes.iter().enumerate() {
                if let ShapeKind::CameNetwork {
                    source: CameSource::Panels { parts: panes, .. },
                    ..
                } = &s.kind
                {
                    if self
                        .parts
                        .iter()
                        .filter(|pane| panes.contains(&pane.name))
                        .any(|pane| {
                            pane.attachment != p.attachment
                                || pane.span_to.is_some()
                                || p.span_to.is_some()
                        })
                    {
                        return Err(format!("part '{}' shape {i}: a came network and its panes must share one rigid attachment", p.name));
                    }
                }
                let (built, face_count) = self
                    .build_shape(s, &parts, master)
                    .map_err(|e| format!("part '{}' shape {i}: {e}", p.name))?;
                if has_variant {
                    let material = self
                        .shape_material_name(p, s)
                        .map_or(p.material, |name| variants[&name]);
                    for mesh in &built {
                        let start = face_materials.len();
                        face_materials.resize(start + mesh.triangles.len(), material);
                        if let Some(panel) = &s.panel_materials {
                            let split = start + face_count;
                            let rim = split + face_count;
                            let end = face_materials.len();
                            for ((name, base), range) in PANEL_REGIONS
                                .into_iter()
                                .zip(&panel.regions)
                                .zip([start..split, split..rim, rim..end])
                            {
                                if let Some(base) = base {
                                    face_materials[range]
                                        .fill(variants[&Self::region_name(p, panel, name, base)]);
                                }
                            }
                        }
                    }
                }
                meshes.extend(built);
            }
            let mesh = if meshes.len() == 1 {
                meshes.pop().unwrap()
            } else {
                merge_meshes(&meshes).map_err(|e| format!("part '{}': {e}", p.name))?
            };
            parts.push(Part {
                name: p.name.clone(),
                material: p.material,
                face_materials,
                role: p.role,
                attachment: Some(p.attachment.clone()),
                mesh,
            });
        }
        Ok(Scene { materials, parts })
    }

    pub fn sockets(&self) -> Vec<Socket> {
        self.sockets.clone()
    }

    /// Build the rigid rig bundle (game scene, rig, bindings, sampled clips).
    pub fn rig_bundle(&self, limits: RigLimits) -> Result<RigBundle, String> {
        let rig = self.rig.as_ref().ok_or_else(|| {
            format!(
                "recipe '{}' has no 'rig' section; add joints and clips to rig it",
                self.name
            )
        })?;
        let scene = self.build_scene(false)?;
        let mut index = BTreeMap::new();
        let mut joints = Vec::with_capacity(rig.joints.len());
        for (i, j) in rig.joints.iter().enumerate() {
            if index.insert(j.name.clone(), i).is_some() {
                return Err(format!("rig.joints: duplicate joint '{}'", j.name));
            }
            let (parent, base) = match &j.parent {
                None => (None, [0.0; 3]),
                Some(p) => {
                    let &pi = index.get(p).ok_or_else(|| {
                        format!(
                            "rig.joints: '{}' names parent '{p}', which must be listed before it",
                            j.name
                        )
                    })?;
                    (Some(pi), rig.joints[pi].pivot)
                }
            };
            let roundtrip_rig_f32 = |x: f32| -> f32 {
                let clean = if x.abs() < 5e-7 { 0.0 } else { x };
                format!("{clean:.6}").parse::<f32>().unwrap_or(clean)
            };
            joints.push(JointDef {
                name: j.name.clone(),
                parent,
                rest_local_translation: [
                    roundtrip_rig_f32(j.pivot[0] - base[0]),
                    roundtrip_rig_f32(j.pivot[1] - base[1]),
                    roundtrip_rig_f32(j.pivot[2] - base[2]),
                ],
                rest_local_rotation: [0.0, 0.0, 0.0, 1.0],
                rest_local_scale: 1.0,
                limits_deg: j.limits_deg,
                pivot_source: format!("recipe:{}", self.name),
            });
        }
        let mut spec = RigSpec {
            schema: RIG_SCHEMA_V01.into(),
            fixture_name: self.name.clone(),
            scale_policy: ScalePolicy::UnitOnly,
            mesh_node_origin: [0.0, 0.0, 0.0],
            surface_topology_fingerprint: scene_surface_fingerprint(&scene),
            connectivity_fingerprint: scene_connectivity_fingerprint(&scene),
            joints,
            sockets: Vec::new(),
            part_joint_overrides: BTreeMap::new(),
            allowed_overlap_pairs: rig.allowed_overlaps.clone(),
        };
        spec.attach_world_sockets(&self.sockets, limits)?;
        let vrig = spec.validate(limits)?;
        let bindings = self.bindings_for_scene(&scene, &vrig)?;
        bindings.validate(&scene, &vrig, limits)?;

        let mut clips = Vec::with_capacity(rig.clips.len());
        for c in &rig.clips {
            clips.push(self.sample_clip(c, &spec, &index)?);
        }
        let anims = AnimationSet {
            schema: ANIMATION_SCHEMA_V01.into(),
            fixture_name: self.name.clone(),
            rig_fingerprint: vrig.rig_fingerprint.clone(),
            clips,
        };
        anims.validate(&vrig, limits)?;
        Ok((scene, spec, vrig, bindings, anims))
    }

    /// Returns true if any part in this recipe uses 2-bone `span_to` LBS skinning.
    pub fn has_weighted_spans(&self) -> bool {
        self.parts.iter().any(|p| p.span_to.is_some())
    }

    /// Synthesize deterministic `SceneBindings` (rigid parts + optional 2-bone Hermite `span_to`
    /// LBS parts) for `scene` (`game`, `master`, or `surfaces-only` filtered subset).
    pub fn bindings_for_scene(
        &self,
        scene: &Scene,
        vrig: &ValidatedRig,
    ) -> Result<SceneBindings, String> {
        if !self.has_weighted_spans() {
            return SceneBindings::from_rigid_scene(scene, vrig);
        }
        let spec_by_name: BTreeMap<&str, &PartSpec> =
            self.parts.iter().map(|ps| (ps.name.as_str(), ps)).collect();
        let nj = vrig.spec.joints.len();
        let mut out_parts = Vec::with_capacity(scene.parts.len());

        for sp in &scene.parts {
            let ps = spec_by_name.get(sp.name.as_str()).ok_or_else(|| {
                format!(
                    "scene part '{}' not found in recipe '{}'",
                    sp.name, self.name
                )
            })?;
            let &j0 = vrig
                .joint_index_by_name
                .get(&ps.attachment)
                .ok_or_else(|| {
                    format!(
                        "part '{}' attachment '{}' does not match any joint in rig '{}'",
                        sp.name, ps.attachment, self.name
                    )
                })?;

            if let Some(ref span_name) = ps.span_to {
                let &j1 = vrig.joint_index_by_name.get(span_name).ok_or_else(|| {
                    format!(
                        "part '{}' span_to '{}' does not match any joint in rig '{}'",
                        sp.name, span_name, self.name
                    )
                })?;
                let (a0, a1) = match ps.span_anchors {
                    Some([p0, p1]) => (p0, p1),
                    None => {
                        let m0 = &vrig.world_bind_matrices[j0].0;
                        let m1 = &vrig.world_bind_matrices[j1].0;
                        ([m0[12], m0[13], m0[14]], [m1[12], m1[13], m1[14]])
                    }
                };
                let axis = [a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]];
                let len_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
                if !len_sq.is_finite() || len_sq <= 1e-6 {
                    return Err(format!(
                        "part '{}': span anchors between '{}' and '{}' coincide; supply distinct 'span_anchors'",
                        sp.name, ps.attachment, span_name
                    ));
                }
                let mut vweights = Vec::with_capacity(sp.mesh.positions.len());
                for &pos in &sp.mesh.positions {
                    let rel = [pos[0] - a0[0], pos[1] - a0[1], pos[2] - a0[2]];
                    let t = ((rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2]) / len_sq)
                        .clamp(0.0, 1.0);
                    let w1 = t * t * (3.0 - 2.0 * t);
                    let w0 = 1.0 - w1;
                    vweights.push(VertexWeights::from_influences(&[(j0, w0), (j1, w1)], nj)?);
                }
                out_parts.push(PartBinding {
                    part_name: sp.name.clone(),
                    role: sp.role,
                    mode: BindingMode::Weighted {
                        original_vertex_weights: vweights,
                    },
                });
            } else {
                out_parts.push(PartBinding {
                    part_name: sp.name.clone(),
                    role: sp.role,
                    mode: BindingMode::Rigid {
                        joint_index: j0,
                        joint_name: ps.attachment.clone(),
                        source: "part_attachment".into(),
                    },
                });
            }
        }

        Ok(SceneBindings {
            schema: BINDINGS_SCHEMA_V01.into(),
            fixture_name: vrig.spec.fixture_name.clone(),
            rig_fingerprint: vrig.rig_fingerprint.clone(),
            parts: out_parts,
        })
    }

    fn sample_clip(
        &self,
        c: &ClipSpec,
        spec: &RigSpec,
        index: &BTreeMap<String, usize>,
    ) -> Result<ClipDef, String> {
        let at = format!("rig clip '{}'", c.name);
        if c.fps == 0 || c.frames < 2 {
            return Err(format!("{at}: needs fps >= 1 and frames >= 2"));
        }
        let mut channels = Vec::with_capacity(c.tracks.len());
        let mut seen = BTreeSet::new();
        for t in &c.tracks {
            let &ji = index
                .get(&t.joint)
                .ok_or_else(|| format!("{at}: no joint named '{}'", t.joint))?;
            if !seen.insert(ji) {
                return Err(format!("{at}: joint '{}' has more than one track", t.joint));
            }
            let n = c.frames as usize;
            let times: Vec<f32> = (0..n).map(|f| f as f32 / c.fps as f32).collect();
            let rest = spec.joints[ji].rest_local_translation;
            let rotations = if t.angle_keys.is_empty() {
                None
            } else {
                let axis = t.axis.unwrap();
                let mut q: Vec<Quat> = (0..n)
                    .map(|f| {
                        quat_from_axis_angle(
                            axis,
                            interp(&t.angle_keys, f as f32, t.smooth, |a, b, s| a + s * (b - a))
                                .to_radians(),
                        )
                    })
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("{at}: {e}"))?;
                enforce_quat_track_sign_continuity(&mut q);
                Some(q)
            };
            let translations = if t.offset_keys.is_empty() {
                None
            } else {
                Some(
                    (0..n)
                        .map(|f| {
                            let o = interp(&t.offset_keys, f as f32, t.smooth, |a, b, s| {
                                [
                                    a[0] + s * (b[0] - a[0]),
                                    a[1] + s * (b[1] - a[1]),
                                    a[2] + s * (b[2] - a[2]),
                                ]
                            });
                            [rest[0] + o[0], rest[1] + o[1], rest[2] + o[2]]
                        })
                        .collect(),
                )
            };
            channels.push(JointChannel {
                joint_index: ji,
                joint_name: t.joint.clone(),
                times_sec: times,
                translations,
                rotations,
            });
        }
        channels.sort_by_key(|ch| ch.joint_index);
        Ok(ClipDef {
            name: c.name.clone(),
            fps: c.fps,
            sample_count: c.frames,
            looping: c.looping,
            channels,
            events: c.events.clone(),
        })
    }
}

/// Piecewise interpolation over `(frame, value)` keys, held flat outside the key range.
fn interp<T: Copy>(keys: &[(f32, T)], f: f32, smooth: bool, lerp: impl Fn(T, T, f32) -> T) -> T {
    if f <= keys[0].0 {
        return keys[0].1;
    }
    for w in keys.windows(2) {
        let ((f0, a), (f1, b)) = (w[0], w[1]);
        if f <= f1 {
            let t = (f - f0) / (f1 - f0);
            let s = if smooth { t * t * (3.0 - 2.0 * t) } else { t };
            return lerp(a, b, s);
        }
    }
    keys[keys.len() - 1].1
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod panel_regions_tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../examples/recipes/panel_regions.json");

    #[test]
    fn panel_regions_resolve_after_bevel_relief_and_copies() {
        let input = EXAMPLE.replace(
            r#""panel_materials": {"name": "long""#,
            r#""copies": {"translate": [[0, 0, 0], [0, 0, 20]]}, "panel_materials": {"name": "long""#,
        );
        let scene = Recipe::from_json_str(&input)
            .unwrap()
            .build_scene(false)
            .unwrap();
        assert_eq!(scene.parts.len(), 1);
        let part = &scene.parts[0];
        let names: Vec<_> = part
            .material_runs()
            .map(|(_, m)| scene.materials[m].name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "glass--skirt--long--front",
                "iron--skirt--long--back",
                "iron--skirt--long--rim",
                "glass--skirt--long--front",
                "iron--skirt--long--back",
                "iron--skirt--long--rim",
                "red_glass--skirt--short--front",
                "glass",
                "iron--skirt--short--rim",
            ]
        );
        assert_eq!(part.face_materials.len(), part.mesh.triangles.len());
        assert_eq!(
            scene.materials[part.material_at(0)].base_color,
            scene.materials[0].base_color
        );
    }

    #[test]
    fn ambiguous_panel_names_and_unknown_materials_are_rejected() {
        let error = |text: String| {
            Recipe::from_json_str(&text)
                .unwrap()
                .build_scene(false)
                .unwrap_err()
        };
        assert!(error(EXAMPLE.replace("\"short\"", "\"long\"")).contains("duplicate panel name"));
        assert!(
            error(EXAMPLE.replace("\"front\": \"red_glass\"", "\"front\": \"missing\""))
                .contains("unknown front material")
        );
    }
}
