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
    fascicle_bundle, lathe_shell, lathe_solid, merge_meshes, muscle_belly, muscle_sheet,
    profile_circle, profile_ellipse, surface_scatter, FascicleSpec, MuscleBellySpec,
    MuscleSheetSpec, ScatterMotif, SurfaceScatterSpec,
};
use armature_rig::{
    enforce_quat_track_sign_continuity, quat_from_axis_angle, quat_mul, quat_normalize_checked,
    AnimationSet, BindingMode, ClipDef, ClipEvent, JointChannel, JointDef, JointLimitsDeg,
    PartBinding, Quat, RigLimits, RigSpec, ScalePolicy, SceneBindings, ValidatedRig, VertexWeights,
    ANIMATION_SCHEMA_V01, BINDINGS_SCHEMA_V01, RIG_SCHEMA_V01,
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
#[cfg(test)]
mod musculature_tests;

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
    MuscleBelly {
        origin: Vec3,
        insertion: Vec3,
        via: Vec<Vec3>,
        radii: [f32; 2],
        peak_at: f32,
        tendon_ends: [f32; 2],
        tendon_taper: [f32; 2],
        belly_bulge: f32,
        arch: f32,
        heads: usize,
        head_split: [f32; 2],
        inscriptions: usize,
        inscription_depth: f32,
        steps: Count,
        segments: Count,
        up: Vec3,
    },
    MuscleSheet {
        origin_line: Vec<Vec3>,
        insertion_line: Vec<Vec3>,
        thickness: [f32; 2],
        peak_at: f32,
        arch: f32,
        lobes: usize,
        groove_depth: f32,
        steps: Count,
        across: Count,
        outward: Option<Vec3>,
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
    /// Reflect across plane `(origin, normal)` with automatic triangle winding correction.
    Mirror {
        origin: Vec3,
        normal: Vec3,
        keep_original: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpanStationSpec {
    pub joint: String,
    pub anchor: Option<Vec3>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DrivenJointSpec {
    pub source: String,
    pub axis: Vec3,
    pub angles_deg: [f32; 2],
    pub offset: Vec3,
    pub rotate_axis: Option<Vec3>,
    pub rotate_deg: f32,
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
    /// Optional `[origin_frac, insertion_frac]` (`0.0..=0.45`) locking inextensible tendon ends to `1.0` weight.
    pub span_tendons: Option<[f32; 2]>,
    /// Optional multi-joint `(joint, anchor)` polyline chain (`2..=16` stations) for multi-segment musculature.
    pub span_chain: Option<Vec<SpanStationSpec>>,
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
    pub driven: Option<DrivenJointSpec>,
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
        "muscle_belly",
        "muscle_sheet",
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
        "muscle_belly" => {
            check_keys(
                b,
                &[
                    "origin",
                    "insertion",
                    "via",
                    "radius",
                    "peak_at",
                    "tendon_ends",
                    "tendon_taper",
                    "belly_bulge",
                    "arch",
                    "heads",
                    "head_split",
                    "inscriptions",
                    "inscription_depth",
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
                Some(vv) => point_list(vv, &format!("{at}.via"))?,
            };
            let r_val = req(b, "radius", at)?;
            let radii = if r_val.as_arr().is_ok() {
                pair(r_val, &format!("{at}.radius"))?
            } else {
                let r = num(r_val, &format!("{at}.radius"))?;
                [r, r]
            };
            let heads = match b.get("heads") {
                None => 1usize,
                Some(hv) => match Count::parse(hv, &format!("{at}.heads"))? {
                    Count::Lit(n) if (1..=4).contains(&n) => n,
                    _ => return Err(format!("{at}.heads: expected an integer in 1..=4")),
                },
            };
            let inscriptions = match b.get("inscriptions") {
                None => 0usize,
                Some(iv) => {
                    let x = iv
                        .as_f64()
                        .map_err(|_| format!("{at}.inscriptions: expected an integer in 0..=8"))?;
                    if x.fract() != 0.0 || !(0.0..=8.0).contains(&x) {
                        return Err(format!("{at}.inscriptions: expected an integer in 0..=8"));
                    }
                    x as usize
                }
            };
            let axis_guess = [
                insertion[0] - origin[0],
                insertion[1] - origin[1],
                insertion[2] - origin[2],
            ];
            ShapeKind::MuscleBelly {
                origin,
                insertion,
                via,
                radii,
                peak_at: optional_num(b, "peak_at", at, 0.50)?,
                tendon_ends: b
                    .get("tendon_ends")
                    .map_or(Ok([0.12, 0.12]), |v| pair(v, &format!("{at}.tendon_ends")))?,
                tendon_taper: b
                    .get("tendon_taper")
                    .map_or(Ok([0.42, 0.38]), |v| pair(v, &format!("{at}.tendon_taper")))?,
                belly_bulge: optional_num(b, "belly_bulge", at, 0.45)?,
                arch: optional_num(b, "arch", at, 0.0)?,
                heads,
                head_split: b
                    .get("head_split")
                    .map_or(Ok([0.0, 0.0]), |v| pair(v, &format!("{at}.head_split")))?,
                inscriptions,
                inscription_depth: optional_num(b, "inscription_depth", at, 0.24)?,
                steps: count_or("steps", 20)?,
                segments: count_or("segments", 14)?,
                up: b
                    .get("up")
                    .map(|u| vec3(u, &format!("{at}.up")))
                    .unwrap_or(Ok(default_up(axis_guess)))?,
            }
        }
        "muscle_sheet" => {
            check_keys(
                b,
                &[
                    "origin_line",
                    "insertion_line",
                    "thickness",
                    "peak_at",
                    "arch",
                    "lobes",
                    "groove_depth",
                    "steps",
                    "across",
                    "outward",
                ],
                at,
            )?;
            let t_val = req(b, "thickness", at)?;
            let thickness = if t_val.as_arr().is_ok() {
                pair(t_val, &format!("{at}.thickness"))?
            } else {
                let t = num(t_val, &format!("{at}.thickness"))?;
                [t * 0.45, t]
            };
            let lobes = match b.get("lobes") {
                None => 4usize,
                Some(lv) => match Count::parse(lv, &format!("{at}.lobes"))? {
                    Count::Lit(n) if (1..=24).contains(&n) => n,
                    _ => return Err(format!("{at}.lobes: expected an integer in 1..=24")),
                },
            };
            ShapeKind::MuscleSheet {
                origin_line: point_list(req(b, "origin_line", at)?, &format!("{at}.origin_line"))?,
                insertion_line: point_list(
                    req(b, "insertion_line", at)?,
                    &format!("{at}.insertion_line"),
                )?,
                thickness,
                peak_at: optional_num(b, "peak_at", at, 0.45)?,
                arch: optional_num(b, "arch", at, 0.0)?,
                lobes,
                groove_depth: optional_num(b, "groove_depth", at, 0.32)?,
                steps: count_or("steps", 10)?,
                across: count_or("across", 12)?,
                outward: b
                    .get("outward")
                    .map(|v| vec3(v, &format!("{at}.outward")))
                    .transpose()?,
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
            } else if let Some(m) = co.get("mirror") {
                check_keys(co, &["mirror"], &at)?;
                let at = format!("{at}.mirror");
                let mo = obj(m, &at)?;
                check_keys(mo, &["origin", "normal", "keep_original"], &at)?;
                let origin = mo
                    .get("origin")
                    .map_or(Ok([0.0, 0.0, 0.0]), |v| vec3(v, &format!("{at}.origin")))?;
                let normal = mo
                    .get("normal")
                    .map_or(Ok([0.0, 1.0, 0.0]), |v| vec3(v, &format!("{at}.normal")))?;
                let n_len = armature_core::dot(normal, normal).sqrt();
                if !n_len.is_finite() || n_len <= 1e-6 {
                    return Err(format!("{at}.normal: expected a nonzero plane normal"));
                }
                let keep_original = mo.get("keep_original").map_or(Ok(true), |v| {
                    v.as_bool()
                        .map_err(|_| format!("{at}.keep_original: expected true/false"))
                })?;
                Some(Copies::Mirror {
                    origin,
                    normal,
                    keep_original,
                })
            } else {
                return Err(format!("{at}: expected 'rotate', 'translate', or 'mirror'"));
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
            }
            | ShapeKind::MuscleBelly {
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
            ShapeKind::MuscleSheet {
                origin_line,
                insertion_line,
                outward,
                ..
            } => {
                origin_line.iter_mut().for_each(point);
                insertion_line.iter_mut().for_each(point);
                if let Some(out_dir) = outward {
                    direction(out_dir);
                }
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
            Some(Copies::Mirror { origin, normal, .. }) => {
                point(origin);
                direction(normal);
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
            check_keys(
                jo,
                &["name", "parent", "pivot", "limits_deg", "driven", "frame"],
                &at,
            )?;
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
            let driven = match jo.get("driven") {
                None => None,
                Some(dv) => {
                    let dat = format!("{at}.driven");
                    let d = obj(dv, &dat)?;
                    check_keys(
                        d,
                        &[
                            "source",
                            "axis",
                            "angles_deg",
                            "offset",
                            "rotate_axis",
                            "rotate_deg",
                        ],
                        &dat,
                    )?;
                    let source = string(req(d, "source", &dat)?, &format!("{dat}.source"))?;
                    identifier(&source, &format!("{dat}.source"))?;
                    if source == name {
                        return Err(format!("{dat}.source: a joint cannot drive itself"));
                    }
                    let mut axis = vec3(req(d, "axis", &dat)?, &format!("{dat}.axis"))?;
                    let angles_deg =
                        pair(req(d, "angles_deg", &dat)?, &format!("{dat}.angles_deg"))?;
                    if (angles_deg[1] - angles_deg[0]).abs() <= 1e-4 {
                        return Err(format!(
                            "{dat}.angles_deg: start and peak angles must differ"
                        ));
                    }
                    let mut offset = d
                        .get("offset")
                        .map_or(Ok([0.0, 0.0, 0.0]), |v| vec3(v, &format!("{dat}.offset")))?;
                    let mut rotate_axis = d
                        .get("rotate_axis")
                        .map(|v| vec3(v, &format!("{dat}.rotate_axis")))
                        .transpose()?;
                    let rotate_deg = optional_num(d, "rotate_deg", &dat, 0.0)?;
                    if rotate_deg.abs() > 1e-6 && rotate_axis.is_none() {
                        return Err(format!(
                            "{dat}.rotate_deg: non-zero rotate_deg requires 'rotate_axis'"
                        ));
                    }
                    if let Some(f) = frame {
                        axis = f.direction(axis);
                        offset = f.direction(offset);
                        rotate_axis = rotate_axis.map(|ra| f.direction(ra));
                    }
                    let ax_len = armature_core::dot(axis, axis).sqrt();
                    if !ax_len.is_finite() || ax_len <= 1e-6 {
                        return Err(format!("{dat}.axis: expected a nonzero direction"));
                    }
                    axis = axis.map(|c| c / ax_len);
                    if let Some(ra) = rotate_axis {
                        let r_len = armature_core::dot(ra, ra).sqrt();
                        if !r_len.is_finite() || r_len <= 1e-6 {
                            return Err(format!("{dat}.rotate_axis: expected a nonzero direction"));
                        }
                        rotate_axis = Some(ra.map(|c| c / r_len));
                    }
                    let has_off = armature_core::dot(offset, offset) > 1e-12;
                    let has_rot = rotate_axis.is_some() && rotate_deg.abs() > 1e-6;
                    if !has_off && !has_rot {
                        return Err(format!(
                            "{dat}: provide a non-zero 'offset' or 'rotate_deg'"
                        ));
                    }
                    Some(DrivenJointSpec {
                        source,
                        axis,
                        angles_deg,
                        offset,
                        rotate_axis,
                        rotate_deg,
                    })
                }
            };
            Ok(JointSpec {
                name,
                parent: jo.get("parent").map(|p| string(p, &at)).transpose()?,
                pivot: frame.map_or(pivot, |frame| frame.point(pivot)),
                limits_deg,
                driven,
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
                    "span_tendons",
                    "span_chain",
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
            let mut span_chain = match po.get("span_chain") {
                None => None,
                Some(cv) => {
                    let cat = format!("{at}.span_chain");
                    if span_to.is_some() {
                        return Err(format!(
                            "{cat}: use either 'span_to' or 'span_chain', not both"
                        ));
                    }
                    if role == Role::ShaderProxy {
                        return Err(format!(
                            "{cat}: shader_proxy parts must remain rigidly attached"
                        ));
                    }
                    let ca = arr(cv, &cat)?;
                    if !(2..=16).contains(&ca.len()) {
                        return Err(format!("{cat}: expected 2..=16 chain stations"));
                    }
                    let mut chain = Vec::with_capacity(ca.len());
                    for (si, st_v) in ca.iter().enumerate() {
                        let sat = format!("{cat}[{si}]");
                        let so = obj(st_v, &sat)?;
                        check_keys(so, &["joint", "anchor"], &sat)?;
                        let jn = string(req(so, "joint", &sat)?, &format!("{sat}.joint"))?;
                        identifier(&jn, &format!("{sat}.joint"))?;
                        let anchor = so
                            .get("anchor")
                            .map(|av| vec3(av, &format!("{sat}.anchor")))
                            .transpose()?;
                        chain.push(SpanStationSpec { joint: jn, anchor });
                    }
                    if chain.windows(2).any(|w| w[0].joint == w[1].joint) {
                        return Err(format!(
                            "{cat}: consecutive stations must name distinct joints"
                        ));
                    }
                    Some(chain)
                }
            };
            let span_tendons = match po.get("span_tendons") {
                None => None,
                Some(tv) => {
                    let tat = format!("{at}.span_tendons");
                    if span_to.is_none() && span_chain.is_none() {
                        return Err(format!("{tat}: requires 'span_to' or 'span_chain'"));
                    }
                    let [f0, f1] = pair(tv, &tat)?;
                    if !(0.0..=0.45).contains(&f0) || !(0.0..=0.45).contains(&f1) || f0 + f1 > 0.85
                    {
                        return Err(format!(
                            "{tat}: expected [origin_frac, insertion_frac] in 0.0..=0.45 with sum <= 0.85"
                        ));
                    }
                    Some([f0, f1])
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
                if let Some(chain) = &mut span_chain {
                    for st in chain {
                        if let Some(anc) = &mut st.anchor {
                            *anc = frame.point(*anc);
                        }
                    }
                }
            }
            parts.push(PartSpec {
                name: pname,
                material,
                role,
                attachment,
                span_to,
                span_anchors,
                span_tendons,
                span_chain,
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
                    }
                    | ShapeKind::MuscleBelly {
                        steps, segments, ..
                    } => {
                        note(steps);
                        note(segments);
                    }
                    ShapeKind::MuscleSheet { steps, across, .. } => {
                        note(steps);
                        note(across);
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
            ShapeKind::MuscleBelly {
                origin,
                insertion,
                via,
                radii,
                peak_at,
                tendon_ends,
                tendon_taper,
                belly_bulge,
                arch,
                heads,
                head_split,
                inscriptions,
                inscription_depth,
                steps,
                segments,
                up,
            } => muscle_belly(
                &MuscleBellySpec {
                    origin: *origin,
                    insertion: *insertion,
                    via: via.clone(),
                    radii: *radii,
                    peak_at: *peak_at,
                    tendon_ends: *tendon_ends,
                    tendon_taper: *tendon_taper,
                    belly_bulge: *belly_bulge,
                    arch: *arch,
                    heads: *heads,
                    head_split: *head_split,
                    inscriptions: *inscriptions,
                    inscription_depth: *inscription_depth,
                    steps: self.count(steps, master),
                    ring_segments: self.count(segments, master),
                    up_hint: *up,
                },
                master,
            )?,
            ShapeKind::MuscleSheet {
                origin_line,
                insertion_line,
                thickness,
                peak_at,
                arch,
                lobes,
                groove_depth,
                steps,
                across,
                outward,
            } => muscle_sheet(
                &MuscleSheetSpec {
                    origin_line: origin_line.clone(),
                    insertion_line: insertion_line.clone(),
                    thickness: *thickness,
                    peak_at: *peak_at,
                    arch: *arch,
                    lobes: *lobes,
                    groove_depth: *groove_depth,
                    steps: self.count(steps, master),
                    across: self.count(across, master),
                    outward_hint: *outward,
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
            Some(Copies::Mirror {
                origin,
                normal,
                keep_original,
            }) => {
                let n_len = armature_core::dot(*normal, *normal).sqrt();
                if !n_len.is_finite() || n_len <= 1e-6 {
                    return Err("mirror copy has a degenerate normal".into());
                }
                let n = normal.map(|c| c / n_len);
                let reflected = Mesh {
                    positions: mesh
                        .positions
                        .iter()
                        .map(|p| {
                            let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
                            let d2 = 2.0 * armature_core::dot(rel, n);
                            [p[0] - d2 * n[0], p[1] - d2 * n[1], p[2] - d2 * n[2]]
                        })
                        .collect(),
                    triangles: mesh.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect(),
                };
                if *keep_original {
                    vec![mesh, reflected]
                } else {
                    vec![reflected]
                }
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
                                || pane.span_chain.is_some()
                                || p.span_to.is_some()
                                || p.span_chain.is_some()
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
        for j in &rig.joints {
            if let Some(ref drv) = j.driven {
                let Some(&source_idx) = index.get(&drv.source) else {
                    return Err(format!(
                        "rig.joints: '{}' driven source '{}' does not match any joint in rig '{}'",
                        j.name, drv.source, self.name
                    ));
                };
                if rig.joints[source_idx].driven.is_some() {
                    return Err(format!(
                        "rig.joints: '{}' driven source '{}' must be an authored joint",
                        j.name, drv.source
                    ));
                }
            }
        }
        let vrig = spec.validate(limits)?;
        let bindings = self.bindings_for_scene(&scene, &vrig)?;
        bindings.validate(&scene, &vrig, limits)?;

        if rig.clips.is_empty() || rig.clips.len() > limits.max_clips {
            return Err(format!(
                "clip count {} outside 1..={}",
                rig.clips.len(),
                limits.max_clips
            ));
        }
        let driven_count = rig
            .joints
            .iter()
            .filter(|joint| joint.driven.is_some())
            .count();
        let mut sampled_bytes = 0usize;
        for clip in &rig.clips {
            let frames = clip.frames as usize;
            if frames < 2 || frames > limits.max_frames_per_clip {
                return Err(format!(
                    "clip '{}': sample_count {} outside 2..={}",
                    clip.name, frames, limits.max_frames_per_clip
                ));
            }
            let channels = clip
                .tracks
                .len()
                .saturating_add(driven_count)
                .min(rig.joints.len());
            // Each channel can have a time, translation, and quaternion per sample.
            sampled_bytes = sampled_bytes.saturating_add(
                frames
                    .saturating_mul(channels)
                    .saturating_mul(std::mem::size_of::<f32>() * 8),
            );
            if sampled_bytes > limits.max_working_bytes {
                return Err(
                    "sampled recipe animation exceeds the rig working memory budget".into(),
                );
            }
        }

        let mut clips = Vec::with_capacity(rig.clips.len());
        for c in &rig.clips {
            clips.push(self.sample_clip(c, &rig.joints, &spec, &index)?);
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

    /// Returns true if any part in this recipe uses `span_to` or `span_chain` LBS skinning.
    pub fn has_weighted_spans(&self) -> bool {
        self.parts
            .iter()
            .any(|p| p.span_to.is_some() || p.span_chain.is_some())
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
                let [tf0, tf1] = ps.span_tendons.unwrap_or([0.0, 0.0]);
                let mut vweights = Vec::with_capacity(sp.mesh.positions.len());
                for &pos in &sp.mesh.positions {
                    let rel = [pos[0] - a0[0], pos[1] - a0[1], pos[2] - a0[2]];
                    let t_raw = ((rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2]) / len_sq)
                        .clamp(0.0, 1.0);
                    let t = remap_tendon_span(t_raw, tf0, tf1);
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
            } else if let Some(ref chain) = ps.span_chain {
                let mut stations: Vec<(usize, Vec3)> = Vec::with_capacity(chain.len());
                for st in chain {
                    let &ji = vrig.joint_index_by_name.get(&st.joint).ok_or_else(|| {
                        format!(
                            "part '{}' span_chain joint '{}' does not match any joint in rig '{}'",
                            sp.name, st.joint, self.name
                        )
                    })?;
                    let anc = st.anchor.unwrap_or_else(|| {
                        let m = &vrig.world_bind_matrices[ji].0;
                        [m[12], m[13], m[14]]
                    });
                    stations.push((ji, anc));
                }
                let n_seg = stations.len() - 1;
                let mut seg_lens = Vec::with_capacity(n_seg);
                let mut cum_s = Vec::with_capacity(stations.len());
                cum_s.push(0.0f32);
                for k in 0..n_seg {
                    let d = armature_core::sub(stations[k + 1].1, stations[k].1);
                    let l = armature_core::dot(d, d).sqrt();
                    if !l.is_finite() || l <= 1e-3 {
                        return Err(format!(
                            "part '{}': consecutive span_chain anchors at segment {k} coincide",
                            sp.name
                        ));
                    }
                    seg_lens.push(l);
                    cum_s.push(cum_s[k] + l);
                }
                let total_len = *cum_s.last().unwrap();
                let sigma2 = ((total_len / (n_seg as f32)) * 0.14).powi(2).max(1e-4);
                let [tf0, tf1] = ps.span_tendons.unwrap_or([0.0, 0.0]);
                let mut vweights = Vec::with_capacity(sp.mesh.positions.len());

                for &pos in &sp.mesh.positions {
                    let t_raw = if n_seg == 1 {
                        let axis = armature_core::sub(stations[1].1, stations[0].1);
                        let rel = armature_core::sub(pos, stations[0].1);
                        (armature_core::dot(rel, axis) / (seg_lens[0] * seg_lens[0]))
                            .clamp(0.0, 1.0)
                    } else {
                        let mut num_s = 0.0f64;
                        let mut den_w = 0.0f64;
                        for k in 0..n_seg {
                            let p0 = stations[k].1;
                            let axis = armature_core::sub(stations[k + 1].1, p0);
                            let l = seg_lens[k];
                            let rel = armature_core::sub(pos, p0);
                            let u_k = (armature_core::dot(rel, axis) / (l * l)).clamp(0.0, 1.0);
                            let closest = [
                                p0[0] + u_k * axis[0],
                                p0[1] + u_k * axis[1],
                                p0[2] + u_k * axis[2],
                            ];
                            let diff = armature_core::sub(pos, closest);
                            let r2 = armature_core::dot(diff, diff);
                            let inv = 1.0 / f64::from(r2 + sigma2);
                            let w_seg = inv * inv * inv;
                            let s_norm = f64::from((cum_s[k] + u_k * l) / total_len);
                            num_s += w_seg * s_norm;
                            den_w += w_seg;
                        }
                        ((num_s / den_w.max(1e-18)) as f32).clamp(0.0, 1.0)
                    };
                    let t_eff = remap_tendon_span(t_raw, tf0, tf1);
                    let target_arc = t_eff * total_len;
                    let mut seg_idx = 0usize;
                    while seg_idx + 1 < n_seg && cum_s[seg_idx + 1] < target_arc {
                        seg_idx += 1;
                    }
                    let u_loc = ((target_arc - cum_s[seg_idx]) / seg_lens[seg_idx]).clamp(0.0, 1.0);
                    let w_next = u_loc * u_loc * (3.0 - 2.0 * u_loc);
                    let w_curr = 1.0 - w_next;
                    let j_curr = stations[seg_idx].0;
                    let j_next = stations[seg_idx + 1].0;
                    vweights.push(VertexWeights::from_influences(
                        &[(j_curr, w_curr), (j_next, w_next)],
                        nj,
                    )?);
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
        joint_specs: &[JointSpec],
        spec: &RigSpec,
        index: &BTreeMap<String, usize>,
    ) -> Result<ClipDef, String> {
        let at = format!("rig clip '{}'", c.name);
        if c.fps == 0 || c.frames < 2 {
            return Err(format!("{at}: needs fps >= 1 and frames >= 2"));
        }
        let n = c.frames as usize;
        let times_template: Vec<f32> = (0..n).map(|f| f as f32 / c.fps as f32).collect();
        let mut channels = Vec::with_capacity(c.tracks.len());
        let mut seen = BTreeSet::new();
        let mut sampled_axis_deg: BTreeMap<usize, Vec<(Vec3, Vec<f32>)>> = BTreeMap::new();
        // Tracks naming the same joint combine into its one channel.
        let mut by_joint: BTreeMap<usize, Vec<&TrackSpec>> = BTreeMap::new();
        for t in &c.tracks {
            let &ji = index
                .get(&t.joint)
                .ok_or_else(|| format!("{at}: no joint named '{}'", t.joint))?;
            by_joint.entry(ji).or_default().push(t);
        }
        for (ji, tracks) in by_joint {
            seen.insert(ji);
            let joint = &joint_specs[ji].name;
            let rest = spec.joints[ji].rest_local_translation;
            let is_driver = joint_specs
                .iter()
                .any(|j| j.driven.as_ref().is_some_and(|drv| drv.source == *joint));
            let mut rotations: Option<Vec<Quat>> = None;
            let mut translations: Option<Vec<Vec3>> = None;
            for t in tracks {
                if let (Some(axis), false) = (t.axis, t.angle_keys.is_empty()) {
                    let degs: Vec<f32> = (0..n)
                        .map(|f| {
                            interp(&t.angle_keys, f as f32, t.smooth, |a, b, s| a + s * (b - a))
                        })
                        .collect();
                    let q: Vec<Quat> = degs
                        .iter()
                        .map(|&deg| quat_from_axis_angle(axis, deg.to_radians()))
                        .collect::<Result<_, _>>()
                        .map_err(|e| format!("{at}: {e}"))?;
                    rotations = Some(match rotations {
                        None => q,
                        // Axes stay fixed in the parent's frame, so a later track multiplies
                        // on the left: it turns the result of the tracks listed before it.
                        Some(prev) => prev
                            .iter()
                            .zip(&q)
                            .map(|(&before, &turn)| quat_normalize_checked(quat_mul(turn, before)))
                            .collect::<Result<_, _>>()
                            .map_err(|e| format!("{at}: {e}"))?,
                    });
                    if is_driver {
                        let ax_len = armature_core::dot(axis, axis).sqrt();
                        if !ax_len.is_finite() || ax_len <= 1e-12 {
                            return Err(format!("{at}: invalid driver track axis on '{joint}'"));
                        }
                        sampled_axis_deg
                            .entry(ji)
                            .or_default()
                            .push((axis.map(|v| v / ax_len), degs));
                    }
                }
                if !t.offset_keys.is_empty() {
                    let sum = translations.get_or_insert_with(|| vec![rest; n]);
                    for (f, at_frame) in sum.iter_mut().enumerate() {
                        let o = interp(&t.offset_keys, f as f32, t.smooth, |a, b, s| {
                            [
                                a[0] + s * (b[0] - a[0]),
                                a[1] + s * (b[1] - a[1]),
                                a[2] + s * (b[2] - a[2]),
                            ]
                        });
                        for k in 0..3 {
                            at_frame[k] += o[k];
                        }
                    }
                }
            }
            if let Some(q) = &mut rotations {
                enforce_quat_track_sign_continuity(q);
            }
            channels.push(JointChannel {
                joint_index: ji,
                joint_name: joint.clone(),
                times_sec: times_template.clone(),
                translations,
                rotations,
            });
        }
        // Synthesize channels for pose-driven muscle belly & helper joints (`rig.joints[].driven`)
        // unless overridden by an explicit track in this clip:
        for (ji, js) in joint_specs.iter().enumerate() {
            let Some(ref drv) = js.driven else { continue };
            if seen.contains(&ji) {
                continue;
            }
            let src_idx = index[&drv.source];
            let rest = spec.joints[ji].rest_local_translation;
            let [a0, a1] = drv.angles_deg;
            let span = a1 - a0;
            let u_vals: Vec<f32> = (0..n)
                .map(|f| {
                    let theta = match sampled_axis_deg.get(&src_idx) {
                        Some(tracks) => tracks
                            .iter()
                            .map(|(ax, degs)| degs[f] * armature_core::dot(*ax, drv.axis))
                            .sum(),
                        None => 0.0,
                    };
                    let raw = ((theta - a0) / span).clamp(0.0, 1.0);
                    raw * raw * (3.0 - 2.0 * raw)
                })
                .collect();

            let translations = if armature_core::dot(drv.offset, drv.offset) > 1e-12 {
                Some(
                    u_vals
                        .iter()
                        .map(|&u| {
                            [
                                rest[0] + u * drv.offset[0],
                                rest[1] + u * drv.offset[1],
                                rest[2] + u * drv.offset[2],
                            ]
                        })
                        .collect(),
                )
            } else {
                None
            };

            let rotations = match drv.rotate_axis {
                Some(rot_ax) if drv.rotate_deg.abs() > 1e-6 => {
                    let mut q: Vec<Quat> = u_vals
                        .iter()
                        .map(|&u| quat_from_axis_angle(rot_ax, (u * drv.rotate_deg).to_radians()))
                        .collect::<Result<_, _>>()
                        .map_err(|e| format!("{at} driven '{}': {e}", js.name))?;
                    enforce_quat_track_sign_continuity(&mut q);
                    Some(q)
                }
                _ => None,
            };

            seen.insert(ji);
            channels.push(JointChannel {
                joint_index: ji,
                joint_name: js.name.clone(),
                times_sec: times_template.clone(),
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

#[inline]
fn remap_tendon_span(t_raw: f32, f0: f32, f1: f32) -> f32 {
    let t = t_raw.clamp(0.0, 1.0);
    if t <= f0 {
        0.0
    } else if t >= 1.0 - f1 {
        1.0
    } else {
        ((t - f0) / (1.0 - f0 - f1).max(1e-5)).clamp(0.0, 1.0)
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
