//! Blender-free conversion of embedded glTF 2.0 assets to IQM v2.
mod accessor;
mod animation;

use std::collections::{BTreeMap, BTreeSet};

use armature_rig::{pos_from_glb, quat_normalize_checked, Mat4};
use armature_surface::json::JsonValue as Json;

use crate::iqm::{self, inverse, IqmExport, Joint, Meshes, Trs, Vertex};
use accessor::Glb;
use animation::Animation;

const MAX_ELEMENTS: usize = 16_000_000;

/// Up axis of the GLB scene after authored node transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlbUp {
    #[default]
    Y,
    Z,
}

#[derive(Clone, Copy, Debug)]
pub struct GlbIqmOptions {
    pub fps: f32,
    pub up: GlbUp,
    /// Default: 1 for Armature map-unit GLBs, 32 for metre or unmarked GLBs.
    pub map_units_per_unit: Option<f32>,
}

impl Default for GlbIqmOptions {
    fn default() -> Self {
        Self {
            fps: 24.0,
            up: GlbUp::Y,
            map_units_per_unit: None,
        }
    }
}

fn field<'a>(j: &'a Json, key: &str) -> Result<&'a Json, String> {
    j.as_obj()?
        .get(key)
        .ok_or_else(|| format!("missing GLB field '{key}'"))
}
fn array<'a>(j: &'a Json, key: &str) -> Result<&'a [Json], String> {
    j.as_obj()?
        .get(key)
        .map(Json::as_arr)
        .transpose()
        .map(|x| x.unwrap_or(&[]))
}
fn optional_integer(j: &Json, key: &str) -> Result<Option<usize>, String> {
    j.as_obj()?
        .get(key)
        .map(|v| v.as_u32().map(|n| n as usize))
        .transpose()
}
fn integer(j: &Json, key: &str) -> Result<usize, String> {
    Ok(field(j, key)?.as_u32()? as usize)
}
fn string<'a>(j: &'a Json, key: &str) -> Result<Option<&'a str>, String> {
    j.as_obj()?.get(key).map(Json::as_str).transpose()
}

fn numbers<const N: usize>(j: &Json) -> Result<[f32; N], String> {
    let a = j.as_arr()?;
    if a.len() != N {
        return Err(format!("expected {N} GLB transform numbers"));
    }
    let mut out = [0.0; N];
    for (x, v) in out.iter_mut().zip(a) {
        *x = v.as_f64()? as f32;
        if !x.is_finite() {
            return Err("non-finite GLB transform".into());
        }
    }
    Ok(out)
}

fn check_affine(mut m: Mat4) -> Result<Mat4, String> {
    if [m.0[3], m.0[7], m.0[11], m.0[15] - 1.0]
        .into_iter()
        .any(|v| v.abs() > 1e-6)
    {
        return Err("GLB node or inverse bind matrix is not affine".into());
    }
    for i in [3, 7, 11] {
        m.0[i] = 0.0;
    }
    m.0[15] = 1.0;
    Ok(m)
}

struct Node {
    name: String,
    trs: Trs,
    matrix: Option<Mat4>,
    parent: Option<usize>,
    mesh: Option<usize>,
    skin: Option<usize>,
}

struct Graph {
    nodes: Vec<Node>,
    order: Vec<usize>,
    active: Vec<bool>,
    depth: Vec<usize>,
}

impl Graph {
    fn load(glb: &Glb<'_>) -> Result<Self, String> {
        let source = array(&glb.json, "nodes")?;
        let mut nodes = Vec::new();
        let mut children = Vec::new();
        for (i, n) in source.iter().enumerate() {
            let o = n.as_obj()?;
            let mut trs = Trs::IDENTITY;
            if let Some(t) = o.get("translation") {
                trs.t = numbers(t)?;
            }
            if let Some(q) = o.get("rotation") {
                trs.q = quat_normalize_checked(numbers(q)?)?;
            }
            if let Some(s) = o.get("scale") {
                trs.s = numbers(s)?;
            }
            let matrix = o
                .get("matrix")
                .map(|m| check_affine(Mat4(numbers(m)?)))
                .transpose()?;
            if matrix.is_some()
                && ["translation", "rotation", "scale"]
                    .iter()
                    .any(|k| o.contains_key(*k))
            {
                return Err("GLB node mixes matrix with TRS".into());
            }
            nodes.push(Node {
                name: string(n, "name")?
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| format!("node_{i}"), str::to_owned),
                trs,
                matrix,
                parent: None,
                mesh: optional_integer(n, "mesh")?,
                skin: optional_integer(n, "skin")?,
            });
            children.push(
                array(n, "children")?
                    .iter()
                    .map(|x| x.as_u32().map(|i| i as usize))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        for (i, ids) in children.iter().enumerate() {
            for &child in ids {
                let n = nodes.get_mut(child).ok_or("GLB child node out of range")?;
                if n.parent.replace(i).is_some() {
                    return Err("GLB node has multiple parents".into());
                }
            }
        }
        let mut order: Vec<_> = (0..nodes.len())
            .filter(|&i| nodes[i].parent.is_none())
            .collect();
        let mut depth = vec![0; nodes.len()];
        let mut next = 0;
        while let Some(&i) = order.get(next) {
            next += 1;
            for &child in &children[i] {
                depth[child] = depth[i] + 1;
                order.push(child);
            }
        }
        if order.len() != nodes.len() {
            return Err("GLB node graph contains a cycle".into());
        }
        let scenes = array(&glb.json, "scenes")?;
        let mut active = vec![true; nodes.len()];
        if !scenes.is_empty() {
            active.fill(false);
            let i = optional_integer(&glb.json, "scene")?.unwrap_or(0);
            let scene = scenes.get(i).ok_or("GLB scene index out of range")?;
            for root in array(scene, "nodes")? {
                let root = root.as_u32()? as usize;
                if nodes
                    .get(root)
                    .ok_or("GLB scene node index out of range")?
                    .parent
                    .is_some()
                {
                    return Err("GLB scene root has a parent".into());
                }
                active[root] = true;
            }
            for &i in &order {
                if nodes[i].parent.is_some_and(|p| active[p]) {
                    active[i] = true;
                }
            }
        }
        Ok(Self {
            nodes,
            order,
            active,
            depth,
        })
    }

    fn local_matrix(&self, locals: &[Trs], i: usize) -> Result<Mat4, String> {
        match self.nodes[i].matrix {
            Some(m) => Ok(m),
            None => locals[i].matrix(),
        }
    }

    fn local_pose(
        &self,
        locals: &[Trs],
        node: usize,
        stop: Option<usize>,
        basis: Basis,
    ) -> Result<Trs, String> {
        let mut parent = self.nodes[node].parent;
        if parent == stop && self.nodes[node].matrix.is_none() {
            return Ok(basis.trs(locals[node]));
        }
        let mut collapsed = self.local_matrix(locals, node)?;
        while parent != stop {
            let p = parent.ok_or("IQM parent is not a GLB ancestor")?;
            collapsed = self.local_matrix(locals, p)?.mul(&collapsed);
            parent = self.nodes[p].parent;
        }
        Trs::from_matrix(basis.matrix(collapsed))
    }

    fn worlds(&self, locals: &[Trs]) -> Result<Vec<Mat4>, String> {
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let n = &self.nodes[i];
            let l = self.local_matrix(locals, i)?;
            world[i] = n.parent.map_or(l, |p| world[p].mul(&l));
        }
        Ok(world)
    }
}

#[derive(Clone, Copy)]
struct Basis {
    up: GlbUp,
    units: f32,
}

impl Basis {
    fn direction(self, v: [f32; 3]) -> [f32; 3] {
        match self.up {
            GlbUp::Y => pos_from_glb(v),
            GlbUp::Z => v,
        }
    }

    fn point(self, p: [f32; 3]) -> [f32; 3] {
        self.direction(p).map(|x| x * self.units)
    }

    fn trs(self, mut t: Trs) -> Trs {
        if self.up == GlbUp::Y {
            let [x, y, z, w] = t.q;
            t.q = [x, -z, y, w];
            t.s.swap(1, 2);
        }
        t.t = self.point(t.t);
        t
    }

    fn matrix(self, m: Mat4) -> Mat4 {
        let [a, b, c, _, d, e, f, _, g, h, i, _, x, y, z, _] = m.0;
        let [tx, ty, tz] = self.point([x, y, z]);
        match self.up {
            // Conjugate by the same rotation used for positions and normals.
            GlbUp::Y => Mat4([
                a, -c, b, 0.0, -g, i, -h, 0.0, d, -f, e, 0.0, tx, ty, tz, 1.0,
            ]),
            GlbUp::Z => {
                let mut scaled = m;
                scaled.0[12..15].copy_from_slice(&[tx, ty, tz]);
                scaled
            }
        }
    }

    fn source_extents(self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        match self.up {
            GlbUp::Y => [x, z, y],
            GlbUp::Z => [x, y, z],
        }
        .map(|span| span / f64::from(self.units))
    }
}

struct SourceJoint {
    node: usize,
    inverse_bind: Mat4,
}

fn append_skin(
    glb: &Glb<'_>,
    graph: &Graph,
    skin_index: usize,
    prefix: bool,
    basis: Basis,
    joints: &mut Vec<Joint>,
    sources: &mut Vec<SourceJoint>,
) -> Result<Vec<u32>, String> {
    let skins = array(&glb.json, "skins")?;
    let skin = skins.get(skin_index).ok_or("GLB skin index out of range")?;
    let ids: Vec<_> = array(skin, "joints")?
        .iter()
        .map(|j| j.as_u32().map(|i| i as usize))
        .collect::<Result<_, _>>()?;
    if ids.is_empty()
        || ids.iter().any(|&i| i >= graph.nodes.len())
        || ids.iter().copied().collect::<BTreeSet<_>>().len() != ids.len()
    {
        return Err("GLB skin joints are empty, duplicated or out of range".into());
    }
    let matrices = match optional_integer(skin, "inverseBindMatrices")? {
        Some(i) => glb
            .accessor::<16>(i, "MAT4")?
            .floats()?
            .into_iter()
            .map(Mat4)
            .map(check_affine)
            .collect::<Result<Vec<_>, _>>()?,
        None => vec![Mat4::IDENTITY; ids.len()],
    };
    if matrices.len() != ids.len() {
        return Err("GLB skin joint and inverse bind counts differ".into());
    }
    let joint_worlds = matrices
        .iter()
        .map(|m| inverse(basis.matrix(*m)))
        .collect::<Result<Vec<_>, _>>()?;
    let id_to_slot: BTreeMap<_, _> = ids
        .iter()
        .copied()
        .enumerate()
        .map(|(i, n)| (n, i))
        .collect();
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_by_key(|&i| (graph.depth[ids[i]], i));
    let mut map = vec![0; ids.len()];
    for slot in order {
        let node = ids[slot];
        let mut p = graph.nodes[node].parent;
        while let Some(i) = p {
            if id_to_slot.contains_key(&i) {
                break;
            }
            p = graph.nodes[i].parent;
        }
        let parent_slot = p.map(|i| id_to_slot[&i]);
        let rest = match parent_slot {
            Some(p) => inverse(joint_worlds[p])?.mul(&joint_worlds[slot]),
            None => joint_worlds[slot],
        };
        let name = &graph.nodes[node].name;
        let name = if prefix {
            format!("skin_{skin_index}_{name}")
        } else {
            name.clone()
        };
        map[slot] = joints.len() as u32;
        joints.push(Joint {
            name,
            parent: parent_slot.map(|p| map[p] as usize),
            rest: Trs::from_matrix(rest)?,
        });
        sources.push(SourceJoint {
            node,
            inverse_bind: matrices[slot],
        });
    }
    Ok(map)
}

fn material_skin(
    glb: &Glb<'_>,
    material: Option<usize>,
    warnings: &mut BTreeSet<String>,
) -> Result<String, String> {
    let materials = array(&glb.json, "materials")?;
    let Some(id) = material else {
        return Ok("default.png".into());
    };
    let m = materials.get(id).ok_or("GLB material index out of range")?;
    let name = string(m, "name")?
        .filter(|s| !s.is_empty())
        .map_or_else(|| format!("material_{id}"), str::to_owned);
    let fields = m.as_obj()?;
    let pbr = fields
        .get("pbrMetallicRoughness")
        .map(Json::as_obj)
        .transpose()?;
    if fields.keys().any(|k| {
        matches!(
            k.as_str(),
            "normalTexture"
                | "occlusionTexture"
                | "emissiveTexture"
                | "emissiveFactor"
                | "doubleSided"
                | "extensions"
        )
    }) || string(m, "alphaMode")?.is_some_and(|s| s != "OPAQUE")
        || pbr.is_some_and(|p| p.keys().any(|k| k != "baseColorTexture"))
    {
        warnings.insert(
            "dropped GLB material factors and rendering properties; IQM stores skin references"
                .into(),
        );
    }
    let color = pbr.and_then(|p| p.get("baseColorTexture"));
    let Some(color) = color else {
        warnings.insert("materials without a base-color image refer to external skins named after the materials".into());
        return Ok(iqm::skin_file(&name));
    };
    if optional_integer(color, "texCoord")?.unwrap_or(0) != 0 {
        warnings.insert("base-color material selects a dropped UV set; IQM uses TEXCOORD_0".into());
    }
    if color.as_obj()?.contains_key("extensions") {
        warnings.insert("dropped base-color texture coordinate transforms/extensions".into());
    }
    let tex = array(&glb.json, "textures")?
        .get(integer(color, "index")?)
        .ok_or("GLB texture index out of range")?;
    let image = array(&glb.json, "images")?
        .get(integer(tex, "source")?)
        .ok_or("GLB image index out of range")?;
    if let Some(uri) = string(image, "uri")?.filter(|s| !s.starts_with("data:")) {
        let file = uri
            .split(['?', '#'])
            .next()
            .unwrap_or(uri)
            .rsplit('/')
            .next()
            .unwrap_or(uri);
        return Ok(iqm::skin_file(file));
    }
    warnings.insert(
        "embedded images are referenced by skin filename and must be supplied separately".into(),
    );
    let fallback = format!("{name}_image_{}", integer(tex, "source")?);
    let named = string(image, "name")?
        .filter(|s| !s.is_empty())
        .unwrap_or(&fallback);
    let mime = string(image, "mimeType")?.or_else(|| {
        string(image, "uri")
            .ok()
            .flatten()?
            .strip_prefix("data:")?
            .split(';')
            .next()
    });
    let extension = match mime {
        Some("image/jpeg") => "jpg",
        Some("image/webp") => "webp",
        _ => "png",
    };
    Ok(if named.rsplit('/').next().unwrap_or("").contains('.') {
        named.to_owned()
    } else {
        format!("{named}.{extension}")
    })
}

struct Geometry<'a> {
    glb: &'a Glb<'a>,
    basis: Basis,
    expanded: usize,
    meshes: Meshes,
    warnings: BTreeSet<String>,
}

impl Geometry<'_> {
    fn primitive(&mut self, p: &Json, map: Option<&[u32]>, rigid: u32) -> Result<(), String> {
        let glb = self.glb;
        let attrs = field(p, "attributes")?;
        let mode = optional_integer(p, "mode")?.unwrap_or(4);
        if !matches!(mode, 4..=6) {
            return Err(format!("GLB primitive mode {mode} is not triangular"));
        }
        let positions = glb
            .accessor::<3>(integer(attrs, "POSITION")?, "VEC3")?
            .floats()?;
        let nv = positions.len();
        self.expanded = self.expanded.saturating_add(nv);
        if self.expanded > MAX_ELEMENTS / 4 {
            return Err("GLB total vertex budget exceeded".into());
        }
        let indices = match optional_integer(p, "indices")? {
            Some(i) => glb
                .accessor::<1>(i, "SCALAR")?
                .unsigned(&[5121, 5123, 5125])?
                .into_iter()
                .map(|[i]| i)
                .collect(),
            None => (0..nv as u32).collect::<Vec<_>>(),
        };
        if indices.iter().any(|&i| i as usize >= nv) {
            return Err("GLB triangle index out of range".into());
        }
        let tris: Vec<[u32; 3]> = match mode {
            4 if indices.len() % 3 == 0 => indices
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect(),
            5 => indices
                .windows(3)
                .enumerate()
                .map(|(i, t)| {
                    if i % 2 == 0 {
                        [t[0], t[1], t[2]]
                    } else {
                        [t[1], t[0], t[2]]
                    }
                })
                .collect(),
            6 => indices
                .get(1..)
                .unwrap_or_default()
                .windows(2)
                .map(|t| [indices[0], t[0], t[1]])
                .collect(),
            _ => return Err("GLB triangle index count is not divisible by 3".into()),
        };
        let mut tris = tris;
        if mode != 4 {
            tris.retain(|t| t[0] != t[1] && t[0] != t[2] && t[1] != t[2]);
        }
        if tris.is_empty() {
            return Err("GLB primitive has no triangles".into());
        }
        let normals = match optional_integer(attrs, "NORMAL")? {
            Some(i) => glb.accessor::<3>(i, "VEC3")?.floats()?,
            None => {
                self.warnings
                    .insert("generated smooth normals for primitives without NORMAL".into());
                super::compute_smooth_normals(&positions, &tris)
            }
        };
        let uv = match optional_integer(attrs, "TEXCOORD_0")? {
            Some(i) => glb.accessor::<2>(i, "VEC2")?.floats()?,
            None => {
                self.warnings
                    .insert("primitives without TEXCOORD_0 received zero UVs".into());
                vec![[0.0; 2]; nv]
            }
        };
        let (joints, weights) = match map {
            Some(map) => {
                let mut j = glb
                    .accessor::<4>(integer(attrs, "JOINTS_0")?, "VEC4")?
                    .unsigned(&[5121, 5123])?;
                let acc = glb.accessor::<4>(integer(attrs, "WEIGHTS_0")?, "VEC4")?;
                if acc.kind != 5126 && !(matches!(acc.kind, 5121 | 5123) && acc.normalized) {
                    return Err(
                        "GLB weights must be FLOAT or normalized unsigned bytes/shorts".into(),
                    );
                }
                let mut w = acc.floats()?;
                for js in &mut j {
                    for i in js {
                        *i = *map
                            .get(*i as usize)
                            .ok_or("GLB vertex joint index outside skin")?;
                    }
                }
                for ws in &mut w {
                    let sum: f64 = ws.iter().map(|&w| f64::from(w)).sum();
                    if sum <= 0.0 || ws.iter().any(|&w| w < 0.0) {
                        return Err("GLB vertex has zero or negative skin weights".into());
                    }
                    *ws = ws.map(|v| (f64::from(v) / sum) as f32);
                }
                (j, w)
            }
            None => (vec![[rigid; 4]; nv], vec![[1.0, 0.0, 0.0, 0.0]; nv]),
        };
        if [normals.len(), uv.len(), joints.len(), weights.len()]
            .iter()
            .any(|&n| n != nv)
        {
            return Err("GLB vertex attribute counts differ".into());
        }
        for attr in attrs.as_obj()?.keys() {
            match attr.as_str() {
                "POSITION" | "NORMAL" | "TEXCOORD_0" | "JOINTS_0" | "WEIGHTS_0" => (),
                other => {
                    self.warnings.insert(format!(
                        "dropped vertex attribute {other} (IQM uses UV0 and up to four influences)"
                    ));
                }
            }
        }
        if !array(p, "targets")?.is_empty() {
            self.warnings.insert("dropped morph targets".into());
        }
        let material = optional_integer(p, "material")?;
        let skin = material_skin(glb, material, &mut self.warnings)?;
        let name = match material {
            Some(i) => format!("material_{i}"),
            None => "default".into(),
        };
        let vertices = (0..nv)
            .map(|i| Vertex {
                pos: self.basis.point(positions[i]),
                normal: self.basis.direction(normals[i]),
                uv: uv[i],
                joints: joints[i],
                weights: weights[i],
            })
            .collect();
        self.meshes
            .entry((name, skin))
            .or_default()
            .append(vertices, tris)
    }
}

/// Convert an embedded GLB scene, resampling channels at the requested IQM frame rate.
pub fn convert_glb_to_iqm(bytes: &[u8], options: GlbIqmOptions) -> Result<IqmExport, String> {
    convert_glb_to_iqm_clip(bytes, options, None)
}

/// Convert one named clip, or all clips when no name is supplied.
pub fn convert_glb_to_iqm_clip(
    bytes: &[u8],
    options: GlbIqmOptions,
    clip: Option<&str>,
) -> Result<IqmExport, String> {
    let fps = options.fps;
    if !fps.is_finite() || fps <= 0.0 {
        return Err("GLB conversion fps must be finite and positive".into());
    }
    let glb = Glb::parse(bytes)?;
    let extras = field(&glb.json, "asset")?
        .as_obj()?
        .get("extras")
        .and_then(|e| e.as_obj().ok());
    let map_units = extras
        .and_then(|e| e.get("units"))
        .and_then(|u| u.as_str().ok())
        == Some("map_units");
    let declared_scale = extras
        .and_then(|e| e.get("map_units_per_unit"))
        .and_then(|v| v.as_f64().ok())
        .map(|v| v as f32);
    let units = options
        .map_units_per_unit
        .or(declared_scale)
        .unwrap_or(if map_units {
            1.0
        } else {
            crate::MAP_UNITS_PER_METRE
        });
    if !units.is_finite() || units <= 0.0 {
        return Err("GLB unit multiplier must be finite and positive".into());
    }
    let basis = Basis {
        up: options.up,
        units,
    };
    let graph = Graph::load(&glb)?;
    let used_skins: BTreeSet<_> = graph
        .nodes
        .iter()
        .zip(&graph.active)
        .filter_map(|(n, &a)| if a && n.mesh.is_some() { n.skin } else { None })
        .collect();
    let mut joints = Vec::new();
    let mut sources = Vec::new();
    let mut maps = BTreeMap::new();
    for &skin in &used_skins {
        maps.insert(
            skin,
            append_skin(
                &glb,
                &graph,
                skin,
                used_skins.len() > 1,
                basis,
                &mut joints,
                &mut sources,
            )?,
        );
    }
    let mut geometry = Geometry {
        glb: &glb,
        basis,
        expanded: 0,
        meshes: Meshes::new(),
        warnings: BTreeSet::new(),
    };
    for extension in array(&glb.json, "extensionsUsed")? {
        geometry.warnings.insert(format!(
            "ignored optional glTF extension {}",
            extension.as_str()?
        ));
    }
    let mesh_defs = array(&glb.json, "meshes")?;
    for (node, n) in graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, _)| graph.active[*i])
    {
        let Some(mesh) = n.mesh else {
            continue;
        };
        let map = n.skin.map(|s| maps[&s].as_slice());
        let rigid = joints.len() as u32;
        if map.is_none() {
            joints.push(Joint {
                name: format!("rigid_{node}_{}", n.name),
                parent: None,
                rest: Trs::IDENTITY,
            });
            sources.push(SourceJoint {
                node,
                inverse_bind: Mat4::IDENTITY,
            });
        }
        let mesh = mesh_defs.get(mesh).ok_or("GLB mesh index out of range")?;
        for p in array(mesh, "primitives")? {
            geometry.primitive(p, map, rigid)?;
        }
    }
    if joints.len() > 256 {
        return Err("combined GLB skeleton exceeds 256 joints".into());
    }
    let mut names = BTreeSet::new();
    for (i, j) in joints.iter_mut().enumerate() {
        if !names.insert(j.name.to_ascii_lowercase()) {
            let mut replacement = format!("{}_joint_{i}", j.name);
            while !names.insert(replacement.to_ascii_lowercase()) {
                replacement.push('_');
            }
            geometry.warnings.insert(format!(
                "renamed duplicate joint '{}' to '{replacement}'",
                j.name
            ));
            j.name = replacement;
        }
    }
    for ((joint, source), actual) in joints
        .iter()
        .zip(&sources)
        .zip(iqm::bind_inverses(&joints)?)
    {
        let expected = basis.matrix(source.inverse_bind);
        if actual
            .0
            .into_iter()
            .zip(expected.0)
            .any(|(a, b)| (a - b).abs() > 1e-4 * (1.0 + b.abs()))
        {
            return Err(format!(
                "IQM rest TRS does not reproduce the inverse bind of '{}'",
                joint.name
            ));
        }
    }
    let mut anims = Vec::new();
    let animations = array(&glb.json, "animations")?;
    let mut available = Vec::new();
    for (i, a) in animations.iter().enumerate() {
        let name = Animation::source_name(a, i)?;
        if clip.is_some_and(|wanted| wanted != name) {
            available.push(name);
            continue;
        }
        anims.push(Animation::load(
            &glb,
            a,
            name,
            &graph.nodes,
            fps,
            &mut geometry.warnings,
        )?);
    }
    if animations.is_empty() {
        let rest = Animation::rest();
        if clip.map_or(true, |wanted| wanted == rest.name) {
            anims.push(rest);
        } else {
            available.push(rest.name);
        }
    }
    if let Some(wanted) = clip {
        match anims.len() {
            0 => {
                return Err(format!(
                    "GLB clip '{wanted}' not found; available: {}",
                    available.join(", ")
                ))
            }
            1 => (),
            _ => {
                return Err(format!(
                    "GLB clip name '{wanted}' matches more than one animation"
                ))
            }
        }
    }
    if anims
        .iter()
        .map(|a| a.frames)
        .fold(0usize, usize::saturating_add)
        .saturating_mul(joints.len())
        > iqm::MAX_POSES
    {
        return Err("resampled GLB pose budget exceeded".into());
    }
    let source_world = |a: &Animation, frame: usize| -> Result<Vec<Mat4>, String> {
        let time = (frame as f32 / fps).min(a.period);
        graph.worlds(&a.locals(&graph.nodes, time)?)
    };
    let mut clips = Vec::new();
    for a in &anims {
        let mut frames = Vec::with_capacity(a.frames);
        for f in 0..a.frames {
            let time = (f as f32 / fps).min(a.period);
            let locals = a.locals(&graph.nodes, time)?;
            let local = joints
                .iter()
                .zip(&sources)
                .map(|(j, source)| {
                    let parent = j.parent.map(|p| sources[p].node);
                    graph.local_pose(&locals, source.node, parent, basis)
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("GLB animation '{}' sample {f}: {e}", a.name))?;
            frames.push(local);
        }
        clips.push(iqm::Clip {
            name: a.name.clone(),
            fps,
            looping: a.looping,
            frames,
        });
    }
    let mut exported = iqm::export(&joints, &geometry.meshes, clips, |clip, frame| {
        let world = source_world(&anims[clip], frame)?;
        Ok(sources
            .iter()
            .map(|s| basis.matrix(world[s.node].mul(&s.inverse_bind)))
            .collect())
    })?;
    exported.warnings.extend(geometry.warnings);
    let extent = std::array::from_fn(|i| {
        f64::from(exported.bounds[1][i]) - f64::from(exported.bounds[0][i])
    });
    let [x, y, height] = extent;
    if height < 0.5 * x.max(y) {
        let [sx, sy, sz] = basis.source_extents(extent);
        let mut warning = format!(
            "converted model may be lying down (IQM extents X={x:.4}, Y={y:.4}, Z={height:.4} map units). Source-axis extents after node transforms: X={sx:.4}, Y={sy:.4}, Z={sz:.4} source units"
        );
        if options.up == GlbUp::Y {
            warning.push_str("; try --up z if the source scene is already Z-up");
        }
        exported.warnings.push(warning);
    }
    let units_per_metre = f64::from(crate::MAP_UNITS_PER_METRE);
    if !(8.0..=2000.0).contains(&height) {
        exported.warnings.push(format!(
            "converted model height is {height:.4} map units ({:.4} m), outside the expected 8–2000 map units (0.25–62.5 m)",
            height / units_per_metre
        ));
        let height_at_one = height / f64::from(units);
        if height > 2000.0
            && !map_units
            && declared_scale.is_none()
            && units > 1.0
            && (8.0..=2000.0).contains(&height_at_one)
        {
            exported.warnings.push(format!(
                "this unmarked GLB may already be in map units; --map-units-per-unit 1 would give a height of about {height_at_one:.4} map units"
            ));
        }
    }
    Ok(exported)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iqm::read_iqm;

    #[derive(Default)]
    struct Fixture {
        bin: Vec<u8>,
        views: Vec<String>,
        accessors: Vec<String>,
    }

    impl Fixture {
        fn floats<const N: usize>(&mut self, shape: &str, data: &[[f32; N]]) -> usize {
            let bytes: Vec<_> = data
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            self.accessor(shape, 5126, data.len(), &bytes, false)
        }

        fn accessor(
            &mut self,
            shape: &str,
            kind: u32,
            count: usize,
            bytes: &[u8],
            norm: bool,
        ) -> usize {
            while self.bin.len() % 4 != 0 {
                self.bin.push(0);
            }
            let view = self.views.len();
            self.views.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
                self.bin.len(),
                bytes.len()
            ));
            self.bin.extend(bytes);
            let i = self.accessors.len();
            self.accessors.push(format!(
                r#"{{"bufferView":{view},"type":"{shape}","componentType":{kind},"count":{count},"normalized":{norm}}}"#
            ));
            i
        }

        fn finish(self, fields: &str) -> Vec<u8> {
            let json = format!(
                r#"{{"asset":{{"version":"2.0","extras":{{"units":"map_units"}}}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}],{fields}}}"#,
                self.bin.len(),
                self.views.join(","),
                self.accessors.join(",")
            );
            let mut json = json.into_bytes();
            while json.len() % 4 != 0 {
                json.push(b' ');
            }
            let mut bin = self.bin;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let mut out = b"glTF".to_vec();
            for n in [2, (28 + json.len() + bin.len()) as u32, json.len() as u32] {
                out.extend(n.to_le_bytes());
            }
            out.extend(b"JSON");
            out.extend(json);
            out.extend((bin.len() as u32).to_le_bytes());
            out.extend(b"BIN\0");
            out.extend(bin);
            out
        }
    }

    #[test]
    fn z_up_source_stays_upright_with_scale_and_skin_animation() {
        let mut b = Fixture::default();
        let pos = b.floats("VEC3", &[[0.0; 3], [6.0, 0.0, 0.0], [0.0, 5.0, 96.0]]);
        let normals = b.floats("VEC3", &[[0.0, 1.0, 0.0]; 3]);
        let joints = b.accessor("VEC4", 5121, 3, &[0; 12], false);
        let weights = b.floats("VEC4", &[[1.0, 0.0, 0.0, 0.0]; 3]);
        let mut inverse_bind = Mat4::IDENTITY;
        inverse_bind.0[12..15].copy_from_slice(&[-1.0, -2.0, -3.0]);
        let bind = b.floats("MAT4", &[inverse_bind.0]);
        let times = b.floats("SCALAR", &[[0.0], [1.0]]);
        let motion = b.floats("VEC3", &[[0.0; 3], [0.0, 0.0, 16.0]]);
        let data = b.finish(&format!(
            r#""scenes":[{{"nodes":[0,2]}}],
            "nodes":[{{"translation":[1,2,3],"children":[1]}},{{"name":"joint"}},{{"mesh":0,"skin":0}}],
            "skins":[{{"joints":[1],"inverseBindMatrices":{bind}}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pos},"NORMAL":{normals},"JOINTS_0":{joints},"WEIGHTS_0":{weights}}}}}]}}],
            "animations":[{{"name":"RISE","samplers":[{{"input":{times},"output":{motion}}}],
                "channels":[{{"sampler":0,"target":{{"node":1,"path":"translation"}}}}]}}]"#
        ));
        let mut options = GlbIqmOptions {
            fps: 1.0,
            map_units_per_unit: Some(2.0),
            ..GlbIqmOptions::default()
        };
        let default = convert_glb_to_iqm(&data, options).unwrap();
        assert_eq!(default.bounds, [[0.0, -224.0, 0.0], [12.0, 0.0, 10.0]]);
        assert!(default.warnings.iter().any(|w| w
            .contains("X=6.0000, Y=5.0000, Z=112.0000 source units")
            && w.contains("--up z")));
        options.up = GlbUp::Z;
        let upright = convert_glb_to_iqm(&data, options).unwrap();
        assert_eq!(upright.bounds, [[0.0; 3], [12.0, 10.0, 224.0]]);
        assert!(!upright.warnings.iter().any(|w| w.contains("lying down")));
        let rb = read_iqm(&upright.bytes).unwrap();
        assert_eq!(rb.posed_positions(0).unwrap()[2], [0.0, 10.0, 192.0]);
        assert_eq!(rb.posed_positions(1).unwrap()[2], [0.0, 10.0, 224.0]);
        assert_eq!(upright.clips[0].max_error_units, 0.0);

        // Read the loader-facing FLOATx3 normal for the first vertex.
        let normal = |bytes: &[u8]| {
            let field =
                |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let vao = field(52);
            let normal_offset = field(vao + 2 * 20 + 16);
            std::array::from_fn::<_, 3, _>(|i| f32::from_bits(field(normal_offset + i * 4) as u32))
        };
        assert_eq!(normal(&default.bytes), [0.0, 0.0, 1.0]);
        assert_eq!(normal(&upright.bytes), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn resamples_out_of_order_skin_with_animated_intermediate_and_preserves_uvs() {
        let mut b = Fixture::default();
        let pos = b.floats("VEC3", &[[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.0, 2.0, 1.0]]);
        let uv = b.floats("VEC2", &[[0.2, 0.8], [0.6, 0.1], [0.3, 0.9]]);
        let joints = b.accessor(
            "VEC4",
            5121,
            3,
            &[0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
            false,
        );
        let weights = b.accessor(
            "VEC4",
            5121,
            3,
            &[200, 0, 0, 0, 128, 128, 0, 0, 255, 0, 0, 0],
            true,
        );
        let mut child_bind = Mat4::IDENTITY;
        child_bind.0[12] = -1.0;
        child_bind.0[13] = -2.0;
        let inverse_bind = b.floats("MAT4", &[child_bind.0, Mat4::IDENTITY.0]);
        let keys = b.floats("SCALAR", &[[0.0], [1.0]]);
        let cubic = b.floats(
            "VEC3",
            &[
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0; 3],
                [3.0, 0.0, 0.0],
                [0.0; 3],
            ],
        );
        let step = b.floats("VEC3", &[[0.0; 3], [0.0, 0.0, 2.0]]);
        let attrs = format!(
            r#"{{"POSITION":{pos},"TEXCOORD_0":{uv},"TEXCOORD_1":{uv},"JOINTS_0":{joints},"WEIGHTS_0":{weights}}}"#
        );
        let data = b.finish(&format!(r#"
            "scenes":[{{"nodes":[2,3]}}],
            "nodes":[
                {{"name":"child","translation":[0,2,0]}},
                {{"translation":[1,0,0],"children":[0]}},
                {{"name":"root","children":[1]}},
                {{"mesh":0,"skin":0,"translation":[90,0,0]}}
            ],
            "skins":[{{"joints":[0,2],"inverseBindMatrices":{inverse_bind}}}],
            "materials":[{{"name":"skin_a.png"}},{{"name":"skin_b","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
            "textures":[{{"source":0}}],"images":[{{"uri":"textures/other.jpg"}}],
            "meshes":[{{"primitives":[
                {{"attributes":{attrs},"material":0,"targets":[{{"POSITION":{pos}}}]}},
                {{"attributes":{attrs},"material":1}}
            ]}}],
            "animations":[{{"name":"resample","samplers":[
                {{"input":{keys},"output":{cubic},"interpolation":"CUBICSPLINE"}},
                {{"input":{keys},"output":{step},"interpolation":"STEP"}}
            ],"channels":[
                {{"sampler":0,"target":{{"node":1,"path":"translation"}}}},
                {{"sampler":1,"target":{{"node":2,"path":"translation"}}}}
            ]}}]
        "#));
        let options = GlbIqmOptions {
            fps: 2.0,
            ..GlbIqmOptions::default()
        };
        let converted = convert_glb_to_iqm(&data, options).unwrap();
        let rb = read_iqm(&converted.bytes).unwrap();
        assert_eq!(rb.joint_count(), 2);
        assert_eq!(rb.skins, ["skin_a.png", "other.jpg"]);
        assert_eq!(rb.clips[0].count, 3);
        assert_eq!(rb.vertex_uvs().next(), Some([0.2, 0.8]));
        assert!(converted.warnings.iter().any(|s| s.contains("TEXCOORD_1")));
        assert!(converted
            .warnings
            .iter()
            .any(|s| s.contains("morph targets")));
        assert_eq!(rb.posed_positions(0).unwrap()[0], [1.0, 0.0, 2.0]);
        let mid = rb.posed_positions(1).unwrap();
        assert!(armature_rig::dist3(mid[0], [2.5, 0.0, 2.0]) < 0.00005);
        assert!(armature_rig::dist3(mid[1], [2.0 + 1.5 * 128.0 / 255.0, 0.0, 2.0]) < 0.00005);
        assert_eq!(rb.posed_positions(2).unwrap()[0], [3.0, -2.0, 2.0]);
        assert_eq!(
            converted.bytes,
            convert_glb_to_iqm(&data, options).unwrap().bytes
        );
        assert!(convert_glb_to_iqm(&data[..data.len() - 1], options).is_err());
        let selected = convert_glb_to_iqm_clip(&data, options, Some("resample")).unwrap();
        assert_eq!(selected.bytes, converted.bytes);
        let missing = convert_glb_to_iqm_clip(&data, options, Some("other"))
            .err()
            .unwrap();
        assert!(missing.contains("available: resample"));
    }
}
