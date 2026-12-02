//! IQM v2 writer and engine-compatible read-back verification.
mod read;

use std::collections::BTreeMap;

use armature_core::{Limits, Role, Scene};
use armature_rig::math::quat_from_orthonormal_cols;
use armature_rig::{
    quat_normalize_checked, AnimationSet, Mat4, RigLimits, SceneBindings, ValidatedRig,
};
use armature_surface::{SurfaceLimits, SurfaceMeshSet};

pub use read::{read_iqm, IqmAnimation, IqmReadback};

const MAGIC: &[u8; 16] = b"INTERQUAKEMODEL\0";
const HEADER: usize = 124;
const FLOAT: u32 = 7;
const UBYTE: u32 = 1;
const MAX_JOINTS: usize = 256;
pub(crate) const MAX_POSES: usize = 4_000_000;
const ARRAYS: [(u32, u32, u32); 5] = [
    (0, FLOAT, 3),
    (1, FLOAT, 2),
    (2, FLOAT, 3),
    (4, UBYTE, 4),
    (5, UBYTE, 4),
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Trs {
    pub t: [f32; 3],
    pub q: [f32; 4],
    pub s: [f32; 3],
}

impl Trs {
    pub const IDENTITY: Self = Self {
        t: [0.0; 3],
        q: [0.0, 0.0, 0.0, 1.0],
        s: [1.0; 3],
    };

    fn channels(self) -> [f32; 10] {
        let [x, y, z] = self.t;
        let [qx, qy, qz, qw] = self.q;
        let [sx, sy, sz] = self.s;
        [x, y, z, qx, qy, qz, qw, sx, sy, sz]
    }

    fn from_channels([x, y, z, qx, qy, qz, qw, sx, sy, sz]: [f32; 10]) -> Result<Self, String> {
        Ok(Self {
            t: [x, y, z],
            q: quat_normalize_checked([qx, qy, qz, qw])?,
            s: [sx, sy, sz],
        })
    }

    pub fn matrix(self) -> Result<Mat4, String> {
        let mut m = Mat4::from_quat_translation(self.q, self.t)?;
        for (col, scale) in m.0.chunks_exact_mut(4).zip(self.s) {
            for v in &mut col[..3] {
                *v *= scale;
            }
        }
        Ok(m)
    }

    pub fn from_matrix(m: Mat4) -> Result<Self, String> {
        let mut cols = [[0.0; 3]; 3];
        let mut s = [0.0; 3];
        for i in 0..3 {
            cols[i].copy_from_slice(&m.0[i * 4..i * 4 + 3]);
            s[i] = dot(cols[i], cols[i]).sqrt();
            if !s[i].is_finite() || s[i] <= 1e-10 {
                return Err("IQM cannot decompose a singular transform".into());
            }
            cols[i] = cols[i].map(|v| v / s[i]);
        }
        let [x, y, z] = cols;
        if dot(x, y).abs().max(dot(x, z).abs()).max(dot(y, z).abs()) > 1e-4 {
            return Err("IQM local TRS cannot represent shear".into());
        }
        if dot(armature_core::cross(x, y), z) < 0.0 {
            s[0] = -s[0];
            cols[0] = x.map(|v| -v);
        }
        let [x, y, z] = cols;
        Ok(Self {
            t: m.translation(),
            q: quat_from_orthonormal_cols(x, y, z)?,
            s,
        })
    }
}

pub(crate) fn dot<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
pub(crate) fn inverse(m: Mat4) -> Result<Mat4, String> {
    let [a, b, c, _, d, e, f, _, g, h, i, _, x, y, z, _] = m.0.map(f64::from);
    let r = [
        [e * i - f * h, f * g - d * i, d * h - e * g],
        [c * h - b * i, a * i - c * g, b * g - a * h],
        [b * f - c * e, c * d - a * f, a * e - b * d],
    ];
    let det = a * r[0][0] + b * r[0][1] + c * r[0][2];
    if !det.is_finite() || det == 0.0 {
        return Err("singular affine transform".into());
    }
    let mut out = Mat4::IDENTITY;
    for (row, rr) in r.iter().enumerate() {
        for (col, v) in rr.iter().enumerate() {
            out.0[col * 4 + row] = (v / det) as f32;
        }
        out.0[12 + row] = (-(rr[0] * x + rr[1] * y + rr[2] * z) / det) as f32;
    }
    if out.0.iter().any(|x| !x.is_finite()) {
        return Err("non-finite inverse transform".into());
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub(crate) struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub rest: Trs,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}
// A mesh record is keyed by both its source material and the game skin.
pub(crate) type Meshes = BTreeMap<(String, String), Mesh>;

#[derive(Default)]
pub(crate) struct Mesh {
    pub vertices: Vec<Vertex>,
    pub triangles: Vec<[u32; 3]>,
}
pub(crate) struct Clip {
    pub name: String,
    pub fps: f32,
    pub looping: bool,
    pub frames: Vec<Vec<Trs>>,
}

#[derive(Debug)]
pub struct IqmClipReport {
    pub name: String,
    pub frames: usize,
    pub fps: f32,
    pub compared_frames: usize,
    pub max_error_units: f32,
}

pub struct IqmExport {
    pub bytes: Vec<u8>,
    pub clips: Vec<IqmClipReport>,
    pub warnings: Vec<String>,
    pub joints: usize,
    pub joint_names: Vec<String>,
    /// Union of the decoded posed bounds in IQM Z-up map units.
    pub bounds: [[f32; 3]; 2],
    pub meshes: usize,
    pub vertices: usize,
    pub triangles: usize,
}

impl IqmExport {
    pub fn height_units(&self) -> f64 {
        f64::from(self.bounds[1][2]) - f64::from(self.bounds[0][2])
    }
}

pub(crate) fn skin_file(name: &str) -> String {
    let mut name = name.replace('\\', "/");
    if !name.rsplit('/').next().unwrap_or("").contains('.') {
        name.push_str(".png");
    }
    name
}

impl Mesh {
    pub fn append(
        &mut self,
        vertices: Vec<Vertex>,
        triangles: impl IntoIterator<Item = [u32; 3]>,
    ) -> Result<(), String> {
        let base = u32_len(self.vertices.len())?;
        u32_len(
            self.vertices
                .len()
                .checked_add(vertices.len())
                .ok_or("vertex count overflow")?,
        )?;
        for tri in triangles {
            if tri.iter().any(|&i| i as usize >= vertices.len()) {
                return Err("triangle index out of range".into());
            }
            self.triangles.push(tri.map(|i| i + base));
        }
        self.vertices.extend(vertices);
        Ok(())
    }
}

pub struct IqmAnimatedInput<'a> {
    pub rig: &'a ValidatedRig,
    pub bindings: &'a SceneBindings,
    pub animations: &'a AnimationSet,
    pub surface: Option<&'a SurfaceMeshSet>,
    pub include_shader_proxies: bool,
}

/// Write IQM directly from internal Z-up scene geometry, rig bindings and evaluated poses.
pub fn iqm_animated(
    scene: &Scene,
    input: &IqmAnimatedInput<'_>,
    limits: Limits,
    surf_limits: SurfaceLimits,
    rig_limits: RigLimits,
    atlas_skin: &str,
) -> Result<IqmExport, String> {
    scene.validate(limits)?;
    input.bindings.validate(scene, input.rig, rig_limits)?;
    input.animations.validate(input.rig, rig_limits)?;
    let surface = input.surface;
    if let Some(s) = surface {
        s.validate(scene, surf_limits)?;
    }
    let rig = input.rig;
    let joints: Vec<_> = rig
        .spec
        .joints
        .iter()
        .map(|j| Joint {
            name: j.name.clone(),
            parent: j.parent,
            rest: Trs {
                t: j.rest_local_translation,
                q: j.rest_local_rotation,
                s: [j.rest_local_scale; 3],
            },
        })
        .collect();

    // Native vertices are already in Armature world-bind space. Cancel the mesh origin in
    // the rig's mesh-local IBM to verify that IQM's implicit inverse binds match.
    let ibms = bind_inverses(&joints)?;
    for (i, (actual, expected)) in ibms.iter().zip(&rig.inverse_bind_matrices).enumerate() {
        if actual.mul(&rig.mesh_node_matrix).max_abs_diff(expected) > 1e-3 {
            return Err(format!("IQM inverse bind mismatch at joint {i}"));
        }
    }

    let meshes = native_meshes(scene, input, surface, surf_limits, atlas_skin)?;
    let pose_count = input
        .animations
        .clips
        .iter()
        .map(|c| c.sample_count as usize)
        .fold(0usize, usize::saturating_add)
        .saturating_mul(joints.len());
    if pose_count > MAX_POSES {
        return Err("native IQM pose budget exceeded".into());
    }
    let mut clips = Vec::new();
    for c in &input.animations.clips {
        let mut frames = Vec::with_capacity(c.sample_count as usize);
        for f in 0..c.sample_count {
            let p = c.sample_at_frame(rig, f)?;
            frames.push(
                joints
                    .iter()
                    .enumerate()
                    .map(|(i, j)| Trs {
                        t: p.local_translations[i],
                        q: p.local_rotations[i],
                        s: j.rest.s,
                    })
                    .collect(),
            );
        }
        clips.push(Clip {
            name: c.name.clone(),
            fps: c.fps as f32,
            looping: c.looping,
            frames,
        });
    }
    let mut result = export(&joints, &meshes, clips, |c, f| {
        let p = input.animations.clips[c].sample_at_frame(rig, f as u32)?;
        Ok(p.skin_matrices
            .into_iter()
            .map(|m| rig.mesh_node_matrix.mul(&m).mul(&rig.mesh_node_inverse))
            .collect())
    })?;
    if surface.is_none() {
        result.warnings.push("native export has no surface bundle: surface UVs are zero; supply matching skins and UVs before texturing".into());
    }
    Ok(result)
}

fn native_meshes(
    scene: &Scene,
    input: &IqmAnimatedInput<'_>,
    surface: Option<&SurfaceMeshSet>,
    limits: SurfaceLimits,
    atlas_skin: &str,
) -> Result<Meshes, String> {
    let mut meshes = Meshes::new();
    let mut surfaces = surface.into_iter().flat_map(|s| &s.parts);
    let mut proxies = surface.into_iter().flat_map(|s| &s.proxy_frames);
    let mut total = 0usize;
    for (pi, part) in scene.parts.iter().enumerate() {
        let (atlas, proxy) = match part.role {
            Role::Surface => (surfaces.next(), None),
            Role::ShaderProxy if input.include_shader_proxies => {
                let p = match proxies.next() {
                    Some(p) => p.clone(),
                    None => armature_surface::build_proxy_fire_frame(part)?,
                };
                (None, Some(p))
            }
            Role::ShaderProxy => {
                proxies.next();
                continue;
            }
        };
        let orig: Vec<u32> = (0..u32_len(part.mesh.positions.len())?).collect();
        let weights = input.bindings.expand_weights_for_part(pi, &orig)?;
        let normals = super::compute_smooth_normals(&part.mesh.positions, &part.mesh.triangles);
        let mut groups: BTreeMap<usize, Vec<(usize, [u32; 3])>> = BTreeMap::new();
        for (ti, tri) in part.mesh.triangles.iter().copied().enumerate() {
            groups
                .entry(part.material_at(ti))
                .or_default()
                .push((ti, tri));
        }
        for (material, faces) in groups {
            let name = &scene.materials[material].name;
            let skin = if atlas.is_some() {
                skin_file(atlas_skin)
            } else {
                skin_file(name)
            };
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            let mut remap = BTreeMap::new();
            for (ti, tri) in faces {
                let mut out = [0; 3];
                for (corner, v) in tri.into_iter().enumerate() {
                    let i = v as usize;
                    let (uv, normal) = if let Some(a) = atlas {
                        let c = a.corners[ti][corner];
                        (c.uv, c.normal)
                    } else if let Some(ref p) = proxy {
                        (p.corners[ti][corner], p.normals[ti][corner])
                    } else {
                        ([0.0; 2], normals[i])
                    };
                    let key = (v, uv.map(f32::to_bits), normal.map(f32::to_bits));
                    let next = u32_len(verts.len())?;
                    let index = *remap.entry(key).or_insert(next);
                    if index == next {
                        verts.push(Vertex {
                            pos: part.mesh.positions[i],
                            normal,
                            uv,
                            joints: weights[i].joints.map(u32::from),
                            weights: weights[i].weights,
                        });
                    }
                    out[corner] = index;
                }
                tris.push(out);
            }
            total += verts.len();
            if total > limits.max_expanded_vertices {
                return Err("IQM expanded vertex budget exceeded".into());
            }
            meshes
                .entry((name.clone(), skin))
                .or_default()
                .append(verts, tris)?;
        }
    }
    Ok(meshes)
}

fn worlds(joints: &[Joint], locals: impl IntoIterator<Item = Trs>) -> Result<Vec<Mat4>, String> {
    let mut result: Vec<Mat4> = Vec::with_capacity(joints.len());
    for (i, (j, l)) in joints.iter().zip(locals).enumerate() {
        let m = l.matrix()?;
        let world = match j.parent {
            Some(p) if p < i => result[p].mul(&m),
            Some(_) => return Err("IQM joints must be parent-first".into()),
            None => m,
        };
        result.push(world);
    }
    Ok(result)
}

pub(crate) fn bind_inverses(joints: &[Joint]) -> Result<Vec<Mat4>, String> {
    // Match UZDoom's local inverse first, then inverse ancestors. Inverting the
    // accumulated world matrix instead changes f32 rounding in world-space bounds.
    let mut result = Vec::with_capacity(joints.len());
    for (i, joint) in joints.iter().enumerate() {
        let rest = Trs::from_channels(joint.rest.channels())?;
        let inv_local = inverse(rest.matrix()?)?;
        result.push(match joint.parent {
            Some(p) if p < i => inv_local.mul(&result[p]),
            Some(_) => return Err("IQM joints must be parent-first".into()),
            None => inv_local,
        });
    }
    Ok(result)
}

fn skin_matrices(
    joints: &[Joint],
    frame: &[Trs],
    inverse_binds: &[Mat4],
) -> Result<Vec<Mat4>, String> {
    Ok(worlds(joints, frame.iter().copied())?
        .iter()
        .zip(inverse_binds)
        .map(|(w, b)| w.mul(b))
        .collect())
}

fn point(v: &Vertex, matrices: &[Mat4]) -> [f32; 3] {
    let mut p = [0.0; 3];
    for (j, w) in v.joints.into_iter().zip(v.weights) {
        if w == 0.0 {
            continue;
        }
        for (a, b) in p
            .iter_mut()
            .zip(matrices[j as usize].transform_point(v.pos))
        {
            *a += b * w;
        }
    }
    p
}

fn bounds(vertices: &[Vertex], matrices: &[Mat4]) -> [f32; 8] {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        0.0,
    ];
    for v in vertices {
        let [x, y, z] = point(v, matrices);
        for (i, p) in [x, y, z].into_iter().enumerate() {
            b[i] = b[i].min(p);
            b[i + 3] = b[i + 3].max(p);
        }
        b[6] = b[6].max(x.hypot(y));
        b[7] = b[7].max(x.hypot(y).hypot(z));
    }
    b
}

fn weight_bytes(v: &Vertex, joints: usize) -> Result<[u8; 4], String> {
    if v.joints.iter().any(|&j| j as usize >= joints)
        || v.weights.iter().any(|&w| !w.is_finite() || w < 0.0)
    {
        return Err("invalid IQM skin weights or joint index".into());
    }
    let sum: f64 = v.weights.iter().map(|&w| f64::from(w)).sum();
    if sum <= 0.0 {
        return Err("vertex has no positive skin weights".into());
    }
    let scaled = v.weights.map(|w| f64::from(w) * 255.0 / sum);
    let mut out = scaled.map(|x| x as u8);
    let mut order = [0, 1, 2, 3];
    order.sort_by(|&a, &b| scaled[b].fract().total_cmp(&scaled[a].fract()));
    let remain = 255 - out.iter().map(|&n| usize::from(n)).sum::<usize>();
    for &i in &order[..remain] {
        out[i] += 1;
    }
    Ok(out)
}

fn u32_len(v: usize) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| "IQM exceeds 32-bit size".into())
}
fn put(out: &mut Vec<u8>, v: u32) {
    out.extend(v.to_le_bytes());
}
fn floats(out: &mut Vec<u8>, values: impl IntoIterator<Item = f32>) {
    for v in values {
        put(out, v.to_bits());
    }
}
fn parent(j: &Joint) -> u32 {
    j.parent.map_or(u32::MAX, |p| p as u32)
}
fn offset(out: &mut Vec<u8>) -> Result<u32, String> {
    while out.len() % 4 != 0 {
        out.push(0);
    }
    u32_len(out.len())
}

#[derive(Clone, Copy)]
struct Channels {
    lo: [f32; 10],
    scale: [f32; 10],
}
impl Channels {
    fn mask(self) -> u32 {
        self.scale
            .iter()
            .enumerate()
            .fold(0, |mask, (k, &s)| mask | (u32::from(s != 0.0) << k))
    }

    fn decode(self, codes: [u16; 10]) -> [f32; 10] {
        std::array::from_fn(|k| self.lo[k] + f32::from(codes[k]) * self.scale[k])
    }

    fn encode(self, t: Trs, previous: Option<[f32; 4]>) -> Result<([u16; 10], Trs), String> {
        let v = t.channels();
        let mut codes = std::array::from_fn(|k| {
            if self.scale[k] == 0.0 {
                0
            } else {
                ((v[k] - self.lo[k]) / self.scale[k]).round() as u16
            }
        });
        let mut decoded = Trs::from_channels(self.decode(codes))?;
        if let Some(q) = previous.filter(|&q| dot(q, decoded.q) < 0.0) {
            // Rounding can cross the hemisphere boundary near a 180° interval.
            // Nudge the quantized components toward the previous quaternion.
            for (k, component) in q.into_iter().enumerate() {
                let i = k + 3;
                if self.scale[i] == 0.0 {
                    continue;
                }
                codes[i] = if component >= 0.0 {
                    codes[i].saturating_add(2)
                } else {
                    codes[i].saturating_sub(2)
                };
            }
            decoded = Trs::from_channels(self.decode(codes))?;
            if dot(q, decoded.q) < 0.0 {
                return Err(
                    "IQM quantization cannot maintain quaternion continuity; increase sampling fps"
                        .into(),
                );
            }
        }
        Ok((codes, decoded))
    }
}

fn quantizers(count: usize, clips: &mut [Clip]) -> Result<Vec<Channels>, String> {
    let mut lo = vec![[f32::INFINITY; 10]; count];
    let mut hi = vec![[f32::NEG_INFINITY; 10]; count];
    let mut previous = vec![None; count];
    for clip in clips {
        for frame in &mut clip.frames {
            if frame.len() != count {
                return Err("IQM pose size differs from joint count".into());
            }
            for (i, t) in frame.iter_mut().enumerate() {
                t.q = quat_normalize_checked(t.q)?;
                if previous[i].is_some_and(|p| dot(p, t.q) < 0.0) {
                    t.q = t.q.map(|v| -v);
                }
                previous[i] = Some(t.q);
                for (k, v) in t.channels().into_iter().enumerate() {
                    if !v.is_finite() {
                        return Err("non-finite IQM animation channel".into());
                    }
                    lo[i][k] = lo[i][k].min(v);
                    hi[i][k] = hi[i][k].max(v);
                }
            }
        }
    }
    let channels: Vec<_> = lo
        .into_iter()
        .zip(hi)
        .map(|(lo, hi)| Channels {
            lo,
            scale: std::array::from_fn(|k| (hi[k] - lo[k]) / 65535.0),
        })
        .collect();
    if channels
        .iter()
        .any(|c| c.scale.iter().any(|s| !s.is_finite()))
    {
        return Err("IQM animation channel range overflow".into());
    }
    Ok(channels)
}

fn add_text(text: &mut Vec<u8>, s: &str) -> Result<u32, String> {
    if s.is_empty() || s.as_bytes().contains(&0) {
        return Err("IQM names must be nonempty and NUL-free".into());
    }
    let at = u32_len(text.len())?;
    text.extend(s.as_bytes());
    text.push(0);
    Ok(at)
}

pub(crate) fn export(
    joints: &[Joint],
    meshes: &Meshes,
    mut clips: Vec<Clip>,
    reference: impl Fn(usize, usize) -> Result<Vec<Mat4>, String>,
) -> Result<IqmExport, String> {
    if joints.is_empty()
        || meshes.is_empty()
        || clips.is_empty()
        || clips.iter().any(|c| c.frames.is_empty())
    {
        return Err("IQM requires joints, meshes and at least one frame per clip".into());
    }
    if joints.len() > MAX_JOINTS {
        return Err(format!(
            "IQM skeleton exceeds {MAX_JOINTS} byte-addressable joints"
        ));
    }
    let ibms = bind_inverses(joints)?;
    let channels = quantizers(joints.len(), &mut clips)?;
    let mut text = vec![0];
    let mut mesh_data = Vec::new();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for ((name, skin), mesh) in meshes {
        let id = add_text(&mut text, name)?;
        let skin_id = add_text(&mut text, skin)?;
        let fv = u32_len(vertices.len())?;
        let ft = u32_len(triangles.len() / 12)?;
        for n in [
            id,
            skin_id,
            fv,
            u32_len(mesh.vertices.len())?,
            ft,
            u32_len(mesh.triangles.len())?,
        ] {
            put(&mut mesh_data, n);
        }
        for tri in &mesh.triangles {
            for i in tri {
                put(
                    &mut triangles,
                    i.checked_add(fv).ok_or("IQM triangle index overflow")?,
                );
            }
        }
        vertices.extend_from_slice(&mesh.vertices);
    }
    if vertices.is_empty()
        || triangles.is_empty()
        || vertices.iter().any(|v| {
            v.pos
                .iter()
                .chain(&v.normal)
                .chain(&v.uv)
                .any(|n| !n.is_finite())
        })
    {
        return Err("IQM needs finite vertices and nonempty triangle geometry".into());
    }
    let mut quant_verts = vertices.clone();
    let mut va: [Vec<u8>; 5] = Default::default();
    for v in &mut quant_verts {
        floats(&mut va[0], v.pos);
        floats(&mut va[1], v.uv);
        floats(&mut va[2], v.normal);
        let wb = weight_bytes(v, joints.len())?;
        va[3].extend(v.joints.map(|j| j as u8));
        va[4].extend(wb);
        v.weights = wb.map(|w| f32::from(w) / 255.0);
    }
    let mut joint_data = Vec::new();
    let mut pose_data = Vec::new();
    for (j, c) in joints.iter().zip(&channels) {
        put(&mut joint_data, add_text(&mut text, &j.name)?);
        put(&mut joint_data, parent(j));
        floats(&mut joint_data, j.rest.channels());
        put(&mut pose_data, parent(j));
        put(&mut pose_data, c.mask());
        floats(&mut pose_data, c.lo);
        floats(&mut pose_data, c.scale);
    }
    let mut anim_data = Vec::new();
    let mut frame_data = Vec::new();
    let mut bounds_data = Vec::new();
    let mut first = 0u32;
    let mut prev = vec![None; joints.len()];
    let mut names = std::collections::BTreeSet::new();
    for c in &clips {
        if !c.fps.is_finite()
            || c.fps <= 0.0
            || c.name.contains(':')
            || !names.insert(c.name.to_ascii_lowercase())
        {
            return Err(format!(
                "invalid IQM animation fps or duplicate/reserved name '{}'",
                c.name
            ));
        }
        let count = u32_len(c.frames.len())?;
        for v in [
            add_text(&mut text, &c.name)?,
            first,
            count,
            c.fps.to_bits(),
            u32::from(c.looping),
        ] {
            put(&mut anim_data, v);
        }
        first = first.checked_add(count).ok_or("IQM frame count overflow")?;
        for frame in &c.frames {
            let mut decoded = Vec::with_capacity(joints.len());
            for (i, (ch, &t)) in channels.iter().zip(frame).enumerate() {
                let (codes, trs) = ch.encode(t, prev[i])?;
                prev[i] = Some(trs.q);
                for (k, code) in codes.into_iter().enumerate() {
                    if ch.scale[k] != 0.0 {
                        frame_data.extend(code.to_le_bytes());
                    }
                }
                decoded.push(trs);
            }
            floats(
                &mut bounds_data,
                bounds(&quant_verts, &skin_matrices(joints, &decoded, &ibms)?),
            );
        }
    }
    let mut out = vec![0; HEADER];
    let text_off = offset(&mut out)?;
    while text.len() % 4 != 0 {
        text.push(0);
    }
    out.extend(&text);
    let mesh_off = offset(&mut out)?;
    out.extend(mesh_data);
    let array_off = offset(&mut out)?;
    let at = out.len();
    out.resize(at + ARRAYS.len() * 20, 0);
    let mut descriptors = Vec::new();
    for ((kind, format, size), data) in ARRAYS.into_iter().zip(va) {
        let off = offset(&mut out)?;
        for v in [kind, 0, format, size, off] {
            put(&mut descriptors, v);
        }
        out.extend(data);
    }
    out[at..at + descriptors.len()].copy_from_slice(&descriptors);
    let tri_off = offset(&mut out)?;
    let ntri = u32_len(triangles.len() / 12)?;
    out.extend(triangles);
    let nj = u32_len(joints.len())?;
    let joint_off = offset(&mut out)?;
    out.extend(joint_data);
    let pose_off = offset(&mut out)?;
    out.extend(pose_data);
    let anim_off = offset(&mut out)?;
    out.extend(anim_data);
    let frame_off = offset(&mut out)?;
    out.extend(frame_data);
    let bounds_off = offset(&mut out)?;
    out.extend(bounds_data);
    let file_size = u32_len(out.len())?;
    let mut header = MAGIC.to_vec();
    for n in [
        2,
        file_size,
        0,
        u32_len(text.len())?,
        text_off,
        u32_len(meshes.len())?,
        mesh_off,
        ARRAYS.len() as u32,
        u32_len(vertices.len())?,
        array_off,
        ntri,
        tri_off,
        0,
        nj,
        joint_off,
        nj,
        pose_off,
        u32_len(clips.len())?,
        anim_off,
        first,
        channels.iter().map(|c| c.mask().count_ones()).sum(),
        frame_off,
        bounds_off,
        0,
        0,
        0,
        0,
    ] {
        put(&mut header, n);
    }
    out[..HEADER].copy_from_slice(&header);
    let rb = read_iqm(&out)?;
    let mut reports = Vec::new();
    for (ci, c) in clips.iter().enumerate() {
        let anim = &rb.clips[ci];
        if anim.name != c.name
            || anim.fps != c.fps
            || anim.looping != c.looping
            || anim.count != c.frames.len()
        {
            return Err("IQM animation metadata differs on read-back".into());
        }
        let mut max_error: f32 = 0.0;
        let samples = (0..anim.count).step_by((anim.count / 8).max(1));
        let mut samples: Vec<_> = samples.collect();
        if samples.last() != Some(&(anim.count - 1)) {
            samples.push(anim.count - 1);
        }
        for &f in &samples {
            let source = reference(ci, f)?;
            let index = anim.first + f;
            let actual = rb.skin(index)?;
            let actual_bounds = bounds(&rb.vertices, &actual);
            if let Some((component, (decoded, stored))) = actual_bounds
                .into_iter()
                .zip(rb.bounds[index])
                .enumerate()
                .find(|(_, (a, b))| (a - b).abs() > 1e-4)
            {
                let label = [
                    "min X",
                    "min Y",
                    "min Z",
                    "max X",
                    "max Y",
                    "max Z",
                    "XY radius",
                    "radius",
                ][component];
                return Err(format!("IQM bounds mismatch in '{}' frame {f}, {label}: stored {stored}, decoded {decoded}", c.name));
            }
            for (v, w) in vertices.iter().zip(&rb.vertices) {
                let err = armature_rig::dist3(point(v, &source), point(w, &actual));
                if !err.is_finite() {
                    return Err("non-finite IQM pose error".into());
                }
                max_error = max_error.max(err);
            }
        }
        reports.push(IqmClipReport {
            name: c.name.clone(),
            frames: anim.count,
            fps: c.fps,
            compared_frames: samples.len(),
            max_error_units: max_error,
        });
    }
    let mut bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
    for b in rb.bounds {
        for axis in 0..3 {
            bounds[0][axis] = bounds[0][axis].min(b[axis]);
            bounds[1][axis] = bounds[1][axis].max(b[axis + 3]);
        }
    }
    Ok(IqmExport {
        bytes: out,
        clips: reports,
        warnings: Vec::new(),
        joints: joints.len(),
        joint_names: joints.iter().map(|j| j.name.clone()).collect(),
        bounds,
        meshes: meshes.len(),
        vertices: vertices.len(),
        triangles: ntri as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_rig::{build_deformable_limb_bundle, quat_from_axis_angle};

    #[test]
    fn quantized_quaternions_cross_w_zero_with_continuous_sign() {
        let r = |angle: f32| Trs {
            q: quat_from_axis_angle([0.0, 0.0, 1.0], angle.to_radians()).unwrap(),
            ..Trs::IDENTITY
        };
        let mut clips = [Clip {
            name: "turn".into(),
            fps: 24.0,
            looping: false,
            frames: [165.0, 180.0, 195.0, 210.0]
                .into_iter()
                .map(|a| vec![r(a)])
                .collect(),
        }];
        clips[0].frames[2][0].q = clips[0].frames[2][0].q.map(|v| -v);
        let ch = quantizers(1, &mut clips).unwrap()[0];
        let mut prev = None;
        for frame in &clips[0].frames {
            let (_, f) = ch.encode(frame[0], prev).unwrap();
            assert!(prev.map_or(true, |p| dot(p, f.q) >= 0.0));
            prev = Some(f.q);
        }
        assert!(prev.unwrap()[3] < 0.0);
    }

    #[test]
    fn large_pose_bounds_use_parent_first_local_inverses() {
        // At this scale a different order of f32 matrix operations is enough
        // to exceed the writer's bounds check tolerance.
        let joints: Vec<_> = [
            ([123.0, -89.0, 480.0], [1.0, 2.0, 3.0], 53.0f32),
            ([53.0, -82.0, 151.0], [1.0, 1.0, -2.0], 35.0),
            ([50.0, 30.0, 25.0], [-1.0, 4.0, 3.0], 74.0),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (t, axis, angle))| Joint {
            name: format!("joint_{i}"),
            parent: i.checked_sub(1),
            rest: Trs {
                t,
                q: quat_from_axis_angle(axis, angle.to_radians()).unwrap(),
                s: [1.0; 3],
            },
        })
        .collect();
        let vertices = [
            [10000.0, 20000.0, 40000.0],
            [10040.0, 20003.0, 40010.0],
            [10020.0, 20004.0, 40100.0],
        ]
        .map(|pos| Vertex {
            pos,
            normal: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
            joints: [2, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
        let meshes = Meshes::from([(
            ("test".into(), "test.png".into()),
            Mesh {
                vertices: vertices.to_vec(),
                triangles: vec![[0, 1, 2]],
            },
        )]);
        let clips = vec![Clip {
            name: "REST".into(),
            fps: 24.0,
            looping: false,
            frames: vec![joints.iter().map(|joint| joint.rest).collect()],
        }];
        let result = export(&joints, &meshes, clips, |_, _| Ok(vec![Mat4::IDENTITY; 3])).unwrap();
        assert!((result.height_units() - 100.0).abs() < 0.02);
        assert!(result.clips[0].max_error_units < 0.02);
    }

    #[test]
    fn native_iqm_keeps_nonzero_mesh_origin_and_blended_poses_consistent() {
        let limits = RigLimits::default();
        let (scene, mut spec, _, bindings, mut animations) =
            build_deformable_limb_bundle(limits).unwrap();
        spec.mesh_node_origin = [4.0, -3.0, 5.0];
        let rig = spec.validate(limits).unwrap();
        animations.rig_fingerprint = rig.rig_fingerprint.clone();
        let mut bindings = bindings;
        bindings.rig_fingerprint = rig.rig_fingerprint.clone();
        let (surface, _) = armature_surface::unwrap::unwrap_scene(
            "deformable_limb",
            &scene,
            &armature_surface::unwrap::UnwrapConfig {
                atlas_size: 256,
                ..Default::default()
            },
            SurfaceLimits::default(),
        )
        .unwrap();
        let input = IqmAnimatedInput {
            rig: &rig,
            bindings: &bindings,
            animations: &animations,
            surface: Some(&surface),
            include_shader_proxies: true,
        };
        let result = iqm_animated(
            &scene,
            &input,
            Limits::default(),
            SurfaceLimits::default(),
            limits,
            "base_color.png",
        )
        .unwrap();
        let rb = read_iqm(&result.bytes).unwrap();
        assert_eq!(rb.joint_count(), spec.joints.len());
        assert_eq!(rb.clips.len(), animations.clips.len());
        assert!(rb.skins.iter().all(|s| s == "base_color.png"));
        assert_eq!(
            rb.vertex_uvs().next(),
            Some(surface.parts[0].corners[0][0].uv)
        );
        assert!(result.clips.iter().all(|p| p.max_error_units < 0.1));
        let mut invalid = result.bytes;
        invalid[104..108].fill(0); // ofs_bounds
        assert!(read_iqm(&invalid).is_err());
    }
}
