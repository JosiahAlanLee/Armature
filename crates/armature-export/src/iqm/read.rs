use super::{bind_inverses, dot, Joint, Trs, Vertex, ARRAYS, HEADER, MAGIC};
use armature_rig::Mat4;

pub struct IqmAnimation {
    pub name: String,
    pub first: usize,
    pub count: usize,
    pub fps: f32,
    pub looping: bool,
}

pub struct IqmReadback {
    joints: Vec<Joint>,
    inverse_bind: Vec<Mat4>,
    frames: Vec<Vec<Trs>>,
    pub(in crate::iqm) vertices: Vec<Vertex>,
    pub clips: Vec<IqmAnimation>,
    pub skins: Vec<String>,
    pub bounds: Vec<[f32; 8]>,
}

impl IqmReadback {
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    pub fn vertex_uvs(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        self.vertices.iter().map(|v| v.uv)
    }

    pub fn posed_positions(&self, frame: usize) -> Result<Vec<[f32; 3]>, String> {
        let skin = self.skin(frame)?;
        Ok(self
            .vertices
            .iter()
            .map(|v| super::point(v, &skin))
            .collect())
    }

    pub(super) fn skin(&self, frame: usize) -> Result<Vec<Mat4>, String> {
        let pose = self.frames.get(frame).ok_or("IQM frame out of range")?;
        let mut world: Vec<Mat4> = Vec::with_capacity(pose.len());
        for (j, t) in self.joints.iter().zip(pose) {
            let local = t.matrix()?;
            world.push(j.parent.map_or(local, |p| world[p].mul(&local)));
        }
        Ok(world
            .iter()
            .zip(&self.inverse_bind)
            .map(|(w, b)| w.mul(b))
            .collect())
    }
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err("truncated IQM section".into());
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn size(&mut self) -> Result<usize, String> {
        Ok(self.u32()? as usize)
    }
    fn float(&mut self) -> Result<f32, String> {
        let x = f32::from_bits(self.u32()?);
        if !x.is_finite() {
            return Err("non-finite IQM float".into());
        }
        Ok(x)
    }
    fn floats<const N: usize>(&mut self) -> Result<[f32; N], String> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.float()?;
        }
        Ok(out)
    }
}

fn section(bytes: &[u8], offset: usize, count: usize, stride: usize) -> Result<Cursor<'_>, String> {
    let end = count
        .checked_mul(stride)
        .and_then(|n| offset.checked_add(n))
        .ok_or("IQM section size overflow")?;
    if offset < HEADER || offset % 4 != 0 {
        return Err("invalid IQM section alignment or missing section".into());
    }
    bytes
        .get(offset..end)
        .map(Cursor)
        .ok_or_else(|| "IQM section outside file".into())
}

/// Read back the IQM v2 subset emitted by Armature and validate the engine-facing layout.
/// This reader is intended for export audits; it expects the writer's five vertex formats.
pub fn read_iqm(bytes: &[u8]) -> Result<IqmReadback, String> {
    let mut h = Cursor(bytes);
    if h.take(16)? != MAGIC || h.u32()? != 2 || h.size()? != bytes.len() {
        return Err("invalid IQM v2 magic, version or file size".into());
    }
    let [flags, ntxt, otxt, nm, om, nva, nv, ova, ntri, otri, adjacency, nj, oj, np, op, na, oa, nf, nch, of, ob, nc, oc, ne, oe] = {
        let mut header = [0; 25];
        for x in &mut header {
            *x = h.size()?;
        }
        header
    };
    if [flags, adjacency, nc, oc, ne, oe] != [0; 6]
        || nj == 0
        || np != nj
        || nf == 0
        || na == 0
        || nm == 0
        || nv == 0
        || ntri == 0
        || nva != ARRAYS.len()
        || nch > nj.saturating_mul(10)
    {
        return Err("inconsistent or unsupported IQM section counts".into());
    }
    // Constant-channel frames may consume no bytes. Bound allocations independently.
    if nf.saturating_mul(nj) > super::MAX_POSES {
        return Err("IQM read-back pose budget exceeded".into());
    }
    let text = section(bytes, otxt, ntxt, 1)?.0;
    if text.first() != Some(&0) || text.last() != Some(&0) {
        return Err("malformed IQM text table".into());
    }
    let name = |at: usize| -> Result<String, String> {
        let tail = text.get(at..).ok_or("IQM name offset outside text table")?;
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or("unterminated IQM name")?;
        if end == 0 {
            return Err("empty IQM name".into());
        }
        String::from_utf8(tail[..end].to_vec()).map_err(|e| e.to_string())
    };

    let mut mesh = section(bytes, om, nm, 24)?;
    let mut tri = section(bytes, otri, ntri, 12)?;
    let mut skins = Vec::with_capacity(nm);
    let mut vertex_end = 0usize;
    let mut triangle_end = 0usize;
    for _ in 0..nm {
        name(mesh.size()?)?;
        skins.push(name(mesh.size()?)?);
        let fv = mesh.size()?;
        let vc = mesh.size()?;
        let ft = mesh.size()?;
        let tc = mesh.size()?;
        if fv != vertex_end
            || ft != triangle_end
            || vc == 0
            || tc == 0
            || vc > nv - vertex_end
            || tc > ntri - triangle_end
        {
            return Err("invalid IQM mesh ranges".into());
        }
        vertex_end += vc;
        triangle_end += tc;
        for _ in 0..tc {
            for _ in 0..3 {
                let index = tri.size()?;
                if !(fv..vertex_end).contains(&index) {
                    return Err("IQM triangle lies outside its mesh's vertex range".into());
                }
            }
        }
    }
    if vertex_end != nv || triangle_end != ntri {
        return Err("IQM mesh ranges omit geometry".into());
    }

    let mut desc = section(bytes, ova, nva, 20)?;
    let mut arrays = Vec::with_capacity(nva);
    for (kind, format, arity) in ARRAYS {
        if [desc.u32()?, desc.u32()?, desc.u32()?, desc.u32()?] != [kind, 0, format, arity] {
            return Err("unsupported IQM vertex array descriptor".into());
        }
        let width = if format == super::UBYTE { 1 } else { 4 };
        arrays.push(section(bytes, desc.size()?, nv, arity as usize * width)?);
    }
    let mut vertices = Vec::with_capacity(nv);
    for _ in 0..nv {
        let pos = arrays[0].floats()?;
        let uv = arrays[1].floats()?;
        let normal = arrays[2].floats()?;
        let selectors: [u8; 4] = arrays[3].take(4)?.try_into().unwrap();
        let joints = selectors.map(u32::from);
        let weights: [u8; 4] = arrays[4].take(4)?.try_into().unwrap();
        if joints.iter().any(|&i| i as usize >= nj)
            || weights.iter().map(|&w| u16::from(w)).sum::<u16>() != 255
        {
            return Err("invalid IQM vertex joint selectors or weight sum".into());
        }
        vertices.push(Vertex {
            pos,
            normal,
            uv,
            joints,
            weights: weights.map(|w| f32::from(w) / 255.0),
        });
    }

    let mut joint_data = section(bytes, oj, nj, 48)?;
    let mut pose_data = section(bytes, op, np, 88)?;
    let mut joints = Vec::with_capacity(nj);
    let mut specs = Vec::with_capacity(np);
    for i in 0..nj {
        let name = name(joint_data.size()?)?;
        let raw = joint_data.u32()?;
        let parent = match raw {
            u32::MAX => None,
            p if (p as usize) < i => Some(p as usize),
            _ => return Err("IQM parent is not earlier than child".into()),
        };
        // Keep the stored rotation here. The shared bind calculation applies
        // the same normalization for writing bounds and for reading them back.
        let [x, y, z, qx, qy, qz, qw, sx, sy, sz] = joint_data.floats()?;
        let rest = Trs {
            t: [x, y, z],
            q: [qx, qy, qz, qw],
            s: [sx, sy, sz],
        };
        joints.push(Joint { name, parent, rest });
        if pose_data.u32()? != raw {
            return Err("IQM pose parent differs from bind parent".into());
        }
        let mask = pose_data.u32()?;
        if mask > 0x3ff {
            return Err("unknown bits in IQM pose channel mask".into());
        }
        specs.push((mask, pose_data.floats::<10>()?, pose_data.floats::<10>()?));
    }
    if specs
        .iter()
        .map(|(mask, _, _)| mask.count_ones() as usize)
        .sum::<usize>()
        != nch
    {
        return Err("IQM channel mask popcounts differ from header".into());
    }

    let mut anim = section(bytes, oa, na, 20)?;
    let mut clips = Vec::with_capacity(na);
    let mut end = 0;
    for _ in 0..na {
        let name = name(anim.size()?)?;
        let first = anim.size()?;
        let count = anim.size()?;
        let fps = anim.float()?;
        let flags = anim.u32()?;
        if first != end || count == 0 || count > nf - end || fps <= 0.0 || flags > 1 {
            return Err("invalid IQM animation range, fps or flags".into());
        }
        end += count;
        clips.push(IqmAnimation {
            name,
            first,
            count,
            fps,
            looping: flags == 1,
        });
    }
    if end != nf {
        return Err("IQM animations omit frames".into());
    }

    let mut frame_data = section(bytes, of, nf, nch * 2)?;
    let mut bounds_data = section(bytes, ob, nf, 32)?;
    let mut frames: Vec<Vec<Trs>> = Vec::with_capacity(nf);
    let mut bounds = Vec::with_capacity(nf);
    for _ in 0..nf {
        let mut frame = Vec::with_capacity(nj);
        for (j, &(mask, offset, scale)) in specs.iter().enumerate() {
            let mut decoded = offset;
            for (k, value) in decoded.iter_mut().enumerate() {
                if mask & (1 << k) != 0 {
                    *value += f32::from(frame_data.u16()?) * scale[k];
                }
            }
            let t = Trs::from_channels(decoded)?;
            if decoded.iter().any(|x| !x.is_finite())
                || frames.last().is_some_and(|p| dot(p[j].q, t.q) < 0.0)
            {
                return Err("non-finite IQM frame or discontinuous quaternion track".into());
            }
            frame.push(t);
        }
        frames.push(frame);
        let b: [f32; 8] = bounds_data.floats()?;
        if (0..3).any(|i| b[i] > b[i + 3]) || b[6] < 0.0 || b[7] < b[6] {
            return Err("invalid IQM frame bounds".into());
        }
        bounds.push(b);
    }
    let inverse_bind = bind_inverses(&joints)?;
    Ok(IqmReadback {
        joints,
        inverse_bind,
        frames,
        vertices,
        clips,
        skins,
        bounds,
    })
}
