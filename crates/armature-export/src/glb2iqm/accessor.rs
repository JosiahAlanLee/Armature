use super::{array, field, integer, optional_integer, Json, MAX_ELEMENTS};

pub(super) struct Glb<'a> {
    pub json: Json,
    pub bin: &'a [u8],
}

fn u32_at(data: &[u8], off: usize) -> Result<u32, String> {
    let bytes = data
        .get(off..off + 4)
        .ok_or("truncated GLB header or chunk")?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

impl<'a> Glb<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.get(..4) != Some(b"glTF")
            || u32_at(bytes, 4)? != 2
            || u32_at(bytes, 8)? as usize != bytes.len()
        {
            return Err("expected a complete GLB v2 container".into());
        }
        let mut chunks = bytes.get(12..).ok_or("missing GLB chunks")?;
        let mut json = None;
        let mut bin = None;
        while !chunks.is_empty() {
            let length = u32_at(chunks, 0)? as usize;
            let kind = u32_at(chunks, 4)?;
            if length % 4 != 0 || length > chunks.len() - 8 {
                return Err("invalid GLB chunk length".into());
            }
            let (chunk, next) = chunks[8..].split_at(length);
            if json.is_none() && kind != 0x4e4f_534a {
                return Err("GLB JSON must be the first chunk".into());
            }
            match kind {
                0x4e4f_534a if json.is_none() => {
                    json = Some(armature_surface::json::parse_json_bounded(
                        std::str::from_utf8(chunk).map_err(|_| "GLB JSON is not UTF-8")?,
                    )?);
                }
                0x004e_4942 if bin.is_none() => bin = Some(chunk),
                0x4e4f_534a | 0x004e_4942 => return Err("duplicate GLB JSON or BIN chunk".into()),
                _ => {}
            }
            chunks = next;
        }
        let json = json.ok_or("missing GLB JSON chunk")?;
        if field(&json, "asset")?.req_str("version")? != "2.0" {
            return Err("expected glTF asset version 2.0".into());
        }
        if !array(&json, "extensionsRequired")?.is_empty() {
            return Err("GLB requires unsupported glTF extensions".into());
        }
        let buffers = array(&json, "buffers")?;
        if buffers.len() != 1 || buffers[0].as_obj()?.contains_key("uri") {
            return Err("GLB converter requires a single embedded BIN buffer".into());
        }
        let bin = bin.ok_or("missing GLB BIN chunk")?;
        let len = integer(&buffers[0], "byteLength")?;
        if len > bin.len() || bin.len() - len > 3 {
            return Err("GLB BIN length differs from buffer declaration".into());
        }
        Ok(Self {
            json,
            bin: &bin[..len],
        })
    }

    fn view(&self, index: usize) -> Result<(&[u8], Option<usize>), String> {
        let views = array(&self.json, "bufferViews")?;
        let view = views.get(index).ok_or("bufferView index out of range")?;
        if integer(view, "buffer")? != 0 {
            return Err("GLB bufferView references a non-embedded buffer".into());
        }
        let offset = optional_integer(view, "byteOffset")?.unwrap_or(0);
        let len = integer(view, "byteLength")?;
        let bytes = self
            .bin
            .get(offset..)
            .and_then(|b| b.get(..len))
            .ok_or("bufferView lies outside BIN")?;
        Ok((bytes, optional_integer(view, "byteStride")?))
    }

    pub fn accessor<const N: usize>(
        &self,
        index: usize,
        shape: &str,
    ) -> Result<Accessor<N>, String> {
        let accessors = array(&self.json, "accessors")?;
        let a = accessors.get(index).ok_or("accessor index out of range")?;
        if a.req_str("type")? != shape {
            return Err(format!("accessor {index} expected {shape}"));
        }
        let kind = integer(a, "componentType")?;
        let width = component_width(kind)?;
        if shape == "MAT4" && kind != 5126 {
            return Err("non-float inverse bind matrix accessor".into());
        }
        let count = integer(a, "count")?;
        if count == 0 || count.saturating_mul(N) > MAX_ELEMENTS {
            return Err(format!(
                "accessor {index} count exceeds GLB conversion budget or is zero"
            ));
        }
        let normalized = a
            .as_obj()?
            .get("normalized")
            .map(Json::as_bool)
            .transpose()?
            .unwrap_or(false);
        if normalized && matches!(kind, 5125 | 5126) {
            return Err("invalid normalized accessor type".into());
        }
        let mut raw = vec![[0; N]; count];
        if let Some(v) = optional_integer(a, "bufferView")? {
            let (view, stride) = self.view(v)?;
            let start = optional_integer(a, "byteOffset")?.unwrap_or(0);
            let stride = stride.unwrap_or(N * width);
            decode(view, start, stride, width, &mut raw)?;
        }
        if let Some(sparse) = a.as_obj()?.get("sparse") {
            let n = integer(sparse, "count")?;
            if n == 0 || n > count {
                return Err("invalid sparse accessor count".into());
            }
            let indices = field(sparse, "indices")?;
            let values = field(sparse, "values")?;
            let (ib, is) = self.view(integer(indices, "bufferView")?)?;
            let (vb, vs) = self.view(integer(values, "bufferView")?)?;
            let ik = integer(indices, "componentType")?;
            if is.is_some() || vs.is_some() || !matches!(ik, 5121 | 5123 | 5125) {
                return Err("invalid sparse accessor index format or stride".into());
            }
            let iw = component_width(ik)?;
            let mut ids = vec![[0]; n];
            let mut data = vec![[0; N]; n];
            decode(
                ib,
                optional_integer(indices, "byteOffset")?.unwrap_or(0),
                iw,
                iw,
                &mut ids,
            )?;
            decode(
                vb,
                optional_integer(values, "byteOffset")?.unwrap_or(0),
                N * width,
                width,
                &mut data,
            )?;
            let mut prev = None;
            for ([i], row) in ids.into_iter().zip(data) {
                if prev.is_some_and(|p| p >= i) {
                    return Err("sparse indices must increase".into());
                }
                *raw.get_mut(i as usize).ok_or("sparse index out of range")? = row;
                prev = Some(i);
            }
        }
        Ok(Accessor {
            raw,
            kind,
            normalized,
        })
    }
}

pub(super) struct Accessor<const N: usize> {
    raw: Vec<[u32; N]>,
    pub kind: usize,
    pub normalized: bool,
}

impl<const N: usize> Accessor<N> {
    pub fn floats(self) -> Result<Vec<[f32; N]>, String> {
        let scale = if self.normalized {
            match self.kind {
                5120 => 127.0,
                5121 => 255.0,
                5122 => 32767.0,
                5123 => 65535.0,
                _ => unreachable!(),
            }
        } else {
            1.0
        };
        let values: Vec<_> = self
            .raw
            .into_iter()
            .map(|row| {
                row.map(|x| {
                    let v = match self.kind {
                        5120 => (x as i8) as f32,
                        5122 => (x as i16) as f32,
                        5126 => f32::from_bits(x),
                        _ => x as f32,
                    } / scale;
                    if self.normalized {
                        v.max(-1.0)
                    } else {
                        v
                    }
                })
            })
            .collect();
        if values.iter().flatten().any(|v| !v.is_finite()) {
            return Err("non-finite GLB accessor data".into());
        }
        Ok(values)
    }

    pub fn unsigned(self, allowed: &[usize]) -> Result<Vec<[u32; N]>, String> {
        if self.normalized || !allowed.contains(&self.kind) {
            return Err("invalid unsigned GLB accessor type".into());
        }
        Ok(self.raw)
    }
}

fn component_width(kind: usize) -> Result<usize, String> {
    match kind {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err("unsupported GLB accessor component type".into()),
    }
}

fn decode<const N: usize>(
    data: &[u8],
    start: usize,
    stride: usize,
    width: usize,
    dst: &mut [[u32; N]],
) -> Result<(), String> {
    let item = N * width;
    if stride < item || stride % width != 0 || start % width != 0 {
        return Err("invalid GLB accessor stride or alignment".into());
    }
    let size = (dst.len() - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(item))
        .ok_or("accessor size overflow")?;
    let data = data
        .get(start..)
        .and_then(|b| b.get(..size))
        .ok_or("GLB accessor lies outside bufferView")?;
    for (row, src) in dst.iter_mut().zip(data.chunks(stride)) {
        for (v, cell) in row.iter_mut().zip(src[..item].chunks_exact(width)) {
            let mut word = [0; 4];
            word[..width].copy_from_slice(cell);
            *v = u32::from_le_bytes(word);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_accessor_overrides_interleaved_values() {
        let mut bin: Vec<u8> = [1.0f32, 2.0, 3.0, 99.0, 4.0, 5.0, 6.0, 99.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        bin.extend([1, 0, 0, 0]);
        bin.extend([7.0f32, 8.0, 9.0].into_iter().flat_map(f32::to_le_bytes));
        let json = armature_surface::json::parse_json_bounded(r#"{
            "bufferViews":[
                {"buffer":0,"byteLength":32,"byteStride":16},
                {"buffer":0,"byteOffset":32,"byteLength":1},
                {"buffer":0,"byteOffset":36,"byteLength":12}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":2,"type":"VEC3",
                 "sparse":{"count":1,"indices":{"bufferView":1,"componentType":5121},"values":{"bufferView":2}}}
            ]
        }"#).unwrap();
        let glb = Glb { json, bin: &bin };
        assert_eq!(
            glb.accessor::<3>(0, "VEC3").unwrap().floats().unwrap(),
            [[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]]
        );
        let truncated = Glb {
            json: glb.json,
            bin: &bin[..bin.len() - 1],
        };
        assert!(truncated.accessor::<3>(0, "VEC3").is_err());
    }
}
