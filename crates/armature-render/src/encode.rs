//! Pure-Rust lossless PNG and raw conditioning-pass encoders/decoders.
//!
//! Separated from rasterization so pixel encoding never alters visibility,
//! depth, normal, silhouette, or material-ID buffers.

use crate::{CardinalView, RenderPass};
use armature_core::Scene;
use std::fs;
use std::path::Path;

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in bytes.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    (s2 << 16) | s1
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap), acc: 0, bits: 0 }
    }

    #[inline]
    fn put_lsb(&mut self, val: u32, count: u32) {
        self.acc |= u64::from(val) << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn put_huff(&mut self, code_msb: u32, count: u32) {
        let rev = code_msb.reverse_bits() >> (32 - count);
        self.put_lsb(rev, count);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
        }
        self.buf
    }
}

#[inline]
fn emit_fixed_lit_len(bw: &mut BitWriter, sym: usize) {
    match sym {
        0..=143 => bw.put_huff(0x30 + sym as u32, 8),
        144..=255 => bw.put_huff(0x190 + (sym as u32 - 144), 9),
        256..=279 => bw.put_huff(sym as u32 - 256, 7),
        280..=287 => bw.put_huff(0xC0 + (sym as u32 - 280), 8),
        _ => unreachable!(),
    }
}

#[inline]
fn encode_length(len: usize) -> (usize, u32, u32) {
    const BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    if len == 258 {
        return (285, 0, 0);
    }
    let mut idx = 0usize;
    for i in 0..28 {
        if len >= BASE[i] && len < BASE[i + 1] {
            idx = i;
            break;
        }
    }
    (257 + idx, EXTRA[idx], (len - BASE[idx]) as u32)
}

#[inline]
fn encode_distance(dist: usize) -> (u32, u32, u32) {
    const BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    let mut idx = 29usize;
    for i in 0..29 {
        if dist >= BASE[i] && dist < BASE[i + 1] {
            idx = i;
            break;
        }
    }
    (idx as u32, EXTRA[idx], (dist - BASE[idx]) as u32)
}

/// Deterministic RFC 1950 / RFC 1951 fixed-Huffman LZ77 compressor.
fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::with_capacity(data.len() / 4 + 64);
    // Zlib header: CMF = 0x78 (Deflate, 32K window), FLG = 0x9C (check bits valid).
    bw.put_lsb(0x78, 8);
    bw.put_lsb(0x9C, 8);
    // Final block (BFINAL = 1), Fixed Huffman (BTYPE = 01).
    bw.put_lsb(1, 1);
    bw.put_lsb(0b01, 2);

    const HASH_BITS: usize = 15;
    let mut head = vec![usize::MAX; 1 << HASH_BITS];
    let mut prev = vec![usize::MAX; 32768];
    let hash3 = |s: &[u8]| -> usize {
        (((usize::from(s[0]) << 10) ^ (usize::from(s[1]) << 5) ^ usize::from(s[2]))
            .wrapping_mul(0x9E37_79B1))
            & ((1 << HASH_BITS) - 1)
    };

    let mut pos = 0usize;
    while pos < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if pos + 3 <= data.len() {
            let h = hash3(&data[pos..pos + 3]);
            let mut cand = head[h];
            prev[pos & 32767] = cand;
            head[h] = pos;

            let max_len = (data.len() - pos).min(258);
            let mut steps = 0usize;
            while cand != usize::MAX && pos - cand <= 32768 && steps < 24 {
                if data[cand + best_len] == data[pos + best_len]
                    && data[cand..cand + 3] == data[pos..pos + 3]
                {
                    let mut l = 3usize;
                    while l < max_len && data[cand + l] == data[pos + l] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = pos - cand;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                let next = prev[cand & 32767];
                if next >= cand {
                    break;
                }
                cand = next;
                steps += 1;
            }
        }

        if best_len >= 4 {
            let (l_sym, l_eb, l_ev) = encode_length(best_len);
            emit_fixed_lit_len(&mut bw, l_sym);
            if l_eb > 0 {
                bw.put_lsb(l_ev, l_eb);
            }
            let (d_code, d_eb, d_ev) = encode_distance(best_dist);
            bw.put_huff(d_code, 5);
            if d_eb > 0 {
                bw.put_lsb(d_ev, d_eb);
            }
            for step in 1..best_len {
                let p = pos + step;
                if p + 3 <= data.len() {
                    let h = hash3(&data[p..p + 3]);
                    prev[p & 32767] = head[h];
                    head[h] = p;
                }
            }
            pos += best_len;
        } else {
            emit_fixed_lit_len(&mut bw, usize::from(data[pos]));
            pos += 1;
        }
    }

    emit_fixed_lit_len(&mut bw, 256); // End of block
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn append_chunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) -> Result<(), String> {
    let len = u32::try_from(payload.len()).map_err(|_| "PNG chunk too large")?;
    out.extend_from_slice(&len.to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&tag);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

fn encode_png_raw(
    width: u32,
    height: u32,
    color_type: u8,
    bpp: usize,
    raw_rows: &[u8],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PNG dimensions must be positive".into());
    }
    let stride = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(bpp))
        .ok_or("PNG row stride overflow")?;
    let expected = stride
        .checked_mul(usize::try_from(height).map_err(|_| "PNG height overflow")?)
        .ok_or("PNG buffer size overflow")?;
    if raw_rows.len() != expected {
        return Err("PNG input buffer length mismatch".into());
    }

    // Apply PNG Sub/Up adaptive filter per row (deterministic minimum sum-of-abs heuristic).
    let mut filtered = Vec::with_capacity(expected + height as usize);
    let mut sub_row = vec![0u8; stride];
    let mut up_row = vec![0u8; stride];
    for y in 0..height as usize {
        let row = &raw_rows[y * stride..(y + 1) * stride];
        let mut cost_none = 0usize;
        let mut cost_sub = 0usize;
        let mut cost_up = 0usize;
        for x in 0..stride {
            let cur = row[x];
            let left = if x >= bpp { row[x - bpp] } else { 0 };
            let above = if y > 0 { raw_rows[(y - 1) * stride + x] } else { 0 };
            let ds = cur.wrapping_sub(left);
            let du = cur.wrapping_sub(above);
            sub_row[x] = ds;
            up_row[x] = du;
            cost_none += usize::from((cur as i8).unsigned_abs());
            cost_sub += usize::from((ds as i8).unsigned_abs());
            cost_up += usize::from((du as i8).unsigned_abs());
        }
        if y > 0 && cost_up <= cost_sub && cost_up <= cost_none {
            filtered.push(2);
            filtered.extend_from_slice(&up_row);
        } else if cost_sub <= cost_none {
            filtered.push(1);
            filtered.extend_from_slice(&sub_row);
        } else {
            filtered.push(0);
            filtered.extend_from_slice(row);
        }
    }

    let idat = zlib_compress(&filtered);
    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth = 8
    ihdr[9] = color_type;
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace = none
    append_chunk(&mut out, *b"IHDR", &ihdr)?;
    append_chunk(&mut out, *b"IDAT", &idat)?;
    append_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

/// Encode an 8-bit single-channel grayscale PNG.
pub fn png_gray8(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, String> {
    encode_png_raw(width, height, 0, 1, pixels)
}

/// Encode an 8-bit 4-channel RGBA PNG.
pub fn png_rgba8(width: u32, height: u32, pixels: &[[u8; 4]]) -> Result<Vec<u8>, String> {
    let mut flat = Vec::with_capacity(pixels.len() * 4);
    for px in pixels {
        flat.extend_from_slice(px);
    }
    encode_png_raw(width, height, 6, 4, &flat)
}

/// Encode silhouette mask (`0` background, `255` foreground) as 8-bit grayscale PNG.
pub fn encode_silhouette_png(pass: &RenderPass) -> Result<Vec<u8>, String> {
    png_gray8(pass.width, pass.height, &pass.silhouette)
}

/// Encode world-space unit normals to RGBA8 PNG:
/// - Foreground (`silhouette != 0`): `RGB = round(clamp(0.5 * n + 0.5, 0, 1) * 255)`, `A = 255`.
/// - Background (`silhouette == 0`): `[0, 0, 0, 0]`.
pub fn encode_normals_png(pass: &RenderPass) -> Result<Vec<u8>, String> {
    let mut rgba = Vec::with_capacity(pass.normals.len());
    for (n, &mask) in pass.normals.iter().zip(pass.silhouette.iter()) {
        if mask == 0 {
            rgba.push([0, 0, 0, 0]);
        } else {
            let map = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba.push([map(n[0]), map(n[1]), map(n[2]), 255]);
        }
    }
    png_rgba8(pass.width, pass.height, &rgba)
}

/// Encode `u32` material IDs (`0` background, `index + 1` foreground) losslessly as RGBA8 PNG
/// using exact little-endian bytes `[b0, b1, b2, b3]` per pixel.
pub fn encode_material_id_png(pass: &RenderPass) -> Result<Vec<u8>, String> {
    let rgba: Vec<[u8; 4]> = pass.material_id.iter().map(|id| id.to_le_bytes()).collect();
    png_rgba8(pass.width, pass.height, &rgba)
}

/// Encode optional flat-shaded sRGB RGBA8 pass as PNG.
pub fn encode_flat_color_png(pass: &RenderPass) -> Result<Option<Vec<u8>>, String> {
    match &pass.flat_color {
        Some(buf) => Ok(Some(png_rgba8(pass.width, pass.height, buf)?)),
        None => Ok(None),
    }
}

/// Encode raw linear depth buffer in map units as little-endian IEEE-754 `f32` bytes
/// (`f32::INFINITY` for background; never normalized per view).
pub fn encode_depth_le_bytes(pass: &RenderPass) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pass.depth.len() * 4);
    for &d in &pass.depth {
        bytes.extend_from_slice(&d.to_le_bytes());
    }
    bytes
}

fn zlib_decompress_fixed_or_stored(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) << 8 | u16::from(flg)) % 31) != 0 || (flg & 0x20) != 0
    {
        return Err("invalid zlib header".into());
    }
    let stream = &data[2..data.len() - 4];
    let expected_adler = u32::from_be_bytes(data[data.len() - 4..].try_into().unwrap());

    struct BitReader<'a> {
        s: &'a [u8],
        byte_idx: usize,
        bit_idx: u8,
    }
    impl<'a> BitReader<'a> {
        fn bit(&mut self) -> Result<u32, String> {
            if self.byte_idx >= self.s.len() {
                return Err("unexpected EOF in DEFLATE stream".into());
            }
            let b = (self.s[self.byte_idx] >> self.bit_idx) & 1;
            self.bit_idx += 1;
            if self.bit_idx == 8 {
                self.bit_idx = 0;
                self.byte_idx += 1;
            }
            Ok(u32::from(b))
        }
        fn bits_lsb(&mut self, n: u32) -> Result<u32, String> {
            let mut v = 0u32;
            for i in 0..n {
                v |= self.bit()? << i;
            }
            Ok(v)
        }
        fn bits_msb(&mut self, n: u32) -> Result<u32, String> {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.bit()?;
            }
            Ok(v)
        }
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = BitReader { s: stream, byte_idx: 0, bit_idx: 0 };
    let mut out = Vec::new();
    loop {
        let bfinal = br.bits_lsb(1)?;
        let btype = br.bits_lsb(2)?;
        match btype {
            0 => {
                if br.bit_idx != 0 {
                    br.bit_idx = 0;
                    br.byte_idx += 1;
                }
                if br.byte_idx + 4 > br.s.len() {
                    return Err("truncated stored block".into());
                }
                let len = u16::from_le_bytes([br.s[br.byte_idx], br.s[br.byte_idx + 1]]) as usize;
                let nlen = u16::from_le_bytes([br.s[br.byte_idx + 2], br.s[br.byte_idx + 3]]);
                if (len as u16) != !nlen || br.byte_idx + 4 + len > br.s.len() {
                    return Err("invalid stored block length".into());
                }
                out.extend_from_slice(&br.s[br.byte_idx + 4..br.byte_idx + 4 + len]);
                br.byte_idx += 4 + len;
            }
            1 => loop {
                let c7 = br.bits_msb(7)?;
                let sym = if c7 <= 0b001_0111 {
                    256 + c7 as usize
                } else {
                    let c8 = (c7 << 1) | br.bit()?;
                    if (0x30..=0xBF).contains(&c8) {
                        (c8 - 0x30) as usize
                    } else if (0xC0..=0xC7).contains(&c8) {
                        280 + (c8 - 0xC0) as usize
                    } else {
                        let c9 = (c8 << 1) | br.bit()?;
                        144 + (c9 - 0x190) as usize
                    }
                };
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = sym - 257;
                    let length = LEN_BASE[li] + br.bits_lsb(LEN_EXTRA[li])? as usize;
                    let dc = br.bits_msb(5)? as usize;
                    if dc >= 30 {
                        return Err("invalid distance code".into());
                    }
                    let dist = DIST_BASE[dc] + br.bits_lsb(DIST_EXTRA[dc])? as usize;
                    if dist > out.len() {
                        return Err("LZ77 distance precedes start of output".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                } else {
                    return Err("reserved fixed Huffman symbol".into());
                }
            },
            _ => return Err("unsupported DEFLATE block type".into()),
        }
        if bfinal == 1 {
            break;
        }
    }
    if adler32(&out) != expected_adler {
        return Err("zlib Adler-32 checksum mismatch".into());
    }
    Ok(out)
}

/// Decode a lossless RGBA8 `material_id` PNG written by `encode_material_id_png` back into `(width, height, Vec<u32>)`.
pub fn decode_material_id_png(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u32>), String> {
    if png_bytes.len() < 33 || png_bytes[0..8] != PNG_SIG {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    let mut saw_iend = false;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        if pos + 12 + len > png_bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let tag = &png_bytes[pos + 4..pos + 8];
        let body = &png_bytes[pos + 8..pos + 8 + len];
        let expected_crc =
            u32::from_be_bytes(png_bytes[pos + 8 + len..pos + 12 + len].try_into().unwrap());
        if crc32(&png_bytes[pos + 4..pos + 8 + len]) != expected_crc {
            return Err("PNG chunk CRC mismatch".into());
        }
        match tag {
            b"IHDR" => {
                if len != 13 {
                    return Err("invalid IHDR length".into());
                }
                width = u32::from_be_bytes(body[0..4].try_into().unwrap());
                height = u32::from_be_bytes(body[4..8].try_into().unwrap());
                if body[8] != 8 || body[10] != 0 || body[11] != 0 || body[12] != 0 {
                    return Err("unsupported PNG bit depth or interlace".into());
                }
                color_type = body[9];
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos += 12 + len;
    }
    if !saw_iend || color_type != 6 || width == 0 || height == 0 {
        return Err("incomplete or non-RGBA8 PNG".into());
    }
    let decompressed = zlib_decompress_fixed_or_stored(&idat)?;
    let bpp = 4usize;
    let stride = width as usize * bpp;
    if decompressed.len() != (stride + 1) * height as usize {
        return Err("decompressed PNG scanline size mismatch".into());
    }
    let mut raw = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        let ftype = decompressed[y * (stride + 1)];
        let src = &decompressed[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let left = if x >= bpp { raw[y * stride + x - bpp] } else { 0 };
            let above = if y > 0 { raw[(y - 1) * stride + x] } else { 0 };
            let val = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(above),
                _ => return Err("unsupported PNG row filter".into()),
            };
            raw[y * stride + x] = val;
        }
    }
    let ids = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((width, height, ids))
}

fn fmt_v3(v: [f32; 3]) -> String {
    format!("[{:.8},{:.8},{:.8}]", v[0], v[1], v[2])
}

/// Serialize complete JSON metadata for a single view or six-view conditioning bundle,
/// preserving exact camera parameters and equations needed to reproject texture candidates.
pub fn conditioning_manifest_json(
    scene: &Scene,
    views: &[(String, &RenderPass)],
) -> String {
    let materials_json: Vec<String> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let [r, g, b, a] = m.base_color;
            format!(
                concat!(
                    r#"{{"id":{},"index":{},"name":"{}","#,
                    r#""base_color_linear":[{:.6},{:.6},{:.6},{:.6}],"#,
                    r#""metallic":{:.6},"roughness":{:.6}}}"#
                ),
                idx + 1,
                idx,
                m.name,
                r,
                g,
                b,
                a,
                m.metallic,
                m.roughness
            )
        })
        .collect();

    let views_json: Vec<String> = views
        .iter()
        .map(|(name, pass)| {
            let cam = &pass.camera;
            let sensor = cam.sensor_origin();
            let mut min_d = f32::INFINITY;
            let mut max_d = f32::NEG_INFINITY;
            for (&d, &m) in pass.depth.iter().zip(pass.silhouette.iter()) {
                if m != 0 && d.is_finite() {
                    min_d = min_d.min(d);
                    max_d = max_d.max(d);
                }
            }
            let depth_stats = if min_d.is_finite() {
                format!(r#""foreground_depth_min":{:.8},"foreground_depth_max":{:.8}"#, min_d, max_d)
            } else {
                r#""foreground_depth_min":null,"foreground_depth_max":null"#.into()
            };
            let flat_file = if pass.flat_color.is_some() {
                format!(r#""{name}_flat_color.png""#)
            } else {
                "null".into()
            };
            format!(
                concat!(
                    r#"{{"view":"{name}","width":{},"height":{},"#,
                    r#""pixel_size":{:.8},"center":{},"sensor_origin":{},"#,
                    r#""right":{},"up":{},"toward_camera":{},"up_hint":{},"#,
                    r#""sensor_distance":{:.8},"near":{:.8},"far":{:.8},"#,
                    r#""covered_pixels":{},"visible_triangles":{},{},"#,
                    r#""files":{{"depth_f32_le":"{name}_depth.f32","normals_png":"{name}_normal_world.png","#,
                    r#""material_id_png":"{name}_material_id.png","silhouette_png":"{name}_silhouette.png","#,
                    r#""flat_color_png":{flat_file}}}}}"#
                ),
                pass.width,
                pass.height,
                cam.pixel_size,
                fmt_v3(cam.center),
                fmt_v3(sensor),
                fmt_v3(cam.right),
                fmt_v3(cam.up),
                fmt_v3(cam.toward_camera),
                fmt_v3(cam.up_hint),
                cam.sensor_distance,
                cam.near,
                cam.far,
                pass.covered_pixels,
                pass.visible_triangles,
                depth_stats,
                name = name,
                flat_file = flat_file,
            )
        })
        .collect();

    format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.conditioning.v0.1","#, "\n",
            r#"  "world_contract": {{"#,
            r#""handedness": "right_handed", "axes": "X_forward_Y_left_Z_up", "#,
            r#""units": "map_units", "null_run_units_per_meter": 32.0, "#,
            r#""glb_export_transform": "[x, z, -y]""#,
            "}},\n",
            r#"  "image_convention": {{"#,
            r#""origin": "top_left", "x_axis": "right (+px)", "y_axis": "down (+py, y decreases up)", "#,
            r#""sample_location": "pixel_center (px + 0.5, py + 0.5)""#,
            "}},\n",
            r#"  "reprojection": {{"#,
            r#""u_offset": "((px + 0.5) - 0.5 * width) * pixel_size","#,
            r#""v_offset": "(0.5 * height - (py + 0.5)) * pixel_size","#,
            r#""world_point_from_pixel_depth": "sensor_origin + u_offset * right + v_offset * up - depth * toward_camera","#,
            r#""depth_from_world_point": "dot(sensor_origin - world_point, toward_camera)""#,
            "}},\n",
            r#"  "encodings": {{"#,
            r#""depth_f32_le": "raw little-endian IEEE-754 f32 in map units; origin = sensor_origin, positive along -toward_camera; background = +Infinity (separate silhouette mask); unnormalized","#,
            r#""normals_png": "RGBA8 world-space flat geometric unit normal: RGB = round(clamp(0.5 * n + 0.5, 0.0, 1.0) * 255.0), A = 255 foreground; [0,0,0,0] background","#,
            r#""material_id_png": "RGBA8 lossless little-endian u32 bytes [b0,b1,b2,b3]: 0 = background, material_index + 1 = foreground","#,
            r#""silhouette_png": "Gray8: 0 = background, 255 = foreground","#,
            r#""flat_color_png": "RGBA8 sRGB flat-shaded preview from linear base_color""#,
            "}},\n",
            r#"  "materials": ["#, "{}" , "],\n",
            r#"  "views": ["#, "{}" , "]\n",
            "}}\n"
        ),
        materials_json.join(","),
        views_json.join(",\n    ")
    )
}

/// Write all conditioning files for a six-camera render set plus `conditioning_manifest.json`.
pub fn write_six_view_conditioning_set(
    out_dir: &Path,
    scene: &Scene,
    views: &[(CardinalView, RenderPass)],
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut manifest_entries = Vec::with_capacity(views.len());
    for (cv, pass) in views {
        let slug = cv.slug();
        fs::write(out_dir.join(format!("{slug}_depth.f32")), encode_depth_le_bytes(pass))
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_normal_world.png")), encode_normals_png(pass)?)
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_material_id.png")), encode_material_id_png(pass)?)
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_silhouette.png")), encode_silhouette_png(pass)?)
            .map_err(|e| e.to_string())?;
        if let Some(flat_png) = encode_flat_color_png(pass)? {
            fs::write(out_dir.join(format!("{slug}_flat_color.png")), flat_png)
                .map_err(|e| e.to_string())?;
        }
        manifest_entries.push((slug.to_string(), pass));
    }
    let manifest = conditioning_manifest_json(scene, &manifest_entries);
    fs::write(out_dir.join("conditioning_manifest.json"), manifest).map_err(|e| e.to_string())?;
    Ok(())
}

/// Stream six cardinal views one camera at a time to `out_dir`, keeping only a single
/// `RenderPass` allocated in memory at once while writing the full `conditioning_manifest.json`.
pub fn render_and_write_six_views_streaming(
    out_dir: &Path,
    scene: &Scene,
    cfg: & crate::FramingConfig,
    options: crate::RenderOptions,
    limits: crate::RenderLimits,
) -> Result<[(CardinalView, usize, usize); 6], String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut cfg_aligned = *cfg;
    cfg_aligned.include_shader_proxies = options.include_shader_proxies;
    let cams = crate::six_view_cameras(scene, &cfg_aligned, limits)?;

    let materials_json: Vec<String> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let [r, g, b, a] = m.base_color;
            format!(
                concat!(
                    r#"{{"id":{},"index":{},"name":"{}","#,
                    r#""base_color_linear":[{:.6},{:.6},{:.6},{:.6}],"#,
                    r#""metallic":{:.6},"roughness":{:.6}}}"#
                ),
                idx + 1,
                idx,
                m.name,
                r,
                g,
                b,
                a,
                m.metallic,
                m.roughness
            )
        })
        .collect();

    let mut views_json = Vec::with_capacity(6);
    let mut stats = [(CardinalView::Front, 0usize, 0usize); 6];

    for (idx, (cv, cam)) in cams.iter().enumerate() {
        let pass = crate::render_view(scene, cam, options, limits)?;
        let slug = cv.slug();
        fs::write(out_dir.join(format!("{slug}_depth.f32")), encode_depth_le_bytes(&pass))
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_normal_world.png")), encode_normals_png(&pass)?)
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_material_id.png")), encode_material_id_png(&pass)?)
            .map_err(|e| e.to_string())?;
        fs::write(out_dir.join(format!("{slug}_silhouette.png")), encode_silhouette_png(&pass)?)
            .map_err(|e| e.to_string())?;
        if let Some(flat_png) = encode_flat_color_png(&pass)? {
            fs::write(out_dir.join(format!("{slug}_flat_color.png")), flat_png)
                .map_err(|e| e.to_string())?;
        }

        let sensor = cam.sensor_origin();
        let mut min_d = f32::INFINITY;
        let mut max_d = f32::NEG_INFINITY;
        for (&d, &m) in pass.depth.iter().zip(pass.silhouette.iter()) {
            if m != 0 && d.is_finite() {
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
        }
        let depth_stats = if min_d.is_finite() {
            format!(r#""foreground_depth_min":{:.8},"foreground_depth_max":{:.8}"#, min_d, max_d)
        } else {
            r#""foreground_depth_min":null,"foreground_depth_max":null"#.into()
        };
        let flat_file = if pass.flat_color.is_some() {
            format!(r#""{slug}_flat_color.png""#)
        } else {
            "null".into()
        };
        views_json.push(format!(
            concat!(
                r#"{{"view":"{name}","width":{},"height":{},"#,
                r#""pixel_size":{:.8},"center":{},"sensor_origin":{},"#,
                r#""right":{},"up":{},"toward_camera":{},"up_hint":{},"#,
                r#""sensor_distance":{:.8},"near":{:.8},"far":{:.8},"#,
                r#""covered_pixels":{},"visible_triangles":{},{},"#,
                r#""files":{{"depth_f32_le":"{name}_depth.f32","normals_png":"{name}_normal_world.png","#,
                r#""material_id_png":"{name}_material_id.png","silhouette_png":"{name}_silhouette.png","#,
                r#""flat_color_png":{flat_file}}}}}"#
            ),
            pass.width,
            pass.height,
            cam.pixel_size,
            fmt_v3(cam.center),
            fmt_v3(sensor),
            fmt_v3(cam.right),
            fmt_v3(cam.up),
            fmt_v3(cam.toward_camera),
            fmt_v3(cam.up_hint),
            cam.sensor_distance,
            cam.near,
            cam.far,
            pass.covered_pixels,
            pass.visible_triangles,
            depth_stats,
            name = slug,
            flat_file = flat_file,
        ));
        stats[idx] = (*cv, pass.covered_pixels, pass.visible_triangles);
    }

    let manifest = format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.conditioning.v0.1","#, "\n",
            r#"  "world_contract": {{"#,
            r#""handedness": "right_handed", "axes": "X_forward_Y_left_Z_up", "#,
            r#""units": "map_units", "null_run_units_per_meter": 32.0, "#,
            r#""glb_export_transform": "[x, z, -y]""#,
            "}},\n",
            r#"  "image_convention": {{"#,
            r#""origin": "top_left", "x_axis": "right (+px)", "y_axis": "down (+py, y decreases up)", "#,
            r#""sample_location": "pixel_center (px + 0.5, py + 0.5)""#,
            "}},\n",
            r#"  "reprojection": {{"#,
            r#""u_offset": "((px + 0.5) - 0.5 * width) * pixel_size","#,
            r#""v_offset": "(0.5 * height - (py + 0.5)) * pixel_size","#,
            r#""world_point_from_pixel_depth": "sensor_origin + u_offset * right + v_offset * up - depth * toward_camera","#,
            r#""depth_from_world_point": "dot(sensor_origin - world_point, toward_camera)""#,
            "}},\n",
            r#"  "encodings": {{"#,
            r#""depth_f32_le": "raw little-endian IEEE-754 f32 in map units; origin = sensor_origin, positive along -toward_camera; background = +Infinity (separate silhouette mask); unnormalized","#,
            r#""normals_png": "RGBA8 world-space flat geometric unit normal: RGB = round(clamp(0.5 * n + 0.5, 0.0, 1.0) * 255.0), A = 255 foreground; [0,0,0,0] background","#,
            r#""material_id_png": "RGBA8 lossless little-endian u32 bytes [b0,b1,b2,b3]: 0 = background, material_index + 1 = foreground","#,
            r#""silhouette_png": "Gray8: 0 = background, 255 = foreground","#,
            r#""flat_color_png": "RGBA8 sRGB flat-shaded preview from linear base_color""#,
            "}},\n",
            r#"  "materials": ["#, "{}", "],\n",
            r#"  "views": ["#, "{}", "]\n",
            "}}\n"
        ),
        materials_json.join(","),
        views_json.join(",\n    ")
    );
    fs::write(out_dir.join("conditioning_manifest.json"), manifest).map_err(|e| e.to_string())?;
    Ok(stats)
}
