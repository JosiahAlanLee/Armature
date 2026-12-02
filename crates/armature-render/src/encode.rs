//! Pure-Rust lossless PNG (`Gray8`, `Gray16`, `RGB8`, `RGBA8`), bounded PNG/DEFLATE
//! verification decoder, diffusion conditioning pass encoders, consolidated manifest
//! serializer, and atomic directory staging.

use crate::{
    estimate_working_set_bytes, render_view, resolve_material_mask_ids, six_view_cameras, Camera,
    CardinalView, ConditioningOptions, DepthPngRangeMode, FramingConfig, RenderLimits, RenderPass,
};
use armature_core::{dot, Role, Scene};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Reserved opaque RGB8 background color for `<view>_material_palette.png` (`material_id == 0`).
pub const PALETTE_BG_RGB: [u8; 3] = [16, 18, 22];
/// Reserved opaque RGB8 flat-+Z background color for `<view>_normal_camera.png` (`silhouette == 0`).
pub const CAMERA_NORMAL_BG_RGB: [u8; 3] = [128, 128, 255];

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
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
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

/// Deterministic RFC 1950 / RFC 1951 fixed-Huffman LZ77 compressor (`256 KiB` hash scratch).
fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::with_capacity(data.len() / 4 + 64);
    bw.put_lsb(0x78, 8);
    bw.put_lsb(0x9C, 8);
    bw.put_lsb(1, 1);
    bw.put_lsb(0b01, 2);

    const HASH_BITS: usize = 15;
    let mut head = vec![u32::MAX; 1 << HASH_BITS];
    let mut prev = vec![u32::MAX; 32768];
    let hash3 = |s: &[u8]| -> usize {
        (((usize::from(s[0]) << 10) ^ (usize::from(s[1]) << 5) ^ usize::from(s[2]))
            .wrapping_mul(0x9E37_79B1))
            & ((1 << HASH_BITS) - 1)
    };

    let mut pos = 0usize;
    while pos < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if pos + 3 <= data.len() && pos < u32::MAX as usize {
            let h = hash3(&data[pos..pos + 3]);
            let mut cand = head[h];
            prev[pos & 32767] = cand;
            head[h] = pos as u32;

            let max_len = (data.len() - pos).min(258);
            let mut steps = 0usize;
            while cand != u32::MAX && pos - (cand as usize) <= 32768 && steps < 24 {
                let c = cand as usize;
                if data[c + best_len] == data[pos + best_len]
                    && data[c..c + 3] == data[pos..pos + 3]
                {
                    let mut l = 3usize;
                    while l < max_len && data[c + l] == data[pos + l] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = pos - c;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                let next = prev[c & 32767];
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
                if p + 3 <= data.len() && p < u32::MAX as usize {
                    let h = hash3(&data[p..p + 3]);
                    prev[p & 32767] = head[h];
                    head[h] = p as u32;
                }
            }
            pos += best_len;
        } else {
            emit_fixed_lit_len(&mut bw, usize::from(data[pos]));
            pos += 1;
        }
    }

    emit_fixed_lit_len(&mut bw, 256);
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

/// Stream-filter rows via `fill_row(y, &mut cur_row)` without requiring a full-image contiguous intermediate copy.
fn encode_png_streaming_rows(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    bpp: usize,
    mut fill_row: impl FnMut(usize, &mut [u8]),
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PNG dimensions must be positive".into());
    }
    let w = usize::try_from(width).map_err(|_| "PNG width overflow")?;
    let h = usize::try_from(height).map_err(|_| "PNG height overflow")?;
    let stride = w.checked_mul(bpp).ok_or("PNG row stride overflow")?;
    let raw_bytes = stride.checked_mul(h).ok_or("PNG buffer size overflow")?;
    let filtered_cap = raw_bytes
        .checked_add(h)
        .ok_or("PNG filtered size overflow")?;

    let mut filtered = Vec::with_capacity(filtered_cap);
    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    let mut sub_row = vec![0u8; stride];
    let mut up_row = vec![0u8; stride];

    for y in 0..h {
        fill_row(y, &mut cur_row);
        let mut cost_none = 0usize;
        let mut cost_sub = 0usize;
        let mut cost_up = 0usize;
        for x in 0..stride {
            let cur = cur_row[x];
            let left = if x >= bpp { cur_row[x - bpp] } else { 0 };
            let above = if y > 0 { prev_row[x] } else { 0 };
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
            filtered.extend_from_slice(&cur_row);
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    let idat = zlib_compress(&filtered);
    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    append_chunk(&mut out, *b"IHDR", &ihdr)?;
    append_chunk(&mut out, *b"IDAT", &idat)?;
    append_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

/// Encode an 8-bit single-channel grayscale PNG (`color_type = 0, bit_depth = 8`).
pub fn png_gray8(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or("Gray8 pixel count overflow")?;
    if pixels.len() != expected {
        return Err("Gray8 input buffer length mismatch".into());
    }
    let w = width as usize;
    encode_png_streaming_rows(width, height, 8, 0, 1, |y, row| {
        row.copy_from_slice(&pixels[y * w..(y + 1) * w]);
    })
}

/// Encode a 16-bit single-channel grayscale PNG (`color_type = 0, bit_depth = 16`, big-endian network order).
pub fn png_gray16(width: u32, height: u32, pixels: &[u16]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or("Gray16 pixel count overflow")?;
    if pixels.len() != expected {
        return Err("Gray16 input buffer length mismatch".into());
    }
    let w = width as usize;
    encode_png_streaming_rows(width, height, 16, 0, 2, |y, row| {
        for (x, &sample) in pixels[y * w..(y + 1) * w].iter().enumerate() {
            let be = sample.to_be_bytes();
            row[x * 2] = be[0];
            row[x * 2 + 1] = be[1];
        }
    })
}

/// Encode an 8-bit 3-channel opaque RGB PNG (`color_type = 2, bit_depth = 8`).
pub fn png_rgb8(width: u32, height: u32, pixels: &[[u8; 3]]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or("RGB8 pixel count overflow")?;
    if pixels.len() != expected {
        return Err("RGB8 input buffer length mismatch".into());
    }
    let w = width as usize;
    encode_png_streaming_rows(width, height, 8, 2, 3, |y, row| {
        for (x, px) in pixels[y * w..(y + 1) * w].iter().enumerate() {
            row[x * 3..x * 3 + 3].copy_from_slice(px);
        }
    })
}

/// Encode an 8-bit 4-channel RGBA PNG (`color_type = 6, bit_depth = 8`).
pub fn png_rgba8(width: u32, height: u32, pixels: &[[u8; 4]]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or("RGBA8 pixel count overflow")?;
    if pixels.len() != expected {
        return Err("RGBA8 input buffer length mismatch".into());
    }
    let w = width as usize;
    encode_png_streaming_rows(width, height, 8, 6, 4, |y, row| {
        for (x, px) in pixels[y * w..(y + 1) * w].iter().enumerate() {
            row[x * 4..x * 4 + 4].copy_from_slice(px);
        }
    })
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

/// Encode opaque camera-space unit normals (`R = +right`, `G = +up`, `B = +toward_camera`) as RGB8 PNG,
/// with neutral flat-+Z `[128, 128, 255]` on background pixels (`silhouette == 0`).
pub fn encode_camera_normals_png(pass: &RenderPass) -> Result<Vec<u8>, String> {
    let cam = &pass.camera;
    let mut rgb = Vec::with_capacity(pass.normals.len());
    for (&n, &mask) in pass.normals.iter().zip(pass.silhouette.iter()) {
        if mask == 0 {
            rgb.push(CAMERA_NORMAL_BG_RGB);
        } else {
            let nx = dot(n, cam.right);
            let ny = dot(n, cam.up);
            let nz = dot(n, cam.toward_camera);
            let map = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgb.push([map(nx), map(ny), map(nz)]);
        }
    }
    png_rgb8(pass.width, pass.height, &rgb)
}

/// Build a deterministic, collision-checked RGB8 palette for `1..=num_materials`
/// (`palette[0]` = `PALETTE_BG_RGB` for background `id == 0`, `palette[id]` for `1..=num_materials`).
pub fn build_material_palette(num_materials: usize) -> Result<Vec<[u8; 3]>, String> {
    const CURATED: [[u8; 3]; 16] = [
        [230, 159, 0],   // 1: warm amber
        [86, 180, 233],  // 2: sky cyan
        [0, 158, 115],   // 3: bluish green
        [213, 94, 0],    // 4: vermilion
        [204, 121, 167], // 5: reddish purple
        [240, 228, 66],  // 6: bright yellow
        [0, 114, 178],   // 7: deep cobalt blue
        [152, 223, 138], // 8: mint green
        [255, 152, 150], // 9: coral rose
        [197, 176, 213], // 10: lavender
        [196, 156, 148], // 11: warm taupe
        [23, 190, 207],  // 12: turquoise
        [188, 189, 34],  // 13: olive chartreuse
        [227, 119, 194], // 14: orchid
        [140, 86, 75],   // 15: sienna
        [255, 187, 120], // 16: apricot
    ];

    let total = num_materials
        .checked_add(1)
        .ok_or("material palette count overflow")?;
    let mut palette = Vec::with_capacity(total);
    let mut seen = BTreeSet::new();
    palette.push(PALETTE_BG_RGB);
    seen.insert(PALETTE_BG_RGB);

    for id in 1..=num_materials {
        let candidate = if id <= CURATED.len() {
            CURATED[id - 1]
        } else {
            // Deterministic golden-ratio HSV sequence with 3 saturation/value tiers; fall back to
            // a deterministic integer stride probe if a quantized RGB cell was already occupied.
            let mut attempt = 0u32;
            loop {
                let k = f64::from((id as u32 - 1).wrapping_add(attempt.wrapping_mul(4099)));
                // 3D plastic-constant quasi-random sequence spans full HSV volume deterministically.
                let h = ((k * 0.754_877_666_246_692_7).fract() * 6.0) as f32;
                let s = (0.42 + 0.53 * (k * 0.569_840_290_998_053_2).fract()) as f32;
                let v = (0.42 + 0.55 * (k * 0.430_159_709_001_946_8).fract()) as f32;
                let i = h.floor();
                let f = h - i;
                let p = v * (1.0 - s);
                let q = v * (1.0 - s * f);
                let t = v * (1.0 - s * (1.0 - f));
                let (r, g, b) = match (i as i32).rem_euclid(6) {
                    0 => (v, t, p),
                    1 => (q, v, p),
                    2 => (p, v, t),
                    3 => (p, q, v),
                    4 => (t, p, v),
                    _ => (v, p, q),
                };
                let rgb = [
                    (r * 255.0 + 0.5) as u8,
                    (g * 255.0 + 0.5) as u8,
                    (b * 255.0 + 0.5) as u8,
                ];
                if !seen.contains(&rgb) {
                    break rgb;
                }
                attempt = attempt
                    .checked_add(1)
                    .ok_or("palette collision search exhausted")?;
                if attempt > 16384 {
                    return Err(format!(
                        "unable to assign unique RGB8 palette entry for ID {id}"
                    ));
                }
            }
        };
        if !seen.insert(candidate) {
            return Err(format!("duplicate RGB8 material palette entry at ID {id}"));
        }
        palette.push(candidate);
    }
    Ok(palette)
}

/// Encode opaque RGB8 material palette preview (`palette[0]` background, `palette[id]` foreground).
pub fn encode_material_palette_png(
    pass: &RenderPass,
    palette: &[[u8; 3]],
) -> Result<Vec<u8>, String> {
    let mut rgb = Vec::with_capacity(pass.material_id.len());
    for &id in &pass.material_id {
        let entry = *palette
            .get(id as usize)
            .ok_or_else(|| format!("material_id {id} exceeds palette length {}", palette.len()))?;
        rgb.push(entry);
    }
    png_rgb8(pass.width, pass.height, &rgb)
}

/// Shared six-view linear depth quantization parameters for `<view>_depth_gray16.png`.
///
/// Convention:
/// - Background (`silhouette == 0`): `0` (`0x0000`).
/// - Foreground (`silhouette != 0`): `[1, 65535]`, **near is bright (`65535` at `min_depth`),
///   far is dark (`1` at `max_depth`)**, matching standard diffusion depth conditioning.
/// - Reconstruction for `q in 1..=65535`: `depth = offset + scale * (q as f32)`
///   where `scale = -span / 65534.0` and `offset = max_depth + span / 65534.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedDepthQuantization {
    pub mode: &'static str,
    pub min_depth: f32,
    pub max_depth: f32,
    pub scale: f32,
    pub offset: f32,
    pub max_quantization_error: f32,
}

impl SharedDepthQuantization {
    pub fn from_range(mode: &'static str, min_depth: f32, max_depth: f32) -> Result<Self, String> {
        if !min_depth.is_finite()
            || !max_depth.is_finite()
            || min_depth < 0.0
            || max_depth < min_depth
        {
            return Err("invalid shared depth range for Gray16 quantization".into());
        }
        let span = (max_depth - min_depth).max(1e-5);
        let adj_max = min_depth + span;
        let step = span / 65534.0;
        Ok(Self {
            mode,
            min_depth,
            max_depth: adj_max,
            scale: -step,
            offset: adj_max + step,
            max_quantization_error: 0.5 * step + adj_max * f32::EPSILON,
        })
    }

    #[inline]
    pub fn quantize_foreground(&self, depth: f32) -> u16 {
        let span = (self.max_depth - self.min_depth).max(1e-5);
        let t = ((self.max_depth - depth) / span).clamp(0.0, 1.0);
        1u16 + (t * 65534.0 + 0.5) as u16
    }

    #[inline]
    pub fn reconstruct_foreground(&self, q: u16) -> Option<f32> {
        if q == 0 {
            None
        } else {
            let span = (self.max_depth - self.min_depth).max(1e-5);
            Some(self.max_depth - (f32::from(q - 1) / 65534.0) * span)
        }
    }
}

/// Compute the shared six-view depth quantization range prior to streaming view generation.
pub fn compute_shared_depth_quantization(
    scene: &Scene,
    cams: &[(CardinalView, Camera)],
    include_shader_proxies: bool,
    mode: DepthPngRangeMode,
) -> Result<SharedDepthQuantization, String> {
    if cams.is_empty() {
        return Err("cannot compute shared depth quantization on empty camera set".into());
    }
    match mode {
        DepthPngRangeMode::ExplicitShared {
            min_depth,
            max_depth,
        } => {
            if max_depth <= min_depth {
                return Err("ExplicitShared depth range requires max_depth > min_depth".into());
            }
            SharedDepthQuantization::from_range("explicit_shared", min_depth, max_depth)
        }
        DepthPngRangeMode::SharedCameraClip => {
            let mut near_min = f32::INFINITY;
            let mut far_max = f32::NEG_INFINITY;
            for (_, cam) in cams {
                near_min = near_min.min(cam.near);
                far_max = far_max.max(cam.far);
            }
            SharedDepthQuantization::from_range("shared_camera_clip", near_min, far_max)
        }
        DepthPngRangeMode::SharedSceneBounds => {
            let mut d_min = f32::INFINITY;
            let mut d_max = f32::NEG_INFINITY;
            for (_, cam) in cams {
                for part in &scene.parts {
                    if part.role == Role::ShaderProxy && !include_shader_proxies {
                        continue;
                    }
                    for &p in &part.mesh.positions {
                        let d = cam.project_point(p)[2].clamp(cam.near, cam.far);
                        d_min = d_min.min(d);
                        d_max = d_max.max(d);
                    }
                }
            }
            if !d_min.is_finite() || !d_max.is_finite() {
                SharedDepthQuantization::from_range(
                    "shared_scene_bounds",
                    cams[0].1.near,
                    cams[0].1.far,
                )
            } else {
                SharedDepthQuantization::from_range("shared_scene_bounds", d_min, d_max)
            }
        }
    }
}

/// Encode shared-range lossless 16-bit grayscale depth PNG (`0` background, `1..=65535` foreground, near=bright).
pub fn encode_depth_gray16_png(
    pass: &RenderPass,
    quant: &SharedDepthQuantization,
) -> Result<Vec<u8>, String> {
    let mut gray16 = Vec::with_capacity(pass.depth.len());
    for (&d, &mask) in pass.depth.iter().zip(pass.silhouette.iter()) {
        if mask == 0 || !d.is_finite() {
            gray16.push(0u16);
        } else {
            gray16.push(quant.quantize_foreground(d));
        }
    }
    png_gray16(pass.width, pass.height, &gray16)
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

/// Bounds enforced by `decode_material_id_png_with_limits` against untrusted or malformed PNG/DEFLATE inputs.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    pub max_width: u32,
    pub max_height: u32,
    pub max_pixels: usize,
    pub max_compressed_bytes: usize,
    pub max_decompressed_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_width: 4096,
            max_height: 4096,
            max_pixels: 16_777_216,
            max_compressed_bytes: 64 * 1024 * 1024,
            max_decompressed_bytes: 68 * 1024 * 1024,
        }
    }
}

fn zlib_decompress_bounded(
    data: &[u8],
    expected_len: usize,
    max_decompressed_bytes: usize,
) -> Result<Vec<u8>, String> {
    if expected_len > max_decompressed_bytes {
        return Err("expected decompressed size exceeds DecodeLimits".into());
    }
    if data.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8
        || (cmf >> 4) > 7
        || ((u16::from(cmf) << 8 | u16::from(flg)) % 31) != 0
        || (flg & 0x20) != 0
    {
        return Err("invalid or dictionary-preset zlib header".into());
    }
    let stream = &data[2..data.len() - 4];
    let adler_slice: [u8; 4] = data[data.len() - 4..]
        .try_into()
        .map_err(|_| "missing zlib Adler-32 trailer")?;
    let expected_adler = u32::from_be_bytes(adler_slice);

    struct BitReader<'a> {
        s: &'a [u8],
        byte_idx: usize,
        bit_idx: u8,
    }
    impl<'a> BitReader<'a> {
        fn bit(&mut self) -> Result<u32, String> {
            let byte = *self
                .s
                .get(self.byte_idx)
                .ok_or("unexpected EOF in DEFLATE stream")?;
            let b = (byte >> self.bit_idx) & 1;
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

    let hard_cap = expected_len.min(max_decompressed_bytes);
    let mut br = BitReader {
        s: stream,
        byte_idx: 0,
        bit_idx: 0,
    };
    // Cap initial allocation to 64 KiB so forged headers never trigger large allocations before data arrives.
    let mut out = Vec::with_capacity(hard_cap.min(65_536));

    loop {
        let bfinal = br.bits_lsb(1)?;
        let btype = br.bits_lsb(2)?;
        match btype {
            0 => {
                if br.bit_idx != 0 {
                    br.bit_idx = 0;
                    br.byte_idx += 1;
                }
                let hdr =
                    br.s.get(br.byte_idx..br.byte_idx + 4)
                        .ok_or("truncated stored DEFLATE block header")?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("invalid stored DEFLATE block NLEN complement".into());
                }
                let end_in = br
                    .byte_idx
                    .checked_add(4)
                    .and_then(|p| p.checked_add(len))
                    .ok_or("stored block offset overflow")?;
                let payload =
                    br.s.get(br.byte_idx + 4..end_in)
                        .ok_or("truncated stored DEFLATE block payload")?;
                let new_len = out
                    .len()
                    .checked_add(len)
                    .ok_or("decompressed byte count overflow")?;
                if new_len > hard_cap {
                    return Err("DEFLATE stored block exceeds decompressed byte limit".into());
                }
                out.extend_from_slice(payload);
                br.byte_idx = end_in;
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
                        if c9 < 0x190 {
                            return Err("malformed fixed-Huffman code".into());
                        }
                        144 + (c9 - 0x190) as usize
                    }
                };
                if sym < 256 {
                    if out.len() >= hard_cap {
                        return Err("DEFLATE literal exceeds decompressed byte limit".into());
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = sym - 257;
                    let length = LEN_BASE[li] + br.bits_lsb(LEN_EXTRA[li])? as usize;
                    let dc = br.bits_msb(5)? as usize;
                    if dc >= 30 {
                        return Err("invalid DEFLATE distance code".into());
                    }
                    let dist = DIST_BASE[dc] + br.bits_lsb(DIST_EXTRA[dc])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("DEFLATE back-reference precedes start of output".into());
                    }
                    let new_len = out
                        .len()
                        .checked_add(length)
                        .ok_or("DEFLATE back-reference length overflow")?;
                    if new_len > hard_cap {
                        return Err(
                            "DEFLATE back-reference expansion exceeds decompressed byte limit"
                                .into(),
                        );
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                } else {
                    return Err("reserved fixed-Huffman symbol".into());
                }
            },
            _ => return Err("unsupported DEFLATE block type (only stored/fixed supported)".into()),
        }
        if bfinal == 1 {
            break;
        }
    }

    let consumed_bytes = br.byte_idx + usize::from(br.bit_idx != 0);
    if consumed_bytes != stream.len() {
        return Err("trailing unconsumed bytes in zlib DEFLATE stream".into());
    }
    if out.len() != expected_len {
        return Err("decompressed PNG scanline byte count does not match IHDR dimensions".into());
    }
    if adler32(&out) != expected_adler {
        return Err("zlib Adler-32 checksum mismatch".into());
    }
    Ok(out)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Decode a lossless RGBA8 `material_id` PNG written by `encode_material_id_png` using default `DecodeLimits`.
///
/// Supports the Armature non-interlaced RGBA8 stored/fixed-Huffman DEFLATE subset only; not a general PNG decoder.
pub fn decode_material_id_png(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u32>), String> {
    decode_material_id_png_with_limits(png_bytes, DecodeLimits::default())
}

/// Hardened bounded decoder for lossless RGBA8 `material_id` PNGs.
pub fn decode_material_id_png_with_limits(
    png_bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(u32, u32, Vec<u32>), String> {
    let (width, height, stride, decompressed) = read_png_scanlines(png_bytes, 6, limits)?;
    let bpp = 4usize;
    let hu = height as usize;
    let raw_len = stride.checked_mul(hu).ok_or("PNG raw output overflow")?;
    let mut raw = vec![0u8; raw_len];

    for y in 0..hu {
        let ftype = decompressed[y * (stride + 1)];
        let src = &decompressed[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let left = if x >= bpp {
                raw[y * stride + x - bpp]
            } else {
                0
            };
            let above = if y > 0 { raw[(y - 1) * stride + x] } else { 0 };
            let upper_left = if y > 0 && x >= bpp {
                raw[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            let val = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(above),
                3 => {
                    let avg = ((u16::from(left) + u16::from(above)) / 2) as u8;
                    src[x].wrapping_add(avg)
                }
                4 => src[x].wrapping_add(paeth_predictor(left, above, upper_left)),
                _ => return Err("invalid PNG scanline filter byte".into()),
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

/// Verify a square Armature RGB8 atlas, including its bounded stored/fixed DEFLATE payload.
pub fn validate_rgb8_atlas_png(
    png_bytes: &[u8],
    atlas_size: u32,
    max_working_bytes: usize,
) -> Result<(), String> {
    let size = atlas_size as usize;
    let pixels = size
        .checked_mul(size)
        .ok_or("PNG atlas pixel count overflow")?;
    let scanline_bytes = pixels
        .checked_mul(3)
        .and_then(|n| n.checked_add(size))
        .ok_or("PNG atlas byte count overflow")?;
    let compressed_budget = max_working_bytes
        .checked_sub(scanline_bytes)
        .ok_or("PNG atlas scanlines exceed working memory budget")?;
    let (width, height, _, _) = read_png_scanlines(
        png_bytes,
        2,
        DecodeLimits {
            max_width: atlas_size,
            max_height: atlas_size,
            max_pixels: pixels,
            max_compressed_bytes: compressed_budget,
            max_decompressed_bytes: scanline_bytes,
        },
    )?;
    if (width, height) != (atlas_size, atlas_size) {
        return Err(format!(
            "PNG dimensions {width}x{height} do not match atlas {atlas_size}x{atlas_size}"
        ));
    }
    Ok(())
}

/// Decode a validated square RGB8 atlas PNG (`color_type = 2, bit_depth = 8`) within `max_working_bytes`.
pub fn decode_rgb8_atlas_png(
    png_bytes: &[u8],
    atlas_size: u32,
    max_working_bytes: usize,
) -> Result<Vec<[u8; 3]>, String> {
    let size = atlas_size as usize;
    let pixels = size
        .checked_mul(size)
        .ok_or("PNG atlas pixel count overflow")?;
    let scanline_bytes = pixels
        .checked_mul(3)
        .and_then(|n| n.checked_add(size))
        .ok_or("PNG atlas byte count overflow")?;
    let raw_bytes = pixels.checked_mul(3).ok_or("PNG raw byte overflow")?;
    let compressed_budget = max_working_bytes
        .checked_sub(scanline_bytes.saturating_add(raw_bytes))
        .ok_or("PNG atlas decode exceeds working memory budget")?;
    let (width, height, stride, decompressed) = read_png_scanlines(
        png_bytes,
        2,
        DecodeLimits {
            max_width: atlas_size,
            max_height: atlas_size,
            max_pixels: pixels,
            max_compressed_bytes: compressed_budget,
            max_decompressed_bytes: scanline_bytes,
        },
    )?;
    if (width, height) != (atlas_size, atlas_size) {
        return Err(format!(
            "PNG dimensions {width}x{height} do not match atlas {atlas_size}x{atlas_size}"
        ));
    }
    let bpp = 3usize;
    let hu = height as usize;
    let mut raw = vec![0u8; raw_bytes];
    for y in 0..hu {
        let ftype = decompressed[y * (stride + 1)];
        let src = &decompressed[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let left = if x >= bpp {
                raw[y * stride + x - bpp]
            } else {
                0
            };
            let above = if y > 0 { raw[(y - 1) * stride + x] } else { 0 };
            let upper_left = if y > 0 && x >= bpp {
                raw[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            raw[y * stride + x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(above),
                3 => src[x].wrapping_add(((u16::from(left) + u16::from(above)) / 2) as u8),
                4 => src[x].wrapping_add(paeth_predictor(left, above, upper_left)),
                _ => return Err("invalid PNG scanline filter byte".into()),
            };
        }
    }
    Ok(raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Return scanlines including their filter byte. Validation does not need to expand filtered pixels.
fn read_png_scanlines(
    png_bytes: &[u8],
    color_type: u8,
    limits: DecodeLimits,
) -> Result<(u32, u32, usize, Vec<u8>), String> {
    let bpp = if color_type == 2 { 3 } else { 4 };
    if png_bytes.len() > limits.max_compressed_bytes {
        return Err("PNG input exceeds max_compressed_bytes".into());
    }
    if png_bytes.len() < 33 || png_bytes.get(0..8) != Some(PNG_SIG.as_slice()) {
        return Err("invalid or truncated PNG signature".into());
    }

    let mut pos = 8usize;
    let mut header: Option<(u32, u32, usize, usize)> = None; // (width, height, stride, expected_decomp)
    let mut idat = Vec::new();
    let mut saw_iend = false;
    let mut idat_ended = false;

    while pos < png_bytes.len() {
        let len_bytes: [u8; 4] = png_bytes
            .get(pos..pos + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or("truncated PNG chunk length")?;
        let len =
            usize::try_from(u32::from_be_bytes(len_bytes)).map_err(|_| "chunk len overflow")?;
        let chunk_end = pos
            .checked_add(12)
            .and_then(|p| p.checked_add(len))
            .ok_or("PNG chunk offset overflow")?;
        if chunk_end > png_bytes.len() {
            return Err("truncated PNG chunk payload".into());
        }

        let tag = &png_bytes[pos + 4..pos + 8];
        let body = &png_bytes[pos + 8..pos + 8 + len];
        let crc_bytes: [u8; 4] = png_bytes[pos + 8 + len..chunk_end]
            .try_into()
            .map_err(|_| "missing PNG chunk CRC")?;
        let expected_crc = u32::from_be_bytes(crc_bytes);
        if crc32(&png_bytes[pos + 4..pos + 8 + len]) != expected_crc {
            return Err("PNG chunk CRC mismatch".into());
        }

        if pos == 8 && tag != b"IHDR" {
            return Err("first PNG chunk must be IHDR".into());
        }

        if !idat.is_empty() && tag != b"IDAT" {
            idat_ended = true;
        }
        match tag {
            b"IHDR" => {
                if header.is_some() || len != 13 {
                    return Err("duplicate or invalid-length IHDR chunk".into());
                }
                let w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                let h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                if w == 0 || h == 0 {
                    return Err("PNG dimensions must be non-zero".into());
                }
                if w > limits.max_width || h > limits.max_height {
                    return Err("PNG dimensions exceed DecodeLimits".into());
                }
                if body[8..] != [8, color_type, 0, 0, 0] {
                    return Err("unsupported PNG format for this Armature pass".into());
                }
                let wu = usize::try_from(w).map_err(|_| "PNG width overflow")?;
                let hu = usize::try_from(h).map_err(|_| "PNG height overflow")?;
                let pixels = wu.checked_mul(hu).ok_or("PNG pixel count overflow")?;
                if pixels > limits.max_pixels {
                    return Err("PNG pixel count exceeds DecodeLimits".into());
                }
                let stride = wu.checked_mul(bpp).ok_or("PNG stride overflow")?;
                let expected_decomp = stride
                    .checked_add(1)
                    .and_then(|s1| s1.checked_mul(hu))
                    .ok_or("PNG decompressed byte count overflow")?;
                if expected_decomp > limits.max_decompressed_bytes {
                    return Err("PNG decompressed byte size exceeds DecodeLimits".into());
                }
                header = Some((w, h, stride, expected_decomp));
            }
            b"IDAT" => {
                if header.is_none() || idat_ended {
                    return Err("IDAT chunks must follow IHDR and be consecutive".into());
                }
                let next_idat = idat
                    .len()
                    .checked_add(len)
                    .ok_or("cumulative IDAT byte overflow")?;
                if next_idat > limits.max_compressed_bytes {
                    return Err("cumulative IDAT size exceeds DecodeLimits".into());
                }
                idat.try_reserve_exact(len).map_err(|err| err.to_string())?;
                idat.extend_from_slice(body);
            }
            b"IEND" => {
                if len != 0 {
                    return Err("non-empty IEND chunk".into());
                }
                if chunk_end != png_bytes.len() {
                    return Err("trailing bytes after IEND chunk".into());
                }
                saw_iend = true;
            }
            _ => {
                if (tag[0] & 0x20) == 0 {
                    return Err("unsupported critical PNG chunk".into());
                }
            }
        }
        pos = chunk_end;
    }

    let (width, height, stride, expected_decomp) = header.ok_or("missing IHDR chunk in PNG")?;
    if !saw_iend || idat.is_empty() {
        return Err("incomplete PNG (missing IDAT or IEND)".into());
    }

    let decompressed =
        zlib_decompress_bounded(&idat, expected_decomp, limits.max_decompressed_bytes)?;
    if decompressed.chunks_exact(stride + 1).any(|row| row[0] > 4) {
        return Err("invalid PNG scanline filter byte".into());
    }
    Ok((width, height, stride, decompressed))
}

pub(crate) fn fmt_v3(v: [f32; 3]) -> String {
    format!("[{:.8},{:.8},{:.8}]", v[0], v[1], v[2])
}

/// Summary of one rendered view written into `conditioning_manifest.json` (shared by retained & streaming writers).
#[derive(Clone, Debug)]
pub struct ViewConditioningSummary {
    pub view_name: String,
    pub camera: Camera,
    pub covered_pixels: usize,
    pub visible_triangles: usize,
    pub foreground_depth_min: Option<f32>,
    pub foreground_depth_max: Option<f32>,
    pub has_flat_color: bool,
    pub has_material_palette: bool,
    pub has_depth_gray16: bool,
    pub has_camera_normals: bool,
    pub mask_files: Vec<(u32, String)>,
}

impl ViewConditioningSummary {
    pub fn from_pass(
        view_name: String,
        pass: &RenderPass,
        cond: &ConditioningOptions,
        mask_specs: &[(u32, String)],
    ) -> Self {
        let mut min_d = f32::INFINITY;
        let mut max_d = f32::NEG_INFINITY;
        for (&d, &m) in pass.depth.iter().zip(pass.silhouette.iter()) {
            if m != 0 && d.is_finite() {
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
        }
        let (foreground_depth_min, foreground_depth_max) = if min_d.is_finite() {
            (Some(min_d), Some(max_d))
        } else {
            (None, None)
        };
        let mask_files = mask_specs
            .iter()
            .map(|(id, mat_name)| (*id, format!("{view_name}_mask_mat_{id:02}_{mat_name}.png")))
            .collect();
        Self {
            view_name,
            camera: pass.camera,
            covered_pixels: pass.covered_pixels,
            visible_triangles: pass.visible_triangles,
            foreground_depth_min,
            foreground_depth_max,
            has_flat_color: cond.render.flat_color && pass.flat_color.is_some(),
            has_material_palette: cond.material_palette_png,
            has_depth_gray16: cond.depth_gray16_png,
            has_camera_normals: cond.camera_normals_png,
            mask_files,
        }
    }
}

/// Consolidated JSON manifest builder shared across retained and streaming conditioning writers.
pub fn build_conditioning_manifest_json(
    scene: &Scene,
    cond: &ConditioningOptions,
    palette: Option<&[[u8; 3]]>,
    depth_quant: Option<&SharedDepthQuantization>,
    views: &[ViewConditioningSummary],
) -> String {
    build_conditioning_manifest(scene, cond, palette, depth_quant, views, None)
}

fn build_conditioning_manifest(
    scene: &Scene,
    cond: &ConditioningOptions,
    palette: Option<&[[u8; 3]]>,
    depth_quant: Option<&SharedDepthQuantization>,
    views: &[ViewConditioningSummary],
    topology_fingerprint: Option<&str>,
) -> String {
    let materials_json: Vec<String> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let id = idx + 1;
            let [r, g, b, a] = m.base_color;
            let pal_fields = if let Some(pal) = palette {
                let rgb = pal[id];
                format!(
                    r##","palette_rgb":[{},{},{}],"palette_hex":"#{:02X}{:02X}{:02X}""##,
                    rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]
                )
            } else {
                String::new()
            };
            let emissive = if m.emissive == [0.0; 3] {
                String::new()
            } else {
                let [r, g, b] = m.emissive;
                format!(r#","emissive_linear":[{r:.6},{g:.6},{b:.6}]"#)
            };
            format!(
                concat!(
                    r#"{{"id":{id},"index":{idx},"name":"{name}","#,
                    r#""base_color_linear":[{r:.6},{g:.6},{b:.6},{a:.6}],"#,
                    r#""metallic":{met:.6},"roughness":{rough:.6}{emissive}{pal}}}"#
                ),
                id = id,
                idx = idx,
                name = m.name,
                r = r,
                g = g,
                b = b,
                a = a,
                met = m.metallic,
                rough = m.roughness,
                pal = pal_fields,
                emissive = emissive,
            )
        })
        .collect();

    let opt_str = |opt: Option<String>| opt.unwrap_or_else(|| "null".into());

    let views_json: Vec<String> = views
        .iter()
        .map(|v| {
            let cam = &v.camera;
            let sensor = cam.sensor_origin();
            let name = &v.view_name;
            let depth_stats = match (v.foreground_depth_min, v.foreground_depth_max) {
                (Some(lo), Some(hi)) => {
                    format!(r#""foreground_depth_min":{lo:.8},"foreground_depth_max":{hi:.8}"#)
                }
                _ => r#""foreground_depth_min":null,"foreground_depth_max":null"#.into(),
            };
            let flat_file = opt_str(
                v.has_flat_color
                    .then(|| format!(r#""{name}_flat_color.png""#)),
            );
            let pal_file = opt_str(
                v.has_material_palette
                    .then(|| format!(r#""{name}_material_palette.png""#)),
            );
            let dg16_file = opt_str(
                v.has_depth_gray16
                    .then(|| format!(r#""{name}_depth_gray16.png""#)),
            );
            let cnrm_file = opt_str(
                v.has_camera_normals
                    .then(|| format!(r#""{name}_normal_camera.png""#)),
            );
            let masks_json: Vec<String> = v
                .mask_files
                .iter()
                .map(|(id, fname)| format!(r#"{{"material_id":{id},"file":"{fname}"}}"#))
                .collect();

            format!(
                concat!(
                    r#"{{"view":"{name}","width":{w},"height":{h},"#,
                    r#""pixel_size":{px:.8},"center":{center},"sensor_origin":{sensor},"#,
                    r#""right":{right},"up":{up},"toward_camera":{toward},"up_hint":{hint},"#,
                    r#""sensor_distance":{sdist:.8},"near":{near:.8},"far":{far:.8},"#,
                    r#""covered_pixels":{cov},"visible_triangles":{tris},{dstats},"#,
                    r#""files":{{"depth_f32_le":"{name}_depth.f32","normals_png":"{name}_normal_world.png","#,
                    r#""material_id_png":"{name}_material_id.png","silhouette_png":"{name}_silhouette.png","#,
                    r#""flat_color_png":{flat},"material_palette_png":{pal},"#,
                    r#""depth_gray16_png":{dg16},"normal_camera_png":{cnrm},"#,
                    r#""material_masks":[{masks}]}}}}"#
                ),
                name = name,
                w = cam.width,
                h = cam.height,
                px = cam.pixel_size,
                center = fmt_v3(cam.center),
                sensor = fmt_v3(sensor),
                right = fmt_v3(cam.right),
                up = fmt_v3(cam.up),
                toward = fmt_v3(cam.toward_camera),
                hint = fmt_v3(cam.up_hint),
                sdist = cam.sensor_distance,
                near = cam.near,
                far = cam.far,
                cov = v.covered_pixels,
                tris = v.visible_triangles,
                dstats = depth_stats,
                flat = flat_file,
                pal = pal_file,
                dg16 = dg16_file,
                cnrm = cnrm_file,
                masks = masks_json.join(","),
            )
        })
        .collect();

    let depth_quant_json = match depth_quant {
        Some(q) => format!(
            concat!(
                r#"{{"mode":"{mode}","shared_across_views":true,"near_is_bright":true,"#,
                r#""background_value":0,"foreground_range":[1,65535],"#,
                r#""min_depth":{lo:.8},"max_depth":{hi:.8},"#,
                r#""reconstruct_scale":{sc:.10},"reconstruct_offset":{off:.8},"#,
                r#""reconstruct_formula":"offset + scale * q (for q in 1..=65535; q == 0 is background)","max_abs_quantization_error":{err:.8}}}"#
            ),
            mode = q.mode,
            lo = q.min_depth,
            hi = q.max_depth,
            sc = q.scale,
            off = q.offset,
            err = q.max_quantization_error,
        ),
        None => "null".into(),
    };

    let palette_meta_json = match palette {
        Some(_) => format!(
            r##"{{"background_rgb":[{},{},{}],"background_hex":"#{:02X}{:02X}{:02X}","collision_checked":true,"authoritative_source":"material_id_png"}}"##,
            PALETTE_BG_RGB[0],
            PALETTE_BG_RGB[1],
            PALETTE_BG_RGB[2],
            PALETTE_BG_RGB[0],
            PALETTE_BG_RGB[1],
            PALETTE_BG_RGB[2],
        ),
        None => "null".into(),
    };

    let mask_mode_str = match &cond.material_masks {
        crate::MaterialMaskSelection::None => "none",
        crate::MaterialMaskSelection::UsedInScene => "used_in_scene",
        crate::MaterialMaskSelection::SelectedIds(_) => "selected_ids",
    };

    format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.conditioning.v0.2","#,
            "\n",
            r#"  "compatible_with": "armature.conditioning.v0.1","#,
            "\n",
            "{fingerprint}",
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
            r#"  "options": {{"#,
            r#""include_shader_proxies": {proxy}, "flat_color": {flat}, "#,
            r#""material_palette_png": {pal}, "depth_gray16_png": {dg16}, "#,
            r#""camera_normals_png": {cnrm}, "material_masks_mode": "{mmode}""#,
            "}},\n",
            r#"  "encodings": {{"#,
            r#""depth_f32_le": "raw little-endian IEEE-754 f32 in map units; origin = sensor_origin, positive along -toward_camera; background = +Infinity (separate silhouette mask); unnormalized","#,
            r#""normals_png": "RGBA8 world-space flat geometric unit normal: RGB = round(clamp(0.5 * n + 0.5, 0.0, 1.0) * 255.0), A = 255 foreground; [0,0,0,0] background","#,
            r#""material_id_png": "RGBA8 lossless little-endian u32 bytes [b0,b1,b2,b3]: 0 = background, material_index + 1 = foreground (data texture; alpha is byte b3, not opacity)","#,
            r#""silhouette_png": "Gray8: 0 = background, 255 = foreground","#,
            r#""flat_color_png": "RGBA8 sRGB flat-shaded preview from linear base_color","#,
            r#""material_palette_png": "RGB8 opaque deterministic high-contrast material ID preview; exact IDs remain authoritative","#,
            r#""depth_gray16_png": "Gray16 big-endian lossless shared-range depth preview; 0 = background, 1..=65535 = foreground (near = bright 65535, far = dark 1); raw depth_f32_le remains authoritative","#,
            r#""normal_camera_png": "RGB8 opaque camera-space normal preview: R = +right, G = +up, B = +toward_camera via round(clamp(0.5 * c + 0.5, 0.0, 1.0) * 255.0); [128,128,255] background","#,
            r#""material_masks": "Gray8 per-material mask: 255 where material_id == id, 0 elsewhere""#,
            "}},\n",
            r#"  "material_palette": {pal_meta},"#,
            "\n",
            r#"  "depth_gray16_quantization": {dquant},"#,
            "\n",
            r#"  "materials": [{mats}],"#,
            "\n",
            r#"  "views": [{views}]"#,
            "\n}}\n"
        ),
        fingerprint = topology_fingerprint
            .map(|hash| format!("  \"topology_fingerprint\": \"{hash}\",\n"))
            .unwrap_or_default(),
        proxy = cond.render.include_shader_proxies,
        flat = cond.render.flat_color,
        pal = cond.material_palette_png,
        dg16 = cond.depth_gray16_png,
        cnrm = cond.camera_normals_png,
        mmode = mask_mode_str,
        pal_meta = palette_meta_json,
        dquant = depth_quant_json,
        mats = materials_json.join(","),
        views = views_json.join(",\n    "),
    )
}

/// Serialize complete JSON metadata for an arbitrary slice of named `RenderPass` views.
pub fn conditioning_manifest_json(scene: &Scene, views: &[(String, &RenderPass)]) -> String {
    let cond = ConditioningOptions::r1_legacy();
    let summaries: Vec<ViewConditioningSummary> = views
        .iter()
        .map(|(name, pass)| ViewConditioningSummary::from_pass(name.clone(), pass, &cond, &[]))
        .collect();
    build_conditioning_manifest_json(scene, &cond, None, None, &summaries)
}

struct ViewEncodeContext<'a> {
    cond: &'a ConditioningOptions,
    palette: Option<&'a [[u8; 3]]>,
    depth_quant: Option<&'a SharedDepthQuantization>,
    mask_specs: &'a [(u32, String)],
}

fn write_single_view_passes(
    stage_dir: &Path,
    view_name: &str,
    pass: &RenderPass,
    ctx: &ViewEncodeContext<'_>,
    mask_scratch: &mut Vec<u8>,
) -> Result<ViewConditioningSummary, String> {
    let cond = ctx.cond;
    let palette = ctx.palette;
    let depth_quant = ctx.depth_quant;
    let mask_specs = ctx.mask_specs;
    fs::write(
        stage_dir.join(format!("{view_name}_depth.f32")),
        encode_depth_le_bytes(pass),
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        stage_dir.join(format!("{view_name}_normal_world.png")),
        encode_normals_png(pass)?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        stage_dir.join(format!("{view_name}_material_id.png")),
        encode_material_id_png(pass)?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        stage_dir.join(format!("{view_name}_silhouette.png")),
        encode_silhouette_png(pass)?,
    )
    .map_err(|e| e.to_string())?;

    if cond.render.flat_color {
        if let Some(flat_png) = encode_flat_color_png(pass)? {
            fs::write(
                stage_dir.join(format!("{view_name}_flat_color.png")),
                flat_png,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    if let Some(pal) = palette {
        fs::write(
            stage_dir.join(format!("{view_name}_material_palette.png")),
            encode_material_palette_png(pass, pal)?,
        )
        .map_err(|e| e.to_string())?;
    }
    if let Some(quant) = depth_quant {
        fs::write(
            stage_dir.join(format!("{view_name}_depth_gray16.png")),
            encode_depth_gray16_png(pass, quant)?,
        )
        .map_err(|e| e.to_string())?;
    }
    if cond.camera_normals_png {
        fs::write(
            stage_dir.join(format!("{view_name}_normal_camera.png")),
            encode_camera_normals_png(pass)?,
        )
        .map_err(|e| e.to_string())?;
    }

    // Stream grayscale material masks one ID at a time reusing `mask_scratch`.
    if !mask_specs.is_empty() {
        mask_scratch.resize(pass.material_id.len(), 0);
        for (target_id, mat_name) in mask_specs {
            for (dst, &id) in mask_scratch.iter_mut().zip(pass.material_id.iter()) {
                *dst = if id == *target_id { 255 } else { 0 };
            }
            let fname = format!("{view_name}_mask_mat_{target_id:02}_{mat_name}.png");
            let png = png_gray8(pass.width, pass.height, mask_scratch)?;
            fs::write(stage_dir.join(fname), png).map_err(|e| e.to_string())?;
        }
    }

    Ok(ViewConditioningSummary::from_pass(
        view_name.to_string(),
        pass,
        cond,
        mask_specs,
    ))
}

fn existing_output_dir(out_dir: &Path) -> Result<bool, String> {
    let metadata = match fs::symlink_metadata(out_dir) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(format!("failed to inspect '{}': {err}", out_dir.display())),
    };
    if !metadata.is_dir() {
        return Err(format!(
            "output path '{}' exists and is not a directory",
            out_dir.display()
        ));
    }
    let canon_out = out_dir.canonicalize().map_err(|err| err.to_string())?;
    let canon_cwd = std::env::current_dir()
        .and_then(|dir| dir.canonicalize())
        .map_err(|err| err.to_string())?;
    if canon_cwd.starts_with(&canon_out) {
        return Err("refusing to overwrite current working directory or its ancestor".into());
    }
    Ok(true)
}

fn ensure_replaceable_bundle(dir: &Path, oracle: bool) -> Result<(), String> {
    let refuse = || {
        format!(
            "refusing to replace '{}': expected an empty directory or an Armature bundle containing only files listed in its manifest; choose a dedicated output directory",
            dir.display()
        )
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        if !entry.file_type().map_err(|err| err.to_string())?.is_file() {
            return Err(refuse());
        }
        names.push(entry.file_name().into_string().map_err(|_| refuse())?);
    }
    if names.is_empty() {
        return Ok(());
    }

    let structural_manifest = if oracle {
        Some(("oracle_manifest.json", "armature.oracle.v0.1"))
    } else if names.iter().any(|n| n == "surface_manifest.json") {
        Some(("surface_manifest.json", "armature.surface.v0.1"))
    } else if names.iter().any(|n| n == "rig_manifest.json") {
        Some(("rig_manifest.json", "armature.rig.v0.1"))
    } else if names.iter().any(|n| n == "pose_manifest.json") {
        Some(("pose_manifest.json", "armature.pose.v0.1"))
    } else if names.iter().any(|n| n == "motion_manifest.json") {
        Some(("motion_manifest.json", "armature.motion.v0.1"))
    } else {
        None
    };
    if let Some((manifest, expected_schema)) = structural_manifest {
        if !names.iter().any(|n| n == manifest) {
            return Err(refuse());
        }
        let json = fs::read_to_string(dir.join(manifest)).map_err(|err| err.to_string())?;
        let schema = json
            .lines()
            .nth(1)
            .and_then(|line| line.trim().strip_prefix("\"schema\": \""))
            .and_then(|value| value.strip_suffix("\","));
        let allowlist = extract_structural_files_array(&json, oracle).ok_or_else(refuse)?;
        if schema != Some(expected_schema)
            || names
                .iter()
                .any(|name| name != manifest && !allowlist.contains(name.as_str()))
        {
            return Err(refuse());
        }
        return Ok(());
    }

    let (manifest, schemas): (_, &[_]) = if names.iter().any(|n| n == "conditioning_manifest.json")
    {
        (
            "conditioning_manifest.json",
            &["armature.conditioning.v0.1", "armature.conditioning.v0.2"],
        )
    } else if names.iter().any(|n| n == "comparison_manifest.json") {
        ("comparison_manifest.json", &["armature.comparison.v0.2"])
    } else {
        return Err(refuse());
    };
    let json = fs::read_to_string(dir.join(manifest)).map_err(|err| err.to_string())?;
    let schema = json
        .lines()
        .nth(1)
        .and_then(|line| line.trim().strip_prefix("\"schema\": \""))
        .and_then(|value| value.strip_suffix("\","));
    if !schema.is_some_and(|schema| schemas.contains(&schema)) {
        return Err(refuse());
    }

    // Armature emits the data filenames as unescaped JSON strings.
    let strings: BTreeSet<_> = json.split('"').skip(1).step_by(2).collect();
    if names.iter().any(|name| {
        name != manifest
            && (!(name.ends_with(".png") || name.ends_with(".f32"))
                || !strings.contains(name.as_str()))
    }) {
        return Err(refuse());
    }
    Ok(())
}

fn extract_structural_files_array(json: &str, oracle: bool) -> Option<BTreeSet<&str>> {
    let marker = "\"files\": [";
    let start = json.find(marker)? + marker.len();
    let rest = &json[start..];
    let end = rest.find(']')?;
    let body = &rest[..end];
    let mut files = BTreeSet::new();
    for raw in body.split(',') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let name = trimmed.strip_prefix('"')?.strip_suffix('"')?;
        let valid_chars = !name.is_empty()
            && name.len() <= 128
            && !name.contains("..")
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.');
        let valid_ext = name.ends_with(".png")
            || name.ends_with(".f32")
            || name.ends_with(".bin")
            || name.ends_with(".json")
            || (oracle && name.ends_with(".ppm"));
        if !valid_chars || !valid_ext {
            return None;
        }
        files.insert(name);
    }
    Some(files)
}

struct StagedOutput {
    path: PathBuf,
    keep: bool,
}

impl StagedOutput {
    fn restore_previous(&mut self, out_dir: &Path, error: String) -> String {
        let previous = self.path.join("previous");
        if let Err(restore) = fs::rename(&previous, out_dir) {
            self.keep = true;
            return format!(
                "{error}; could not restore the previous output ({restore}); it is saved at '{}'",
                previous.display()
            );
        }
        error
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Stage a bundle beside `out_dir` and publish it only after all writes succeed.
/// Existing directories may be replaced when they are empty or contain only files
/// named in their Armature manifest. Reruns remove obsolete files from the previous bundle.
pub fn publish_staged_dir<T>(
    out_dir: &Path,
    write_fn: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<T, String> {
    publish_staged_bundle(out_dir, false, write_fn)
}

/// Publish synthetic candidate inputs only over an empty directory or a prior oracle bundle.
pub fn publish_staged_oracle_dir<T>(
    out_dir: &Path,
    write_fn: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<T, String> {
    publish_staged_bundle(out_dir, true, write_fn)
}

fn publish_staged_bundle<T>(
    out_dir: &Path,
    oracle: bool,
    write_fn: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<T, String> {
    if out_dir.as_os_str().is_empty() {
        return Err("output directory path must not be empty".into());
    }
    let leaf = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .ok_or("output directory must name a concrete target folder (not '/', '.', or '..')")?;

    let parent = match out_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    // Inspect the directory entry itself, even when the caller supplied a trailing slash.
    let target = parent.join(leaf);
    let out_dir = target.as_path();
    if existing_output_dir(out_dir)? {
        ensure_replaceable_bundle(out_dir, oracle)?;
    }

    fs::create_dir_all(parent).map_err(|e| format!("failed to create parent directory: {e}"))?;

    // Creating the same sibling directory exclusively serializes writers to this destination.
    let staging_path = parent.join(format!(".armature_stage_{leaf}"));
    fs::create_dir(&staging_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::AlreadyExists {
            let pid_note = fs::read_to_string(staging_path.join("owner.pid"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(|pid| format!(" (recorded owner PID: {pid})"))
                .unwrap_or_default();
            let prev = staging_path.join("previous");
            if prev.exists() {
                format!(
                    "failed to reserve staging directory '{}'{pid_note}: {err}; preserved previous output exists at '{}' — verify no Armature process is active, move '{}' back to '{}', then remove stale '{}'",
                    staging_path.display(),
                    prev.display(),
                    prev.display(),
                    out_dir.display(),
                    staging_path.display()
                )
            } else {
                format!(
                    "failed to reserve staging directory '{}'{pid_note}: {err}; if a prior run was killed mid-stage (e.g. SIGKILL), verify no Armature process is active and remove stale directory '{}'",
                    staging_path.display(),
                    staging_path.display()
                )
            }
        } else {
            format!(
                "failed to reserve staging directory '{}': {err}",
                staging_path.display()
            )
        }
    })?;
    let mut staging = StagedOutput {
        path: staging_path,
        keep: false,
    };
    let _ = fs::write(
        staging.path.join("owner.pid"),
        format!("{}\n", std::process::id()),
    );
    let stage_dir = staging.path.join("new");
    let backup_dir = staging.path.join("previous");
    fs::create_dir(&stage_dir).map_err(|err| err.to_string())?;
    let value = write_fn(&stage_dir)?;

    let had_existing = existing_output_dir(out_dir)?;
    if had_existing {
        fs::rename(out_dir, &backup_dir)
            .map_err(|err| format!("failed to move previous output directory aside: {err}"))?;
        if let Err(err) = ensure_replaceable_bundle(&backup_dir, oracle) {
            return Err(staging.restore_previous(out_dir, err));
        }
    }

    if let Err(err) = fs::rename(&stage_dir, out_dir) {
        let err = format!("failed to publish staged output directory: {err}");
        if had_existing {
            return Err(staging.restore_previous(out_dir, err));
        }
        return Err(err);
    }
    Ok(value)
}

/// Write an already-rendered six-view slice to `out_dir` using `cond` options and atomic staging.
pub fn write_conditioning_set_with_options(
    out_dir: &Path,
    scene: &Scene,
    views: &[(CardinalView, RenderPass)],
    cond: &ConditioningOptions,
    limits: RenderLimits,
) -> Result<(), String> {
    scene.validate(limits.scene)?;
    if views.is_empty() {
        return Err("views slice must not be empty".into());
    }
    let mask_ids = resolve_material_mask_ids(
        scene,
        cond.render.include_shader_proxies,
        &cond.material_masks,
        limits,
    )?;
    let (w, h) = (views[0].1.width, views[0].1.height);
    for (_, p) in views {
        if (p.width, p.height) != (w, h) {
            return Err("all views in conditioning bundle must share identical dimensions".into());
        }
    }
    estimate_working_set_bytes(
        (w, h),
        (views.len(), views.len()),
        Some(cond),
        cond.render,
        mask_ids.len(),
        limits,
    )?;

    let cams: Vec<(CardinalView, Camera)> = views.iter().map(|(cv, p)| (*cv, p.camera)).collect();
    let palette = if cond.material_palette_png {
        Some(build_material_palette(scene.materials.len())?)
    } else {
        None
    };
    let depth_quant = if cond.depth_gray16_png {
        Some(compute_shared_depth_quantization(
            scene,
            &cams,
            cond.render.include_shader_proxies,
            cond.depth_range_mode,
        )?)
    } else {
        None
    };
    let mask_specs: Vec<(u32, String)> = mask_ids
        .iter()
        .map(|&id| (id, scene.materials[(id - 1) as usize].name.clone()))
        .collect();

    publish_staged_dir(out_dir, |stage_dir| {
        let mut summaries = Vec::with_capacity(views.len());
        let mut mask_scratch = Vec::new();
        for (cv, pass) in views {
            let ctx = ViewEncodeContext {
                cond,
                palette: palette.as_deref(),
                depth_quant: depth_quant.as_ref(),
                mask_specs: &mask_specs,
            };
            summaries.push(write_single_view_passes(
                stage_dir,
                cv.slug(),
                pass,
                &ctx,
                &mut mask_scratch,
            )?);
        }
        let manifest = build_conditioning_manifest_json(
            scene,
            cond,
            palette.as_deref(),
            depth_quant.as_ref(),
            &summaries,
        );
        fs::write(stage_dir.join("conditioning_manifest.json"), manifest)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Write legacy R1 conditioning files for a retained six-view render set.
pub fn write_six_view_conditioning_set(
    out_dir: &Path,
    scene: &Scene,
    views: &[(CardinalView, RenderPass)],
) -> Result<(), String> {
    let cond = ConditioningOptions::r1_legacy();
    // Allow already-allocated retained views to write out by accounting their existing footprint.
    let min_working = if let Some((_, p)) = views.first() {
        (p.width as usize)
            .saturating_mul(p.height as usize)
            .saturating_mul(views.len().saturating_mul(25).saturating_add(16))
            .max(crate::DEFAULT_MAX_WORKING_BYTES)
    } else {
        crate::DEFAULT_MAX_WORKING_BYTES
    };
    let limits = RenderLimits::default().with_max_working_bytes(min_working);
    write_conditioning_set_with_options(out_dir, scene, views, &cond, limits)
}

/// Stream six cardinal views one camera at a time to `out_dir` with full Wave 2 `ConditioningOptions`,
/// validating scene and aggregate memory/output budgets prior to any allocation or disk write.
pub fn render_and_write_conditioning(
    out_dir: &Path,
    scene: &Scene,
    cfg: &FramingConfig,
    cond: &ConditioningOptions,
    limits: RenderLimits,
) -> Result<[(CardinalView, usize, usize); 6], String> {
    render_and_write_conditioning_with_fingerprint(out_dir, scene, cfg, cond, limits, None)
}

/// Stream conditioning with an optional caller-supplied receiver geometry SHA-256.
pub fn render_and_write_conditioning_with_fingerprint(
    out_dir: &Path,
    scene: &Scene,
    cfg: &FramingConfig,
    cond: &ConditioningOptions,
    limits: RenderLimits,
    topology_fingerprint: Option<&str>,
) -> Result<[(CardinalView, usize, usize); 6], String> {
    if let Some(hash) = topology_fingerprint {
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("conditioning topology fingerprint must be a SHA-256 hex digest".into());
        }
    }
    scene.validate(limits.scene)?;
    let mask_ids = resolve_material_mask_ids(
        scene,
        cond.render.include_shader_proxies,
        &cond.material_masks,
        limits,
    )?;
    let mut cfg_aligned = *cfg;
    cfg_aligned.include_shader_proxies = cond.render.include_shader_proxies;

    // Validate working-set (`retained_views = 1`) and cumulative output budgets BEFORE rendering.
    estimate_working_set_bytes(
        (cfg_aligned.width, cfg_aligned.height),
        (1, 6),
        Some(cond),
        cond.render,
        mask_ids.len(),
        limits,
    )?;

    let cams = six_view_cameras(scene, &cfg_aligned, limits)?;
    let palette = if cond.material_palette_png {
        Some(build_material_palette(scene.materials.len())?)
    } else {
        None
    };
    let depth_quant = if cond.depth_gray16_png {
        Some(compute_shared_depth_quantization(
            scene,
            &cams,
            cond.render.include_shader_proxies,
            cond.depth_range_mode,
        )?)
    } else {
        None
    };
    let mask_specs: Vec<(u32, String)> = mask_ids
        .iter()
        .map(|&id| (id, scene.materials[(id - 1) as usize].name.clone()))
        .collect();

    publish_staged_dir(out_dir, |stage_dir| {
        let mut summaries = Vec::with_capacity(6);
        let mut stats = [(CardinalView::Front, 0usize, 0usize); 6];
        let mut mask_scratch = Vec::new();

        for (idx, (cv, cam)) in cams.iter().enumerate() {
            let pass = render_view(scene, cam, cond.render, limits)?;
            let ctx = ViewEncodeContext {
                cond,
                palette: palette.as_deref(),
                depth_quant: depth_quant.as_ref(),
                mask_specs: &mask_specs,
            };
            let summary =
                write_single_view_passes(stage_dir, cv.slug(), &pass, &ctx, &mut mask_scratch)?;
            stats[idx] = (*cv, pass.covered_pixels, pass.visible_triangles);
            summaries.push(summary);
        }

        let manifest = build_conditioning_manifest(
            scene,
            cond,
            palette.as_deref(),
            depth_quant.as_ref(),
            &summaries,
            topology_fingerprint,
        );
        fs::write(stage_dir.join("conditioning_manifest.json"), manifest)
            .map_err(|e| e.to_string())?;
        Ok(stats)
    })
}

/// Legacy R1 streaming six-view writer preserved for compatibility with R1 callers/benchmarks.
pub fn render_and_write_six_views_streaming(
    out_dir: &Path,
    scene: &Scene,
    cfg: &FramingConfig,
    options: crate::RenderOptions,
    limits: RenderLimits,
) -> Result<[(CardinalView, usize, usize); 6], String> {
    let mut cond = ConditioningOptions::r1_legacy();
    cond.render = options;
    render_and_write_conditioning(out_dir, scene, cfg, &cond, limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_rejects_concurrent_publishers_and_preserves_new_destination_files() {
        let root = std::env::temp_dir().join(format!("armature_publish_{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let out = root.join("conditioned");
        let sentinel = out.join("keep.txt");

        let result = publish_staged_dir(&out, |stage| {
            let concurrent = publish_staged_dir(&out, |_| Ok(()));
            assert!(concurrent
                .unwrap_err()
                .contains("reserve staging directory"));
            fs::write(stage.join("result.txt"), b"staged result").unwrap();
            fs::create_dir(&out).unwrap();
            fs::write(&sentinel, b"keep me").unwrap();
            Ok(())
        });

        assert!(result.unwrap_err().contains("refusing to replace"));
        assert_eq!(fs::read(sentinel).unwrap(), b"keep me");
        assert!(!out.join("result.txt").exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);

        // Killed-run stale staging directory yields actionable recovery naming exact directory & PID:
        let stale_out = root.join("killed_bundle");
        let stale_stage = root.join(".armature_stage_killed_bundle");
        fs::create_dir(&stale_stage).unwrap();
        fs::write(stale_stage.join("owner.pid"), b"999999\n").unwrap();
        let stale_err = publish_staged_dir(&stale_out, |_| Ok(())).unwrap_err();
        assert!(
            stale_err.contains(".armature_stage_killed_bundle"),
            "{stale_err}"
        );
        assert!(stale_err.contains("999999"), "{stale_err}");
        assert!(stale_err.contains("remove stale directory"), "{stale_err}");

        fs::remove_dir_all(root).unwrap();
    }
    use crate::RenderOptions;

    fn make_custom_png(width: u32, height: u32, color_type: u8, idat_zlib: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&PNG_SIG);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = color_type;
        append_chunk(&mut out, *b"IHDR", &ihdr).unwrap();
        append_chunk(&mut out, *b"IDAT", idat_zlib).unwrap();
        append_chunk(&mut out, *b"IEND", &[]).unwrap();
        out
    }

    #[test]
    fn decoder_rejects_huge_dimensions_oversized_compressed_and_overexpansion() {
        // 1. Huge declared dimensions in IHDR rejected BEFORE allocating buffers:
        let fake_zlib = [0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
        let huge_png = make_custom_png(1_000_000, 1_000_000, 6, &fake_zlib);
        let err = decode_material_id_png(&huge_png).unwrap_err();
        assert!(err.contains("exceed DecodeLimits"), "{err}");

        // 2. Oversized compressed input rejected immediately:
        let small_limits = DecodeLimits {
            max_width: 64,
            max_height: 64,
            max_pixels: 4096,
            max_compressed_bytes: 48,
            max_decompressed_bytes: 20_000,
        };
        let valid_small = png_rgba8(2, 2, &[[1, 0, 0, 0]; 4]).unwrap();
        assert!(valid_small.len() > 48);
        assert!(decode_material_id_png_with_limits(&valid_small, small_limits).is_err());

        // 3. Zip-bomb over-expansion: 1x1 RGBA8 expects 5 bytes, stream expands to 200 bytes via stored block:
        let mut bomb_zlib = vec![0x78, 0x9C];
        let payload = [0u8; 200];
        bomb_zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        bomb_zlib.extend_from_slice(&(200u16).to_le_bytes());
        bomb_zlib.extend_from_slice(&(!200u16).to_le_bytes());
        bomb_zlib.extend_from_slice(&payload);
        bomb_zlib.extend_from_slice(&adler32(&payload).to_be_bytes());
        let bomb_png = make_custom_png(1, 1, 6, &bomb_zlib);
        let bomb_err = decode_material_id_png(&bomb_png).unwrap_err();
        assert!(
            bomb_err.contains("exceeds decompressed byte limit"),
            "{bomb_err}"
        );

        // 4. Fixed-Huffman LZ77 back-reference over-expansion & invalid distance before start of buffer:
        let mut bad_dist = BitWriter::with_capacity(16);
        bad_dist.put_lsb(0x78, 8);
        bad_dist.put_lsb(0x9C, 8);
        bad_dist.put_lsb(1, 1); // BFINAL=1
        bad_dist.put_lsb(0b01, 2); // Fixed Huffman
        emit_fixed_lit_len(&mut bad_dist, 257); // length = 3 on empty output!
        bad_dist.put_huff(0, 5); // dist = 1 (> out.len() == 0)
        emit_fixed_lit_len(&mut bad_dist, 256);
        let mut bad_dist_bytes = bad_dist.finish();
        bad_dist_bytes.extend_from_slice(&1u32.to_be_bytes());
        let bad_dist_png = make_custom_png(2, 2, 6, &bad_dist_bytes);
        let dist_err = decode_material_id_png(&bad_dist_png).unwrap_err();
        assert!(dist_err.contains("precedes start"), "{dist_err}");
    }

    #[test]
    fn decoder_rejects_bad_crc_adler_truncation_and_stored_roundtrip() {
        let valid = png_rgba8(
            4,
            4,
            &(0..16u32)
                .map(|i| (i * 257).to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let (w, h, ids) = decode_material_id_png(&valid).unwrap();
        assert_eq!((w, h), (4, 4));
        assert_eq!(ids[15], 15 * 257);

        // Corrupt a byte inside IDAT -> CRC mismatch
        let mut bad_crc = valid.clone();
        let mid = bad_crc.len() / 2;
        bad_crc[mid] ^= 0x55;
        assert!(decode_material_id_png(&bad_crc).is_err());

        // Valid chunk CRC, but corrupted Adler-32 checksum
        let raw_1x1 = [0u8, 7, 0, 0, 0]; // filter=0, id=7
        let mut z = vec![0x78, 0x9C, 0x01];
        z.extend_from_slice(&(5u16).to_le_bytes());
        z.extend_from_slice(&(!5u16).to_le_bytes());
        z.extend_from_slice(&raw_1x1);
        z.extend_from_slice(&0xDEADBEEFu32.to_be_bytes()); // wrong adler
        let bad_adler_png = make_custom_png(1, 1, 6, &z);
        let adler_err = decode_material_id_png(&bad_adler_png).unwrap_err();
        assert!(adler_err.contains("Adler-32"), "{adler_err}");

        // Valid stored-block roundtrip
        let mut z_ok = vec![0x78, 0x9C, 0x01];
        z_ok.extend_from_slice(&(5u16).to_le_bytes());
        z_ok.extend_from_slice(&(!5u16).to_le_bytes());
        z_ok.extend_from_slice(&raw_1x1);
        z_ok.extend_from_slice(&adler32(&raw_1x1).to_be_bytes());
        let ok_stored = make_custom_png(1, 1, 6, &z_ok);
        assert_eq!(decode_material_id_png(&ok_stored).unwrap(), (1, 1, vec![7]));

        // Truncated PNG
        assert!(decode_material_id_png(&valid[..valid.len() - 5]).is_err());
        // Trailing garbage after IEND
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(decode_material_id_png(&trailing).is_err());
    }

    #[test]
    fn palette_uniqueness_depth_quantization_and_manifest_equivalence() {
        // Verify deterministic collision-free palette up to Limits::default().max_parts (4096)
        let pal = build_material_palette(4096).unwrap();
        assert_eq!(pal.len(), 4097);
        assert_eq!(pal[0], PALETTE_BG_RGB);
        let unique: BTreeSet<[u8; 3]> = pal.iter().copied().collect();
        assert_eq!(unique.len(), 4097);

        // Verify Gray16 shared depth quantization error bound
        let q = SharedDepthQuantization::from_range("shared_scene_bounds", 9.4, 36.4).unwrap();
        assert_eq!(q.quantize_foreground(9.4), 65535);
        assert_eq!(q.quantize_foreground(36.4), 1);
        for step in 0..=100 {
            let d = 9.4 + (36.4 - 9.4) * (step as f32 / 100.0);
            let code = q.quantize_foreground(d);
            let rec = q.reconstruct_foreground(code).unwrap();
            assert!((rec - d).abs() <= q.max_quantization_error + 1e-5);
        }

        // Verify byte-for-byte equivalence between retained and streaming writers across ALL Wave 2 outputs!
        let scene = armature_geometry::cuirass(false).unwrap();
        let cfg = FramingConfig::square(64);
        let cond = ConditioningOptions {
            render: RenderOptions::default(),
            material_palette_png: true,
            depth_gray16_png: true,
            depth_range_mode: DepthPngRangeMode::SharedSceneBounds,
            camera_normals_png: true,
            material_masks: crate::MaterialMaskSelection::UsedInScene,
        };
        let limits = RenderLimits::default();
        let tmp_base = std::env::temp_dir().join(format!("armature_w2_eq_{}", std::process::id()));
        let dir_ret = tmp_base.join("retained");
        let dir_str = tmp_base.join("streaming");
        let _ = fs::remove_dir_all(&tmp_base);

        let views = crate::render_six_views(&scene, &cfg, cond.render, limits).unwrap();
        write_conditioning_set_with_options(&dir_ret, &scene, &views, &cond, limits).unwrap();
        render_and_write_conditioning(&dir_str, &scene, &cfg, &cond, limits).unwrap();

        let files_ret: BTreeSet<_> = fs::read_dir(&dir_ret)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        let files_str: BTreeSet<_> = fs::read_dir(&dir_str)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(files_ret, files_str);
        // 6 views * (8 per-view files + 3 material masks) + 1 manifest = 67 files!
        assert_eq!(files_ret.len(), 6 * 11 + 1);
        for fname in &files_ret {
            assert_eq!(
                fs::read(dir_ret.join(fname)).unwrap(),
                fs::read(dir_str.join(fname)).unwrap(),
                "mismatch on {fname:?}"
            );
        }

        // Verify overwrite removes stale files when re-running without masks/camera_normals!
        let cond_min = ConditioningOptions::default();
        render_and_write_conditioning(&dir_str, &scene, &cfg, &cond_min, limits).unwrap();
        let files_after: BTreeSet<_> = fs::read_dir(&dir_str)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(files_after.len(), 6 * 7 + 1);

        let _ = fs::remove_dir_all(&tmp_base);
    }
}
