//! Bounded raw/PPM P6 image interchange codecs, sRGB/linear color helpers, and deterministic
//! seamless material-tile synthesis for offline tests & fallback projection (`W4-S4`, `11.2`, `11.3`).

use std::path::Path;
use std::{fs::File, io::Read};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    Srgb,
    Linear,
}

impl ColorSpace {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "srgb" => Ok(Self::Srgb),
            "linear" => Ok(Self::Linear),
            other => Err(format!(
                "unsupported color_space '{other}': expected 'srgb' or 'linear'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Linear => "linear",
        }
    }
}

#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    let x = f32::from(c) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

#[inline]
pub fn linear_u8_to_f32(c: u8) -> f32 {
    f32::from(c) / 255.0
}

#[inline]
pub fn rgb_u8_to_linear(px: [u8; 3], cs: ColorSpace) -> [f32; 3] {
    match cs {
        ColorSpace::Srgb => [
            srgb_u8_to_linear(px[0]),
            srgb_u8_to_linear(px[1]),
            srgb_u8_to_linear(px[2]),
        ],
        ColorSpace::Linear => [
            linear_u8_to_f32(px[0]),
            linear_u8_to_f32(px[1]),
            linear_u8_to_f32(px[2]),
        ],
    }
}

#[inline]
pub fn linear_to_srgb_rgb8(rgb: [f32; 3]) -> [u8; 3] {
    [
        linear_to_srgb_u8(rgb[0]),
        linear_to_srgb_u8(rgb[1]),
        linear_to_srgb_u8(rgb[2]),
    ]
}

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    pub pixels: Vec<[u8; 3]>,
}

impl RgbImage {
    pub fn sample_linear(&self, x: u32, y: u32) -> [f32; 3] {
        let px = self.pixels[(y as usize) * (self.width as usize) + (x as usize)];
        rgb_u8_to_linear(px, self.color_space)
    }

    /// Periodic wrap-around bilinear sample in `[0, 1)` UV space for seamless material tiles (`11.2`).
    pub fn sample_seamless_bilinear_linear(&self, u: f32, v: f32) -> [f32; 3] {
        let w = self.width as f32;
        let h = self.height as f32;
        let uf = u.rem_euclid(1.0) * w - 0.5;
        let vf = v.rem_euclid(1.0) * h - 0.5;
        let x0 = (uf.floor() as i64).rem_euclid(i64::from(self.width)) as u32;
        let y0 = (vf.floor() as i64).rem_euclid(i64::from(self.height)) as u32;
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1) % self.height;
        let tx = uf - uf.floor();
        let ty = vf - vf.floor();

        let c00 = self.sample_linear(x0, y0);
        let c10 = self.sample_linear(x1, y0);
        let c01 = self.sample_linear(x0, y1);
        let c11 = self.sample_linear(x1, y1);
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let a = c00[k] * (1.0 - tx) + c10[k] * tx;
            let b = c01[k] * (1.0 - tx) + c11[k] * tx;
            out[k] = a * (1.0 - ty) + b * ty;
        }
        out
    }
}

/// Encode an `RGB8` image in binary Netpbm `PPM P6` (`P6\n<w> <h>\n255\n<rgb bytes>`).
pub fn encode_ppm_p6(width: u32, height: u32, pixels: &[[u8; 3]]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or("PPM pixel count overflow")?;
    if pixels.len() != expected {
        return Err("PPM pixel buffer length mismatch".into());
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let raw_bytes = expected.checked_mul(3).ok_or("PPM byte count overflow")?;
    let mut out = Vec::with_capacity(header.len() + raw_bytes);
    out.extend_from_slice(header.as_bytes());
    for px in pixels {
        out.extend_from_slice(px);
    }
    Ok(out)
}

/// Bounded `PPM P6` (`maxval == 255`) decoder with strict dimension and byte-budget validation.
pub fn decode_ppm_p6(
    bytes: &[u8],
    color_space: ColorSpace,
    max_dim: u32,
    max_pixels: usize,
) -> Result<RgbImage, String> {
    decode_ppm_p6_with_expected_dims(bytes, color_space, max_dim, max_pixels, None)
}

fn decode_ppm_p6_with_expected_dims(
    bytes: &[u8],
    color_space: ColorSpace,
    max_dim: u32,
    max_pixels: usize,
    expected_dims: Option<(u32, u32)>,
) -> Result<RgbImage, String> {
    if bytes.len() < 11 || &bytes[0..2] != b"P6" || !bytes[2].is_ascii_whitespace() {
        return Err("invalid PPM P6 magic header (expected 'P6' followed by whitespace)".into());
    }
    let mut pos = 2usize;
    let mut tokens: [u32; 3] = [0; 3];
    for tok_out in &mut tokens {
        // Skip whitespace and '#' comment lines
        loop {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return Err("malformed PPM P6 header integer token".into());
        }
        let s = std::str::from_utf8(&bytes[start..pos]).map_err(|_| "invalid PPM token")?;
        *tok_out = s
            .parse::<u32>()
            .map_err(|_| format!("PPM header integer overflow: '{s}'"))?;
    }
    // Single mandatory whitespace byte immediately following maxval (`255`)
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err("missing single whitespace separator after PPM P6 maxval".into());
    }
    pos += 1;

    let [width, height, maxval] = tokens;
    if width == 0 || height == 0 || width > max_dim || height > max_dim {
        return Err(format!(
            "PPM dimensions {width}x{height} invalid or exceed max_dim {max_dim}"
        ));
    }
    if let Some((w, h)) = expected_dims {
        if (width, height) != (w, h) {
            return Err(format!(
                "PPM dimensions {width}x{height} do not match camera {w}x{h}"
            ));
        }
    }
    if maxval != 255 {
        return Err(format!(
            "unsupported PPM maxval {maxval}: expected 8-bit 255"
        ));
    }
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("PPM pixel count overflow")?;
    if px_count > max_pixels {
        return Err(format!(
            "PPM pixel count {px_count} exceeds limit {max_pixels}"
        ));
    }
    let expected_body = px_count.checked_mul(3).ok_or("PPM byte count overflow")?;
    let body = &bytes[pos..];
    if body.len() != expected_body {
        return Err(format!(
            "PPM P6 payload byte length mismatch: got {}, expected {expected_body}",
            body.len()
        ));
    }
    let mut pixels = Vec::with_capacity(px_count);
    for chunk in body.chunks_exact(3) {
        pixels.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(RgbImage {
        width,
        height,
        color_space,
        pixels,
    })
}

/// Bounded file loader supporting `.ppm` (`PPM P6`) and `.rgb8` (`expected_dims` required for raw `.rgb8`).
pub fn load_bounded_rgb_image(
    path: &Path,
    format: &str,
    color_space: ColorSpace,
    expected_dims: Option<(u32, u32)>,
    max_file_bytes: usize,
    max_dim: u32,
) -> Result<RgbImage, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open candidate image '{}': {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err(format!(
            "candidate image '{}' is not a regular file",
            path.display()
        ));
    }
    let file_len = usize::try_from(meta.len()).map_err(|_| "candidate file too large")?;
    if file_len > max_file_bytes {
        return Err(format!(
            "candidate image '{}' ({file_len} bytes) exceeds max_candidate_bytes ({max_file_bytes})",
            path.display()
        ));
    }
    let mut bytes = Vec::with_capacity(file_len);
    file.take(file_len as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read candidate image '{}': {e}", path.display()))?;
    if bytes.len() != file_len {
        return Err(format!(
            "candidate image '{}' changed size while reading",
            path.display()
        ));
    }
    let max_pixels = (max_dim as usize)
        .checked_mul(max_dim as usize)
        .ok_or("candidate pixel limit overflow")?;
    let img = match format {
        "ppm" => decode_ppm_p6_with_expected_dims(
            &bytes,
            color_space,
            max_dim,
            max_pixels,
            expected_dims,
        )?,
        "rgb8" => {
            let (w, h) =
                expected_dims.ok_or("raw 'rgb8' format requires explicit width and height")?;
            if w == 0 || h == 0 || w > max_dim || h > max_dim {
                return Err(format!(
                    "raw rgb8 dimensions {w}x{h} exceed max_dim {max_dim}"
                ));
            }
            let px_count = (w as usize)
                .checked_mul(h as usize)
                .ok_or("rgb8 pixel overflow")?;
            let expected = px_count.checked_mul(3).ok_or("rgb8 byte overflow")?;
            if bytes.len() != expected {
                return Err(format!(
                    "raw rgb8 length mismatch on '{}': got {}, expected {expected}",
                    path.display(),
                    bytes.len()
                ));
            }
            let mut pixels = Vec::with_capacity(px_count);
            for chunk in bytes.chunks_exact(3) {
                pixels.push([chunk[0], chunk[1], chunk[2]]);
            }
            RgbImage {
                width: w,
                height: h,
                color_space,
                pixels,
            }
        }
        other => {
            return Err(format!(
                "unsupported candidate image format '{other}': expected 'ppm' or 'rgb8'"
            ))
        }
    };
    if let Some((ew, eh)) = expected_dims {
        if (img.width, img.height) != (ew, eh) {
            return Err(format!(
                "candidate image '{}' dimensions {}x{} do not match camera {}x{}",
                path.display(),
                img.width,
                img.height,
                ew,
                eh
            ));
        }
    }
    Ok(img)
}

/// Material families the procedural tile fallback recognises from words in a material name.
/// Names matching none of them (and the original `ceramic`, `cobalt` names) keep the earlier
/// patterns, so existing fixtures produce byte-identical tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialFamily {
    /// Cast or forged metal: low-frequency mottling plus fine pitting.
    Metal,
    /// Wired glass: faint waviness with an embedded square wire mesh.
    WiredGlass,
    /// Painted metal: orange-peel texture with chipped patches.
    Paint,
    /// Rubber, tar, felt: fine even noise.
    Rubber,
    /// Wood and timber: warped grain stripes.
    Wood,
    /// Stone, brick, concrete, plaster: speckle plus mottling.
    Masonry,
    /// Striated skeletal/mycelial muscle bellies: longitudinal myofibril bands plus cross-grain.
    Muscle,
    /// Tendon, sinew, fascia, bone, and chitin: taut collagen fibrils plus mineral micropores.
    SinewBone,
}

impl MaterialFamily {
    pub fn from_name(name: &str) -> Option<Self> {
        let n = name.to_ascii_lowercase();
        // Match explicit organic palette names, including their generated region and tint IDs.
        match n.split("--").next() {
            Some("striated_muscle") => return Some(Self::Muscle),
            Some("sinew_tendon" | "ossified_bone") => return Some(Self::SinewBone),
            _ => {}
        }
        let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
        if has(&["glass"]) {
            Some(Self::WiredGlass)
        } else if has(&["paint", "lacquer", "enamel_paint"]) {
            Some(Self::Paint)
        } else if has(&["iron", "steel", "metal", "wire", "rivet", "zinc", "chrome"]) {
            Some(Self::Metal)
        } else if has(&["rubber", "tar", "bitumen", "felt"]) {
            Some(Self::Rubber)
        } else if has(&["wood", "timber", "plank"]) {
            Some(Self::Wood)
        } else if has(&["stone", "brick", "concrete", "plaster", "masonry"]) {
            Some(Self::Masonry)
        } else {
            None
        }
    }
}

fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn hash3(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x
        .wrapping_mul(0x8da6_b343)
        .wrapping_add(y.wrapping_mul(0xd816_3841))
        .wrapping_add(seed.wrapping_mul(0xcb1a_b31f));
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Value noise on a `cells × cells` lattice that wraps at the tile edge (seamless), in `[0, 1)`.
fn periodic_value_noise(u: f32, v: f32, cells: u32, seed: u32) -> f32 {
    let (x, y) = (
        u.rem_euclid(1.0) * cells as f32,
        v.rem_euclid(1.0) * cells as f32,
    );
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (i0, j0) = (x0 as u32 % cells, y0 as u32 % cells);
    let (i1, j1) = ((i0 + 1) % cells, (j0 + 1) % cells);
    let a = hash3(i0, j0, seed);
    let b = hash3(i1, j0, seed);
    let c = hash3(i0, j1, seed);
    let d = hash3(i1, j1, seed);
    let top = a + sx * (b - a);
    let bot = c + sx * (d - c);
    top + sy * (bot - top)
}

/// Periodic fractal noise in roughly `[-0.5, 0.5]` (octaves double the lattice, so it stays seamless).
fn periodic_fbm(u: f32, v: f32, cells: u32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0f32, 1.0f32, 0.0f32);
    for o in 0..octaves {
        sum += amp * (periodic_value_noise(u, v, cells << o, seed.wrapping_add(o * 7919)) - 0.5);
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

/// Lighting-free multiplicative grain (mean close to 1.0) for a recognised material family.
fn family_grain(family: MaterialFamily, u: f32, v: f32, seed: u32) -> f32 {
    match family {
        MaterialFamily::Metal => {
            let mottle = periodic_fbm(u, v, 4, 3, seed);
            let pit = periodic_value_noise(u, v, 48, seed ^ 0x5bd1);
            let pits = if pit > 0.86 {
                -0.22 * (pit - 0.86) / 0.14
            } else {
                0.0
            };
            1.0 + 0.24 * mottle + pits + 0.02
        }
        MaterialFamily::WiredGlass => {
            // Square wire mesh, 8 cells per tile, ~1/14 of a cell wide, with a soft edge.
            let line = |t: f32| {
                let d = ((t * 8.0).fract() - 0.5).abs() * 2.0; // 1 at the wire, 0 mid-cell
                ((d - 0.86) / 0.14).clamp(0.0, 1.0)
            };
            let wire = line(u).max(line(v));
            let wave = periodic_fbm(u, v, 3, 2, seed);
            1.0 + 0.08 * wave - 0.45 * wire + 0.06
        }
        MaterialFamily::Paint => {
            let peel = periodic_fbm(u, v, 24, 2, seed);
            let chip = periodic_fbm(u, v, 5, 3, seed ^ 0x9e37);
            let chipped = if chip > 0.22 { -0.35 } else { 0.0 };
            1.0 + 0.05 * peel + chipped + 0.02
        }
        MaterialFamily::Rubber => 1.0 + 0.28 * periodic_fbm(u, v, 32, 2, seed),
        MaterialFamily::Wood => {
            let warp = periodic_fbm(u, v, 3, 2, seed);
            let grain = (std::f32::consts::TAU * (12.0 * v + 1.5 * warp)).sin();
            1.0 + 0.10 * grain + 0.10 * periodic_fbm(u, v, 6, 2, seed ^ 0x51ed)
        }
        MaterialFamily::Masonry => {
            let speck = periodic_value_noise(u, v, 64, seed) - 0.5;
            1.0 + 0.16 * periodic_fbm(u, v, 4, 3, seed ^ 0x2545) + 0.12 * speck
        }
        MaterialFamily::Muscle => {
            let warp = periodic_fbm(u, v, 3, 2, seed);
            let fibers = (std::f32::consts::TAU * (16.0 * u + 1.15 * warp)).sin();
            let sarcomere = (std::f32::consts::TAU * (28.0 * v + 0.65 * warp)).cos();
            let mottle = periodic_fbm(u, v, 6, 3, seed ^ 0x6d75);
            1.0 + 0.13 * fibers + 0.035 * sarcomere + 0.09 * mottle
        }
        MaterialFamily::SinewBone => {
            let warp = periodic_fbm(u, v, 4, 2, seed);
            let collagen = (std::f32::consts::TAU * (22.0 * u + 0.45 * warp)).cos();
            let pore = periodic_value_noise(u, v, 56, seed ^ 0x426f);
            let pores = if pore > 0.84 {
                -0.18 * (pore - 0.84) / 0.16
            } else {
                0.0
            };
            1.0 + 0.08 * collagen + 0.12 * periodic_fbm(u, v, 5, 3, seed ^ 0x7369) + pores + 0.015
        }
    }
}

/// Synthesize a deterministic, lighting-free, seamlessly tileable `size × size` material tile
/// anchored to `base_color` linear RGB (for `--procedural` smoke tests and `11.2` tile-only fallback).
pub fn synthesize_seamless_material_tile(
    material_name: &str,
    base_color_linear: [f32; 4],
    size: u32,
) -> RgbImage {
    use std::f32::consts::TAU;
    let n = size.max(16);
    let mut pixels = Vec::with_capacity((n as usize) * (n as usize));
    let base = [
        base_color_linear[0].clamp(0.005, 0.98),
        base_color_linear[1].clamp(0.005, 0.98),
        base_color_linear[2].clamp(0.005, 0.98),
    ];

    let family = MaterialFamily::from_name(material_name);
    let seed = fnv1a32(material_name.as_bytes());
    for y in 0..n {
        let v = (y as f32) / (n as f32);
        for x in 0..n {
            let u = (x as f32) / (n as f32);
            // Strictly periodic harmonics (`TAU * k * u`, `TAU * m * v`) so left/right & top/bottom edges match seamlessly!
            let grain = if material_name.contains("ceramic") {
                // Subtle glazed Timurid turquoise crackle/weave without directional lighting
                let c1 = (TAU * 4.0 * u + (TAU * 2.0 * v).sin() * 0.4).cos();
                let c2 = (TAU * 4.0 * v - (TAU * 2.0 * u).cos() * 0.4).cos();
                let micro = (TAU * 11.0 * u + TAU * 7.0 * v).sin();
                1.0 + 0.065 * (c1 * c2) + 0.025 * micro
            } else if material_name.contains("cobalt") {
                // Deep lapis-cobalt vitreous enamel mottling
                let m1 = (TAU * 3.0 * u + TAU * 5.0 * v).sin();
                let m2 = (TAU * 6.0 * u - TAU * 3.0 * v).cos();
                1.0 + 0.075 * m1 * m2
            } else if let Some(family) = family {
                family_grain(family, u, v, seed)
            } else {
                // Brushed / hammered bronze grain (mean gain = 1.0, lighting-free!)
                let brush = (TAU * 14.0 * v + 0.35 * (TAU * 3.0 * u).sin()).sin();
                let patina = (TAU * 3.0 * u).cos() * (TAU * 3.0 * v).sin();
                1.0 + 0.055 * brush + 0.045 * patina
            };
            let lin = [
                (base[0] * grain).clamp(0.0, 1.0),
                (base[1] * grain).clamp(0.0, 1.0),
                (base[2] * grain).clamp(0.0, 1.0),
            ];
            pixels.push(linear_to_srgb_rgb8(lin));
        }
    }
    RgbImage {
        width: n,
        height: n,
        color_space: ColorSpace::Srgb,
        pixels,
    }
}

#[cfg(test)]
mod family_tile_tests {
    use super::*;

    #[test]
    fn families_are_recognised_and_old_names_keep_their_patterns() {
        assert_eq!(
            MaterialFamily::from_name("cast_iron"),
            Some(MaterialFamily::Metal)
        );
        assert_eq!(
            MaterialFamily::from_name("wired_glass"),
            Some(MaterialFamily::WiredGlass)
        );
        assert_eq!(
            MaterialFamily::from_name("conduit_paint"),
            Some(MaterialFamily::Paint)
        );
        assert_eq!(
            MaterialFamily::from_name("striated_muscle--variant-shadow"),
            Some(MaterialFamily::Muscle)
        );
        for old in [
            "bronze",
            "ceramic",
            "cobalt",
            "sleeve_alloy",
            "void_proxy",
            "arm_tendon",
        ] {
            assert_eq!(MaterialFamily::from_name(old), None, "{old}");
        }
    }

    #[test]
    fn family_tiles_vary_stay_seamless_and_are_deterministic() {
        for name in [
            "cast_iron",
            "wired_glass",
            "conduit_paint",
            "rubber_gasket",
            "oak_plank",
            "brick",
            "striated_muscle",
            "sinew_tendon",
            "ossified_bone",
        ] {
            let a = synthesize_seamless_material_tile(name, [0.3, 0.3, 0.3, 1.0], 128);
            let b = synthesize_seamless_material_tile(name, [0.3, 0.3, 0.3, 1.0], 128);
            assert_eq!(a.pixels, b.pixels, "{name} not deterministic");
            let lum: Vec<f32> = a.pixels.iter().map(|p| f32::from(p[1])).collect();
            let mean = lum.iter().sum::<f32>() / lum.len() as f32;
            let sd = (lum.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / lum.len() as f32)
                .sqrt();
            assert!(sd > 2.0, "{name} tile is nearly flat (sd {sd})");
            // Seamless: the pattern at u = 1 (v = 1) equals the pattern at u = 0 (v = 0).
            let fam = MaterialFamily::from_name(name).unwrap();
            let seed = fnv1a32(name.as_bytes());
            for k in 0..64 {
                let t = k as f32 / 64.0;
                for (a0, a1) in [((0.0, t), (1.0, t)), ((t, 0.0), (t, 1.0))] {
                    let g0 = family_grain(fam, a0.0, a0.1, seed);
                    let g1 = family_grain(fam, a1.0, a1.1, seed);
                    assert!(
                        (g0 - g1).abs() < 1e-4,
                        "{name} not periodic at {a0:?}: {g0} vs {g1}"
                    );
                }
            }
        }
    }
}
