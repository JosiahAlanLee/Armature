//! Headless CPU orthographic rasterizer, diffusion conditioning pipeline, and
//! geometry comparison harness for `armature-core` v0.1 scenes.
//!
//! Coordinate and pass conventions (per `docs/scene-contract.md` and `docs/renderer-wave2.md`):
//! - World space is right-handed, `+X` forward, `+Y` left, `+Z` up, in map units (`32 units/m` in Null Run).
//! - Camera basis `(right, up, toward_camera)` is right-handed orthonormal:
//!   `right = normalize(up_hint × toward_camera)`, `up = normalize(toward_camera × right)`.
//! - Image `px` increases right (`0..width`), `py` increases down (`0..height`, so image `y` decreases up),
//!   sampled at pixel centers `(px + 0.5, py + 0.5)`.
//! - Linear depth is measured in map units from `sensor_origin = center + sensor_distance * toward_camera`
//!   positively along `-toward_camera` (smaller depth = closer to camera; background = `f32::INFINITY`
//!   with separate `silhouette` mask; never normalized silently per view).
//! - All outputs (`depth`, `normals`, `material_id`, `silhouette`, optional `flat_color`, and derived
//!   conditioning previews/masks) share the exact same visibility, clipping, top-left edge, and tie rule.

pub mod compare;
pub mod encode;
pub mod preview;

use armature_core::{cross, dot, sub, Limits, Role, Scene, Vec3};
use std::collections::BTreeSet;

/// Default working-buffer ceiling (`128 MiB`) covering retained view buffers plus peak encoder scratch/output.
pub const DEFAULT_MAX_WORKING_BYTES: usize = 128 * 1024 * 1024;
/// Default cumulative output ceiling (`512 MiB`) for a conditioning or comparison job.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 512 * 1024 * 1024;
/// Default cap on per-view grayscale material masks (`64`).
pub const DEFAULT_MAX_MATERIAL_MASKS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardinalView {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
}

impl CardinalView {
    pub const ALL: [Self; 6] = [
        Self::Front,
        Self::Back,
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Left => "left",
            Self::Right => "right",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }

    /// Unit vector from scene center toward the orthographic camera.
    pub const fn toward_camera(self) -> Vec3 {
        match self {
            Self::Front => [1.0, 0.0, 0.0],
            Self::Back => [-1.0, 0.0, 0.0],
            Self::Left => [0.0, 1.0, 0.0],
            Self::Right => [0.0, -1.0, 0.0],
            Self::Top => [0.0, 0.0, 1.0],
            Self::Bottom => [0.0, 0.0, -1.0],
        }
    }

    /// Default world up hint; top (`-X`) and bottom (`+X`) pitch continuously around `+Y` (`right`) from Front.
    pub const fn default_up_hint(self) -> Vec3 {
        match self {
            Self::Front | Self::Back | Self::Left | Self::Right => [0.0, 0.0, 1.0],
            Self::Top => [-1.0, 0.0, 0.0],
            Self::Bottom => [1.0, 0.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CullMode {
    /// Cull triangles not facing `+toward_camera` (enforces outward CCW contract).
    #[default]
    Back,
    /// Render both front and back faces (diagnostic use only).
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderLimits {
    pub scene: Limits,
    pub max_width: u32,
    pub max_height: u32,
    pub max_pixels: usize,
    /// Aggregate byte budget for concurrently live render passes plus peak encoder scratch/output buffers.
    pub max_working_bytes: usize,
    /// Cumulative worst-case output byte budget across all files written in a single export job.
    pub max_output_bytes: usize,
    /// Maximum number of per-material grayscale masks allowed per view.
    pub max_material_masks: usize,
}

impl Default for RenderLimits {
    fn default() -> Self {
        Self {
            scene: Limits::default(),
            max_width: 4096,
            max_height: 4096,
            max_pixels: 16_777_216,
            max_working_bytes: DEFAULT_MAX_WORKING_BYTES,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_material_masks: DEFAULT_MAX_MATERIAL_MASKS,
        }
    }
}

impl RenderLimits {
    /// Construct limits with an explicit working-buffer ceiling in bytes, scaling `max_output_bytes`
    /// upward proportionally when larger jobs are explicitly requested.
    pub fn with_max_working_bytes(mut self, max_working_bytes: usize) -> Self {
        self.max_working_bytes = max_working_bytes;
        let scaled_out = max_working_bytes.saturating_mul(4);
        if scaled_out > self.max_output_bytes {
            self.max_output_bytes = scaled_out;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    /// Exclude `Role::ShaderProxy` unless explicitly requested (`false` by default).
    pub include_shader_proxies: bool,
    /// Emit optional flat-shaded sRGB RGBA8 buffer from the same visibility test.
    pub flat_color: bool,
    /// Winding cull mode (`CullMode::Back` by default).
    pub cull_mode: CullMode,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            include_shader_proxies: false,
            flat_color: true,
            cull_mode: CullMode::Back,
        }
    }
}

/// Policy for selecting 1-based material IDs for optional per-material grayscale masks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum MaterialMaskSelection {
    #[default]
    None,
    /// Emit one grayscale mask per material ID referenced by renderable parts in the scene.
    UsedInScene,
    /// Emit grayscale masks for an explicit list of 1-based material IDs.
    SelectedIds(Vec<u32>),
}

/// Shared depth range policy for the 16-bit grayscale diffusion depth preview.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DepthPngRangeMode {
    /// Tight shared `[min_depth, max_depth]` across all renderable vertices over all six views.
    #[default]
    SharedSceneBounds,
    /// Shared `[near, far]` camera clip range across all six views.
    SharedCameraClip,
    /// Explicit caller-supplied shared `[min_depth, max_depth]` in map units.
    ExplicitShared { min_depth: f32, max_depth: f32 },
}

/// Configuration for six-view conditioning generation and encoding.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditioningOptions {
    pub render: RenderOptions,
    /// Emit `<view>_material_palette.png` (opaque RGB8 deterministic palette).
    pub material_palette_png: bool,
    /// Emit `<view>_depth_gray16.png` (shared-range lossless 16-bit grayscale depth).
    pub depth_gray16_png: bool,
    pub depth_range_mode: DepthPngRangeMode,
    /// Emit `<view>_normal_camera.png` (opaque RGB8 camera-space normal preview).
    pub camera_normals_png: bool,
    /// Optional per-ID grayscale material masks (`<view>_mask_mat_<id>_<name>.png`).
    pub material_masks: MaterialMaskSelection,
}

impl Default for ConditioningOptions {
    fn default() -> Self {
        Self {
            render: RenderOptions::default(),
            material_palette_png: true,
            depth_gray16_png: true,
            depth_range_mode: DepthPngRangeMode::SharedSceneBounds,
            camera_normals_png: false,
            material_masks: MaterialMaskSelection::None,
        }
    }
}

impl ConditioningOptions {
    /// Legacy R1 five-pass configuration (raw f32 depth, RGBA8 world normals, RGBA8 u32 IDs, silhouette, flat color).
    pub fn r1_legacy() -> Self {
        Self {
            render: RenderOptions::default(),
            material_palette_png: false,
            depth_gray16_png: false,
            depth_range_mode: DepthPngRangeMode::SharedSceneBounds,
            camera_normals_png: false,
            material_masks: MaterialMaskSelection::None,
        }
    }
}

/// Pre-allocation working-set and worst-case output estimate (in bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkingSetEstimate {
    pub pixels_per_view: usize,
    pub bytes_per_render_pass: usize,
    pub retained_views: usize,
    pub retained_pass_bytes: usize,
    pub peak_encoder_bytes: usize,
    pub total_working_bytes: usize,
    pub worst_case_output_bytes: usize,
    pub resolved_mask_count: usize,
}

/// Resolve and validate the sorted list of 1-based material IDs to export as grayscale masks.
pub fn resolve_material_mask_ids(
    scene: &Scene,
    include_shader_proxies: bool,
    selection: &MaterialMaskSelection,
    limits: RenderLimits,
) -> Result<Vec<u32>, String> {
    let max_id = u32::try_from(scene.materials.len()).map_err(|_| "material count overflow")?;
    let ids: Vec<u32> = match selection {
        MaterialMaskSelection::None => Vec::new(),
        MaterialMaskSelection::UsedInScene => {
            let mut set = BTreeSet::new();
            for p in &scene.parts {
                if p.role == Role::ShaderProxy && !include_shader_proxies {
                    continue;
                }
                for (_, material) in p.material_runs() {
                    let id = u32::try_from(material)
                        .ok()
                        .and_then(|m| m.checked_add(1))
                        .ok_or("material ID overflow")?;
                    set.insert(id);
                }
            }
            set.into_iter().collect()
        }
        MaterialMaskSelection::SelectedIds(raw) => {
            if raw.is_empty() {
                return Err("selected material mask ID list must not be empty".into());
            }
            let mut set = BTreeSet::new();
            for &id in raw {
                if id == 0 || id > max_id {
                    return Err(format!(
                        "material mask ID {id} out of range (valid IDs: 1..={max_id})"
                    ));
                }
                set.insert(id);
            }
            set.into_iter().collect()
        }
    };
    if ids.len() > limits.max_material_masks {
        return Err(format!(
            "material mask count ({}) exceeds max_material_masks ({})",
            ids.len(),
            limits.max_material_masks
        ));
    }
    Ok(ids)
}

pub(crate) fn checked_png_pass_peak_and_out(
    pixels: usize,
    width: usize,
    height: usize,
    bpp: usize,
    needs_staging_buf: bool,
) -> Result<(usize, usize), String> {
    // LZ77 fixed hash tables (`head` + `prev` = 2 * 32768 * 4 bytes = 256 KiB).
    const LZ77_TABLES: usize = 256 * 1024;
    let raw = pixels.checked_mul(bpp).ok_or("PNG raw byte overflow")?;
    let staging = if needs_staging_buf { raw } else { 0 };
    let filtered = raw
        .checked_add(height)
        .ok_or("PNG filtered byte overflow")?;
    let row_scratch = width
        .checked_mul(bpp)
        .and_then(|s| s.checked_mul(2))
        .ok_or("PNG row scratch overflow")?;
    // Worst-case Fixed-Huffman DEFLATE expansion is 9 bits per literal byte + headers.
    let compressed_bound = filtered
        .checked_add(filtered / 8)
        .and_then(|v| v.checked_add(1024))
        .ok_or("PNG output bound overflow")?;
    let peak = staging
        .checked_add(filtered)
        .and_then(|v| v.checked_add(row_scratch))
        .and_then(|v| v.checked_add(LZ77_TABLES))
        .and_then(|v| v.checked_add(compressed_bound))
        .ok_or("PNG working-set overflow")?;
    Ok((peak, compressed_bound))
}

pub(crate) fn check_bundle_output_budget(
    per_view_bytes: usize,
    num_views: usize,
    max_output_bytes: usize,
) -> Result<usize, String> {
    let bytes = per_view_bytes
        .checked_mul(num_views)
        .and_then(|v| v.checked_add(64 * 1024))
        .ok_or("cumulative output byte overflow")?;
    if bytes > max_output_bytes {
        return Err(format!(
            "worst-case output size ({:.2} MiB = {} B) exceeds max_output_bytes ({:.2} MiB = {} B); reduce output size or raise budget",
            bytes as f64 / (1024.0 * 1024.0),
            bytes,
            max_output_bytes as f64 / (1024.0 * 1024.0),
            max_output_bytes
        ));
    }
    Ok(bytes)
}

/// Estimate and validate memory + output byte budgets for rendering `retained_views` concurrently
/// (plus optional conditioning encoding across `num_output_views`).
pub fn estimate_working_set_bytes(
    dims: (u32, u32),
    view_counts: (usize, usize),
    cond: Option<&ConditioningOptions>,
    render_opts: RenderOptions,
    resolved_mask_count: usize,
    limits: RenderLimits,
) -> Result<WorkingSetEstimate, String> {
    let (width, height) = dims;
    let (retained_views, num_output_views) = view_counts;
    if width == 0 || height == 0 {
        return Err("image width and height must be non-zero".into());
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(format!(
            "requested dimensions {}x{} exceed max {}x{}",
            width, height, limits.max_width, limits.max_height
        ));
    }
    let w = usize::try_from(width).map_err(|_| "image width overflow")?;
    let h = usize::try_from(height).map_err(|_| "image height overflow")?;
    let pixels = w.checked_mul(h).ok_or("pixel count overflow")?;
    if pixels == 0 || pixels > limits.max_pixels {
        return Err(format!(
            "requested pixel count ({pixels}) exceeds max_pixels ({})",
            limits.max_pixels
        ));
    }
    if resolved_mask_count > limits.max_material_masks {
        return Err(format!(
            "material mask count ({resolved_mask_count}) exceeds max_material_masks ({})",
            limits.max_material_masks
        ));
    }

    // Per-RenderPass buffer bytes: depth(4) + normals(12) + material_id(4) + silhouette(1) [+ flat_color(4)].
    let per_px = 21usize + if render_opts.flat_color { 4 } else { 0 };
    let bytes_per_render_pass = pixels
        .checked_mul(per_px)
        .ok_or("per-view buffer byte overflow")?;
    let retained_pass_bytes = bytes_per_render_pass
        .checked_mul(retained_views)
        .ok_or("retained multi-view buffer byte overflow")?;

    let mut peak_encoder_bytes = 0usize;
    let mut per_view_out_bytes = 0usize;

    if let Some(c) = cond {
        // 1. Raw depth f32 (written via 64 KiB BufWriter or Vec<u8>; account full P*4 buffer ceiling).
        let depth_raw = pixels.checked_mul(4).ok_or("depth byte overflow")?;
        peak_encoder_bytes = peak_encoder_bytes.max(depth_raw);
        per_view_out_bytes = per_view_out_bytes
            .checked_add(depth_raw)
            .ok_or("output byte overflow")?;

        // 2. World normals RGBA8 (needs RGBA staging) + Material ID RGBA8 (needs RGBA staging).
        let (rgba_staged_peak, rgba_out) = checked_png_pass_peak_and_out(pixels, w, h, 4, true)?;
        peak_encoder_bytes = peak_encoder_bytes.max(rgba_staged_peak);
        per_view_out_bytes = per_view_out_bytes
            .checked_add(rgba_out)
            .and_then(|v| v.checked_add(rgba_out))
            .ok_or("output byte overflow")?;

        // 3. Silhouette Gray8 (reads silhouette buffer directly, no staging copy).
        let (gray8_peak, gray8_out) = checked_png_pass_peak_and_out(pixels, w, h, 1, false)?;
        peak_encoder_bytes = peak_encoder_bytes.max(gray8_peak);
        per_view_out_bytes = per_view_out_bytes
            .checked_add(gray8_out)
            .ok_or("output byte overflow")?;

        // 4. Optional flat_color RGBA8 (reads flat_color slice directly, no staging copy).
        if c.render.flat_color {
            let (fc_peak, fc_out) = checked_png_pass_peak_and_out(pixels, w, h, 4, false)?;
            peak_encoder_bytes = peak_encoder_bytes.max(fc_peak);
            per_view_out_bytes = per_view_out_bytes
                .checked_add(fc_out)
                .ok_or("output byte overflow")?;
        }

        // 5. Optional opaque RGB8 material palette preview (needs RGB8 staging).
        if c.material_palette_png {
            let (rgb_peak, rgb_out) = checked_png_pass_peak_and_out(pixels, w, h, 3, true)?;
            peak_encoder_bytes = peak_encoder_bytes.max(rgb_peak);
            per_view_out_bytes = per_view_out_bytes
                .checked_add(rgb_out)
                .ok_or("output byte overflow")?;
        }

        // 6. Optional Gray16 shared-range depth PNG (needs u16 staging).
        if c.depth_gray16_png {
            let (g16_peak, g16_out) = checked_png_pass_peak_and_out(pixels, w, h, 2, true)?;
            peak_encoder_bytes = peak_encoder_bytes.max(g16_peak);
            per_view_out_bytes = per_view_out_bytes
                .checked_add(g16_out)
                .ok_or("output byte overflow")?;
        }

        // 7. Optional opaque RGB8 camera-space normal preview (needs RGB8 staging).
        if c.camera_normals_png {
            let (cn_peak, cn_out) = checked_png_pass_peak_and_out(pixels, w, h, 3, true)?;
            peak_encoder_bytes = peak_encoder_bytes.max(cn_peak);
            per_view_out_bytes = per_view_out_bytes
                .checked_add(cn_out)
                .ok_or("output byte overflow")?;
        }

        // 8. Optional grayscale material masks (streamed 1 mask buffer at a time!).
        if resolved_mask_count > 0 {
            let (mask_peak, mask_out) = checked_png_pass_peak_and_out(pixels, w, h, 1, true)?;
            peak_encoder_bytes = peak_encoder_bytes.max(mask_peak);
            let masks_out_total = mask_out
                .checked_mul(resolved_mask_count)
                .ok_or("material masks output byte overflow")?;
            per_view_out_bytes = per_view_out_bytes
                .checked_add(masks_out_total)
                .ok_or("output byte overflow")?;
        }
    }

    let total_working_bytes = retained_pass_bytes
        .checked_add(peak_encoder_bytes)
        .ok_or("total working-set byte overflow")?;
    if total_working_bytes > limits.max_working_bytes {
        return Err(format!(
            "estimated working-buffer memory ({:.2} MiB = {} B) exceeds budget ({:.2} MiB = {} B); reduce --size or pass --max-memory-mib",
            total_working_bytes as f64 / (1024.0 * 1024.0),
            total_working_bytes,
            limits.max_working_bytes as f64 / (1024.0 * 1024.0),
            limits.max_working_bytes
        ));
    }

    let output_limit = if cond.is_some() {
        limits.max_output_bytes
    } else {
        usize::MAX
    };
    let worst_case_output_bytes =
        check_bundle_output_budget(per_view_out_bytes, num_output_views, output_limit)?;

    Ok(WorkingSetEstimate {
        pixels_per_view: pixels,
        bytes_per_render_pass,
        retained_views,
        retained_pass_bytes,
        peak_encoder_bytes,
        total_working_bytes,
        worst_case_output_bytes,
        resolved_mask_count,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub center: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub toward_camera: Vec3,
    pub up_hint: Vec3,
    /// World map units per pixel (uniform horizontal and vertical scale).
    pub pixel_size: f32,
    pub width: u32,
    pub height: u32,
    /// Distance in map units from `center` along `+toward_camera` to the depth=0 sensor plane.
    pub sensor_distance: f32,
    /// Near clip distance in map units from `sensor_origin` along `-toward_camera` (`near >= 0`).
    pub near: f32,
    /// Far clip distance in map units from `sensor_origin` along `-toward_camera` (`far > near`).
    pub far: f32,
}

pub(crate) fn finite_v3(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

pub(crate) fn normalize_v3(v: Vec3) -> Option<Vec3> {
    if !finite_v3(v) {
        return None;
    }
    let len2 = f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]);
    if !len2.is_finite() || len2 <= 1e-20 {
        return None;
    }
    let inv = 1.0 / len2.sqrt();
    Some([
        (f64::from(v[0]) * inv) as f32,
        (f64::from(v[1]) * inv) as f32,
        (f64::from(v[2]) * inv) as f32,
    ])
}

fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Camera {
    /// Construct an explicit orthographic camera using:
    /// `right = normalize(up_hint × toward_camera)` and `up = normalize(toward_camera × right)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_look(
        center: Vec3,
        toward_camera: Vec3,
        up_hint: Vec3,
        pixel_size: f32,
        width: u32,
        height: u32,
        sensor_distance: f32,
        near: f32,
        far: f32,
    ) -> Result<Self, String> {
        if !finite_v3(center) {
            return Err("non-finite camera center".into());
        }
        let toward = normalize_v3(toward_camera).ok_or("invalid toward_camera vector")?;
        let hint = normalize_v3(up_hint).ok_or("invalid up_hint vector")?;
        let right =
            normalize_v3(cross(hint, toward)).ok_or("up_hint is collinear with toward_camera")?;
        let up = normalize_v3(cross(toward, right))
            .ok_or("failed to construct orthonormal camera up vector")?;
        let cam = Self {
            center,
            right,
            up,
            toward_camera: toward,
            up_hint: hint,
            pixel_size,
            width,
            height,
            sensor_distance,
            near,
            far,
        };
        cam.validate_intrinsics()?;
        Ok(cam)
    }

    pub(crate) fn validate_intrinsics(&self) -> Result<(), String> {
        if !finite_v3(self.center)
            || !finite_v3(self.right)
            || !finite_v3(self.up)
            || !finite_v3(self.toward_camera)
            || !finite_v3(self.up_hint)
        {
            return Err("non-finite camera basis or center".into());
        }
        if self.width == 0 || self.height == 0 {
            return Err("camera width and height must be non-zero".into());
        }
        if !self.pixel_size.is_finite() || self.pixel_size <= 0.0 {
            return Err("camera pixel_size must be finite and positive".into());
        }
        if !self.sensor_distance.is_finite()
            || !self.near.is_finite()
            || !self.far.is_finite()
            || self.near < 0.0
            || self.near >= self.far
        {
            return Err("invalid camera sensor_distance or near/far clip range".into());
        }
        for (label, v) in [
            ("right", self.right),
            ("up", self.up),
            ("toward_camera", self.toward_camera),
        ] {
            let len = dot(v, v).sqrt();
            if (len - 1.0).abs() > 1e-4 {
                return Err(format!("camera {label} vector is not unit length"));
            }
        }
        if dot(self.right, self.up).abs() > 1e-4
            || dot(self.right, self.toward_camera).abs() > 1e-4
            || dot(self.up, self.toward_camera).abs() > 1e-4
        {
            return Err("camera basis is not orthogonal".into());
        }
        if dot(cross(self.up, self.toward_camera), self.right) < 0.999 {
            return Err("camera basis must satisfy right = up × toward_camera".into());
        }
        Ok(())
    }

    pub fn validate(&self, limits: RenderLimits) -> Result<usize, String> {
        self.validate_intrinsics()?;
        if self.width > limits.max_width || self.height > limits.max_height {
            return Err("requested image dimensions exceed RenderLimits".into());
        }
        let w = usize::try_from(self.width).map_err(|_| "image width overflow")?;
        let h = usize::try_from(self.height).map_err(|_| "image height overflow")?;
        let n_pixels = w.checked_mul(h).ok_or("pixel count overflow")?;
        if n_pixels == 0 || n_pixels > limits.max_pixels {
            return Err("requested pixel count exceeds RenderLimits".into());
        }
        Ok(n_pixels)
    }

    /// World-space center of the `depth = 0` orthographic sensor plane.
    pub fn sensor_origin(&self) -> Vec3 {
        [
            self.center[0] + self.sensor_distance * self.toward_camera[0],
            self.center[1] + self.sensor_distance * self.toward_camera[1],
            self.center[2] + self.sensor_distance * self.toward_camera[2],
        ]
    }

    /// Project a world-space point to `[img_x, img_y, linear_depth]`.
    pub fn project_point(&self, world: Vec3) -> [f32; 3] {
        let rel = sub(world, self.center);
        let u = dot(rel, self.right);
        let v = dot(rel, self.up);
        let t = dot(rel, self.toward_camera);
        let img_x = 0.5 * self.width as f32 + u / self.pixel_size;
        let img_y = 0.5 * self.height as f32 - v / self.pixel_size;
        let depth = self.sensor_distance - t;
        [img_x, img_y, depth]
    }

    /// Reproject pixel center `(px + 0.5, py + 0.5)` at `linear_depth` back to world space.
    pub fn unproject_pixel(&self, px: u32, py: u32, linear_depth: f32) -> Vec3 {
        let u = ((px as f32 + 0.5) - 0.5 * self.width as f32) * self.pixel_size;
        let v = (0.5 * self.height as f32 - (py as f32 + 0.5)) * self.pixel_size;
        let t = self.sensor_distance - linear_depth;
        [
            self.center[0] + u * self.right[0] + v * self.up[0] + t * self.toward_camera[0],
            self.center[1] + u * self.right[1] + v * self.up[1] + t * self.toward_camera[1],
            self.center[2] + u * self.right[2] + v * self.up[2] + t * self.toward_camera[2],
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FramingConfig {
    pub width: u32,
    pub height: u32,
    /// Uniform viewport span multiplier (`>= 1.0`) applied to the largest scene AABB extent.
    pub padding: f32,
    /// Extra front/back clearance in map units beyond the bounding-sphere radius.
    pub depth_margin: f32,
    pub top_up_hint: Vec3,
    pub bottom_up_hint: Vec3,
    pub include_shader_proxies: bool,
}

impl FramingConfig {
    pub fn square(size: u32) -> Self {
        Self {
            width: size,
            height: size,
            padding: 1.15,
            depth_margin: 2.0,
            top_up_hint: CardinalView::Top.default_up_hint(),
            bottom_up_hint: CardinalView::Bottom.default_up_hint(),
            include_shader_proxies: false,
        }
    }
}

/// Compute AABB `[min, max]` over renderable parts in `scene` according to `include_shader_proxies`.
pub fn scene_renderable_bounds(
    scene: &Scene,
    include_shader_proxies: bool,
) -> Result<(Vec3, Vec3), String> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any_part = false;
    for part in &scene.parts {
        if part.role == Role::ShaderProxy && !include_shader_proxies {
            continue;
        }
        any_part = true;
        for &p in &part.mesh.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if !any_part {
        return Err("scene has no renderable parts after ShaderProxy filtering".into());
    }
    Ok((lo, hi))
}

/// Build six cardinal orthographic cameras from an explicit world AABB `[lo, hi]`.
pub fn six_view_cameras_from_bounds(
    lo: Vec3,
    hi: Vec3,
    cfg: &FramingConfig,
    limits: RenderLimits,
) -> Result<[(CardinalView, Camera); 6], String> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err("framing width and height must be non-zero".into());
    }
    if !cfg.padding.is_finite() || cfg.padding < 1.0 {
        return Err("framing padding must be finite and >= 1.0".into());
    }
    if !cfg.depth_margin.is_finite() || cfg.depth_margin <= 0.0 {
        return Err("framing depth_margin must be finite and positive".into());
    }
    if !finite_v3(lo) || !finite_v3(hi) || lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] {
        return Err("invalid framing bounds".into());
    }

    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let max_ext = ext[0].max(ext[1]).max(ext[2]).max(1e-4);
    let min_dim = cfg.width.min(cfg.height) as f32;
    let pixel_size = (max_ext * cfg.padding) / min_dim;

    let half = [0.5 * ext[0], 0.5 * ext[1], 0.5 * ext[2]];
    let radius = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2])
        .sqrt()
        .max(1e-3);
    let sensor_distance = radius + cfg.depth_margin;
    let near = 0.0;
    let far = 2.0 * sensor_distance;

    let build = |cv: CardinalView| -> Result<(CardinalView, Camera), String> {
        let hint = match cv {
            CardinalView::Top => cfg.top_up_hint,
            CardinalView::Bottom => cfg.bottom_up_hint,
            _ => cv.default_up_hint(),
        };
        let cam = Camera::from_look(
            center,
            cv.toward_camera(),
            hint,
            pixel_size,
            cfg.width,
            cfg.height,
            sensor_distance,
            near,
            far,
        )?;
        cam.validate(limits)?;
        Ok((cv, cam))
    };

    Ok([
        build(CardinalView::Front)?,
        build(CardinalView::Back)?,
        build(CardinalView::Left)?,
        build(CardinalView::Right)?,
        build(CardinalView::Top)?,
        build(CardinalView::Bottom)?,
    ])
}

/// Compute six cardinal orthographic cameras sharing a single fixed world center,
/// `pixel_size`, `sensor_distance`, `near`, and `far` across all views.
pub fn six_view_cameras(
    scene: &Scene,
    cfg: &FramingConfig,
    limits: RenderLimits,
) -> Result<[(CardinalView, Camera); 6], String> {
    scene.validate(limits.scene)?;
    let (lo, hi) = scene_renderable_bounds(scene, cfg.include_shader_proxies)?;
    six_view_cameras_from_bounds(lo, hi, cfg, limits)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderPass {
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
    /// Linear depth in map units (`f32::INFINITY` on background).
    pub depth: Vec<f32>,
    /// World-space flat geometric unit normals (`[0.0; 3]` on background).
    pub normals: Vec<Vec3>,
    /// Material ID (`0` background, `material_index + 1` foreground).
    pub material_id: Vec<u32>,
    /// Foreground mask (`0` background, `255` foreground).
    pub silhouette: Vec<u8>,
    /// Optional flat-shaded sRGB RGBA8 buffer (`[0; 4]` on background).
    pub flat_color: Option<Vec<[u8; 4]>>,
    pub visible_triangles: usize,
    pub covered_pixels: usize,
}

#[derive(Clone, Copy)]
struct ClipVert {
    world: [f64; 3],
    depth: f64,
}

fn canonical_lerp_plane(a: ClipVert, b: ClipVert, plane_depth: f64) -> ClipVert {
    let (p0, p1) = if a.world <= b.world { (a, b) } else { (b, a) };
    let denom = p1.depth - p0.depth;
    let t = if denom.abs() <= 1e-18 {
        0.5
    } else {
        ((plane_depth - p0.depth) / denom).clamp(0.0, 1.0)
    };
    ClipVert {
        world: [
            p0.world[0] + t * (p1.world[0] - p0.world[0]),
            p0.world[1] + t * (p1.world[1] - p0.world[1]),
            p0.world[2] + t * (p1.world[2] - p0.world[2]),
        ],
        depth: plane_depth,
    }
}

fn clip_polygon_depth(poly: &[ClipVert], plane_depth: f64, keep_geq: bool) -> Vec<ClipVert> {
    if poly.is_empty() {
        return Vec::new();
    }
    let inside = |v: ClipVert| {
        if keep_geq {
            v.depth >= plane_depth
        } else {
            v.depth <= plane_depth
        }
    };
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let cur = poly[i];
        let nxt = poly[(i + 1) % poly.len()];
        let cur_in = inside(cur);
        let nxt_in = inside(nxt);
        if cur_in && nxt_in {
            out.push(nxt);
        } else if cur_in && !nxt_in {
            out.push(canonical_lerp_plane(cur, nxt, plane_depth));
        } else if !cur_in && nxt_in {
            out.push(canonical_lerp_plane(cur, nxt, plane_depth));
            out.push(nxt);
        }
    }
    out
}

/// Canonical 2D edge evaluation in top-down image space (`+x` right, `+y` down),
/// returning positive values inside a front-facing triangle.
#[inline]
fn canonical_edge_w(p: [f64; 2], q: [f64; 2], m: [f64; 2]) -> f64 {
    if p <= q {
        (p[0] - q[0]) * (m[1] - p[1]) - (p[1] - q[1]) * (m[0] - p[0])
    } else {
        -((q[0] - p[0]) * (m[1] - q[1]) - (q[1] - p[1]) * (m[0] - q[0]))
    }
}

#[inline]
fn is_top_or_left(p: [f64; 2], q: [f64; 2]) -> bool {
    let dx = q[0] - p[0];
    let dy = q[1] - p[1];
    dy > 0.0 || (dy == 0.0 && dx < 0.0)
}

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn shade_flat_rgba(
    base_color: [f32; 4],
    emissive: [f32; 3],
    normal: Vec3,
    camera: &Camera,
) -> [u8; 4] {
    let key_raw = [
        0.35 * camera.right[0] + 0.55 * camera.up[0] + 0.75 * camera.toward_camera[0],
        0.35 * camera.right[1] + 0.55 * camera.up[1] + 0.75 * camera.toward_camera[1],
        0.35 * camera.right[2] + 0.55 * camera.up[2] + 0.75 * camera.toward_camera[2],
    ];
    let key_dir = normalize_v3(key_raw).unwrap_or(camera.toward_camera);
    let ndotl = dot(normal, key_dir).max(0.0);
    let hemi = 0.5 * dot(normal, camera.up) + 0.5;
    let irradiance = 0.22 + 0.68 * ndotl + 0.14 * hemi;
    [
        linear_to_srgb_u8(base_color[0] * irradiance + emissive[0]),
        linear_to_srgb_u8(base_color[1] * irradiance + emissive[1]),
        linear_to_srgb_u8(base_color[2] * irradiance + emissive[2]),
        (base_color[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

/// Render a single orthographic view from explicit camera parameters, enforcing `limits.max_working_bytes`
/// before buffer allocation.
pub fn render_view(
    scene: &Scene,
    camera: &Camera,
    options: RenderOptions,
    limits: RenderLimits,
) -> Result<RenderPass, String> {
    render_view_internal(scene, camera, options, limits, false).map(|(pass, _)| pass)
}

/// Rasterize the usual pass plus exact scene part IDs from the same depth winner.
/// ID zero is background; a foreground ID is the original Scene::parts index + 1.
/// This opt-in buffer does not change legacy conditioning encodings or IDs.
pub fn render_view_with_part_ids(
    scene: &Scene,
    camera: &Camera,
    options: RenderOptions,
    limits: RenderLimits,
) -> Result<(RenderPass, Vec<u32>), String> {
    let (pass, ids) = render_view_internal(scene, camera, options, limits, true)?;
    Ok((pass, ids.ok_or("missing requested part ID buffer")?))
}

fn render_view_internal(
    scene: &Scene,
    camera: &Camera,
    options: RenderOptions,
    limits: RenderLimits,
    capture_part_ids: bool,
) -> Result<(RenderPass, Option<Vec<u32>>), String> {
    scene.validate(limits.scene)?;
    let n_pixels = camera.validate(limits)?;
    let estimate = estimate_working_set_bytes(
        (camera.width, camera.height),
        (1, 0),
        None,
        options,
        0,
        limits,
    )?;
    if capture_part_ids {
        let total = n_pixels
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(estimate.total_working_bytes))
            .ok_or("part ID working budget overflow")?;
        if total > limits.max_working_bytes {
            return Err("render pass with part IDs exceeds max_working_bytes".into());
        }
    }
    let mut part_ids = capture_part_ids.then(|| vec![0u32; n_pixels]);

    let mut depth_buf = vec![f32::INFINITY; n_pixels];
    let mut normals_buf = vec![[0.0f32; 3]; n_pixels];
    let mut mat_id_buf = vec![0u32; n_pixels];
    let mut silhouette_buf = vec![0u8; n_pixels];
    let mut color_buf = if options.flat_color {
        Some(vec![[0u8; 4]; n_pixels])
    } else {
        None
    };

    let center64 = camera.center.map(f64::from);
    let right64 = camera.right.map(f64::from);
    let up64 = camera.up.map(f64::from);
    let toward64 = camera.toward_camera.map(f64::from);
    let inv_px = 1.0 / f64::from(camera.pixel_size);
    let half_w = 0.5 * f64::from(camera.width);
    let half_h = 0.5 * f64::from(camera.height);
    let sensor_dist64 = f64::from(camera.sensor_distance);
    let near64 = f64::from(camera.near);
    let far64 = f64::from(camera.far);
    let w_usize = camera.width as usize;

    let project_xy = |world: [f64; 3]| -> [f64; 2] {
        let rel = [
            world[0] - center64[0],
            world[1] - center64[1],
            world[2] - center64[2],
        ];
        let u = dot64(rel, right64);
        let v = dot64(rel, up64);
        [half_w + u * inv_px, half_h - v * inv_px]
    };

    let mut visible_triangles = 0usize;

    for (part_index, part) in scene.parts.iter().enumerate() {
        if part.role == Role::ShaderProxy && !options.include_shader_proxies {
            continue;
        }
        let part_id = u32::try_from(part_index)
            .ok()
            .and_then(|i| i.checked_add(1))
            .ok_or("part ID overflow")?;
        let positions = &part.mesh.positions;

        for (ti, tri) in part.mesh.triangles.iter().enumerate() {
            let material_index = part.material_at(ti);
            let material = &scene.materials[material_index];
            let mat_id = u32::try_from(material_index)
                .ok()
                .and_then(|m| m.checked_add(1))
                .ok_or("material ID overflow")?;
            let a = positions[tri[0] as usize].map(f64::from);
            let b = positions[tri[1] as usize].map(f64::from);
            let c = positions[tri[2] as usize].map(f64::from);

            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let raw_n = cross64(e1, e2);
            let n_len2 = dot64(raw_n, raw_n);
            if !n_len2.is_finite() || n_len2 <= 1e-24 {
                continue;
            }
            let facing = dot64(raw_n, toward64);
            if options.cull_mode == CullMode::Back && facing <= 0.0 {
                continue;
            }

            let inv_n = 1.0 / n_len2.sqrt();
            let mut unit_n = [
                (raw_n[0] * inv_n) as f32,
                (raw_n[1] * inv_n) as f32,
                (raw_n[2] * inv_n) as f32,
            ];
            let shade_n = if facing < 0.0 {
                [-unit_n[0], -unit_n[1], -unit_n[2]]
            } else {
                unit_n
            };
            if let Some(renorm) = normalize_v3(unit_n) {
                unit_n = renorm;
            }
            let flat_rgba = if options.flat_color {
                shade_flat_rgba(material.base_color, material.emissive, shade_n, camera)
            } else {
                [0; 4]
            };

            let make_cv = |w: [f64; 3]| -> ClipVert {
                let rel = [w[0] - center64[0], w[1] - center64[1], w[2] - center64[2]];
                ClipVert {
                    world: w,
                    depth: sensor_dist64 - dot64(rel, toward64),
                }
            };

            let initial = if facing >= 0.0 {
                [make_cv(a), make_cv(b), make_cv(c)]
            } else {
                [make_cv(a), make_cv(c), make_cv(b)]
            };

            let clipped_near = clip_polygon_depth(&initial, near64, true);
            if clipped_near.len() < 3 {
                continue;
            }
            let clipped = clip_polygon_depth(&clipped_near, far64, false);
            if clipped.len() < 3 {
                continue;
            }

            visible_triangles += 1;

            let v0 = clipped[0];
            let p0 = project_xy(v0.world);
            for idx_fan in 1..(clipped.len() - 1) {
                let v1 = clipped[idx_fan];
                let v2 = clipped[idx_fan + 1];
                let p1 = project_xy(v1.world);
                let p2 = project_xy(v2.world);

                let area2 = canonical_edge_w(p0, p1, p2);
                if !area2.is_finite() || area2 <= 0.0 {
                    continue;
                }
                let inv_area2 = 1.0 / area2;

                let min_x = p0[0].min(p1[0]).min(p2[0]);
                let max_x = p0[0].max(p1[0]).max(p2[0]);
                let min_y = p0[1].min(p1[1]).min(p2[1]);
                let max_y = p0[1].max(p1[1]).max(p2[1]);

                if max_x < 0.5
                    || min_x > f64::from(camera.width) - 0.5
                    || max_y < 0.5
                    || min_y > f64::from(camera.height) - 0.5
                {
                    continue;
                }

                let px0 = (min_x - 0.5).ceil().max(0.0) as u32;
                let px1 = (max_x - 0.5).floor().min(f64::from(camera.width - 1)) as u32;
                let py0 = (min_y - 0.5).ceil().max(0.0) as u32;
                let py1 = (max_y - 0.5).floor().min(f64::from(camera.height - 1)) as u32;

                if px0 > px1 || py0 > py1 {
                    continue;
                }

                let tl01 = is_top_or_left(p0, p1);
                let tl12 = is_top_or_left(p1, p2);
                let tl20 = is_top_or_left(p2, p0);

                for py in py0..=py1 {
                    let cy = f64::from(py) + 0.5;
                    let row_offset = py as usize * w_usize;
                    for px in px0..=px1 {
                        let m = [f64::from(px) + 0.5, cy];

                        let w12 = canonical_edge_w(p1, p2, m);
                        if w12 < 0.0 || (w12 == 0.0 && !tl12) {
                            continue;
                        }
                        let w20 = canonical_edge_w(p2, p0, m);
                        if w20 < 0.0 || (w20 == 0.0 && !tl20) {
                            continue;
                        }
                        let w01 = canonical_edge_w(p0, p1, m);
                        if w01 < 0.0 || (w01 == 0.0 && !tl01) {
                            continue;
                        }

                        let l0 = w12 * inv_area2;
                        let l1 = w20 * inv_area2;
                        let l2 = w01 * inv_area2;
                        let d = (l0 * v0.depth + l1 * v1.depth + l2 * v2.depth).clamp(near64, far64)
                            as f32;

                        let pix = row_offset + px as usize;
                        if d < depth_buf[pix] {
                            depth_buf[pix] = d;
                            normals_buf[pix] = unit_n;
                            mat_id_buf[pix] = mat_id;
                            if let Some(ids) = part_ids.as_mut() {
                                ids[pix] = part_id;
                            }
                            silhouette_buf[pix] = 255;
                            if let Some(cb) = color_buf.as_mut() {
                                cb[pix] = flat_rgba;
                            }
                        }
                    }
                }
            }
        }
    }

    let covered_pixels = silhouette_buf.iter().filter(|&&s| s != 0).count();

    Ok((
        RenderPass {
            camera: *camera,
            width: camera.width,
            height: camera.height,
            depth: depth_buf,
            normals: normals_buf,
            material_id: mat_id_buf,
            silhouette: silhouette_buf,
            flat_color: color_buf,
            visible_triangles,
            covered_pixels,
        },
        part_ids,
    ))
}

/// Render all six cardinal conditioning views in memory, enforcing the aggregate six-view
/// working-buffer budget (`6 * bytes_per_render_pass <= limits.max_working_bytes`) before rendering.
pub fn render_six_views(
    scene: &Scene,
    cfg: &FramingConfig,
    options: RenderOptions,
    limits: RenderLimits,
) -> Result<[(CardinalView, RenderPass); 6], String> {
    let mut cfg_aligned = *cfg;
    cfg_aligned.include_shader_proxies = options.include_shader_proxies;
    estimate_working_set_bytes(
        (cfg_aligned.width, cfg_aligned.height),
        (6, 0),
        None,
        options,
        0,
        limits,
    )?;
    let cams = six_view_cameras(scene, &cfg_aligned, limits)?;
    Ok([
        (cams[0].0, render_view(scene, &cams[0].1, options, limits)?),
        (cams[1].0, render_view(scene, &cams[1].1, options, limits)?),
        (cams[2].0, render_view(scene, &cams[2].1, options, limits)?),
        (cams[3].0, render_view(scene, &cams[3].1, options, limits)?),
        (cams[4].0, render_view(scene, &cams[4].1, options, limits)?),
        (cams[5].0, render_view(scene, &cams[5].1, options, limits)?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::{Material, Mesh, Part};

    fn base_materials() -> Vec<Material> {
        vec![
            Material {
                name: "mat_1".into(),
                base_color: [0.8, 0.2, 0.1, 1.0],
                emissive: [0.0; 3],
                metallic: 0.5,
                roughness: 0.4,
            },
            Material {
                name: "mat_2".into(),
                base_color: [0.1, 0.7, 0.3, 1.0],
                emissive: [0.0; 3],
                metallic: 0.1,
                roughness: 0.6,
            },
            Material {
                name: "mat_3".into(),
                base_color: [0.1, 0.2, 0.9, 1.0],
                emissive: [0.0; 3],
                metallic: 0.2,
                roughness: 0.3,
            },
        ]
    }

    fn front_test_camera(width: u32, height: u32, pixel_size: f32) -> Camera {
        Camera::from_look(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            pixel_size,
            width,
            height,
            20.0,
            1.0,
            40.0,
        )
        .unwrap()
    }

    fn closed_six_face_cube_scene() -> Scene {
        let materials: Vec<Material> = (0..6)
            .map(|i| Material {
                name: format!("face_mat_{i}"),
                base_color: [0.15 * (i as f32 + 1.0), 0.3, 0.5, 1.0],
                emissive: [0.0; 3],
                metallic: 0.2,
                roughness: 0.5,
            })
            .collect();
        let faces: [(&str, usize, [Vec3; 4]); 6] = [
            (
                "pos_x",
                0,
                [[4., -4., -4.], [4., 4., -4.], [4., 4., 4.], [4., -4., 4.]],
            ),
            (
                "neg_x",
                1,
                [
                    [-4., 4., -4.],
                    [-4., -4., -4.],
                    [-4., -4., 4.],
                    [-4., 4., 4.],
                ],
            ),
            (
                "pos_y",
                2,
                [[4., 4., -4.], [-4., 4., -4.], [-4., 4., 4.], [4., 4., 4.]],
            ),
            (
                "neg_y",
                3,
                [
                    [-4., -4., -4.],
                    [4., -4., -4.],
                    [4., -4., 4.],
                    [-4., -4., 4.],
                ],
            ),
            (
                "pos_z",
                4,
                [[-4., -4., 4.], [4., -4., 4.], [4., 4., 4.], [-4., 4., 4.]],
            ),
            (
                "neg_z",
                5,
                [
                    [-4., 4., -4.],
                    [4., 4., -4.],
                    [4., -4., -4.],
                    [-4., -4., -4.],
                ],
            ),
        ];
        let parts = faces
            .into_iter()
            .map(|(name, mat, q)| Part {
                name: name.into(),
                material: mat,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: q.to_vec(),
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                },
            })
            .collect();
        Scene { materials, parts }
    }

    fn single_closed_box_mesh(h: f32) -> Mesh {
        let p = [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ];
        let tris = vec![
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
            [2, 3, 7],
            [2, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [4, 5, 6],
            [4, 6, 7],
            [3, 2, 1],
            [3, 1, 0],
        ];
        let m = Mesh {
            positions: p.to_vec(),
            triangles: tris,
        };
        assert!(m.closed_edges() && m.signed_volume() > 0.0);
        m
    }

    #[test]
    fn overlapping_triangles_and_deterministic_tie_break() {
        let cam = front_test_camera(32, 32, 0.5);
        let scene = Scene {
            materials: base_materials(),
            parts: vec![
                Part {
                    name: "far_plate".into(),
                    material: 0,
                    face_materials: Vec::new(),
                    role: Role::Surface,
                    attachment: None,
                    mesh: Mesh {
                        positions: vec![
                            [2.0, -4.0, -4.0],
                            [2.0, 4.0, -4.0],
                            [2.0, 4.0, 4.0],
                            [2.0, -4.0, 4.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
                Part {
                    name: "near_first".into(),
                    material: 1,
                    face_materials: Vec::new(),
                    role: Role::Surface,
                    attachment: None,
                    mesh: Mesh {
                        positions: vec![
                            [6.0, -2.0, -2.0],
                            [6.0, 2.0, -2.0],
                            [6.0, 2.0, 2.0],
                            [6.0, -2.0, 2.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
                Part {
                    name: "near_coplanar_second".into(),
                    material: 2,
                    face_materials: Vec::new(),
                    role: Role::Surface,
                    attachment: None,
                    mesh: Mesh {
                        positions: vec![
                            [6.0, -2.0, -2.0],
                            [6.0, 2.0, -2.0],
                            [6.0, 2.0, 2.0],
                            [6.0, -2.0, 2.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
            ],
        };
        let pass = render_view(
            &scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        let center_idx = 16 * 32 + 16;
        assert_eq!(pass.silhouette[center_idx], 255);
        assert!((pass.depth[center_idx] - 14.0).abs() < 1e-5);
        assert_eq!(pass.material_id[center_idx], 2);

        let outer_idx = 16 * 32 + 10;
        assert_eq!(pass.silhouette[outer_idx], 255);
        assert!((pass.depth[outer_idx] - 18.0).abs() < 1e-5);
        assert_eq!(pass.material_id[outer_idx], 1);
    }

    #[test]
    fn winding_culls_backfaces_and_accepts_outward_ccw() {
        let cam = front_test_camera(16, 16, 1.0);
        let cw_scene = Scene {
            materials: base_materials(),
            parts: vec![Part {
                name: "backfacing".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![[0.0, -4.0, -4.0], [0.0, -4.0, 4.0], [0.0, 4.0, 4.0]],
                    triangles: vec![[0, 1, 2]],
                },
            }],
        };
        let culled = render_view(
            &cw_scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        assert_eq!(culled.covered_pixels, 0);
        assert!(culled.depth.iter().all(|d| d.is_infinite()));
        assert!(culled.material_id.iter().all(|&id| id == 0));

        let unculled = render_view(
            &cw_scene,
            &cam,
            RenderOptions {
                cull_mode: CullMode::None,
                ..RenderOptions::default()
            },
            RenderLimits::default(),
        )
        .unwrap();
        assert!(unculled.covered_pixels > 0);
        let hit = unculled.silhouette.iter().position(|&s| s != 0).unwrap();
        assert_eq!(unculled.normals[hit], [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn explicit_near_far_and_viewport_clipping() {
        let cam = Camera::from_look(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            20,
            20,
            20.0,
            12.0,
            28.0,
        )
        .unwrap();
        let scene = Scene {
            materials: base_materials(),
            parts: vec![Part {
                name: "slanted_slab".into(),
                material: 2,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![
                        [14.0, -50.0, -8.0],
                        [14.0, 50.0, -8.0],
                        [-14.0, 50.0, 8.0],
                        [-14.0, -50.0, 8.0],
                    ],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                },
            }],
        };
        let pass = render_view(
            &scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        assert!(pass.covered_pixels > 0);
        for i in 0..pass.depth.len() {
            if pass.silhouette[i] != 0 {
                assert!(
                    pass.depth[i] >= 12.0 && pass.depth[i] <= 28.0,
                    "depth out of clip bounds: {}",
                    pass.depth[i]
                );
                assert_eq!(pass.material_id[i], 3);
            } else {
                assert!(pass.depth[i].is_infinite());
                assert_eq!(pass.material_id[i], 0);
            }
        }
    }

    #[test]
    fn shared_edges_and_closed_fixture_have_zero_unexpected_holes() {
        let cam = front_test_camera(20, 20, 1.0);
        let scene = Scene {
            materials: base_materials(),
            parts: vec![Part {
                name: "tessellated_plate".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![
                        [0.0, -5.5, -5.5],
                        [0.0, -0.5, -5.5],
                        [0.0, 5.5, -5.5],
                        [0.0, -5.5, 0.5],
                        [0.0, -0.5, 0.5],
                        [0.0, 5.5, 0.5],
                        [0.0, -5.5, 5.5],
                        [0.0, -0.5, 5.5],
                        [0.0, 5.5, 5.5],
                    ],
                    triangles: vec![
                        [0, 1, 4],
                        [0, 4, 3],
                        [1, 2, 5],
                        [1, 5, 4],
                        [3, 4, 7],
                        [3, 7, 6],
                        [4, 5, 8],
                        [4, 8, 7],
                    ],
                },
            }],
        };
        let pass = render_view(
            &scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        for py in 5..=14 {
            for px in 5..=14 {
                let idx = py * 20 + px;
                assert_eq!(pass.silhouette[idx], 255, "crack at ({px}, {py})");
                assert!((pass.depth[idx] - 20.0).abs() < 1e-6);
            }
        }

        let box_scene = Scene {
            materials: base_materials(),
            parts: vec![Part {
                name: "closed_box".into(),
                material: 1,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: single_closed_box_mesh(5.0),
            }],
        };
        let oblique_cam = Camera::from_look(
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            0.25,
            96,
            96,
            25.0,
            1.0,
            50.0,
        )
        .unwrap();
        let ob_pass = render_view(
            &box_scene,
            &oblique_cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        assert!(ob_pass.covered_pixels > 1500);
        for py in 0..96usize {
            let row = &ob_pass.silhouette[py * 96..(py + 1) * 96];
            if let (Some(first), Some(last)) = (
                row.iter().position(|&s| s != 0),
                row.iter().rposition(|&s| s != 0),
            ) {
                assert!(
                    row[first..=last].iter().all(|&s| s == 255),
                    "interior hole on row {py}"
                );
            }
        }
    }

    #[test]
    fn exact_depth_id_and_world_reprojection() {
        let cam = front_test_camera(64, 64, 0.25);
        let pt = |y: f32, z: f32| -> Vec3 { [3.0 + 0.25 * y - 0.125 * z, y, z] };
        let scene = Scene {
            materials: base_materials(),
            parts: vec![Part {
                name: "tilted_plate".into(),
                material: 2,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![pt(-5.0, -5.0), pt(5.0, -5.0), pt(5.0, 5.0), pt(-5.0, 5.0)],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                },
            }],
        };
        let pass = render_view(
            &scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        for (px, py) in [(32u32, 32u32), (20, 25), (44, 39), (18, 42)] {
            let idx = (py * 64 + px) as usize;
            assert_eq!(pass.silhouette[idx], 255);
            assert_eq!(pass.material_id[idx], 3);
            let world = cam.unproject_pixel(px, py, pass.depth[idx]);
            let expected_x = 3.0 + 0.25 * world[1] - 0.125 * world[2];
            assert!(
                (world[0] - expected_x).abs() < 1e-4,
                "reprojection mismatch: {world:?} vs {expected_x}"
            );
            let reproj = cam.project_point(world);
            assert!((reproj[0] - (px as f32 + 0.5)).abs() < 1e-4);
            assert!((reproj[1] - (py as f32 + 0.5)).abs() < 1e-4);
            assert!((reproj[2] - pass.depth[idx]).abs() < 1e-4);
        }
    }

    #[test]
    fn shader_proxy_excluded_by_default_and_optional_including_framing() {
        let cam = front_test_camera(16, 16, 1.0);
        let scene = Scene {
            materials: base_materials(),
            parts: vec![
                Part {
                    name: "armor_surface".into(),
                    material: 0,
                    face_materials: Vec::new(),
                    role: Role::Surface,
                    attachment: None,
                    mesh: Mesh {
                        positions: vec![
                            [0.0, -4.0, -4.0],
                            [0.0, 4.0, -4.0],
                            [0.0, 4.0, 4.0],
                            [0.0, -4.0, 4.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
                Part {
                    name: "aura_proxy".into(),
                    material: 1,
                    face_materials: Vec::new(),
                    role: Role::ShaderProxy,
                    attachment: None,
                    mesh: Mesh {
                        positions: vec![
                            [5.0, -20.0, -20.0],
                            [5.0, 20.0, -20.0],
                            [5.0, 20.0, 20.0],
                            [5.0, -20.0, 20.0],
                        ],
                        triangles: vec![[0, 1, 2], [0, 2, 3]],
                    },
                },
            ],
        };
        let default_pass = render_view(
            &scene,
            &cam,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        let c = 8 * 16 + 8;
        assert_eq!(default_pass.material_id[c], 1);
        assert!((default_pass.depth[c] - 20.0).abs() < 1e-5);

        let with_proxy = render_view(
            &scene,
            &cam,
            RenderOptions {
                include_shader_proxies: true,
                ..RenderOptions::default()
            },
            RenderLimits::default(),
        )
        .unwrap();
        assert_eq!(with_proxy.material_id[c], 2);
        assert!((with_proxy.depth[c] - 15.0).abs() < 1e-5);

        // Verify framing excludes ShaderProxy bounds unless include_shader_proxies is set.
        let mut cfg = FramingConfig::square(64);
        let cams_no_proxy = six_view_cameras(&scene, &cfg, RenderLimits::default()).unwrap();
        cfg.include_shader_proxies = true;
        let cams_with_proxy = six_view_cameras(&scene, &cfg, RenderLimits::default()).unwrap();
        assert!(cams_with_proxy[0].1.pixel_size > cams_no_proxy[0].1.pixel_size * 2.0);
    }

    #[test]
    fn six_camera_orientations_and_shared_framing() {
        let scene = closed_six_face_cube_scene();
        let cfg = FramingConfig::square(64);
        let views = render_six_views(
            &scene,
            &cfg,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();

        let ref_cam = views[0].1.camera;
        let expected: [(CardinalView, u32, Vec3); 6] = [
            (CardinalView::Front, 1, [1.0, 0.0, 0.0]),
            (CardinalView::Back, 2, [-1.0, 0.0, 0.0]),
            (CardinalView::Left, 3, [0.0, 1.0, 0.0]),
            (CardinalView::Right, 4, [0.0, -1.0, 0.0]),
            (CardinalView::Top, 5, [0.0, 0.0, 1.0]),
            (CardinalView::Bottom, 6, [0.0, 0.0, -1.0]),
        ];
        for ((cv, pass), (exp_cv, exp_id, exp_n)) in views.iter().zip(expected.iter()) {
            assert_eq!(cv, exp_cv);
            assert_eq!(pass.camera.center, ref_cam.center);
            assert_eq!(pass.camera.pixel_size, ref_cam.pixel_size);
            assert_eq!(pass.camera.sensor_distance, ref_cam.sensor_distance);
            assert_eq!(pass.camera.near, ref_cam.near);
            assert_eq!(pass.camera.far, ref_cam.far);

            let mid = 32 * 64 + 32;
            assert_eq!(pass.silhouette[mid], 255);
            assert_eq!(pass.material_id[mid], *exp_id);
            assert_eq!(pass.normals[mid], *exp_n);
        }
        let front_cam = views[0].1.camera;
        assert_eq!(front_cam.right, [0.0, 1.0, 0.0]);
        assert_eq!(front_cam.up, [0.0, 0.0, 1.0]);
        let p_high_z = front_cam.project_point([0.0, 0.0, 3.0]);
        let p_low_z = front_cam.project_point([0.0, 0.0, -3.0]);
        assert!(
            p_high_z[1] < p_low_z[1],
            "image y must decrease as world +up increases"
        );
    }

    #[test]
    fn deterministic_cuirass_output_and_lossless_png_roundtrip() {
        let scene = armature_geometry::cuirass(false).unwrap();
        let cfg = FramingConfig::square(128);
        let run1 = render_six_views(
            &scene,
            &cfg,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        let run2 = render_six_views(
            &scene,
            &cfg,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap();
        assert_eq!(run1, run2);

        for (_, pass) in &run1 {
            assert!(pass.covered_pixels > 0);
            let fc = pass.flat_color.as_ref().unwrap();
            for (i, rgba) in fc.iter().enumerate() {
                let fg = pass.silhouette[i] != 0;
                assert_eq!(fg, pass.depth[i].is_finite());
                assert_eq!(fg, pass.material_id[i] != 0);
                assert_eq!(fg, pass.normals[i] != [0.0, 0.0, 0.0]);
                assert_eq!(fg, rgba[3] != 0);
            }
            let png_id = encode::encode_material_id_png(pass).unwrap();
            assert_eq!(png_id, encode::encode_material_id_png(pass).unwrap());
            let (w, h, decoded_ids) = encode::decode_material_id_png(&png_id).unwrap();
            assert_eq!((w, h), (128, 128));
            assert_eq!(decoded_ids, pass.material_id);
        }
    }

    #[test]
    fn bounded_oversized_and_aggregate_byte_budgets_enforced() {
        let scene = closed_six_face_cube_scene();
        // 1024x1024 streaming conditioning fits comfortably inside default 128 MiB budget:
        let est_1024_stream = estimate_working_set_bytes(
            (1024, 1024),
            (1, 6),
            Some(&ConditioningOptions::default()),
            RenderOptions::default(),
            3,
            RenderLimits::default(),
        )
        .unwrap();
        assert!(est_1024_stream.total_working_bytes < DEFAULT_MAX_WORKING_BYTES);

        // 1024x1024 *retained* six-view (6 * 25 MiB = 150 MiB) exceeds default 128 MiB budget!
        let cfg_1024 = FramingConfig::square(1024);
        let err_retained = render_six_views(
            &scene,
            &cfg_1024,
            RenderOptions::default(),
            RenderLimits::default(),
        )
        .unwrap_err();
        assert!(err_retained.contains("exceeds budget"), "{err_retained}");

        // Tight custom byte budget rejects even small render before allocating:
        let tiny_budget = RenderLimits::default().with_max_working_bytes(4096);
        let cam_64 = front_test_camera(64, 64, 0.5);
        assert!(render_view(&scene, &cam_64, RenderOptions::default(), tiny_budget).is_err());

        // 4096x4096 single view (400 MiB) rejected under 128 MiB default without allocating:
        let cam_4096 = Camera::from_look(
            [0.; 3],
            [1., 0., 0.],
            [0., 0., 1.],
            0.05,
            4096,
            4096,
            20.,
            0.,
            40.,
        )
        .unwrap();
        assert!(render_view(
            &scene,
            &cam_4096,
            RenderOptions::default(),
            RenderLimits::default()
        )
        .is_err());

        // Invalid camera parameters:
        assert!(Camera::from_look(
            [0.; 3],
            [1., 0., 0.],
            [0., 0., 1.],
            0.1,
            0,
            64,
            10.,
            0.,
            20.
        )
        .is_err());
        assert!(Camera::from_look(
            [0.; 3],
            [0., 0., 1.],
            [0., 0., 1.],
            0.1,
            64,
            64,
            10.,
            0.,
            20.
        )
        .is_err());
        assert!(Camera::from_look(
            [0.; 3],
            [1., 0., 0.],
            [0., 0., 1.],
            0.1,
            64,
            64,
            10.,
            20.,
            10.
        )
        .is_err());
        assert!(Camera::from_look(
            [0.; 3],
            [1., 0., 0.],
            [0., 0., 1.],
            f32::NAN,
            64,
            64,
            10.,
            0.,
            20.
        )
        .is_err());
    }
}
