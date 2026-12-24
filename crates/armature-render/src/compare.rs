//! Shared-camera geometry comparison, silhouette IoU, joint depth-error telemetry,
//! out-of-frame detection, and lossless difference-mask generation (Wave 2 W2-R4).

use crate::{
    check_bundle_output_budget, checked_png_pass_peak_and_out,
    encode::{fmt_v3, png_rgb8, publish_staged_dir},
    estimate_working_set_bytes, render_view, scene_renderable_bounds, six_view_cameras_from_bounds,
    Camera, CardinalView, FramingConfig, RenderLimits, RenderOptions, RenderPass,
};
use armature_core::{Role, Scene, Vec3};
use std::fs;
use std::path::Path;

/// Background color (`neither`) in `<view>_diff_mask.png`.
pub const DIFF_BG_RGB: [u8; 3] = [16, 18, 22];
/// Overlap color (`reference && candidate`) in `<view>_diff_mask.png`.
pub const DIFF_OVERLAP_RGB: [u8; 3] = [64, 196, 120];
/// Reference-only color (`reference && !candidate`) in `<view>_diff_mask.png`.
pub const DIFF_REF_ONLY_RGB: [u8; 3] = [232, 92, 74];
/// Candidate-only color (`!reference && candidate`) in `<view>_diff_mask.png`.
pub const DIFF_CAND_ONLY_RGB: [u8; 3] = [78, 148, 242];

/// Policy for deriving the shared six-view camera framing across reference and candidate scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FramingPolicy {
    /// Derive shared center, `pixel_size`, and depth bounds from the union AABB of both scenes.
    #[default]
    UnionBounds,
    /// Derive shared center, `pixel_size`, and depth bounds strictly from the reference scene AABB.
    ReferenceBounds,
}

impl FramingPolicy {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::UnionBounds => "union_bounds",
            Self::ReferenceBounds => "reference_bounds",
        }
    }
}

/// Explicit empty/disjoint overlap classification so no-overlap cases are never confused with zero depth error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapStatus {
    /// Neither reference nor candidate has any foreground pixels in this view (`silhouette_iou = None`).
    BothEmpty,
    /// At least one scene has foreground pixels, but `intersection_pixels == 0` (`silhouette_iou = Some(0.0)`, depth errors `None`).
    Disjoint,
    /// `intersection_pixels > 0` (`silhouette_iou` and joint depth error metrics are defined).
    Overlapping,
}

impl OverlapStatus {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::BothEmpty => "both_empty",
            Self::Disjoint => "disjoint",
            Self::Overlapping => "overlapping",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ComparisonConfig {
    pub framing: FramingConfig,
    pub framing_policy: FramingPolicy,
    pub write_diff_masks: bool,
}

impl ComparisonConfig {
    pub fn square(size: u32) -> Self {
        Self {
            framing: FramingConfig::square(size),
            framing_policy: FramingPolicy::UnionBounds,
            write_diff_masks: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneSummary {
    pub total_parts: usize,
    pub renderable_parts: usize,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

pub fn summarize_scene(
    scene: &Scene,
    include_shader_proxies: bool,
) -> Result<SceneSummary, String> {
    let (bounds_min, bounds_max) = scene_renderable_bounds(scene, include_shader_proxies)?;
    let mut renderable_parts = 0usize;
    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;
    for p in &scene.parts {
        if p.role == Role::ShaderProxy && !include_shader_proxies {
            continue;
        }
        renderable_parts += 1;
        total_vertices = total_vertices
            .checked_add(p.mesh.positions.len())
            .ok_or("vertex count overflow")?;
        total_triangles = total_triangles
            .checked_add(p.mesh.triangles.len())
            .ok_or("triangle count overflow")?;
    }
    Ok(SceneSummary {
        total_parts: scene.parts.len(),
        renderable_parts,
        total_vertices,
        total_triangles,
        bounds_min,
        bounds_max,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutOfFrameStats {
    pub viewport_outside_vertices: usize,
    pub depth_clipped_vertices: usize,
}

impl OutOfFrameStats {
    pub fn any(&self) -> bool {
        self.viewport_outside_vertices > 0 || self.depth_clipped_vertices > 0
    }
}

fn check_scene_out_of_frame(
    scene: &Scene,
    cam: &Camera,
    include_shader_proxies: bool,
) -> OutOfFrameStats {
    let mut stats = OutOfFrameStats::default();
    let max_x = cam.width as f32;
    let max_y = cam.height as f32;
    for part in &scene.parts {
        if part.role == Role::ShaderProxy && !include_shader_proxies {
            continue;
        }
        for &p in &part.mesh.positions {
            let [ix, iy, d] = cam.project_point(p);
            if ix < 0.0 || ix > max_x || iy < 0.0 || iy > max_y {
                stats.viewport_outside_vertices += 1;
            }
            if d < cam.near || d > cam.far {
                stats.depth_clipped_vertices += 1;
            }
        }
    }
    stats
}

#[derive(Clone, Debug, PartialEq)]
pub struct ViewComparison {
    pub view: Option<CardinalView>,
    pub camera: Camera,
    pub status: OverlapStatus,
    pub reference_pixels: usize,
    pub candidate_pixels: usize,
    pub intersection_pixels: usize,
    pub union_pixels: usize,
    pub reference_only_pixels: usize,
    pub candidate_only_pixels: usize,
    /// `candidate_pixels as i64 - reference_pixels as i64`.
    pub area_diff_pixels: i64,
    /// Signed foreground area difference in square map units (`area_diff_pixels * pixel_size^2`).
    pub area_diff_map_units2: f64,
    /// `Some(intersection / union)` when `union > 0`; `None` when `BothEmpty`.
    pub silhouette_iou: Option<f64>,
    /// Mean absolute linear depth error (in map units) over jointly occupied foreground pixels.
    pub depth_mae: Option<f64>,
    /// Root-mean-square linear depth error (in map units) over jointly occupied foreground pixels.
    pub depth_rmse: Option<f64>,
    /// Maximum absolute linear depth error (in map units) over jointly occupied foreground pixels.
    pub depth_max_abs_err: Option<f64>,
    pub reference_out_of_frame: OutOfFrameStats,
    pub candidate_out_of_frame: OutOfFrameStats,
}

/// Compare two rendered passes that MUST share identical camera parameters and image dimensions.
pub fn compare_render_passes(
    view: Option<CardinalView>,
    reference: &RenderPass,
    candidate: &RenderPass,
) -> Result<ViewComparison, String> {
    if reference.width != candidate.width
        || reference.height != candidate.height
        || reference.camera != candidate.camera
    {
        return Err(
            "camera or resolution mismatch between reference and candidate RenderPass".into(),
        );
    }
    let n = reference.silhouette.len();
    if candidate.silhouette.len() != n || reference.depth.len() != n || candidate.depth.len() != n {
        return Err("corrupt RenderPass buffer lengths".into());
    }

    let mut ref_px = 0usize;
    let mut cand_px = 0usize;
    let mut inter_px = 0usize;
    let mut union_px = 0usize;
    let mut ref_only = 0usize;
    let mut cand_only = 0usize;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    for i in 0..n {
        let r = reference.silhouette[i] != 0;
        let c = candidate.silhouette[i] != 0;
        if r {
            ref_px += 1;
        }
        if c {
            cand_px += 1;
        }
        match (r, c) {
            (true, true) => {
                inter_px += 1;
                union_px += 1;
                let diff = (f64::from(candidate.depth[i]) - f64::from(reference.depth[i])).abs();
                sum_abs += diff;
                sum_sq += diff * diff;
                if diff > max_abs {
                    max_abs = diff;
                }
            }
            (true, false) => {
                ref_only += 1;
                union_px += 1;
            }
            (false, true) => {
                cand_only += 1;
                union_px += 1;
            }
            (false, false) => {}
        }
    }

    let (status, silhouette_iou, depth_mae, depth_rmse, depth_max_abs_err) = if union_px == 0 {
        (OverlapStatus::BothEmpty, None, None, None, None)
    } else if inter_px == 0 {
        (OverlapStatus::Disjoint, Some(0.0), None, None, None)
    } else {
        let inv = 1.0 / (inter_px as f64);
        (
            OverlapStatus::Overlapping,
            Some(inter_px as f64 / union_px as f64),
            Some(sum_abs * inv),
            Some((sum_sq * inv).sqrt()),
            Some(max_abs),
        )
    };

    let area_diff_pixels = (cand_px as i64) - (ref_px as i64);
    let px_area = f64::from(reference.camera.pixel_size) * f64::from(reference.camera.pixel_size);

    Ok(ViewComparison {
        view,
        camera: reference.camera,
        status,
        reference_pixels: ref_px,
        candidate_pixels: cand_px,
        intersection_pixels: inter_px,
        union_pixels: union_px,
        reference_only_pixels: ref_only,
        candidate_only_pixels: cand_only,
        area_diff_pixels,
        area_diff_map_units2: (area_diff_pixels as f64) * px_area,
        silhouette_iou,
        depth_mae,
        depth_rmse,
        depth_max_abs_err,
        reference_out_of_frame: OutOfFrameStats::default(),
        candidate_out_of_frame: OutOfFrameStats::default(),
    })
}

/// Encode a lossless RGB8 silhouette difference mask from two co-registered `RenderPass` views.
pub fn encode_diff_mask_png(
    reference: &RenderPass,
    candidate: &RenderPass,
) -> Result<Vec<u8>, String> {
    if reference.width != candidate.width
        || reference.height != candidate.height
        || reference.camera != candidate.camera
    {
        return Err("camera or resolution mismatch when encoding difference mask".into());
    }
    let mut rgb = Vec::with_capacity(reference.silhouette.len());
    for (&r, &c) in reference.silhouette.iter().zip(candidate.silhouette.iter()) {
        let px = match (r != 0, c != 0) {
            (false, false) => DIFF_BG_RGB,
            (true, true) => DIFF_OVERLAP_RGB,
            (true, false) => DIFF_REF_ONLY_RGB,
            (false, true) => DIFF_CAND_ONLY_RGB,
        };
        rgb.push(px);
    }
    png_rgb8(reference.width, reference.height, &rgb)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneComparisonReport {
    pub framing_policy: FramingPolicy,
    pub reference_summary: SceneSummary,
    pub candidate_summary: SceneSummary,
    pub views: Vec<ViewComparison>,
    pub mean_silhouette_iou: Option<f64>,
    pub min_silhouette_iou: Option<f64>,
    pub total_intersection_pixels: usize,
    pub total_union_pixels: usize,
    pub global_depth_mae: Option<f64>,
    pub global_depth_max_abs_err: Option<f64>,
    pub any_out_of_frame: bool,
}

struct SharedComparisonSetup {
    ref_sum: SceneSummary,
    cand_sum: SceneSummary,
    cams: [(CardinalView, Camera); 6],
}

fn compute_shared_comparison_cameras(
    reference: &Scene,
    candidate: &Scene,
    cfg: &ComparisonConfig,
    limits: RenderLimits,
) -> Result<SharedComparisonSetup, String> {
    reference.validate(limits.scene)?;
    candidate.validate(limits.scene)?;
    let inc = cfg.framing.include_shader_proxies;
    let ref_sum = summarize_scene(reference, inc)?;
    let cand_sum = summarize_scene(candidate, inc)?;

    let (lo, hi) = match cfg.framing_policy {
        FramingPolicy::ReferenceBounds => (ref_sum.bounds_min, ref_sum.bounds_max),
        FramingPolicy::UnionBounds => (
            [
                ref_sum.bounds_min[0].min(cand_sum.bounds_min[0]),
                ref_sum.bounds_min[1].min(cand_sum.bounds_min[1]),
                ref_sum.bounds_min[2].min(cand_sum.bounds_min[2]),
            ],
            [
                ref_sum.bounds_max[0].max(cand_sum.bounds_max[0]),
                ref_sum.bounds_max[1].max(cand_sum.bounds_max[1]),
                ref_sum.bounds_max[2].max(cand_sum.bounds_max[2]),
            ],
        ),
    };
    let cams = six_view_cameras_from_bounds(lo, hi, &cfg.framing, limits)?;
    Ok(SharedComparisonSetup {
        ref_sum,
        cand_sum,
        cams,
    })
}

fn finalize_report(
    policy: FramingPolicy,
    ref_sum: SceneSummary,
    cand_sum: SceneSummary,
    views: Vec<ViewComparison>,
) -> SceneComparisonReport {
    let mut iou_sum = 0.0f64;
    let mut iou_cnt = 0usize;
    let mut min_iou: Option<f64> = None;
    let mut total_inter = 0usize;
    let mut total_union = 0usize;
    let mut weighted_abs_depth = 0.0f64;
    let mut global_max_err: Option<f64> = None;
    let mut any_oof = false;

    for v in &views {
        total_inter += v.intersection_pixels;
        total_union += v.union_pixels;
        if let Some(iou) = v.silhouette_iou {
            iou_sum += iou;
            iou_cnt += 1;
            min_iou = Some(min_iou.map_or(iou, |m| m.min(iou)));
        }
        if let Some(mae) = v.depth_mae {
            weighted_abs_depth += mae * (v.intersection_pixels as f64);
        }
        if let Some(mx) = v.depth_max_abs_err {
            global_max_err = Some(global_max_err.map_or(mx, |m| m.max(mx)));
        }
        if v.reference_out_of_frame.any() || v.candidate_out_of_frame.any() {
            any_oof = true;
        }
    }

    SceneComparisonReport {
        framing_policy: policy,
        reference_summary: ref_sum,
        candidate_summary: cand_sum,
        views,
        mean_silhouette_iou: (iou_cnt > 0).then_some(iou_sum / (iou_cnt as f64)),
        min_silhouette_iou: min_iou,
        total_intersection_pixels: total_inter,
        total_union_pixels: total_union,
        global_depth_mae: (total_inter > 0).then_some(weighted_abs_depth / (total_inter as f64)),
        global_depth_max_abs_err: global_max_err,
        any_out_of_frame: any_oof,
    }
}

/// Compare two scenes across six shared-framing views in memory (streaming 1 view pair at a time).
pub fn compare_scenes_six_views(
    reference: &Scene,
    candidate: &Scene,
    cfg: &ComparisonConfig,
    limits: RenderLimits,
) -> Result<SceneComparisonReport, String> {
    let ropts = RenderOptions {
        include_shader_proxies: cfg.framing.include_shader_proxies,
        flat_color: false,
        cull_mode: crate::CullMode::Back,
    };
    // Two concurrent RenderPasses (reference + candidate) per view, without flat_color.
    estimate_working_set_bytes(
        (cfg.framing.width, cfg.framing.height),
        (2, 0),
        None,
        ropts,
        0,
        limits,
    )?;
    let SharedComparisonSetup {
        ref_sum,
        cand_sum,
        cams,
    } = compute_shared_comparison_cameras(reference, candidate, cfg, limits)?;

    let mut view_reports = Vec::with_capacity(6);
    for (cv, cam) in &cams {
        let ref_pass = render_view(reference, cam, ropts, limits)?;
        let cand_pass = render_view(candidate, cam, ropts, limits)?;
        let mut cmp = compare_render_passes(Some(*cv), &ref_pass, &cand_pass)?;
        cmp.reference_out_of_frame =
            check_scene_out_of_frame(reference, cam, ropts.include_shader_proxies);
        cmp.candidate_out_of_frame =
            check_scene_out_of_frame(candidate, cam, ropts.include_shader_proxies);
        view_reports.push(cmp);
    }
    Ok(finalize_report(
        cfg.framing_policy,
        ref_sum,
        cand_sum,
        view_reports,
    ))
}

/// Serialize `SceneComparisonReport` as deterministic JSON (`armature.comparison.v0.2`).
pub fn comparison_manifest_json(report: &SceneComparisonReport, wrote_diff_masks: bool) -> String {
    let fmt_opt = |v: Option<f64>| {
        v.map(|x| format!("{x:.8}"))
            .unwrap_or_else(|| "null".into())
    };
    let fmt_sum = |s: &SceneSummary| {
        format!(
            r#"{{"total_parts":{},"renderable_parts":{},"total_vertices":{},"total_triangles":{},"bounds_min":{},"bounds_max":{}}}"#,
            s.total_parts,
            s.renderable_parts,
            s.total_vertices,
            s.total_triangles,
            fmt_v3(s.bounds_min),
            fmt_v3(s.bounds_max),
        )
    };

    let views_json: Vec<String> = report
        .views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let vname = v.view.map(|cv| cv.slug()).unwrap_or("custom");
            let diff_file = if wrote_diff_masks {
                format!(r#""{vname}_diff_mask.png""#)
            } else {
                "null".into()
            };
            format!(
                concat!(
                    r#"{{"index":{i},"view":"{vname}","width":{w},"height":{h},"#,
                    r#""pixel_size":{px:.8},"center":{center},"status":"{status}","#,
                    r#""reference_pixels":{rpx},"candidate_pixels":{cpx},"#,
                    r#""intersection_pixels":{ipx},"union_pixels":{upx},"#,
                    r#""reference_only_pixels":{ro},"candidate_only_pixels":{co},"#,
                    r#""area_diff_pixels":{adpx},"area_diff_map_units2":{adu:.8},"#,
                    r#""silhouette_iou":{iou},"depth_mae":{mae},"depth_rmse":{rmse},"depth_max_abs_err":{dmax},"#,
                    r#""reference_out_of_frame":{{"viewport_outside_vertices":{rv},"depth_clipped_vertices":{rd}}},"#,
                    r#""candidate_out_of_frame":{{"viewport_outside_vertices":{cv},"depth_clipped_vertices":{cd}}},"#,
                    r#""diff_mask_png":{dfile}}}"#
                ),
                i = i,
                vname = vname,
                w = v.camera.width,
                h = v.camera.height,
                px = v.camera.pixel_size,
                center = fmt_v3(v.camera.center),
                status = v.status.slug(),
                rpx = v.reference_pixels,
                cpx = v.candidate_pixels,
                ipx = v.intersection_pixels,
                upx = v.union_pixels,
                ro = v.reference_only_pixels,
                co = v.candidate_only_pixels,
                adpx = v.area_diff_pixels,
                adu = v.area_diff_map_units2,
                iou = fmt_opt(v.silhouette_iou),
                mae = fmt_opt(v.depth_mae),
                rmse = fmt_opt(v.depth_rmse),
                dmax = fmt_opt(v.depth_max_abs_err),
                rv = v.reference_out_of_frame.viewport_outside_vertices,
                rd = v.reference_out_of_frame.depth_clipped_vertices,
                cv = v.candidate_out_of_frame.viewport_outside_vertices,
                cd = v.candidate_out_of_frame.depth_clipped_vertices,
                dfile = diff_file,
            )
        })
        .collect();

    format!(
        concat!(
            "{{\n",
            r#"  "schema": "armature.comparison.v0.2","#,
            "\n",
            r#"  "framing_policy": "{policy}","#,
            "\n",
            r#"  "empty_mask_policy": "both_empty => silhouette_iou: null, depth_*: null; disjoint => silhouette_iou: 0.0, depth_*: null; overlapping => exact ratios/errors on intersection_pixels","#,
            "\n",
            r#"  "diff_mask_legend": {{"#,
            r#""background_rgb": [{bg0},{bg1},{bg2}], "#,
            r#""overlap_rgb": [{ov0},{ov1},{ov2}], "#,
            r#""reference_only_rgb": [{ro0},{ro1},{ro2}], "#,
            r#""candidate_only_rgb": [{co0},{co1},{co2}]"#,
            "}},\n",
            r#"  "reference": {ref_s},"#,
            "\n",
            r#"  "candidate": {cand_s},"#,
            "\n",
            r#"  "summary": {{"#,
            r#""mean_silhouette_iou": {miou}, "min_silhouette_iou": {miniou}, "#,
            r#""total_intersection_pixels": {tinter}, "total_union_pixels": {tunion}, "#,
            r#""global_depth_mae": {gmae}, "global_depth_max_abs_err": {gdmax}, "#,
            r#""any_out_of_frame": {oof}"#,
            "}},\n",
            r#"  "views": [{views}]"#,
            "\n}}\n"
        ),
        policy = report.framing_policy.slug(),
        bg0 = DIFF_BG_RGB[0],
        bg1 = DIFF_BG_RGB[1],
        bg2 = DIFF_BG_RGB[2],
        ov0 = DIFF_OVERLAP_RGB[0],
        ov1 = DIFF_OVERLAP_RGB[1],
        ov2 = DIFF_OVERLAP_RGB[2],
        ro0 = DIFF_REF_ONLY_RGB[0],
        ro1 = DIFF_REF_ONLY_RGB[1],
        ro2 = DIFF_REF_ONLY_RGB[2],
        co0 = DIFF_CAND_ONLY_RGB[0],
        co1 = DIFF_CAND_ONLY_RGB[1],
        co2 = DIFF_CAND_ONLY_RGB[2],
        ref_s = fmt_sum(&report.reference_summary),
        cand_s = fmt_sum(&report.candidate_summary),
        miou = fmt_opt(report.mean_silhouette_iou),
        miniou = fmt_opt(report.min_silhouette_iou),
        tinter = report.total_intersection_pixels,
        tunion = report.total_union_pixels,
        gmae = fmt_opt(report.global_depth_mae),
        gdmax = fmt_opt(report.global_depth_max_abs_err),
        oof = report.any_out_of_frame,
        views = views_json.join(",\n    "),
    )
}

/// Compare two scenes across six shared-framing views and atomically write `comparison_manifest.json`
/// (plus optional lossless RGB8 `<view>_diff_mask.png` files) to `out_dir`.
pub fn compare_and_write_six_views(
    out_dir: &Path,
    reference: &Scene,
    candidate: &Scene,
    cfg: &ComparisonConfig,
    limits: RenderLimits,
) -> Result<SceneComparisonReport, String> {
    let ropts = RenderOptions {
        include_shader_proxies: cfg.framing.include_shader_proxies,
        flat_color: false,
        cull_mode: crate::CullMode::Back,
    };
    let (width, height) = (cfg.framing.width, cfg.framing.height);
    let est = estimate_working_set_bytes((width, height), (2, 0), None, ropts, 0, limits)?;
    let mask_output_bytes = if cfg.write_diff_masks {
        let extra_rgb = est
            .pixels_per_view
            .checked_mul(10)
            .and_then(|v| v.checked_add(512 * 1024))
            .ok_or("diff-mask memory estimate overflow")?;
        if est.retained_pass_bytes.saturating_add(extra_rgb) > limits.max_working_bytes {
            return Err("comparison + diff-mask working buffers exceed max_working_bytes".into());
        }
        checked_png_pass_peak_and_out(
            est.pixels_per_view,
            width as usize,
            height as usize,
            3,
            true,
        )?
        .1
    } else {
        0
    };
    check_bundle_output_budget(
        mask_output_bytes,
        CardinalView::ALL.len(),
        limits.max_output_bytes,
    )?;

    let SharedComparisonSetup {
        ref_sum,
        cand_sum,
        cams,
    } = compute_shared_comparison_cameras(reference, candidate, cfg, limits)?;

    publish_staged_dir(out_dir, |stage_dir| {
        let mut view_reports = Vec::with_capacity(6);
        for (cv, cam) in &cams {
            let ref_pass = render_view(reference, cam, ropts, limits)?;
            let cand_pass = render_view(candidate, cam, ropts, limits)?;
            let mut cmp = compare_render_passes(Some(*cv), &ref_pass, &cand_pass)?;
            cmp.reference_out_of_frame =
                check_scene_out_of_frame(reference, cam, ropts.include_shader_proxies);
            cmp.candidate_out_of_frame =
                check_scene_out_of_frame(candidate, cam, ropts.include_shader_proxies);
            if cfg.write_diff_masks {
                let png = encode_diff_mask_png(&ref_pass, &cand_pass)?;
                fs::write(stage_dir.join(format!("{}_diff_mask.png", cv.slug())), png)
                    .map_err(|e| e.to_string())?;
            }
            view_reports.push(cmp);
        }
        let report = finalize_report(cfg.framing_policy, ref_sum, cand_sum, view_reports);
        let manifest = comparison_manifest_json(&report, cfg.write_diff_masks);
        fs::write(stage_dir.join("comparison_manifest.json"), manifest)
            .map_err(|e| e.to_string())?;
        Ok(report)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_core::{Material, Mesh, Part};

    fn quad_scene(x: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> Scene {
        Scene {
            materials: vec![Material {
                name: "m".into(),
                base_color: [0.5, 0.5, 0.5, 1.0],
                emissive: [0.0; 3],
                metallic: 0.0,
                roughness: 1.0,
            }],
            parts: vec![Part {
                name: "q".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                },
            }],
        }
    }

    #[test]
    fn identical_translated_analytical_overlap_disjoint_empty_and_camera_mismatch() {
        let cam = Camera::from_look(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            20,
            20,
            20.0,
            1.0,
            40.0,
        )
        .unwrap();
        let ropts = RenderOptions::default();
        let limits = RenderLimits::default();

        // 1. Identical geometry => IoU = 1.0, depth MAE = 0.0
        // Quad y in [-4, 4], z in [-4, 4] covers 8x8 = 64 pixels (px in 6..14, py in 6..14).
        let s_ref = quad_scene(5.0, -4.0, 4.0, -4.0, 4.0);
        let p_ref = render_view(&s_ref, &cam, ropts, limits).unwrap();
        let cmp_same = compare_render_passes(Some(CardinalView::Front), &p_ref, &p_ref).unwrap();
        assert_eq!(cmp_same.status, OverlapStatus::Overlapping);
        assert_eq!(cmp_same.reference_pixels, 64);
        assert_eq!(cmp_same.intersection_pixels, 64);
        assert_eq!(cmp_same.union_pixels, 64);
        assert_eq!(cmp_same.area_diff_pixels, 0);
        assert!((cmp_same.silhouette_iou.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(cmp_same.depth_mae.unwrap(), 0.0);

        // 2. Analytically known translated silhouette + depth shift:
        // Shift candidate by +2 units in Y ([-2, 6]) and +1.5 units in X (depth 13.5 vs 15.0 => |diff| = 1.5).
        // Overlap is y in [-2, 4] (6 px) * z in [-4, 4] (8 px) = 48 px!
        // Union is 64 + 64 - 48 = 80 px => exact IoU = 48 / 80 = 0.6!
        let s_shift = quad_scene(6.5, -2.0, 6.0, -4.0, 4.0);
        let p_shift = render_view(&s_shift, &cam, ropts, limits).unwrap();
        let cmp_shift = compare_render_passes(Some(CardinalView::Front), &p_ref, &p_shift).unwrap();
        assert_eq!(cmp_shift.intersection_pixels, 48);
        assert_eq!(cmp_shift.union_pixels, 80);
        assert_eq!(cmp_shift.reference_only_pixels, 16);
        assert_eq!(cmp_shift.candidate_only_pixels, 16);
        assert!((cmp_shift.silhouette_iou.unwrap() - 0.6).abs() < 1e-12);
        assert!((cmp_shift.depth_mae.unwrap() - 1.5).abs() < 1e-5);

        // 3. Disjoint masks =>OverlapStatus::Disjoint, IoU = 0.0, depth_mae = None (NOT Some(0.0)!)
        let s_disjoint = quad_scene(5.0, 5.0, 9.0, -4.0, 4.0);
        let p_disjoint = render_view(&s_disjoint, &cam, ropts, limits).unwrap();
        let cmp_dis =
            compare_render_passes(Some(CardinalView::Front), &p_ref, &p_disjoint).unwrap();
        assert_eq!(cmp_dis.status, OverlapStatus::Disjoint);
        assert_eq!(cmp_dis.silhouette_iou, Some(0.0));
        assert_eq!(cmp_dis.depth_mae, None);

        // 4. BothEmpty => OverlapStatus::BothEmpty, IoU = None, depth_mae = None
        let back_cam = Camera::from_look(
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            20,
            20,
            20.0,
            1.0,
            40.0,
        )
        .unwrap();
        let p_empty = render_view(&s_ref, &back_cam, ropts, limits).unwrap();
        assert_eq!(p_empty.covered_pixels, 0);
        let cmp_empty =
            compare_render_passes(Some(CardinalView::Back), &p_empty, &p_empty).unwrap();
        assert_eq!(cmp_empty.status, OverlapStatus::BothEmpty);
        assert_eq!(cmp_empty.silhouette_iou, None);
        assert_eq!(cmp_empty.depth_mae, None);

        // 5. Camera or resolution mismatch MUST be rejected
        assert!(compare_render_passes(None, &p_ref, &p_empty).is_err());
        let cam_res = Camera::from_look(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            24,
            20,
            20.0,
            1.0,
            40.0,
        )
        .unwrap();
        let p_res = render_view(&s_ref, &cam_res, ropts, limits).unwrap();
        assert!(compare_render_passes(None, &p_ref, &p_res).is_err());

        // 6. Out-of-frame detection under ReferenceBounds when candidate extends beyond reference viewport
        let mut cfg_ref = ComparisonConfig::square(32);
        cfg_ref.framing_policy = FramingPolicy::ReferenceBounds;
        let s_far_cand = quad_scene(5.0, -40.0, 40.0, -4.0, 4.0);
        let rep = compare_scenes_six_views(&s_ref, &s_far_cand, &cfg_ref, limits).unwrap();
        assert!(rep.any_out_of_frame);
    }

    #[test]
    fn game_vs_master_cuirass_comparison_high_iou_and_low_depth_error() {
        let game = armature_geometry::cuirass(false).unwrap();
        let master = armature_geometry::cuirass(true).unwrap();
        let cfg = ComparisonConfig::square(256);
        let report =
            compare_scenes_six_views(&game, &master, &cfg, RenderLimits::default()).unwrap();
        assert!(!report.any_out_of_frame);
        let mean_iou = report.mean_silhouette_iou.unwrap();
        let depth_mae = report.global_depth_mae.unwrap();
        assert!(mean_iou > 0.97, "unexpectedly low cuirass IoU: {mean_iou}");
        assert!(
            depth_mae < 0.25,
            "unexpectedly high cuirass depth MAE: {depth_mae}"
        );
    }

    #[test]
    fn comparison_checks_output_budget_before_publishing() {
        let root =
            std::env::temp_dir().join(format!("armature_compare_budget_{}", std::process::id()));
        let scene = quad_scene(5.0, -4.0, 4.0, -4.0, 4.0);
        let mut cfg = ComparisonConfig::square(32);
        let mut limits = RenderLimits {
            max_output_bytes: 64 * 1024,
            ..RenderLimits::default()
        };

        let error = compare_and_write_six_views(&root, &scene, &scene, &cfg, limits).unwrap_err();
        assert!(error.contains("max_output_bytes"));
        assert!(!root.exists());

        cfg.write_diff_masks = false;
        limits.max_output_bytes = 1;
        let error = compare_and_write_six_views(&root, &scene, &scene, &cfg, limits).unwrap_err();
        assert!(error.contains("max_output_bytes"));
        assert!(!root.exists());

        limits.max_output_bytes = 64 * 1024;
        compare_and_write_six_views(&root, &scene, &scene, &cfg, limits).unwrap();
        assert!(root.join("comparison_manifest.json").is_file());
        assert!(!root.join("front_diff_mask.png").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
