//! Wave 4 procedural surface pipeline for Armature (`armature.surface.v0.1`).
//!
//! Modules:
//! - `hash`: pure-Rust RFC 6234 SHA-256 and scene topology/surface fingerprinting
//! - `json`: bounded structural JSON parser and relative path traversal guard (`W4-S6`)
//! - `image_io`: lossless `PPM P6` / raw RGB8 codecs, sRGB math, and seamless tile synthesis (`W4-S4`, `11.2`)
//! - `contract`: per-corner UV/normal/tangent contract, GLB seam flattening, and proxy fire frames (`W4-S1`, `11.5`)
//! - `unwrap`: UV chart segmentation, importance-weighted packing, and exact overlap validation (`W4-S2`)
//! - `bake`: deterministic AABB BVH and master-to-game normal/height/AO baker (`W4-S3`)
//! - `reproject`: visibility-aware candidate reprojection, `N·L` shading audit, tile fallback, and seam repair (`W4-S4`)

pub mod bake;
pub mod contract;
pub mod hash;
pub mod image_io;
pub mod json;
mod pack;
pub mod reproject;
mod trim_charts;
pub mod unwrap;

pub use bake::{
    bake_master_to_game, dilate_rgb8_within_charts, load_bake_bundle, write_bake_bundle,
    BakeConfig, BakeOutputs, PartBakeReport, SurfaceBvh,
};
pub use contract::{
    build_proxy_fire_frame, compute_part_corners, to_glb_vec3, ChartInfo, CornerAttr,
    FlattenedGlbPart, FlattenedGlbPartWithOrig, PartSurface, ProxyFireFrame, SmoothingPolicy,
    SurfaceLimits, SurfaceMeshSet, SURFACE_SCHEMA_V01,
};
pub use hash::{scene_connectivity_fingerprint, scene_surface_fingerprint, sha256_hex, Sha256};
pub use image_io::{
    decode_ppm_p6, encode_ppm_p6, load_bounded_rgb_image, synthesize_seamless_material_tile,
    ColorSpace, RgbImage,
};
pub use reproject::{
    analytic_oracle_linear_rgb, compute_ndotl_shading_correlation, load_candidates_manifest,
    render_textured_view, reproject_to_surface, write_reproject_bundle,
    write_synthetic_oracle_candidates, write_synthetic_oracle_candidates_with_limits,
    CandidateView, CoverageClass, MaterialTileSet, ReprojectConfig, ReprojectOutputs,
    CANDIDATES_SCHEMA_V01,
};
pub use unwrap::{
    build_uv_checker_rgb8, count_positive_area_uv_overlaps, load_surface_mesh_set,
    triangle_overlap_area_2d, unwrap_scene, write_unwrap_bundle, UnwrapConfig, UnwrapStats,
};
