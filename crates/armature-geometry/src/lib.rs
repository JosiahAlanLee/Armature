//! Procedural geometry construction kernel and Armored Djinn fixtures for Armature.
//!
//! Modules:
//! - `loft`: generalized 3D planar section lofts (`W3-G1`)
//! - `sweep`: parallel-transport profile sweeps and architectural moldings (`W3-G2`)
//! - `shell`: variable-thickness normal/profile shells with periodic seams and domain cutouts (`W3-G3`)
//! - `validate`: pre-volume mesh checks, per-component volume, and 2-manifold vertex validation (`W3-G3`)
//! - `recess`: true cutout recessed panels, pocket floors, inset inlays, and arch/border motifs (`W3-G4`)
//! - `socket`: rest-space attachment socket metadata (`armature.sockets.v0.1`) and role filters (`W3-G5`)
//! - `cuirass`: preserved Wave 1 structural Cuirass 01 regression fixture (`W3-G7`)
//! - `helmet`: Wave 3 hollow Armored Djinn helmet, gorget, and interior `Role::ShaderProxy` (`W3-G6`)
//! - `fixtures`: shared fixture registry for CLI and integration tests (`W3-G7`)

pub mod came;
pub mod cuirass;
pub mod fixtures;
pub mod growth;
pub mod helmet;
pub mod lathe;
pub mod loft;
pub mod muscle;
pub mod panel;
pub mod recess;
pub mod shell;
pub mod socket;
pub mod strip;
pub mod sweep;
pub mod validate;
pub mod vec;

pub use cuirass::{closed_grid, cuirass, cuirass_sockets};
pub use fixtures::{fixture_names_csv, lookup_fixture, FixtureDescriptor, FIXTURES};
pub use growth::{
    fascicle_bundle, surface_scatter, FascicleSpec, ScatterMotif, SurfaceScatterSpec,
};
pub use helmet::{helmet, helmet_sockets, helmet_with_cuirass};
pub use lathe::{lathe_shell, lathe_solid};
pub use muscle::{muscle_belly, muscle_sheet, MuscleBellySpec, MuscleSheetSpec};
pub use sweep::{profile_circle, profile_ellipse};
pub use validate::merge_meshes;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::socket::{filter_scene_by_role, sockets_manifest_json};
    use crate::validate::validate_closed_solid;
    use armature_core::{Limits, Role};

    #[test]
    fn cuirass_baseline_remains_closed_and_exact_counts() {
        for (master, expected_tris) in [(false, 8152usize), (true, 39584usize)] {
            let s = cuirass(master).unwrap();
            s.validate(Limits::default()).unwrap();
            assert_eq!(s.parts.len(), 22);
            let total_tris: usize = s.parts.iter().map(|p| p.mesh.triangles.len()).sum();
            assert_eq!(total_tris, expected_tris);
            assert!(s
                .parts
                .iter()
                .all(|p| p.mesh.closed_edges() && p.mesh.signed_volume() > 0.0));
            assert_eq!(s, cuirass(master).unwrap());
        }
    }

    #[test]
    fn helmet_game_and_master_satisfy_budgets_envelope_manifoldness_and_proxy_clearance() {
        let game = helmet(false).unwrap();
        let master = helmet(true).unwrap();

        game.validate(Limits::default()).unwrap();
        master.validate(Limits::default()).unwrap();

        // Identical part list, roles, attachments, and materials between game and master!
        assert_eq!(game.materials, master.materials);
        assert_eq!(game.parts.len(), master.parts.len());
        for (pg, pm) in game.parts.iter().zip(master.parts.iter()) {
            assert_eq!(pg.name, pm.name);
            assert_eq!(pg.material, pm.material);
            assert_eq!(pg.role, pm.role);
            assert_eq!(pg.attachment, pm.attachment);
        }

        // Determinism check:
        assert_eq!(game, helmet(false).unwrap());
        assert_eq!(master, helmet(true).unwrap());

        for (label, s, surf_ceiling) in [
            ("game", &game, 12_000usize),
            ("master", &master, 100_000usize),
        ] {
            let mut surf_tris = 0usize;
            let mut proxy_tris = 0usize;
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];

            for p in &s.parts {
                let rep = validate_closed_solid(&p.mesh, 125_000, 250_000).unwrap_or_else(|e| {
                    panic!("{label} part '{}' failed solid check: {e}", p.name)
                });
                assert!(rep.total_volume > 0.0);
                match p.role {
                    Role::Surface => {
                        surf_tris += p.mesh.triangles.len();
                        for k in 0..3 {
                            lo[k] = lo[k].min(rep.bounds_min[k]);
                            hi[k] = hi[k].max(rep.bounds_max[k]);
                        }
                    }
                    Role::ShaderProxy => {
                        proxy_tris += p.mesh.triangles.len();
                    }
                }
            }

            assert!(
                surf_tris <= surf_ceiling,
                "{label} surface tris {surf_tris} exceeded ceiling {surf_ceiling}"
            );
            assert!(
                proxy_tris > 0 && proxy_tris <= 1_000,
                "{label} proxy tris {proxy_tris} outside 1..=1000"
            );

            // Envelope checks (`z <= 96`, `gorget >= 73`, `width <= 24`, `depth <= 22`):
            let depth_x = hi[0] - lo[0];
            let width_y = hi[1] - lo[1];
            assert!(hi[2] <= 96.0, "{label} crown z={} > 96.0", hi[2]);
            assert!(
                lo[2] >= 73.0 && lo[2] <= 74.5,
                "{label} gorget base z={}",
                lo[2]
            );
            assert!(width_y <= 24.0, "{label} width {width_y} > 24.0");
            assert!(depth_x <= 22.0, "{label} depth {depth_x} > 22.0");
        }

        // Verify visor_void_proxy lies strictly inside the hollow cranial cavity with clearance >= 0.45 u!
        let proxy = master
            .parts
            .iter()
            .find(|p| p.role == Role::ShaderProxy)
            .unwrap();
        for &v in &proxy.mesh.positions {
            let (rx_outer, ry_outer) = helmet::helmet_dome_radii(v[2]);
            // Inner wall thickness <= 1.05 u => inner radii >= (rx_outer - 1.05, ry_outer - 1.05)
            let rx_in = rx_outer - 1.05;
            let ry_in = ry_outer - 1.05;
            let norm_rad =
                ((v[0] - 0.25) / (rx_in - 0.45)).powi(2) + (v[1] / (ry_in - 0.45)).powi(2);
            assert!(
                norm_rad < 1.0,
                "proxy vertex {v:?} encroaches within 0.45 u of inner cranial shell!"
            );
        }

        // Verify socket metadata & proxy-only scene filter:
        let sock_json = sockets_manifest_json("helmet", &helmet_sockets()).unwrap();
        assert!(sock_json.contains(r#""schema": "armature.sockets.v0.1""#));
        assert!(sock_json.contains(r#""head_pivot""#));
        let proxy_only = filter_scene_by_role(&game, Role::ShaderProxy, true).unwrap();
        proxy_only.validate(Limits::default()).unwrap();
        assert_eq!(proxy_only.parts.len(), 1);
    }

    #[test]
    fn combined_cuirass_and_helmet_rest_and_head_turn_clearance() {
        let cu = cuirass(false).unwrap();
        let he = helmet(false).unwrap();

        // 1. Check gorget/helmet vs cuirass radial clearance wherever Z ranges overlap (`z in [73.6, 75.4]`):
        // Collect cuirass outer positions in z >= 73.0 and check minimum 3D distance to all helmet/gorget vertices!
        let cu_collar_pts: Vec<_> = cu
            .parts
            .iter()
            .flat_map(|p| p.mesh.positions.iter().copied())
            .filter(|v| v[2] >= 73.0)
            .collect();
        let mut min_cuirass_gorget_dist = f32::INFINITY;
        for p in he.parts.iter().filter(|p| p.role == Role::Surface) {
            for &hv in &p.mesh.positions {
                if hv[2] <= 76.0 {
                    for &cv in &cu_collar_pts {
                        min_cuirass_gorget_dist = min_cuirass_gorget_dist.min(vec::dist(hv, cv));
                    }
                }
            }
        }
        assert!(
            min_cuirass_gorget_dist >= 0.25,
            "unintended collision/tightness between gorget and cuirass collar: min_dist={min_cuirass_gorget_dist}"
        );

        // 2. Check head-turn clearance (`±25°` yaw + `±8°` pitch around `head_pivot = [0, 0, 79.45]`)
        // between `attachment == "head"` surface parts and `attachment == "neck"` gorget parts!
        let pivot = [0.0f32, 0.0, 79.45];
        let neck_pts: Vec<_> = he
            .parts
            .iter()
            .filter(|p| p.role == Role::Surface && p.attachment.as_deref() == Some("neck"))
            .flat_map(|p| p.mesh.positions.iter().copied())
            .filter(|v| v[2] >= 76.8)
            .collect();
        let head_low_pts: Vec<_> = he
            .parts
            .iter()
            .filter(|p| p.role == Role::Surface && p.attachment.as_deref() == Some("head"))
            .flat_map(|p| p.mesh.positions.iter().copied())
            .filter(|v| v[2] <= 80.6)
            .collect();

        for yaw_deg in [-25.0f32, 0.0, 25.0] {
            for pitch_deg in [-6.0f32, 0.0, 6.0] {
                let yaw = yaw_deg.to_radians();
                let pitch = pitch_deg.to_radians();
                let mut min_d = f32::INFINITY;
                for &hp in &head_low_pts {
                    let rel = armature_core::sub(hp, pivot);
                    let pitched = vec::rotate_around_axis(rel, [0.0, 1.0, 0.0], pitch);
                    let turned = vec::add(
                        pivot,
                        vec::rotate_around_axis(pitched, [0.0, 0.0, 1.0], yaw),
                    );
                    for &np in &neck_pts {
                        min_d = min_d.min(vec::dist(turned, np));
                    }
                }
                assert!(
                    min_d >= 0.25,
                    "head-turn collision at yaw={yaw_deg}°, pitch={pitch_deg}°: min_dist={min_d}"
                );
            }
        }

        // Combined alignment scene validates cleanly
        let comb = helmet_with_cuirass(false).unwrap();
        comb.validate(Limits::default()).unwrap();
    }
}
