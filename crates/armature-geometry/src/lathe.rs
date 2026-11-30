//! Solids and shells of revolution ("turned" parts: knobs, bosses, globes, collars, screws).
//!
//! Both builders take an `origin`, an `axis` and an `up_hint` (any vector not parallel to the
//! axis; it only fixes where the ring seam starts) plus a meridian of `[s, r]` stations, where
//! `s` is the distance along the axis from `origin` and `r` the radius at that distance.

use crate::loft::{loft_solid, Section3D};
use crate::shell::{profile_offset_shell, ShellGridSpec};
use crate::sweep::ellipse_ring_points;
use crate::vec::{add, finite2, finite3, frame_from_normal_and_up, scale};
use armature_core::{Mesh, Vec3};
use std::f32::consts::TAU;

const MIN_RADIUS: f32 = 1e-3;
const MIN_STATION_ADVANCE: f32 = 1e-4;

fn check_meridian(what: &str, stations: &[[f32; 2]]) -> Result<(), String> {
    if stations.len() < 2 {
        return Err(format!("{what}: need at least 2 stations"));
    }
    for (i, st) in stations.iter().enumerate() {
        if !finite2(*st) || st[1] < MIN_RADIUS {
            return Err(format!(
                "{what}: station {i} must be finite with radius >= {MIN_RADIUS}"
            ));
        }
        if i > 0 && st[0] - stations[i - 1][0] < MIN_STATION_ADVANCE {
            return Err(format!(
                "{what}: station {i} must advance along the axis (s strictly increasing)"
            ));
        }
    }
    Ok(())
}

fn check_segments(what: &str, segments: usize) -> Result<(), String> {
    if !(3..=512).contains(&segments) {
        return Err(format!("{what}: segments must be in 3..=512"));
    }
    Ok(())
}

/// Closed, capped solid of revolution through `stations` (`s` strictly increasing, `r > 0`).
pub fn lathe_solid(
    origin: Vec3,
    axis: Vec3,
    up_hint: Vec3,
    stations: &[[f32; 2]],
    segments: usize,
    subdivisions_per_span: usize,
) -> Result<Mesh, String> {
    check_meridian("lathe_solid", stations)?;
    check_segments("lathe_solid", segments)?;
    if !finite3(origin) {
        return Err("lathe_solid: non-finite origin".into());
    }
    let (_, _, n) = frame_from_normal_and_up(axis, up_hint)?;
    let sections = stations
        .iter()
        .map(|&[s, r]| {
            Section3D::new(
                add(origin, scale(n, s)),
                n,
                up_hint,
                ellipse_ring_points(r, r, segments),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    loft_solid(&sections, subdivisions_per_span)
}

/// Hollow shell of revolution, open at both ends (a globe, a lamp shade, a sleeve): the outer
/// surface runs through `meridian`, the inner surface sits `wall` inside it radially, and both
/// open rims are sealed. Each span between stations gets `steps_per_span` rows.
pub fn lathe_shell(
    origin: Vec3,
    axis: Vec3,
    up_hint: Vec3,
    meridian: &[[f32; 2]],
    wall: f32,
    segments: usize,
    steps_per_span: usize,
) -> Result<Mesh, String> {
    check_meridian("lathe_shell", meridian)?;
    check_segments("lathe_shell", segments)?;
    if !finite3(origin) {
        return Err("lathe_shell: non-finite origin".into());
    }
    if !wall.is_finite() || wall <= 0.0 {
        return Err("lathe_shell: wall must be finite and positive".into());
    }
    if let Some(i) = meridian.iter().position(|st| st[1] - wall < MIN_RADIUS) {
        return Err(format!(
            "lathe_shell: station {i} radius {} is not larger than the wall {wall}",
            meridian[i][1]
        ));
    }
    if !(1..=64).contains(&steps_per_span) {
        return Err("lathe_shell: steps_per_span must be in 1..=64".into());
    }
    let (u_ax, v_ax, n) = frame_from_normal_and_up(axis, up_hint)?;
    let spans = meridian.len() - 1;
    let nv = spans * steps_per_span;
    profile_offset_shell(
        ShellGridSpec {
            nu: segments,
            nv,
            periodic_u: true,
        },
        |u, v, off| {
            let t = (v * spans as f32).clamp(0.0, spans as f32);
            let k = (t.floor() as usize).min(spans - 1);
            let f = t - k as f32;
            let [s0, r0] = meridian[k];
            let [s1, r1] = meridian[k + 1];
            let s = s0 + f * (s1 - s0);
            let r = r0 + f * (r1 - r0) + off;
            let a = TAU * u;
            add(
                add(origin, scale(n, s)),
                add(scale(u_ax, r * a.cos()), scale(v_ax, r * a.sin())),
            )
        },
        |_, _| wall,
        |_, _| true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::validate_closed_solid;

    #[test]
    fn lathe_solid_is_closed_with_the_expected_volume() {
        // A cylinder of radius 2 and length 3 along +Y: volume ~ pi r^2 h (polygon slightly less).
        let m = lathe_solid(
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            &[[0.0, 2.0], [3.0, 2.0]],
            64,
            1,
        )
        .unwrap();
        let rep = validate_closed_solid(&m, 10_000, 10_000).unwrap();
        let want = std::f64::consts::PI * 4.0 * 3.0;
        assert!(
            (rep.total_volume - want).abs() / want < 0.01,
            "{}",
            rep.total_volume
        );
        assert!((rep.bounds_min[1] - 2.0).abs() < 1e-4 && (rep.bounds_max[1] - 5.0).abs() < 1e-4);
    }

    #[test]
    fn lathe_shell_is_closed_hollow_and_rejects_walls_thicker_than_the_radius() {
        let meridian = [[0.0, 2.0], [1.0, 3.0], [2.0, 3.0], [3.0, 1.5]];
        let m = lathe_shell(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            &meridian,
            0.2,
            32,
            3,
        )
        .unwrap();
        let rep = validate_closed_solid(&m, 10_000, 10_000).unwrap();
        // Hollow: far less volume than the matching solid.
        let solid =
            lathe_solid([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], &meridian, 32, 3).unwrap();
        let solid_rep = validate_closed_solid(&solid, 10_000, 10_000).unwrap();
        assert!(rep.total_volume < 0.4 * solid_rep.total_volume);
        assert!(lathe_shell(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            &meridian,
            1.6,
            32,
            1
        )
        .is_err());
        assert!(lathe_solid([0.0; 3], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], &meridian, 32, 1).is_err());
        assert!(lathe_solid(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            &[[1.0, 1.0], [1.0, 2.0]],
            8,
            1
        )
        .is_err());
    }
}
