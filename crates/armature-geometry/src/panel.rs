use crate::loft::{polygon_signed_area_2d, validate_ccw_ring};
use crate::validate::{validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES};
use crate::vec::{add, dist, finite3, lerp3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Triangle, Vec3};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct PanelShell {
    pub boundary: Vec<Vec3>,
    pub thickness: f32,
    pub bevel: f32,
    pub relief: f32,
    pub midline: Option<[Vec3; 2]>,
    pub chips: Option<EdgeChips>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeChips {
    pub seed: u64,
    pub depth: f32,
    pub chance: f32,
}

pub(crate) fn random_unit(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((z ^ (z >> 31)) >> 40) as f32 / 16_777_216.0
}

pub(crate) fn orient(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f64 {
    let [ax, ay] = a.map(f64::from);
    let [bx, by] = b.map(f64::from);
    let [cx, cy] = c.map(f64::from);
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

pub(crate) fn segments_touch(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
    const EPS: f64 = 1e-9;
    let [ac, ad, ca, cb] = [
        orient(a, b, c),
        orient(a, b, d),
        orient(c, d, a),
        orient(c, d, b),
    ];
    let opposite = |x: f64, y: f64| (x > EPS && y < -EPS) || (x < -EPS && y > EPS);
    let between = |p: [f32; 2], u: [f32; 2], v: [f32; 2]| {
        (0..2).all(|k| p[k] >= u[k].min(v[k]) && p[k] <= u[k].max(v[k]))
    };
    (opposite(ac, ad) && opposite(ca, cb))
        || (ac.abs() <= EPS && between(c, a, b))
        || (ad.abs() <= EPS && between(d, a, b))
        || (ca.abs() <= EPS && between(a, c, d))
        || (cb.abs() <= EPS && between(b, c, d))
}

fn simple_ring(pts: &[[f32; 2]]) -> Result<(), String> {
    validate_ccw_ring(pts)?;
    for i in 0..pts.len() {
        for j in i + 2..pts.len() {
            if i == 0 && j == pts.len() - 1 {
                continue;
            }
            if segments_touch(pts[i], pts[i + 1], pts[j], pts[(j + 1) % pts.len()]) {
                return Err("panel boundary crosses or touches itself".into());
            }
        }
    }
    Ok(())
}

fn triangulate(pts: &[[f32; 2]]) -> Result<Vec<Triangle>, String> {
    let mut active: Vec<_> = (0..pts.len()).collect();
    let mut tris = Vec::with_capacity(pts.len() - 2);
    while active.len() > 3 {
        let len = active.len();
        let (i, ear) = (0..len)
            .find_map(|i| {
                let ear = [
                    active[(i + len - 1) % len],
                    active[i],
                    active[(i + 1) % len],
                ];
                let [a, b, c] = ear.map(|v| pts[v]);
                (orient(a, b, c) > 1e-9
                    && active.iter().all(|v| {
                        let p = pts[*v];
                        ear.contains(v)
                            || [orient(a, b, p), orient(b, c, p), orient(c, a, p)]
                                .iter()
                                .any(|s| *s < -1e-9)
                    }))
                .then_some((i, ear))
            })
            .ok_or("could not triangulate panel face")?;
        active.remove(i);
        tris.push(ear.map(|v| v as u32));
    }
    tris.push([active[0] as u32, active[1] as u32, active[2] as u32]);
    Ok(tris)
}

fn inward(a: [f32; 2], b: [f32; 2]) -> Result<[f32; 2], String> {
    let d = normalize([a[1] - b[1], b[0] - a[0], 0.0]).ok_or("collapsed rim segment")?;
    Ok([d[0], d[1]])
}

fn inset(pts: &[[f32; 2]], bevel: f32) -> Result<Vec<[f32; 2]>, String> {
    let n = pts.len();
    let ring = (0..n)
        .map(|i| {
            let p = pts[i];
            let a = inward(pts[(i + n - 1) % n], p)?;
            let b = inward(p, pts[(i + 1) % n])?;
            let denom = 1.0 + a[0] * b[0] + a[1] * b[1];
            if denom < 0.02 {
                return Err("panel bevel meets an acute or reversing rim corner".into());
            }
            Ok([
                p[0] + bevel * (a[0] + b[0]) / denom,
                p[1] + bevel * (a[1] + b[1]) / denom,
            ])
        })
        .collect::<Result<Vec<_>, String>>()?;
    simple_ring(&ring)?;
    if (0..n).any(|i| {
        let j = (i + 1) % n;
        (pts[j][0] - pts[i][0]) * (ring[j][0] - ring[i][0])
            + (pts[j][1] - pts[i][1]) * (ring[j][1] - ring[i][1])
            <= 0.0
    }) || (0..n).any(|i| {
        (0..n).any(|j| segments_touch(pts[i], pts[(i + 1) % n], ring[j], ring[(j + 1) % n]))
    }) {
        return Err("panel bevel crosses or consumes a rim edge".into());
    }
    Ok(ring)
}

fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let v = [p[0] - a[0], p[1] - a[1]];
    let t = ((d[0] * v[0] + d[1] * v[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
    (v[0] - t * d[0]).hypot(v[1] - t * d[1])
}

pub(crate) fn join_rings(tris: &mut Vec<Triangle>, upper: u32, lower: u32, n: u32) {
    for a in 0..n {
        let b = (a + 1) % n;
        tris.push([upper + a, lower + a, lower + b]);
        tris.push([upper + a, lower + b, upper + b]);
    }
}

/// Construct a single panel by projecting the rim for triangulation and
/// displacing its two faces along the same thickness axis.
pub fn panel_shell(spec: &PanelShell) -> Result<Mesh, String> {
    panel_shell_with_faces(spec).map(|(mesh, _)| mesh)
}

/// Returns the mesh and number of triangles in each face. The front comes
/// first, then the back, then all bevels and edge walls.
pub fn panel_shell_with_faces(spec: &PanelShell) -> Result<(Mesh, usize), String> {
    let mut boundary = spec.boundary.clone();
    if boundary.len() > 3 && boundary.first() == boundary.last() {
        boundary.pop();
    }
    if !(3..=256).contains(&boundary.len())
        || !boundary.iter().copied().all(finite3)
        || !(0.001..=64.0).contains(&spec.thickness)
        || !spec.bevel.is_finite()
        || spec.bevel < 0.0
        || spec.bevel * 2.0 >= spec.thickness
        || !spec.relief.is_finite()
    {
        return Err("invalid panel boundary, thickness, bevel or relief".into());
    }
    let origin = boundary[0];
    let mut area_normal = [0.0; 3];
    for i in 0..boundary.len() {
        let next = (i + 1) % boundary.len();
        area_normal = add(
            area_normal,
            cross(sub(boundary[i], origin), sub(boundary[next], origin)),
        );
    }
    let n = normalize(area_normal).ok_or("panel boundary has no area")?;
    let u = normalize(cross(
        n,
        if n[2].abs() < 0.8 {
            [0., 0., 1.]
        } else {
            [0., 1., 0.]
        },
    ))
    .ok_or("invalid panel plane")?;
    let v = cross(n, u);
    let project = |p: Vec3| {
        let q = sub(p, origin);
        [dot(q, u), dot(q, v)]
    };
    let mut xy: Vec<_> = boundary.iter().copied().map(project).collect();
    simple_ring(&xy)?;
    if let Some(chips) = &spec.chips {
        if !(0.0..=1.0).contains(&chips.chance) || !chips.depth.is_finite() || chips.depth <= 0.0 {
            return Err("chips need a positive depth and a chance in 0..=1".into());
        }
        let mut state = chips.seed;
        let mut altered = Vec::new();
        let mut altered_xy = Vec::new();
        for i in 0..boundary.len() {
            let j = (i + 1) % boundary.len();
            altered.push(boundary[i]);
            altered_xy.push(xy[i]);
            if random_unit(&mut state) < chips.chance {
                let t = 0.35 + 0.3 * random_unit(&mut state);
                let [du, dv] = inward(xy[i], xy[j])?;
                let depth = chips.depth.min(0.22 * dist(boundary[i], boundary[j]));
                for (s, h) in [(t - 0.15, 0.0), (t, depth), (t + 0.15, 0.0)] {
                    let p = add(
                        lerp3(boundary[i], boundary[j], s),
                        add(scale(u, du * h), scale(v, dv * h)),
                    );
                    altered.push(p);
                    altered_xy.push(project(p));
                }
            }
        }
        boundary = altered;
        xy = altered_xy;
        simple_ring(&xy)?;
    }
    let midline = spec.midline.map(|[a, b]| [project(a), project(b)]);
    if let Some([a, b]) = midline {
        if !a.iter().chain(b.iter()).all(|x| x.is_finite())
            || (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-5
        {
            return Err("panel midline must have two distinct projected points".into());
        }
    }
    let face_xy = if spec.bevel > 0.0 {
        inset(&xy, spec.bevel)?
    } else {
        xy.clone()
    };
    let face: Vec<_> = boundary
        .iter()
        .zip(xy.iter().zip(&face_xy))
        .map(|(&p, (a, b))| add(p, add(scale(u, b[0] - a[0]), scale(v, b[1] - a[1]))))
        .collect();
    let rim = face.len() as u32;
    let (mut face, mut tris) = (face, triangulate(&face_xy)?);
    if spec.relief != 0.0 {
        let mut midpoints = BTreeMap::new();
        tris = tris
            .into_iter()
            .flat_map(|[a, b, c]| {
                let center = face.len() as u32;
                let [pa, pb, pc] = [a, b, c].map(|i| face[i as usize]);
                face.push(scale(add(add(pa, pb), pc), 1.0 / 3.0));
                let mut subdivided = Vec::with_capacity(6);
                for (start, end) in [(a, b), (b, c), (c, a)] {
                    let (lo, hi) = (start.min(end), start.max(end));
                    if hi - lo == 1 || (lo == 0 && hi == rim - 1) {
                        subdivided.push([start, end, center]);
                    } else {
                        let mid = *midpoints.entry((lo, hi)).or_insert_with(|| {
                            let i = face.len() as u32;
                            face.push(lerp3(face[lo as usize], face[hi as usize], 0.5));
                            i
                        });
                        subdivided.extend([[start, mid, center], [mid, end, center]]);
                    }
                }
                subdivided
            })
            .collect();
        let width = (polygon_signed_area_2d(&face_xy) as f32).sqrt();
        let interior = &mut face[rim as usize..];
        let weights: Vec<_> = interior
            .iter()
            .map(|&p| {
                let q = project(p);
                let edge = (0..face_xy.len())
                    .map(|i| segment_distance(q, face_xy[i], face_xy[(i + 1) % face_xy.len()]))
                    .fold(f32::INFINITY, f32::min);
                midline.map_or(edge, |[s, t]| {
                    edge / (1.0 + 4.0 * segment_distance(q, s, t) / width)
                })
            })
            .collect();
        let peak = weights.iter().copied().fold(0.0f32, f32::max);
        if peak <= 0.0 {
            return Err("panel has no interior for relief".into());
        }
        for (p, w) in interior.iter_mut().zip(weights) {
            *p = add(*p, scale(n, spec.relief * w / peak));
        }
    }

    let half = spec.thickness * 0.5;
    let back = face.len() as u32;
    let mut positions: Vec<_> = face.iter().map(|&p| add(p, scale(n, half))).collect();
    positions.extend(face.iter().map(|&p| add(p, scale(n, -half))));
    let face_triangles = tris.len();
    let back_tris: Vec<_> = tris
        .iter()
        .map(|&[a, b, c]| [a + back, c + back, b + back])
        .collect();
    tris.extend(back_tris);
    if spec.bevel > 0.0 {
        let top_rim = positions.len() as u32;
        let bottom_rim = top_rim + rim;
        positions.extend(
            boundary
                .iter()
                .map(|&p| add(p, scale(n, half - spec.bevel))),
        );
        positions.extend(
            boundary
                .iter()
                .map(|&p| add(p, scale(n, spec.bevel - half))),
        );
        join_rings(&mut tris, 0, top_rim, rim);
        join_rings(&mut tris, top_rim, bottom_rim, rim);
        join_rings(&mut tris, bottom_rim, back, rim);
    } else {
        join_rings(&mut tris, 0, back, rim);
    }
    let mesh = Mesh {
        positions,
        triangles: tris,
    };
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok((mesh, face_triangles))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn concave_panel() -> PanelShell {
        PanelShell {
            boundary: vec![
                [0., 0., 0.],
                [8., 0., 0.],
                [8., 7., 0.],
                [4., 3., 0.],
                [0., 7., 0.],
            ],
            thickness: 0.6,
            bevel: 0.08,
            relief: 0.9,
            midline: Some([[1., 2., 0.], [7., 2., 0.]]),
            chips: Some(EdgeChips {
                seed: 7,
                chance: 0.5,
                depth: 0.35,
            }),
        }
    }

    #[test]
    fn concave_beveled_panel_is_closed_seeded_and_reversible_in_relief() {
        let mut spec = concave_panel();
        let crown = panel_shell(&spec).unwrap();
        assert_eq!(crown, panel_shell(&spec).unwrap());
        assert!(crown.closed_edges());
        assert!(crown.positions.iter().any(|p| (p[2] - 1.2).abs() < 1e-5));
        spec.relief = -0.9;
        let slump = panel_shell(&spec).unwrap();
        assert!(slump.positions.iter().any(|p| (p[2] + 1.2).abs() < 1e-5));
        assert!((crown.signed_volume() - slump.signed_volume()).abs() < 1e-4);
        spec.chips.as_mut().unwrap().seed = 8;
        assert_ne!(slump, panel_shell(&spec).unwrap());
    }

    #[test]
    fn rejects_crossing_boundary_and_oversized_bevel() {
        let mut spec = concave_panel();
        spec.boundary.swap(1, 2);
        assert!(panel_shell(&spec).is_err());
        spec = concave_panel();
        spec.bevel = spec.thickness;
        assert!(panel_shell(&spec).is_err());
    }
}
