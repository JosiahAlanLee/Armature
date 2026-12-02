use crate::panel::random_unit;
use crate::shell::{
    assemble_sealed_shell, ShellGridSpec, MAX_SHELL_THICKNESS, MIN_SHELL_THICKNESS,
};
use crate::vec::{add, dist, finite3, lerp3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Vec3};

#[derive(Clone, Debug, PartialEq)]
pub struct GuidedStrip {
    pub left: Vec<Vec3>,
    pub right: Vec<Vec3>,
    pub thickness: f32,
    pub across: usize,
    pub taper: [f32; 2],
    pub lap: StripLap,
    pub ragged: Option<RaggedEnds>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StripLap {
    pub left: f32,
    pub right: f32,
    pub lift: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RaggedEnds {
    pub seed: u64,
    pub depth: f32,
}

struct Guide<'a> {
    points: &'a [Vec3],
    stations: Vec<f32>,
}

impl<'a> Guide<'a> {
    fn new(points: &'a [Vec3]) -> Result<Self, String> {
        if !(2..=256).contains(&points.len()) || !points.iter().copied().all(finite3) {
            return Err("each strip guide needs 2..=256 finite points".into());
        }
        let mut stations = vec![0.0];
        let mut length = 0.0;
        for edge in points.windows(2) {
            let span = dist(edge[0], edge[1]);
            if !span.is_finite() || span < 1e-5 {
                return Err("strip guide has a collapsed segment".into());
            }
            length += span;
            stations.push(length);
        }
        if !length.is_finite() {
            return Err("strip guide length overflow".into());
        }
        stations.iter_mut().for_each(|s| *s /= length);
        Ok(Self { points, stations })
    }

    fn at(&self, t: f32) -> Vec3 {
        let i = self
            .stations
            .partition_point(|&s| s < t)
            .clamp(1, self.stations.len() - 1);
        let [a, b] = [self.stations[i - 1], self.stations[i]];
        lerp3(self.points[i - 1], self.points[i], (t - a) / (b - a))
    }
}

fn sample_normal(
    grid: &[Vec3],
    cols: usize,
    rows: usize,
    i: usize,
    j: usize,
) -> Result<Vec3, String> {
    let u = sub(
        grid[j * cols + (i + 1).min(cols - 1)],
        grid[j * cols + i.saturating_sub(1)],
    );
    let v = sub(
        grid[(j + 1).min(rows - 1) * cols + i],
        grid[j.saturating_sub(1) * cols + i],
    );
    normalize(cross(u, v)).ok_or("strip has a singular tangent frame".into())
}

fn check_cells(grid: &[Vec3], cols: usize, rows: usize) -> Result<(), String> {
    for j in 0..rows - 1 {
        for i in 0..cols - 1 {
            let k = j * cols + i;
            let [a, b, c, d] = [grid[k], grid[k + 1], grid[k + cols + 1], grid[k + cols]];
            if dot(cross(sub(b, a), sub(c, a)), cross(sub(c, a), sub(d, a))) <= 0.0 {
                return Err(format!("strip folds or collapses at cell ({i}, {j})"));
            }
        }
    }
    Ok(())
}

/// Resample two guides at the union of their normalized arc-length stations,
/// then seal an optionally lapped and ragged ribbon.
pub fn guided_strip(spec: &GuidedStrip) -> Result<Mesh, String> {
    if !(MIN_SHELL_THICKNESS..=MAX_SHELL_THICKNESS).contains(&spec.thickness)
        || !(2..=64).contains(&spec.across)
        || spec.taper.iter().any(|t| !(0.01..=4.0).contains(t))
        || [spec.lap.left, spec.lap.right, spec.lap.lift]
            .into_iter()
            .any(|n| !n.is_finite() || n < 0.0)
        || spec
            .ragged
            .as_ref()
            .is_some_and(|r| !r.depth.is_finite() || r.depth <= 0.0)
    {
        return Err("invalid strip thickness, across count, taper, lap or ragged depth".into());
    }
    let left = Guide::new(&spec.left)?;
    let right = Guide::new(&spec.right)?;
    let mut stations = left.stations.clone();
    stations.extend(&right.stations);
    stations.sort_by(f32::total_cmp);
    stations.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);
    *stations.last_mut().unwrap() = 1.0;

    let left_lap = usize::from(spec.lap.left > 0.0);
    let right_lap = usize::from(spec.lap.right > 0.0);
    let cols = spec.across + 1 + left_lap + right_lap;
    let rows = stations.len();
    let mut mid = Vec::with_capacity(cols * rows);
    for t in stations {
        let a = left.at(t);
        let b = right.at(t);
        let across = normalize(sub(b, a)).ok_or("strip guides meet at a station")?;
        let center = lerp3(a, b, 0.5);
        let taper = spec.taper[0] + (spec.taper[1] - spec.taper[0]) * t;
        let a = add(center, scale(sub(a, center), taper));
        let b = add(center, scale(sub(b, center), taper));
        if left_lap > 0 {
            mid.push(add(a, scale(across, -spec.lap.left)));
        }
        for i in 0..=spec.across {
            mid.push(lerp3(a, b, i as f32 / spec.across as f32));
        }
        if right_lap > 0 {
            mid.push(add(b, scale(across, spec.lap.right)));
        }
    }

    if let Some(ragged) = &spec.ragged {
        // Recess sampled end points into their own adjacent span. The clamp
        // also leaves a gap between the two ends on a single-span guide.
        let mut state = ragged.seed;
        for i in 0..cols {
            let start = mid[i];
            let end_id = (rows - 1) * cols + i;
            let first_span = sub(mid[cols + i], start);
            let last_span = sub(mid[end_id - cols], mid[end_id]);
            for (id, span) in [(i, first_span), (end_id, last_span)] {
                let length = crate::vec::length(span);
                if length <= 1e-6 {
                    return Err("collapsed strip end span".into());
                }
                let retract = (ragged.depth / length).min(0.38) * random_unit(&mut state);
                mid[id] = add(mid[id], scale(span, retract));
            }
        }
    }
    if spec.lap.lift > 0.0 {
        for j in 0..rows {
            let left_axis = sample_normal(&mid, cols, rows, left_lap, j)?;
            let right_axis = sample_normal(&mid, cols, rows, cols - 1 - right_lap, j)?;
            if left_lap > 0 {
                mid[j * cols] = add(mid[j * cols], scale(left_axis, spec.lap.lift));
            }
            if right_lap > 0 {
                let i = j * cols + cols - 1;
                mid[i] = add(mid[i], scale(right_axis, spec.lap.lift));
            }
        }
    }
    check_cells(&mid, cols, rows)?;
    let mut outer = Vec::with_capacity(mid.len());
    let mut inner = Vec::with_capacity(mid.len());
    for j in 0..rows {
        for i in 0..cols {
            let n = scale(sample_normal(&mid, cols, rows, i, j)?, spec.thickness * 0.5);
            let p = mid[j * cols + i];
            outer.push(add(p, n));
            inner.push(sub(p, n));
        }
    }
    check_cells(&outer, cols, rows)?;
    check_cells(&inner, cols, rows)?;
    assemble_sealed_shell(
        ShellGridSpec {
            nu: cols - 1,
            nv: rows - 1,
            periodic_u: false,
        },
        cols,
        &outer,
        &inner,
        |_, _| true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip() -> GuidedStrip {
        GuidedStrip {
            left: vec![[0., 0., 0.], [0., 9., 0.]],
            right: vec![[5., 0., 0.], [5., 3., 1.], [4., 9., 1.]],
            thickness: 0.25,
            across: 6,
            taper: [1., 0.35],
            lap: StripLap {
                left: 0.6,
                right: 0.0,
                lift: 0.3,
            },
            ragged: Some(RaggedEnds {
                seed: 19,
                depth: 0.5,
            }),
        }
    }

    #[test]
    fn unequal_guides_give_one_lapped_seeded_closed_strip() {
        let mut spec = strip();
        let mesh = guided_strip(&spec).unwrap();
        assert_eq!(mesh, guided_strip(&spec).unwrap());
        assert!(mesh.closed_edges());
        assert_eq!(mesh.positions.len(), 2 * 3 * 8);
        assert!(mesh.positions.iter().any(|p| p[0] < -0.5));
        spec.ragged.as_mut().unwrap().seed += 1;
        assert_ne!(mesh, guided_strip(&spec).unwrap());
    }

    #[test]
    fn rejects_collapsed_or_crossed_guides() {
        let mut spec = strip();
        spec.right[1] = spec.right[0];
        assert!(guided_strip(&spec).is_err());
        spec = strip();
        spec.right = vec![[5., 0., 0.], [-5., 9., 0.]];
        assert!(guided_strip(&spec).is_err());
    }
}
