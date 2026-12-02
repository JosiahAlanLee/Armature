use crate::panel::orient;
use crate::validate::{validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES};
use crate::vec::{add, dist, finite3, lerp3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Triangle, Vec3};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq)]
pub struct CameGraph {
    pub vertices: Vec<Vec3>,
    pub edges: Vec<[usize; 2]>,
}

fn edge_key(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

fn point_key(p: Vec3) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

/// Find panel seam segments before bevels or chips. The same pair of
/// endpoints may be authored in either direction. Intermediate endpoints
/// on a neighboring collinear edge split that edge before counting its uses.
pub fn panel_borders(boundaries: &[&[Vec3]], include_boundary: bool) -> Result<CameGraph, String> {
    let mut map = BTreeMap::new();
    let mut vertices = Vec::new();
    let mut rings = Vec::new();
    for boundary in boundaries {
        let mut ring = Vec::new();
        for &p in *boundary {
            if !finite3(p) {
                return Err("non-finite panel border vertex".into());
            }
            let index = *map.entry(point_key(p)).or_insert_with(|| {
                let i = vertices.len();
                vertices.push(p);
                i
            });
            ring.push(index);
        }
        if ring.first() == ring.last() {
            ring.pop();
        }
        if ring.len() < 3 || ring.iter().collect::<BTreeSet<_>>().len() != ring.len() {
            return Err("panel border needs three or more distinct vertices".into());
        }
        rings.push(ring);
        if vertices.len() > 512 || rings.len() > 512 {
            return Err("panel border network exceeds 512 vertices or panels".into());
        }
    }

    let mut uses = BTreeMap::<[usize; 2], usize>::new();
    for ring in rings {
        let mut segments = BTreeSet::new();
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            let span = sub(vertices[b], vertices[a]);
            let len2 = dot(span, span);
            if len2 <= 1e-10 {
                return Err("collapsed panel border edge".into());
            }
            let mut cuts = vec![(0.0, a), (1.0, b)];
            for (j, &p) in vertices.iter().enumerate() {
                let t = dot(sub(p, vertices[a]), span) / len2;
                if t > 1e-6 && t < 1.0 - 1e-6 && dist(p, lerp3(vertices[a], vertices[b], t)) <= 1e-5
                {
                    cuts.push((t, j));
                }
            }
            cuts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for pair in cuts.windows(2) {
                if !segments.insert(edge_key(pair[0].1, pair[1].1)) {
                    return Err("panel border backtracks along itself".into());
                }
            }
        }
        for segment in segments {
            *uses.entry(segment).or_default() += 1;
        }
    }
    if uses.values().any(|&n| n > 2) {
        return Err("a panel border seam belongs to more than two panes".into());
    }
    let mut edges: Vec<_> = uses
        .into_iter()
        .filter_map(|(edge, n)| (n == 2 || include_boundary).then_some(edge))
        .collect();
    let kept: BTreeSet<_> = edges.iter().flatten().copied().collect();
    let mut remapped = vec![0; vertices.len()];
    let mut compact = Vec::with_capacity(kept.len());
    for old in kept {
        remapped[old] = compact.len();
        compact.push(vertices[old]);
    }
    for edge in &mut edges {
        *edge = edge.map(|v| remapped[v]);
    }
    Ok(CameGraph {
        vertices: compact,
        edges,
    })
}

struct Branch {
    to: usize,
    axis: [f32; 2],
    angle: f32,
    len: f32,
}

fn has_overlap(plane: &[[f32; 2]], tris: &[Triangle]) -> bool {
    let mut bounds: Vec<_> = tris
        .iter()
        .map(|t| {
            let pts = t.map(|i| plane[i as usize]);
            let min = std::array::from_fn::<_, 2, _>(|i| pts[0][i].min(pts[1][i]).min(pts[2][i]));
            let max = std::array::from_fn::<_, 2, _>(|i| pts[0][i].max(pts[1][i]).max(pts[2][i]));
            (min, max, pts)
        })
        .collect();
    bounds.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let separates = |a: [[f32; 2]; 3], b: [[f32; 2]; 3]| {
        (0..3).any(|i| b.iter().all(|&p| orient(a[i], a[(i + 1) % 3], p) <= 1e-9))
    };
    for (i, &(min, max, a)) in bounds.iter().enumerate() {
        for &(other_min, other_max, b) in &bounds[i + 1..] {
            if other_min[0] >= max[0] {
                break;
            }
            if other_min[1] < max[1]
                && other_max[1] > min[1]
                && !separates(a, b)
                && !separates(b, a)
            {
                return true;
            }
        }
    }
    false
}

/// Build one closed network from edge strips welded into shared junctions.
/// The face is a height field over the given normal's plane. Center-line
/// heights are retained so a single network can follow faceted panes.
pub fn came_network(graph: &CameGraph, normal: Vec3, radius: f32) -> Result<Mesh, String> {
    if !(0.001..=64.0).contains(&radius)
        || !(2..=512).contains(&graph.vertices.len())
        || !(1..=1024).contains(&graph.edges.len())
        || !graph.vertices.iter().copied().all(finite3)
    {
        return Err("invalid came size, radius or vertex coordinates".into());
    }
    let n = normalize(normal).ok_or("invalid came profile normal")?;
    let hint = if n[2].abs() < 0.8 {
        [0., 0., 1.]
    } else {
        [0., 1., 0.]
    };
    let u = normalize(cross(n, hint)).ok_or("invalid came projection plane")?;
    let v = cross(n, u);
    let origin = graph.vertices[0];
    let xy: Vec<_> = graph
        .vertices
        .iter()
        .map(|&p| {
            let d = sub(p, origin);
            [dot(d, u), dot(d, v)]
        })
        .collect();
    let mut weld = BTreeMap::new();
    let mut canonical = Vec::with_capacity(xy.len());
    for (i, &p) in graph.vertices.iter().enumerate() {
        canonical.push(*weld.entry(point_key(p)).or_insert(i));
    }
    let mut unique = BTreeSet::new();
    let mut adjacency: Vec<Vec<Branch>> = (0..xy.len()).map(|_| Vec::new()).collect();
    for &[a, b] in &graph.edges {
        if a >= xy.len() || b >= xy.len() {
            return Err("came edge vertex index out of range".into());
        }
        let (a, b) = (canonical[a], canonical[b]);
        if !unique.insert(edge_key(a, b)) {
            continue;
        }
        for (from, to) in [(a, b), (b, a)] {
            let d = [xy[to][0] - xy[from][0], xy[to][1] - xy[from][1]];
            let len = d[0].hypot(d[1]);
            if len <= 1e-5 {
                return Err("came edge collapses in the profile plane".into());
            }
            adjacency[from].push(Branch {
                to,
                axis: [d[0] / len, d[1] / len],
                angle: d[1].atan2(d[0]),
                len,
            });
        }
    }

    let mut visited = BTreeSet::new();
    let start = unique.first().ok_or("came network has no edges")?[0];
    let mut stack = vec![start];
    while let Some(i) = stack.pop() {
        if visited.insert(i) {
            stack.extend(adjacency[i].iter().map(|b| b.to));
        }
    }
    if visited.len() != weld.len() {
        return Err("came vertices must form a single connected graph".into());
    }

    let mut setback = vec![0.0f32; xy.len()];
    for (i, branches) in adjacency.iter_mut().enumerate() {
        branches.sort_by(|a, b| a.angle.total_cmp(&b.angle));
        if branches.len() < 2 {
            continue;
        }
        for a in 0..branches.len() {
            let b = (a + 1) % branches.len();
            let gap = (branches[b].angle - branches[a].angle).rem_euclid(std::f32::consts::TAU);
            if gap < 0.01 {
                return Err("came has overlapping or nearly coincident outgoing edges".into());
            }
            if gap < std::f32::consts::PI {
                setback[i] = setback[i].max(radius / (gap * 0.5).tan());
            }
        }
        setback[i] += radius * 0.35;
    }

    let mut positions = Vec::new();
    let mut projected = Vec::new();
    let push = |positions: &mut Vec<Vec3>, projected: &mut Vec<[f32; 2]>, p: Vec3, q: [f32; 2]| {
        let index = positions.len() as u32;
        positions.push(p);
        projected.push(q);
        index
    };
    let mut ports = BTreeMap::new();
    let mut top = Vec::new();
    for (i, branches) in adjacency.iter().enumerate() {
        let mut ring = Vec::new();
        for b in branches {
            if setback[i] + setback[b.to] >= b.len - 1e-5 {
                return Err("came radius is too large for the junction spacing".into());
            }
            let s = setback[i];
            let center = lerp3(graph.vertices[i], graph.vertices[b.to], s / b.len);
            let across = [-b.axis[1], b.axis[0]];
            let port = [-radius, radius].map(|offset| {
                push(
                    &mut positions,
                    &mut projected,
                    add(
                        center,
                        add(scale(u, across[0] * offset), scale(v, across[1] * offset)),
                    ),
                    [
                        xy[i][0] + s * b.axis[0] + across[0] * offset,
                        xy[i][1] + s * b.axis[1] + across[1] * offset,
                    ],
                )
            });
            ports.insert((i, b.to), port);
            ring.extend(port);
        }
        if branches.len() >= 2 {
            let center = push(&mut positions, &mut projected, graph.vertices[i], xy[i]);
            for j in 0..ring.len() {
                let a = ring[j];
                let b = ring[(j + 1) % ring.len()];
                if j % 2 == 1 {
                    let direction = |port: u32| {
                        let [x, y] = projected[port as usize];
                        (y - xy[i][1]).atan2(x - xy[i][0])
                    };
                    let start = direction(a);
                    let gap = (direction(b) - start).rem_euclid(std::f32::consts::TAU);
                    if gap >= std::f32::consts::PI {
                        let (y, x) = (start + gap * 0.5).sin_cos();
                        let h = radius * 0.75;
                        let cap = push(
                            &mut positions,
                            &mut projected,
                            add(graph.vertices[i], add(scale(u, h * x), scale(v, h * y))),
                            [xy[i][0] + h * x, xy[i][1] + h * y],
                        );
                        top.extend([[center, a, cap], [center, cap, b]]);
                        continue;
                    }
                }
                top.push([center, a, b]);
            }
        }
    }
    for [a, b] in unique {
        let [ar, al] = ports[&(a, b)];
        let [br, bl] = ports[&(b, a)];
        top.extend([[ar, bl, br], [ar, br, al]]);
    }

    if top.iter().any(|t| {
        let [a, b, c] = t.map(|i| projected[i as usize]);
        orient(a, b, c) <= 1e-9
    }) || has_overlap(&projected, &top)
    {
        return Err("came strips or junctions overlap in the profile plane".into());
    }

    let mut boundary = BTreeSet::new();
    for &[a, b, c] in &top {
        for edge in [(a, b), (b, c), (c, a)] {
            if !boundary.remove(&(edge.1, edge.0)) {
                boundary.insert(edge);
            }
        }
    }
    let offset = positions.len() as u32;
    let mut solid: Vec<_> = positions
        .iter()
        .map(|&p| add(p, scale(n, radius)))
        .collect();
    solid.extend(positions.iter().map(|&p| add(p, scale(n, -radius))));
    let mut triangles = top;
    let bottom: Vec<_> = triangles
        .iter()
        .map(|&[a, b, c]| [a + offset, c + offset, b + offset])
        .collect();
    triangles.extend(bottom);
    for (a, b) in boundary {
        triangles.extend([[a, a + offset, b + offset], [a, b + offset, b]]);
    }
    let mesh = Mesh {
        positions: solid,
        triangles,
    };
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welded_t_junction_omits_duplicate_rods_and_has_closed_ends() {
        let mut graph = CameGraph {
            vertices: vec![
                [0., 0., 0.],
                [-8., 0., 0.],
                [8., 0., 1.],
                [0., 8., 0.],
                [-0., 0., 0.],
            ],
            edges: vec![[0, 1], [2, 0], [3, 0], [1, 4]],
        };
        let mesh = came_network(&graph, [0., 0., 1.], 0.4).unwrap();
        graph.edges.pop();
        assert_eq!(mesh, came_network(&graph, [0., 0., 1.], 0.4).unwrap());
        assert_eq!(mesh.positions.len(), 26);
        assert!(mesh.closed_edges());
        assert!(mesh.signed_volume() > 0.);
    }

    #[test]
    fn discovers_split_pane_seams_and_rejects_crossed_graph() {
        let a = [[0., 0., 0.], [6., 0., 0.], [6., 8., 0.], [0., 8., 0.]];
        let b = [[6., 0., 0.], [12., 0., 0.], [12., 4., 0.], [6., 4., 0.]];
        let c = [[6., 4., 0.], [12., 4., 0.], [12., 8., 0.], [6., 8., 0.]];
        let graph = panel_borders(&[&a, &b, &c], false).unwrap();
        assert_eq!(graph.edges.len(), 3);
        assert!(came_network(&graph, [0., 0., 1.], 0.3).is_ok());
        let graph = CameGraph {
            vertices: vec![[0., 0., 0.], [6., 6., 0.], [6., 0., 0.], [0., 6., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 3]],
        };
        assert!(came_network(&graph, [0., 0., 1.], 0.3).is_err());
    }
}
