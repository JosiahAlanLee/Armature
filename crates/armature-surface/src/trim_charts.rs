use crate::contract::len3;
use crate::unwrap::{count_positive_area_uv_overlaps, triangle_overlap_area_2d};
use armature_core::{cross, dot, sub, Mesh, Vec3};
use std::collections::BTreeMap;

pub(crate) type UvTri = [[f32; 2]; 3];
pub(crate) const MAX_TRIM_FACES: usize = 64;

pub(crate) fn bounds(uvs: &[UvTri]) -> ([f32; 2], [f32; 2]) {
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for p in uvs.iter().flatten() {
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    (lo, hi)
}

/// Rotate a metric chart to reduce wasted space around elongated trim.
pub(crate) fn orient_for_packing(uvs: &mut [UvTri]) {
    let mut best = f32::INFINITY;
    let mut axis = [1.0, 0.0];
    let mut candidate = uvs.to_vec();
    for d in std::iter::once([1.0, 0.0])
        .chain(uvs.iter().flat_map(|t| {
            (0..3).filter_map(move |i| {
                let [a, b] = [t[i], t[(i + 1) % 3]];
                let [x, y] = [b[0] - a[0], b[1] - a[1]];
                let length = x.hypot(y);
                (length > 1e-6).then_some([x / length, y / length])
            })
        }))
        .take(257)
    {
        for (dst, src) in candidate.iter_mut().flatten().zip(uvs.iter().flatten()) {
            *dst = [
                src[0] * d[0] + src[1] * d[1],
                -src[0] * d[1] + src[1] * d[0],
            ];
        }
        let (lo, hi) = bounds(&candidate);
        let [w, h] = [hi[0] - lo[0], hi[1] - lo[1]];
        let area = w * h;
        if area < best {
            best = area;
            axis = if w > h { d } else { [d[1], -d[0]] };
        }
    }
    for p in uvs.iter_mut().flatten() {
        *p = [
            p[0] * axis[0] + p[1] * axis[1],
            -p[0] * axis[1] + p[1] * axis[0],
        ];
    }
}

fn place_triangle(mesh: &Mesh, ti: usize, edge: usize, a: [f32; 2], b: [f32; 2]) -> UvTri {
    let tri = mesh.triangles[ti];
    let p = |i| mesh.positions[tri[i] as usize];
    let ab = sub(p((edge + 1) % 3), p(edge));
    let ac = sub(p((edge + 2) % 3), p(edge));
    let length = len3(ab);
    let x = dot(ab, ac) / length;
    let y = len3(cross(ab, ac)) / length;
    let [dx, dy] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
    let mut result = [[0.0; 2]; 3];
    result[edge] = a;
    result[(edge + 1) % 3] = b;
    result[(edge + 2) % 3] = [a[0] + dx * x + dy * y, a[1] + dy * x - dx * y];
    result
}

fn score_span(lo: [f32; 2], hi: [f32; 2], uv: UvTri) -> f32 {
    let a = uv[0];
    let b = uv[1];
    let c = uv[2];
    (0..2)
        .map(|i| hi[i].max(a[i]).max(b[i]).max(c[i]) - lo[i].min(a[i]).min(b[i]).min(c[i]))
        .product()
}

fn fits(candidate: UvTri, laid: &[(usize, UvTri)]) -> bool {
    let wide = |t: UvTri| t.map(|p| p.map(f64::from));
    let a = wide(candidate);
    laid.iter()
        .all(|&(_, b)| triangle_overlap_area_2d(&a, &wide(b)) <= 1e-9)
}

fn grow_net(
    mesh: &Mesh,
    normals: &[Vec3],
    welded: &[u32],
    adj: &[Vec<usize>],
    component: &[usize],
    seed: usize,
) -> Vec<(usize, UvTri)> {
    let [a, b, _] = mesh.triangles[seed].map(|i| mesh.positions[i as usize]);
    let mut laid = vec![(
        seed,
        place_triangle(mesh, seed, 0, [0.0, 0.0], [len3(sub(b, a)), 0.0]),
    )];
    let mut remaining = component.to_vec();
    remaining.retain(|&i| i != seed);
    while !remaining.is_empty() {
        let mut candidates = Vec::new();
        let uvs: Vec<_> = laid.iter().map(|p| p.1).collect();
        let (lo, hi) = bounds(&uvs);
        for &(from, uv) in &laid {
            let ids = mesh.triangles[from].map(|i| welded[i as usize]);
            for &to in &adj[from] {
                if remaining.binary_search(&to).is_err() {
                    continue;
                }
                let corners = mesh.triangles[to].map(|i| welded[i as usize]);
                for i in 0..3 {
                    if let Some(j) = (0..3)
                        .find(|&j| ids[j] == corners[(i + 1) % 3] && ids[(j + 1) % 3] == corners[i])
                    {
                        let proposal = place_triangle(mesh, to, i, uv[(j + 1) % 3], uv[j]);
                        let cosine = dot(normals[from], normals[to]);
                        let score = score_span(lo, hi, proposal);
                        candidates.push((cosine > 0.9999, score, to, proposal));
                        break;
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        let Some((_, _, to, uv)) = candidates.into_iter().find(|x| fits(x.3, &laid)) else {
            break;
        };
        laid.push((to, uv));
        remaining.retain(|&i| i != to);
    }
    laid
}

// Independent hinge paths can reach the same corner with slightly different
// floating-point coordinates. Reuse a nearby UV for that exact mesh vertex
// before packing, while leaving vertices on genuinely cut seams distinct.
fn weld_net_corners(mesh: &Mesh, welded: &[u32], triangles: &[usize], uvs: &mut [UvTri]) {
    let (lo, hi) = bounds(uvs);
    let tolerance = (hi[0] - lo[0]).max(hi[1] - lo[1]) * 1e-6;
    let mut corners = BTreeMap::<u32, Vec<[f32; 2]>>::new();
    for (&ti, uv) in triangles.iter().zip(uvs) {
        for (&vi, point) in mesh.triangles[ti].iter().zip(uv) {
            let copies = corners.entry(welded[vi as usize]).or_default();
            if let Some(&same) = copies.iter().find(|same| {
                (same[0] - point[0]).abs().max((same[1] - point[1]).abs()) <= tolerance
            }) {
                *point = same;
            } else {
                copies.push(*point);
            }
        }
    }
}

/// Cut a small component into a metric net. Larger parts use normal-cone
/// projection, which keeps broad pane faces from being cut into hinge trees.
pub(crate) fn unfold_trim(
    mesh: &Mesh,
    normals: &[Vec3],
    welded: &[u32],
    adj: &[Vec<usize>],
    component: &[usize],
) -> Option<(Vec<usize>, Vec<UvTri>)> {
    let mut roots = component.to_vec();
    let area = |i: usize| {
        let [a, b, c] = mesh.triangles[i].map(|v| mesh.positions[v as usize]);
        len3(cross(sub(b, a), sub(c, a)))
    };
    roots.sort_by(|&a, &b| area(b).total_cmp(&area(a)).then(a.cmp(&b)));
    for seed in roots.into_iter().take(8) {
        let mut laid = grow_net(mesh, normals, welded, adj, component, seed);
        if laid.len() != component.len() {
            continue;
        }
        laid.sort_by_key(|p| p.0);
        let (triangles, mut uvs): (Vec<_>, Vec<_>) = laid.into_iter().unzip();
        weld_net_corners(mesh, welded, &triangles, &mut uvs);
        orient_for_packing(&mut uvs);
        if count_positive_area_uv_overlaps(&uvs, 16, 1e-8) == 0 {
            return Some((triangles, uvs));
        }
    }
    None
}
