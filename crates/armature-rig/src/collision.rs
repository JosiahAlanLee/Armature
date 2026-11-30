//! Exact dual-BVH 3D triangle-to-triangle distance & intersection verifier (`armature.motion.v0.1`, `W5-A4`).
//!
//! Deliberately avoids claiming continuous collision detection (CCD) from discrete poses
//! (`continuous_ccd_claimed: false`); evaluates exact 3D triangle-interior and edge-edge
//! distances/intersections at every sampled pose and inter-key midpoint.

use crate::math::dist3;
use armature_core::{cross, dot, sub, Mesh, Vec3};

pub const MOTION_SCHEMA_V01: &str = "armature.motion.v0.1";

#[derive(Clone, Copy, Debug)]
struct TriPrim {
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    lo: Vec3,
    hi: Vec3,
    centroid: Vec3,
}

#[derive(Clone, Debug)]
enum BvhNode {
    Leaf {
        lo: Vec3,
        hi: Vec3,
        start: usize,
        count: usize,
    },
    Inner {
        lo: Vec3,
        hi: Vec3,
        left: usize,
        right: usize,
    },
}

impl BvhNode {
    #[inline]
    fn bounds(&self) -> (Vec3, Vec3) {
        match *self {
            Self::Leaf { lo, hi, .. } | Self::Inner { lo, hi, .. } => (lo, hi),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TriBvh {
    tris: Vec<TriPrim>,
    nodes: Vec<BvhNode>,
}

#[inline]
pub fn aabb_dist_sq(a_lo: Vec3, a_hi: Vec3, b_lo: Vec3, b_hi: Vec3) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        let gap = if a_hi[k] < b_lo[k] {
            b_lo[k] - a_hi[k]
        } else if b_hi[k] < a_lo[k] {
            a_lo[k] - b_hi[k]
        } else {
            0.0
        };
        d2 += gap * gap;
    }
    d2
}

impl TriBvh {
    pub fn build(mesh: &Mesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.triangles.len());
        for &t in &mesh.triangles {
            let p0 = mesh.positions[t[0] as usize];
            let p1 = mesh.positions[t[1] as usize];
            let p2 = mesh.positions[t[2] as usize];
            let lo = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let hi = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            let centroid = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            tris.push(TriPrim {
                p0,
                p1,
                p2,
                lo,
                hi,
                centroid,
            });
        }
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        if !tris.is_empty() {
            let len = tris.len();
            Self::build_rec(&mut tris, 0, len, &mut nodes);
        }
        Self { tris, nodes }
    }

    fn build_rec(
        tris: &mut [TriPrim],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut c_lo = [f32::INFINITY; 3];
        let mut c_hi = [f32::NEG_INFINITY; 3];
        for tp in &tris[start..end] {
            for k in 0..3 {
                lo[k] = lo[k].min(tp.lo[k]);
                hi[k] = hi[k].max(tp.hi[k]);
                c_lo[k] = c_lo[k].min(tp.centroid[k]);
                c_hi[k] = c_hi[k].max(tp.centroid[k]);
            }
        }
        let idx = nodes.len();
        let count = end - start;
        if count <= 6 {
            nodes.push(BvhNode::Leaf {
                lo,
                hi,
                start,
                count,
            });
            return idx;
        }
        let ext = [c_hi[0] - c_lo[0], c_hi[1] - c_lo[1], c_hi[2] - c_lo[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        tris[start..end].sort_by(|a, b| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mid = start + count / 2;
        nodes.push(BvhNode::Leaf {
            lo,
            hi,
            start: 0,
            count: 0,
        });
        let left = Self::build_rec(tris, start, mid, nodes);
        let right = Self::build_rec(tris, mid, end, nodes);
        nodes[idx] = BvhNode::Inner {
            lo,
            hi,
            left,
            right,
        };
        idx
    }

    pub fn root_bounds(&self) -> Option<(Vec3, Vec3)> {
        self.nodes.first().map(BvhNode::bounds)
    }
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson real-time Voronoi region method).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc = sub(c, b);
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
    }

    let denom = 1.0 / (va + vb + vc).max(1e-20);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

/// Closest points `(pa, pb)` between two 3D segments `[p1, q1]` and `[p2, q2]`.
fn closest_points_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);

    let (s, t) = if a <= 1e-16 && e <= 1e-16 {
        (0.0, 0.0)
    } else if a <= 1e-16 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= 1e-16 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-16 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    (
        [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s],
        [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t],
    )
}

/// Exact Möller-Trumbore segment `[s0, s1]` vs triangle `(t0, t1, t2)` piercing check.
fn segment_intersects_triangle(s0: Vec3, s1: Vec3, t0: Vec3, t1: Vec3, t2: Vec3) -> Option<Vec3> {
    let dir = sub(s1, s0);
    let e1 = sub(t1, t0);
    let e2 = sub(t2, t0);
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if det.abs() <= 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub(s0, t0);
    let u = dot(tvec, pvec) * inv_det;
    if !(-1e-5..=1.0 + 1e-5).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return None;
    }
    let t = dot(e2, qvec) * inv_det;
    if (-1e-5..=1.0 + 1e-5).contains(&t) {
        Some([
            s0[0] + dir[0] * t.clamp(0.0, 1.0),
            s0[1] + dir[1] * t.clamp(0.0, 1.0),
            s0[2] + dir[2] * t.clamp(0.0, 1.0),
        ])
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PairDistanceResult {
    pub distance: f32,
    pub intersecting: bool,
    pub witness_a: Vec3,
    pub witness_b: Vec3,
}

/// Exact 3D distance and intersection query between two triangles `(a0,a1,a2)` and `(b0,b1,b2)`.
pub fn triangle_triangle_distance(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> PairDistanceResult {
    for &(s0, s1) in &[(a0, a1), (a1, a2), (a2, a0)] {
        if let Some(hit) = segment_intersects_triangle(s0, s1, b0, b1, b2) {
            return PairDistanceResult {
                distance: 0.0,
                intersecting: true,
                witness_a: hit,
                witness_b: hit,
            };
        }
    }
    for &(s0, s1) in &[(b0, b1), (b1, b2), (b2, b0)] {
        if let Some(hit) = segment_intersects_triangle(s0, s1, a0, a1, a2) {
            return PairDistanceResult {
                distance: 0.0,
                intersecting: true,
                witness_a: hit,
                witness_b: hit,
            };
        }
    }

    let mut best_d2 = f32::INFINITY;
    let mut best_a = a0;
    let mut best_b = b0;

    let mut update = |pa: Vec3, pb: Vec3| {
        let d = sub(pa, pb);
        let d2 = dot(d, d);
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = pa;
            best_b = pb;
        }
    };

    for &pa in &[a0, a1, a2] {
        update(pa, closest_point_on_triangle(pa, b0, b1, b2));
    }
    for &pb in &[b0, b1, b2] {
        update(closest_point_on_triangle(pb, a0, a1, a2), pb);
    }

    let edges_a = [(a0, a1), (a1, a2), (a2, a0)];
    let edges_b = [(b0, b1), (b1, b2), (b2, b0)];
    for &(ea0, ea1) in &edges_a {
        for &(eb0, eb1) in &edges_b {
            let (pa, pb) = closest_points_segment_segment(ea0, ea1, eb0, eb1);
            update(pa, pb);
        }
    }

    let dist = best_d2.max(0.0).sqrt();
    PairDistanceResult {
        distance: dist,
        intersecting: false,
        witness_a: best_a,
        witness_b: best_b,
    }
}

/// Exact dual-BVH branch-and-bound minimum 3D triangle-to-triangle distance between two meshes.
pub fn bvh_min_distance(a: &TriBvh, b: &TriBvh, cutoff: f32) -> Option<PairDistanceResult> {
    if a.nodes.is_empty() || b.nodes.is_empty() {
        return None;
    }
    let (alo, ahi) = a.nodes[0].bounds();
    let (blo, bhi) = b.nodes[0].bounds();
    if aabb_dist_sq(alo, ahi, blo, bhi) > cutoff * cutoff {
        return None;
    }

    let mut best = PairDistanceResult {
        distance: cutoff,
        intersecting: false,
        witness_a: [0.0; 3],
        witness_b: [0.0; 3],
    };
    let mut found = false;
    let mut stack: Vec<(usize, usize, f32)> = Vec::with_capacity(64);
    stack.push((0, 0, aabb_dist_sq(alo, ahi, blo, bhi)));

    while let Some((ia, ib, box_d2)) = stack.pop() {
        if box_d2 > best.distance * best.distance {
            continue;
        }
        match (&a.nodes[ia], &b.nodes[ib]) {
            (
                BvhNode::Leaf {
                    start: sa,
                    count: ca,
                    ..
                },
                BvhNode::Leaf {
                    start: sb,
                    count: cb,
                    ..
                },
            ) => {
                for ta in &a.tris[*sa..*sa + *ca] {
                    for tb in &b.tris[*sb..*sb + *cb] {
                        if aabb_dist_sq(ta.lo, ta.hi, tb.lo, tb.hi) > best.distance * best.distance
                        {
                            continue;
                        }
                        let r =
                            triangle_triangle_distance(ta.p0, ta.p1, ta.p2, tb.p0, tb.p1, tb.p2);
                        if r.intersecting {
                            return Some(r);
                        }
                        if r.distance <= best.distance {
                            best = r;
                            found = true;
                        }
                    }
                }
            }
            (BvhNode::Inner { left, right, .. }, BvhNode::Leaf { lo, hi, .. }) => {
                let (l_lo, l_hi) = a.nodes[*left].bounds();
                let (r_lo, r_hi) = a.nodes[*right].bounds();
                let dl = aabb_dist_sq(l_lo, l_hi, *lo, *hi);
                let dr = aabb_dist_sq(r_lo, r_hi, *lo, *hi);
                // Push larger distance first so smaller distance is popped & tightens bound first!
                if dl < dr {
                    if dr <= best.distance * best.distance {
                        stack.push((*right, ib, dr));
                    }
                    if dl <= best.distance * best.distance {
                        stack.push((*left, ib, dl));
                    }
                } else {
                    if dl <= best.distance * best.distance {
                        stack.push((*left, ib, dl));
                    }
                    if dr <= best.distance * best.distance {
                        stack.push((*right, ib, dr));
                    }
                }
            }
            (BvhNode::Leaf { lo, hi, .. }, BvhNode::Inner { left, right, .. }) => {
                let (l_lo, l_hi) = b.nodes[*left].bounds();
                let (r_lo, r_hi) = b.nodes[*right].bounds();
                let dl = aabb_dist_sq(*lo, *hi, l_lo, l_hi);
                let dr = aabb_dist_sq(*lo, *hi, r_lo, r_hi);
                if dl < dr {
                    if dr <= best.distance * best.distance {
                        stack.push((ia, *right, dr));
                    }
                    if dl <= best.distance * best.distance {
                        stack.push((ia, *left, dl));
                    }
                } else {
                    if dl <= best.distance * best.distance {
                        stack.push((ia, *left, dl));
                    }
                    if dr <= best.distance * best.distance {
                        stack.push((ia, *right, dr));
                    }
                }
            }
            (
                BvhNode::Inner {
                    left: la,
                    right: ra,
                    ..
                },
                BvhNode::Inner {
                    left: lb,
                    right: rb,
                    ..
                },
            ) => {
                let mut pairs = [
                    (*la, *lb, {
                        let (a0, a1) = a.nodes[*la].bounds();
                        let (b0, b1) = b.nodes[*lb].bounds();
                        aabb_dist_sq(a0, a1, b0, b1)
                    }),
                    (*la, *rb, {
                        let (a0, a1) = a.nodes[*la].bounds();
                        let (b0, b1) = b.nodes[*rb].bounds();
                        aabb_dist_sq(a0, a1, b0, b1)
                    }),
                    (*ra, *lb, {
                        let (a0, a1) = a.nodes[*ra].bounds();
                        let (b0, b1) = b.nodes[*lb].bounds();
                        aabb_dist_sq(a0, a1, b0, b1)
                    }),
                    (*ra, *rb, {
                        let (a0, a1) = a.nodes[*ra].bounds();
                        let (b0, b1) = b.nodes[*rb].bounds();
                        aabb_dist_sq(a0, a1, b0, b1)
                    }),
                ];
                // Sort descending so smallest distance is at the top of `stack`:
                pairs.sort_by(|x, y| y.2.partial_cmp(&x.2).unwrap_or(std::cmp::Ordering::Equal));
                let cap2 = best.distance * best.distance;
                for (ca, cb, d2) in pairs {
                    if d2 <= cap2 {
                        stack.push((ca, cb, d2));
                    }
                }
            }
        }
    }

    if found {
        let _ = dist3(best.witness_a, best.witness_b);
        Some(best)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_face_interior_piercing_and_measures_exact_parallel_gap() {
        // Triangle B lies in z = 0; Triangle A pierces B's interior vertically with all vertices far from B's vertices!
        let a = Mesh {
            positions: vec![[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [0.3, 0.2, 1.0]],
            triangles: vec![[0, 1, 2]],
        };
        let b = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        let ba = TriBvh::build(&a);
        let bb = TriBvh::build(&b);
        let hit = bvh_min_distance(&ba, &bb, 10.0).unwrap();
        assert!(hit.intersecting);
        assert_eq!(hit.distance, 0.0);

        // Parallel offset by z = 0.375 -> exact interior gap 0.375 u (smaller than any vertex-to-vertex distance!):
        let c = Mesh {
            positions: vec![[0.5, 0.5, 0.375], [0.6, 0.5, 0.375], [0.5, 0.6, 0.375]],
            triangles: vec![[0, 1, 2]],
        };
        let bc = TriBvh::build(&c);
        let gap = bvh_min_distance(&bc, &bb, 10.0).unwrap();
        assert!(!gap.intersecting);
        assert!((gap.distance - 0.375).abs() < 1e-5);
    }
}
