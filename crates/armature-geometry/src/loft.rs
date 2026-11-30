//! Generalized planar cross-section lofts (`W3-G1`).
//!
//! Conventions:
//! - Each `Section3D` defines a right-handed planar frame `(u_axis, v_axis, normal)` with
//!   `u_axis × v_axis = normal` and an implicit closed ring of `M >= 3` unique 2D points
//!   `points_2d` (no duplicated seam endpoint).
//! - Profile points MUST be strictly counter-clockwise (`CCW`) in `(u_axis, v_axis)`.
//! - Sections are ordered along `+normal`: consecutive section centers must advance forward
//!   along both sections' normals (`dot(origin_{k+1} - origin_k, normal_k) > MIN_SPAN_ADVANCE`),
//!   rejecting zero-thickness, coincident, or reversed section sequences.
//! - End caps are separated from longitudinal tube tessellation:
//!   - `loft_open_tube` emits only the uncapped longitudinal surface (intermediate helper, not a solid).
//!   - `loft_solid` validates strict polygon convexity on both end profiles before deterministic
//!     boundary-vertex fan triangulation (explicitly rejecting concave caps rather than producing
//!     invalid fans) and verifies closed-solid manifoldness and positive volume.
//!   - `loft_hollow_solid` connects paired outer + inner `CCW` section sequences and seals both
//!     ends with annular quad-strip caps (supporting hollow collars, sleeves, and arch frames).
//! - Not detected: global non-adjacent self-intersection of sharply curved or self-crossing multi-span tubes.

use crate::validate::{
    validate_closed_solid, validate_surface_mesh, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES,
};
use crate::vec::{add, dist, finite2, finite3, frame_from_normal_and_up, lerp3, scale};
use armature_core::{cross, dot, sub, Mesh, Triangle, Vec3};

const MIN_RING_EDGE: f32 = 1e-5;
const MIN_POLYGON_AREA: f64 = 1e-10;
const MIN_CONVEX_CROSS: f64 = 1e-9;
const MIN_SPAN_ADVANCE: f32 = 1e-5;

/// Planar 3D cross-section with explicit local frame and closed `CCW` 2D profile ring.
#[derive(Clone, Debug, PartialEq)]
pub struct Section3D {
    pub origin: Vec3,
    pub u_axis: Vec3,
    pub v_axis: Vec3,
    pub normal: Vec3,
    pub points_2d: Vec<[f32; 2]>,
}

impl Section3D {
    /// Construct a validated `Section3D` from `origin`, `normal`, `up_hint`, and unique `CCW` `points_2d`.
    pub fn new(
        origin: Vec3,
        normal: Vec3,
        up_hint: Vec3,
        points_2d: Vec<[f32; 2]>,
    ) -> Result<Self, String> {
        if !finite3(origin) {
            return Err("non-finite section origin".into());
        }
        let (u_axis, v_axis, n_unit) = frame_from_normal_and_up(normal, up_hint)?;
        validate_ccw_ring(&points_2d)?;
        Ok(Self {
            origin,
            u_axis,
            v_axis,
            normal: n_unit,
            points_2d,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        if !finite3(self.origin)
            || !finite3(self.u_axis)
            || !finite3(self.v_axis)
            || !finite3(self.normal)
        {
            return Err("non-finite section frame".into());
        }
        for v in [self.u_axis, self.v_axis, self.normal] {
            if (dot(v, v).sqrt() - 1.0).abs() > 1e-4 {
                return Err("section basis vector is not unit length".into());
            }
        }
        if dot(self.u_axis, self.v_axis).abs() > 1e-4
            || dot(self.u_axis, self.normal).abs() > 1e-4
            || dot(self.v_axis, self.normal).abs() > 1e-4
            || dot(cross(self.u_axis, self.v_axis), self.normal) < 0.999
        {
            return Err("section basis must be right-handed orthonormal (u × v = normal)".into());
        }
        validate_ccw_ring(&self.points_2d)
    }

    /// Evaluate the 3D world position of profile sample `idx`.
    #[inline]
    pub fn world_point(&self, idx: usize) -> Vec3 {
        let [pu, pv] = self.points_2d[idx];
        add(
            self.origin,
            add(scale(self.u_axis, pu), scale(self.v_axis, pv)),
        )
    }
}

/// Signed 2D polygon area (`> 0` for `CCW`).
pub fn polygon_signed_area_2d(pts: &[[f32; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        sum += f64::from(p[0]) * f64::from(q[1]) - f64::from(q[0]) * f64::from(p[1]);
    }
    0.5 * sum
}

/// Validate that `pts` is a finite, duplicate-free, non-degenerate `CCW` closed ring (`len >= 3`).
pub fn validate_ccw_ring(pts: &[[f32; 2]]) -> Result<(), String> {
    if pts.len() < 3 {
        return Err("profile ring requires at least 3 unique vertices".into());
    }
    if pts.len() > 4096 {
        return Err("profile ring exceeds 4096 sample limit".into());
    }
    if !pts.iter().copied().all(finite2) {
        return Err("profile ring contains non-finite 2D coordinates".into());
    }
    let n = pts.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            if (dx * dx + dy * dy).sqrt() <= MIN_RING_EDGE {
                return Err(format!(
                    "profile ring contains duplicate or collapsed vertices ({i} vs {j}); omit repeated seam endpoint"
                ));
            }
        }
    }
    let area = polygon_signed_area_2d(pts);
    if !area.is_finite() || area <= MIN_POLYGON_AREA {
        return Err("profile ring must be positively oriented CCW with non-zero area".into());
    }
    Ok(())
}

/// Validate that `pts` is a strictly convex `CCW` polygon suitable for deterministic boundary fan capping.
/// Concave or self-crossing rings are explicitly rejected rather than triangulated incorrectly.
pub fn validate_strictly_convex_ccw_ring(pts: &[[f32; 2]]) -> Result<(), String> {
    validate_ccw_ring(pts)?;
    let n = pts.len();
    let mut angle_sum = 0.0f64;
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let e1 = [
            f64::from(curr[0]) - f64::from(prev[0]),
            f64::from(curr[1]) - f64::from(prev[1]),
        ];
        let e2 = [
            f64::from(next[0]) - f64::from(curr[0]),
            f64::from(next[1]) - f64::from(curr[1]),
        ];
        let cross2 = e1[0] * e2[1] - e1[1] * e2[0];
        let dot2 = e1[0] * e2[0] + e1[1] * e2[1];
        if cross2 <= -MIN_CONVEX_CROSS {
            return Err(
                "concave corner detected in profile cap; use convex profile or hollow annular loft"
                    .into(),
            );
        }
        // Reject 180-degree spike reversals (`cross2 ~ 0` and `dot2 < 0`).
        if cross2.abs() <= MIN_CONVEX_CROSS && dot2 <= 0.0 {
            return Err("folded 180-degree edge reversal in profile cap".into());
        }
        angle_sum += cross2.atan2(dot2);
    }
    // A simple convex polygon has exterior turning angle sum == +2*PI (reject self-wrapping star polygons!).
    if (angle_sum - std::f64::consts::TAU).abs() > 1e-2 {
        return Err("self-intersecting or multi-winding star polygon rejected".into());
    }
    Ok(())
}

/// Cyclically shift `candidate` (preserving `CCW` order) to minimize squared chord distance against `reference`.
pub fn align_ring_seam(
    reference: &[[f32; 2]],
    candidate: &[[f32; 2]],
) -> Result<Vec<[f32; 2]>, String> {
    validate_ccw_ring(reference)?;
    validate_ccw_ring(candidate)?;
    if reference.len() != candidate.len() {
        return Err("cannot align rings with mismatched sample counts".into());
    }
    let m = reference.len();
    let mut best_shift = 0usize;
    let mut best_cost = f64::INFINITY;
    for shift in 0..m {
        let mut cost = 0.0f64;
        for i in 0..m {
            let r = reference[i];
            let c = candidate[(i + shift) % m];
            let dx = f64::from(r[0]) - f64::from(c[0]);
            let dy = f64::from(r[1]) - f64::from(c[1]);
            cost += dx * dx + dy * dy;
        }
        if cost < best_cost {
            best_cost = cost;
            best_shift = shift;
        }
    }
    Ok((0..m).map(|i| candidate[(i + best_shift) % m]).collect())
}

/// Deterministic boundary-only triangulation of a validated convex `CCW` ring.
/// `reverse == true` orients outward normal along `-section.normal` (start cap);
/// `reverse == false` orients outward normal along `+section.normal` (end cap).
pub fn triangulate_convex_cap(
    ring_indices: &[u32],
    pts_2d: &[[f32; 2]],
    reverse: bool,
) -> Result<Vec<Triangle>, String> {
    if ring_indices.len() != pts_2d.len() {
        return Err("cap index slice length does not match profile ring".into());
    }
    validate_strictly_convex_ccw_ring(pts_2d)?;
    let mut tris = Vec::with_capacity(ring_indices.len() - 2);
    let root = ring_indices[0];
    for i in 1..(ring_indices.len() - 1) {
        let b = ring_indices[i];
        let c = ring_indices[i + 1];
        if reverse {
            tris.push([root, c, b]);
        } else {
            tris.push([root, b, c]);
        }
    }
    Ok(tris)
}

fn validate_section_sequence(
    sections: &[Section3D],
    subdivisions_per_span: usize,
) -> Result<(usize, usize), String> {
    if sections.len() < 2 {
        return Err("loft requires at least 2 cross-sections".into());
    }
    if !(1..=128).contains(&subdivisions_per_span) {
        return Err("subdivisions_per_span must be in 1..=128".into());
    }
    sections[0].validate()?;
    let ring_len = sections[0].points_2d.len();

    for k in 1..sections.len() {
        sections[k].validate()?;
        if sections[k].points_2d.len() != ring_len {
            return Err("all loft sections must have identical profile sample counts".into());
        }
        let prev = &sections[k - 1];
        let curr = &sections[k];
        let delta = sub(curr.origin, prev.origin);
        if dot(delta, prev.normal) <= MIN_SPAN_ADVANCE
            || dot(delta, curr.normal) <= MIN_SPAN_ADVANCE
        {
            return Err(format!(
                "loft span {}..{} has zero/negative longitudinal advance or reversed normal",
                k - 1,
                k
            ));
        }
        // Check that corresponding ring samples actually advance (no pinched/collapsed span).
        for i in 0..ring_len {
            if dist(prev.world_point(i), curr.world_point(i)) <= MIN_SPAN_ADVANCE {
                return Err(format!(
                    "coincident vertex between sections {} and {} at sample {i}",
                    k - 1,
                    k
                ));
            }
        }
    }

    let total_rings = (sections.len() - 1)
        .checked_mul(subdivisions_per_span)
        .and_then(|r| r.checked_add(1))
        .ok_or("loft ring count overflow")?;
    Ok((ring_len, total_rings))
}

/// Build an explicitly open, uncapped longitudinal tube connecting `sections` (`reverse_normals`
/// flips triangle winding inward for inner cavity walls).
///
/// Do NOT export an open tube directly as a `Role::Surface` part; cap it via `loft_solid` or `loft_hollow_solid`.
pub fn loft_open_tube(
    sections: &[Section3D],
    subdivisions_per_span: usize,
    reverse_normals: bool,
) -> Result<Mesh, String> {
    let (m, total_rings) = validate_section_sequence(sections, subdivisions_per_span)?;
    let n_verts = total_rings
        .checked_mul(m)
        .ok_or("loft vertex count overflow")?;
    let n_tris = (total_rings - 1)
        .checked_mul(m)
        .and_then(|q| q.checked_mul(2))
        .ok_or("loft triangle count overflow")?;
    if n_verts > MAX_PRIMITIVE_VERTICES || n_tris > MAX_PRIMITIVE_TRIANGLES {
        return Err("loft exceeds primitive vertex or triangle budget".into());
    }

    let mut positions = Vec::with_capacity(n_verts);
    let spans = sections.len() - 1;
    for s in 0..spans {
        let a = &sections[s];
        let b = &sections[s + 1];
        let steps = if s + 1 == spans {
            subdivisions_per_span + 1
        } else {
            subdivisions_per_span
        };
        for step in 0..steps {
            let t = (step as f32) / (subdivisions_per_span as f32);
            for i in 0..m {
                positions.push(lerp3(a.world_point(i), b.world_point(i), t));
            }
        }
    }
    debug_assert_eq!(positions.len(), n_verts);

    let m32 = m as u32;
    let mut triangles = Vec::with_capacity(n_tris);
    for r in 0..(total_rings - 1) {
        let base0 = (r * m) as u32;
        let base1 = base0 + m32;
        for i in 0..m32 {
            let inext = (i + 1) % m32;
            let a = base0 + i;
            let b = base0 + inext;
            let c = base1 + inext;
            let d = base1 + i;
            if reverse_normals {
                triangles.push([a, c, b]);
                triangles.push([a, d, c]);
            } else {
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
    }

    let mesh = Mesh {
        positions,
        triangles,
    };
    validate_surface_mesh(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

/// Build a closed, capped solid loft from ordered `CCW` `sections` with convex end profiles.
pub fn loft_solid(sections: &[Section3D], subdivisions_per_span: usize) -> Result<Mesh, String> {
    let (m, total_rings) = validate_section_sequence(sections, subdivisions_per_span)?;
    validate_strictly_convex_ccw_ring(&sections[0].points_2d)?;
    validate_strictly_convex_ccw_ring(&sections[sections.len() - 1].points_2d)?;

    let cap_tris = 2 * (m - 2);
    let side_tris = 2 * m * (total_rings - 1);
    let total_tris = side_tris
        .checked_add(cap_tris)
        .ok_or("solid loft triangle count overflow")?;
    if total_tris > MAX_PRIMITIVE_TRIANGLES {
        return Err("solid loft exceeds primitive triangle budget".into());
    }

    let mut mesh = loft_open_tube(sections, subdivisions_per_span, false)?;
    let start_ring: Vec<u32> = (0..m as u32).collect();
    let end_base = ((total_rings - 1) * m) as u32;
    let end_ring: Vec<u32> = (0..m as u32).map(|i| end_base + i).collect();

    mesh.triangles.extend(triangulate_convex_cap(
        &start_ring,
        &sections[0].points_2d,
        true,
    )?);
    mesh.triangles.extend(triangulate_convex_cap(
        &end_ring,
        &sections[sections.len() - 1].points_2d,
        false,
    )?);

    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

/// Build a closed hollow annular solid loft between `outer_sections` and `inner_sections`
/// (sealing start and end annular rims with quad strips; supports hollow collars and sleeves).
pub fn loft_hollow_solid(
    outer_sections: &[Section3D],
    inner_sections: &[Section3D],
    subdivisions_per_span: usize,
) -> Result<Mesh, String> {
    if outer_sections.len() != inner_sections.len() {
        return Err("outer and inner hollow loft section counts must match".into());
    }
    let (m, total_rings) = validate_section_sequence(outer_sections, subdivisions_per_span)?;
    let (m_in, _) = validate_section_sequence(inner_sections, subdivisions_per_span)?;
    if m != m_in {
        return Err("outer and inner hollow loft rings must have matching sample counts".into());
    }
    for (k, (out_s, in_s)) in outer_sections.iter().zip(inner_sections.iter()).enumerate() {
        if polygon_signed_area_2d(&out_s.points_2d) <= polygon_signed_area_2d(&in_s.points_2d) {
            return Err(format!(
                "hollow loft outer ring area must exceed inner ring area at section {k}"
            ));
        }
        for i in 0..m {
            if dist(out_s.world_point(i), in_s.world_point(i)) <= MIN_RING_EDGE {
                return Err(format!(
                    "zero wall thickness between outer and inner ring at section {k}, sample {i}"
                ));
            }
        }
    }

    let outer_tube = loft_open_tube(outer_sections, subdivisions_per_span, false)?;
    let inner_tube = loft_open_tube(inner_sections, subdivisions_per_span, true)?;

    let n_outer_v = outer_tube.positions.len();
    let total_v = n_outer_v
        .checked_add(inner_tube.positions.len())
        .ok_or("hollow loft vertex overflow")?;
    let total_t = outer_tube
        .triangles
        .len()
        .checked_add(inner_tube.triangles.len())
        .and_then(|t| t.checked_add(4 * m))
        .ok_or("hollow loft triangle overflow")?;
    if total_v > MAX_PRIMITIVE_VERTICES || total_t > MAX_PRIMITIVE_TRIANGLES {
        return Err("hollow loft exceeds primitive vertex/triangle budget".into());
    }

    let mut positions = Vec::with_capacity(total_v);
    positions.extend_from_slice(&outer_tube.positions);
    positions.extend_from_slice(&inner_tube.positions);

    let in_off = n_outer_v as u32;
    let m32 = m as u32;
    let mut triangles = Vec::with_capacity(total_t);
    triangles.extend_from_slice(&outer_tube.triangles);
    for &t in &inner_tube.triangles {
        triangles.push([t[0] + in_off, t[1] + in_off, t[2] + in_off]);
    }

    // Start annular cap (`-normal` outward): opposite to outer[o0 -> o1] and inner[i1 -> i0]
    for i in 0..m32 {
        let inext = (i + 1) % m32;
        let o0 = i;
        let o1 = inext;
        let i0 = in_off + i;
        let i1 = in_off + inext;
        triangles.push([o0, i1, o1]);
        triangles.push([o0, i0, i1]);
    }

    // End annular cap (`+normal` outward): opposite to outer[o1 -> o0] and inner[i0 -> i1]
    let end_base = ((total_rings - 1) * m) as u32;
    for i in 0..m32 {
        let inext = (i + 1) % m32;
        let o0 = end_base + i;
        let o1 = end_base + inext;
        let i0 = in_off + end_base + i;
        let i1 = in_off + end_base + inext;
        triangles.push([o0, o1, i1]);
        triangles.push([o0, i1, i0]);
    }

    let mesh = Mesh {
        positions,
        triangles,
    };
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_ring(w: f32, h: f32) -> Vec<[f32; 2]> {
        let hw = 0.5 * w;
        let hh = 0.5 * h;
        vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
    }

    #[test]
    fn analytical_prism_tapered_frustum_nonuniform_and_hollow_lofts() {
        // 1. Analytical rectangular prism: 4 x 6 x 10 = exact volume 240.0!
        let s0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(4.0, 6.0),
        )
        .unwrap();
        let s1 = Section3D::new(
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(4.0, 6.0),
        )
        .unwrap();
        let s2 = Section3D::new(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(4.0, 6.0),
        )
        .unwrap();
        let prism = loft_solid(&[s0.clone(), s1, s2.clone()], 2).unwrap();
        let rep = validate_closed_solid(&prism, 10_000, 10_000).unwrap();
        assert!(
            (rep.total_volume - 240.0).abs() < 1e-4,
            "got {}",
            rep.total_volume
        );
        assert_eq!(rep.bounds_min, [-2.0, -3.0, 0.0]);
        assert_eq!(rep.bounds_max, [2.0, 3.0, 10.0]);
        // Repeatability check
        assert_eq!(
            prism,
            loft_solid(
                &[
                    s0,
                    Section3D::new(
                        [0.0, 0.0, 3.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                        rect_ring(4.0, 6.0)
                    )
                    .unwrap(),
                    s2
                ],
                2
            )
            .unwrap()
        );

        // 2. Tapered asymmetric shifted frustum: base 6x6 (A1=36) at z=0 to top 2x2 (A2=4) shifted in X/Y at z=9:
        // Exact frustum volume = (h / 3) * (A1 + A2 + sqrt(A1 * A2)) = 3 * (36 + 4 + 12) = 156.0!
        let f0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(6.0, 6.0),
        )
        .unwrap();
        let f1 = Section3D::new(
            [1.5, -0.8, 9.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(2.0, 2.0),
        )
        .unwrap();
        let frustum = loft_solid(&[f0, f1], 1).unwrap();
        let frep = validate_closed_solid(&frustum, 10_000, 10_000).unwrap();
        assert!(
            (frep.total_volume - 156.0).abs() < 1e-3,
            "got {}",
            frep.total_volume
        );

        // 3. Hollow annular tube: outer 6x6 (36) - inner 4x4 (16) = area 20 * height 5 = exact volume 100.0!
        let ho0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(6.0, 6.0),
        )
        .unwrap();
        let ho1 = Section3D::new(
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(6.0, 6.0),
        )
        .unwrap();
        let hi0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(4.0, 4.0),
        )
        .unwrap();
        let hi1 = Section3D::new(
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(4.0, 4.0),
        )
        .unwrap();
        let hollow = loft_hollow_solid(&[ho0, ho1], &[hi0, hi1], 1).unwrap();
        let hrep = validate_closed_solid(&hollow, 10_000, 10_000).unwrap();
        assert!(
            (hrep.total_volume - 100.0).abs() < 1e-4,
            "got {}",
            hrep.total_volume
        );
    }

    #[test]
    fn rejects_reversed_winding_concave_caps_duplicate_seam_and_overflow() {
        // Reversed CW ring rejected:
        let cw = vec![[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
        assert!(Section3D::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], cw).is_err());

        // Duplicated seam vertex rejected:
        let dup = vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]];
        assert!(Section3D::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], dup).is_err());

        // Concave L-shaped cap rejected by loft_solid:
        let concave_l = vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let c0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            concave_l.clone(),
        )
        .unwrap();
        let c1 =
            Section3D::new([0.0, 0.0, 4.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], concave_l).unwrap();
        assert!(loft_solid(&[c0, c1], 1).is_err());

        // Zero-thickness / reversed longitudinal section order rejected:
        let a = Section3D::new(
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(2.0, 2.0),
        )
        .unwrap();
        let b = Section3D::new(
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(2.0, 2.0),
        )
        .unwrap();
        assert!(loft_solid(&[a, b], 1).is_err());

        // Excessive subdivisions rejected:
        let ok0 = Section3D::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(2.0, 2.0),
        )
        .unwrap();
        let ok1 = Section3D::new(
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            rect_ring(2.0, 2.0),
        )
        .unwrap();
        assert!(loft_solid(&[ok0, ok1], 999).is_err());
    }
}
