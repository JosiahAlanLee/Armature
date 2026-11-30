//! Mesh topology, connected-component, vertex-manifold, and solid-shell validation (`W3-G3`).
//!
//! Geometric & topological scope:
//! - Validates finite vertex coordinates, index bounds, distinct triangle corners, and non-degenerate
//!   face cross-product area (`|e1 × e2|^2 > MIN_FACE_AREA2`) **before** invoking `Mesh::signed_volume`.
//! - Splits disconnected triangle shells into connected components and verifies that every component
//!   independently satisfies two-sided opposite edge incidence (`closed_edges`) and positive signed
//!   volume (`> MIN_SOLID_VOLUME`), preventing a negative-volume inner void or inverted sub-shell from
//!   hiding behind a larger positive-volume shell.
//! - Checks 2-manifold vertex neighborhoods (`is_vertex_manifold`): around every referenced vertex,
//!   incident triangles must form a single edge-connected umbrella cycle (rejecting pinch vertices
//!   and non-manifold fans).
//! - Limitation: edge incidence + vertex manifoldness + positive signed volume establishes closed
//!   orientable 2-manifold topology per component, **not** absence of geometric self-intersections
//!   between non-adjacent faces. Intentional multi-part mechanical overlaps across distinct `Part`s
//!   remain permitted by `docs/scene-contract.md`.

use crate::vec::finite3;
use armature_core::{cross, dot, sub, Mesh, Triangle, Vec3};
use std::collections::{BTreeMap, BTreeSet};

/// Minimum squared parallelogram area (`|e1 × e2|^2`) matching `armature-core` face validation.
pub const MIN_FACE_AREA2: f32 = 1e-16;
/// Minimum positive signed volume required for a closed solid component (in cubic map units).
pub const MIN_SOLID_VOLUME: f64 = 1e-8;
/// Default per-primitive vertex ceiling (`<= Limits::default().max_vertices`).
pub const MAX_PRIMITIVE_VERTICES: usize = 125_000;
/// Default per-primitive triangle ceiling (`<= Limits::default().max_triangles`).
pub const MAX_PRIMITIVE_TRIANGLES: usize = 250_000;

/// Validate vertex/triangle budgets, finite coordinates, valid distinct indices, and non-degenerate faces.
/// Safe to call on untrusted or open meshes prior to `signed_volume()`.
pub fn validate_surface_mesh(
    mesh: &Mesh,
    max_vertices: usize,
    max_triangles: usize,
) -> Result<(), String> {
    if mesh.positions.is_empty() || mesh.triangles.is_empty() {
        return Err("mesh has empty positions or triangles".into());
    }
    if mesh.positions.len() > max_vertices {
        return Err(format!(
            "mesh vertex count ({}) exceeds limit ({max_vertices})",
            mesh.positions.len()
        ));
    }
    if mesh.triangles.len() > max_triangles {
        return Err(format!(
            "mesh triangle count ({}) exceeds limit ({max_triangles})",
            mesh.triangles.len()
        ));
    }
    if !mesh.positions.iter().copied().all(finite3) {
        return Err("mesh contains non-finite vertex coordinates".into());
    }
    let nv = mesh.positions.len();
    for (ti, &t) in mesh.triangles.iter().enumerate() {
        let [i0, i1, i2] = [t[0] as usize, t[1] as usize, t[2] as usize];
        if i0 >= nv || i1 >= nv || i2 >= nv {
            return Err(format!("triangle {ti} vertex index out of bounds"));
        }
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return Err(format!("triangle {ti} has repeated corner indices"));
        }
        let a = mesh.positions[i0];
        let b = mesh.positions[i1];
        let c = mesh.positions[i2];
        let n = cross(sub(b, a), sub(c, a));
        let area2 = dot(n, n);
        if !area2.is_finite() || area2 <= MIN_FACE_AREA2 {
            return Err(format!("triangle {ti} is degenerate (area2={area2})"));
        }
    }
    Ok(())
}

/// Check that every referenced vertex has a single edge-connected umbrella of incident triangles
/// and no unreferenced isolated vertices remain when `require_compact` is set.
pub fn is_vertex_manifold(mesh: &Mesh) -> bool {
    if mesh.positions.is_empty() || mesh.triangles.is_empty() {
        return false;
    }
    let nv = mesh.positions.len();
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ti, &t) in mesh.triangles.iter().enumerate() {
        for &vi in &t {
            let u = vi as usize;
            if u >= nv {
                return false;
            }
            incident[u].push(ti);
        }
    }

    for (v, tris) in incident.iter().enumerate() {
        if tris.is_empty() {
            continue;
        }
        if tris.len() < 3 {
            return false;
        }
        let v_u32 = v as u32;
        // Build link graph: each triangle incident to `v` has an opposite link edge `(a, b)`.
        // Around a closed 2-manifold vertex, the link edges `(a -> b)` form a single simple directed cycle!
        let mut next_on_link = BTreeMap::<u32, u32>::new();
        for &ti in tris {
            let tri = mesh.triangles[ti];
            let (a, b) = if tri[0] == v_u32 {
                (tri[1], tri[2])
            } else if tri[1] == v_u32 {
                (tri[2], tri[0])
            } else {
                (tri[0], tri[1])
            };
            if next_on_link.insert(a, b).is_some() {
                // Two incident triangles share the same outgoing link half-edge -> non-manifold!
                return false;
            }
        }
        if next_on_link.len() != tris.len() {
            return false;
        }
        // Traverse the single directed link cycle from an arbitrary start vertex:
        let start = *next_on_link.keys().next().unwrap();
        let mut cur = start;
        let mut steps = 0usize;
        loop {
            let Some(&nxt) = next_on_link.get(&cur) else {
                return false; // Open boundary or broken umbrella at `v`
            };
            steps += 1;
            cur = nxt;
            if cur == start || steps > tris.len() {
                break;
            }
        }
        if cur != start || steps != tris.len() {
            // Multiple disconnected cones pinched at `v`!
            return false;
        }
    }
    true
}

/// Decompose `mesh` into edge/vertex-connected triangle components with compacted vertex buffers.
pub fn connected_components(mesh: &Mesh) -> Result<Vec<Mesh>, String> {
    validate_surface_mesh(mesh, usize::MAX / 4, usize::MAX / 4)?;
    let nt = mesh.triangles.len();
    let nv = mesh.positions.len();
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ti, &t) in mesh.triangles.iter().enumerate() {
        for &v in &t {
            vert_tris[v as usize].push(ti);
        }
    }

    let mut visited = vec![false; nt];
    let mut components = Vec::new();
    let mut queue = Vec::new();

    for start_t in 0..nt {
        if visited[start_t] {
            continue;
        }
        visited[start_t] = true;
        queue.clear();
        queue.push(start_t);
        let mut comp_tris_idx = Vec::new();
        let mut used_verts = BTreeSet::new();

        while let Some(ti) = queue.pop() {
            comp_tris_idx.push(ti);
            let t = mesh.triangles[ti];
            for &v in &t {
                used_verts.insert(v);
                for &nbr_t in &vert_tris[v as usize] {
                    if !visited[nbr_t] {
                        visited[nbr_t] = true;
                        queue.push(nbr_t);
                    }
                }
            }
        }

        let mut remap = BTreeMap::<u32, u32>::new();
        let mut positions: Vec<Vec3> = Vec::with_capacity(used_verts.len());
        for (new_idx, old_idx) in used_verts.into_iter().enumerate() {
            remap.insert(old_idx, new_idx as u32);
            positions.push(mesh.positions[old_idx as usize]);
        }
        let mut triangles: Vec<Triangle> = Vec::with_capacity(comp_tris_idx.len());
        for ti in comp_tris_idx {
            let old_t = mesh.triangles[ti];
            triangles.push([remap[&old_t[0]], remap[&old_t[1]], remap[&old_t[2]]]);
        }
        components.push(Mesh {
            positions,
            triangles,
        });
    }
    Ok(components)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolidReport {
    pub component_count: usize,
    pub component_volumes: Vec<f64>,
    pub total_volume: f64,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

/// Full closed-solid validation: surface validity, closed opposite-directed edge incidence,
/// 2-manifold vertex link cycles, and positive signed volume on every connected component.
pub fn validate_closed_solid(
    mesh: &Mesh,
    max_vertices: usize,
    max_triangles: usize,
) -> Result<SolidReport, String> {
    validate_surface_mesh(mesh, max_vertices, max_triangles)?;
    if !mesh.closed_edges() {
        return Err("solid mesh failed closed opposite-edge incidence check".into());
    }
    if !is_vertex_manifold(mesh) {
        return Err("solid mesh contains a non-manifold or pinched vertex umbrella".into());
    }
    let comps = connected_components(mesh)?;
    let mut vols = Vec::with_capacity(comps.len());
    for (ci, c) in comps.iter().enumerate() {
        if !c.closed_edges() {
            return Err(format!("component {ci} is not edge-closed"));
        }
        let v = c.signed_volume();
        if !v.is_finite() || v <= MIN_SOLID_VOLUME {
            return Err(format!(
                "component {ci} has non-positive or degenerate signed volume ({v})"
            ));
        }
        vols.push(v);
    }

    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &p in &mesh.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let total_volume = vols.iter().sum();
    Ok(SolidReport {
        component_count: comps.len(),
        component_volumes: vols,
        total_volume,
        bounds_min: lo,
        bounds_max: hi,
    })
}

/// Merge multiple disjoint closed solid `Mesh`es into a single multi-component `Mesh`.
pub fn merge_meshes(meshes: &[Mesh]) -> Result<Mesh, String> {
    let mut total_v = 0usize;
    let mut total_t = 0usize;
    for m in meshes {
        total_v = total_v
            .checked_add(m.positions.len())
            .ok_or("merged vertex count overflow")?;
        total_t = total_t
            .checked_add(m.triangles.len())
            .ok_or("merged triangle count overflow")?;
    }
    if total_v > MAX_PRIMITIVE_VERTICES || total_t > MAX_PRIMITIVE_TRIANGLES {
        return Err("merged mesh exceeds primitive vertex/triangle budget".into());
    }
    let mut out = Mesh {
        positions: Vec::with_capacity(total_v),
        triangles: Vec::with_capacity(total_t),
    };
    for m in meshes {
        let base = u32::try_from(out.positions.len()).map_err(|_| "vertex index overflow")?;
        out.positions.extend_from_slice(&m.positions);
        for &t in &m.triangles {
            out.triangles.push([t[0] + base, t[1] + base, t[2] + base]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box(x0: f32, x1: f32) -> Mesh {
        let p = vec![
            [x0, 0., 0.],
            [x1, 0., 0.],
            [x1, 1., 0.],
            [x0, 1., 0.],
            [x0, 0., 1.],
            [x1, 0., 1.],
            [x1, 1., 1.],
            [x0, 1., 1.],
        ];
        let t = vec![
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
            [2, 3, 7],
            [2, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [4, 5, 6],
            [4, 6, 7],
            [3, 2, 1],
            [3, 1, 0],
        ];
        Mesh {
            positions: p,
            triangles: t,
        }
    }

    #[test]
    fn detects_inverted_subcomponent_and_pinched_vertex() {
        let good = unit_box(0.0, 2.0); // vol = +2.0
        let rep = validate_closed_solid(&good, 1000, 1000).unwrap();
        assert_eq!(rep.component_count, 1);
        assert!((rep.total_volume - 2.0).abs() < 1e-6);

        // Add a smaller inverted box (vol = -0.5): net signed_volume is +1.5 > 0,
        // but per-component validation MUST reject the negative-volume component!
        let mut inverted_small = unit_box(5.0, 5.5);
        for t in &mut inverted_small.triangles {
            t.swap(1, 2);
        }
        let combined = merge_meshes(&[good.clone(), inverted_small]).unwrap();
        assert!(combined.signed_volume() > 1.0);
        assert!(validate_closed_solid(&combined, 1000, 1000).is_err());

        // Pinch two boxes at a single shared vertex -> closed_edges() is still true,
        // but is_vertex_manifold MUST reject the pinched vertex!
        let mut b2 = unit_box(2.0, 3.0);
        // Weld b2's vertex 0 ([2,0,0]) onto good's vertex 1 ([2,0,0])!
        let mut pinched = good;
        let base = pinched.positions.len() as u32;
        pinched.positions.extend_from_slice(&b2.positions[1..]);
        for t in &mut b2.triangles {
            let mapped = t.map(|idx| if idx == 0 { 1 } else { base + idx - 1 });
            pinched.triangles.push(mapped);
        }
        assert!(pinched.closed_edges());
        assert!(!is_vertex_manifold(&pinched));
        assert!(validate_closed_solid(&pinched, 1000, 1000).is_err());
    }
}
