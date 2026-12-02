//! Variable-thickness parametric shells with periodic seams and explicit domain cutouts (`W3-G3`).
//!
//! Offset mode definitions:
//! - `ShellOffsetMode::NormalOffset`: Caller supplies outer surface `S(u, v)` and positive scalar
//!   `thickness(u, v)`. The outward unit surface normal `N(u, v) = normalize(∂S/∂u × ∂S/∂v)` (oriented
//!   to match cell winding) is evaluated by central/one-sided finite differences, and the inner sheet
//!   is placed at `S_in(u, v) = S(u, v) - thickness(u, v) * N(u, v)`. Local inner cell area normals are
//!   checked against outer cell normals (`dot(n_outer, n_inner_sheet) > 0`) to detect and reject
//!   focal-radius thickness inversions (`thickness >= radius_of_curvature`).
//! - `ShellOffsetMode::ProfileOffset`: Caller supplies `S_profile(u, v, signed_offset)` where `0.0` is
//!   the outer sheet and `-thickness(u, v)` displaces along explicit radial/profile coordinates
//!   (generalizing `closed_grid` to variable thickness, periodic seams, and domain cutouts while also
//!   checking against local sheet orientation inversion).
//!
//! Domain & tolerance conventions:
//! - `u, v in [0, 1]`, grid subdivisions `nu, nv in 1..=512`, `thickness(u, v) in [MIN_THICKNESS, MAX_THICKNESS]`.
//! - When `periodic_u == true`, `|S(0, v) - S(1, v)| <= PERIODIC_SEAM_TOL` (`1e-3 u`) and
//!   `|thickness(0, v) - thickness(1, v)| <= PERIODIC_SEAM_TOL` are verified and column `nu` welds
//!   directly onto column `0` with zero duplicate seam vertices.
//! - Active cells are selected by `cell_active(i, j)` (`i in 0..nu`, `j in 0..nv`), enabling true
//!   parameter-domain openings (e.g. faceless helmet portal or recessed backing cutouts) sealed along
//!   all exposed outer and inner rims. Full manifoldness (`validate_closed_solid`, including pinch-vertex
//!   rejection) is verified before returning.

use crate::validate::{validate_closed_solid, MAX_PRIMITIVE_TRIANGLES, MAX_PRIMITIVE_VERTICES};
use crate::vec::{add, dist, finite3, normalize, scale};
use armature_core::{cross, dot, sub, Mesh, Triangle, Vec3};
use std::collections::BTreeMap;

/// Minimum allowed wall thickness in map units.
pub const MIN_SHELL_THICKNESS: f32 = 1e-3;
/// Maximum allowed wall thickness in map units.
pub const MAX_SHELL_THICKNESS: f32 = 64.0;
/// Periodic seam closure tolerance in map units (`u = 0` vs `u = 1`).
pub const PERIODIC_SEAM_TOL: f32 = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellOffsetMode {
    NormalOffset,
    ProfileOffset,
}

#[derive(Clone, Copy, Debug)]
pub struct ShellGridSpec {
    pub nu: usize,
    pub nv: usize,
    pub periodic_u: bool,
}

impl ShellGridSpec {
    pub fn validate(&self) -> Result<usize, String> {
        if !(1..=512).contains(&self.nu) || !(1..=512).contains(&self.nv) {
            return Err("shell grid subdivisions nu, nv must be in 1..=512".into());
        }
        if self.periodic_u && self.nu < 3 {
            return Err("periodic_u shell requires nu >= 3".into());
        }
        let cols = if self.periodic_u {
            self.nu
        } else {
            self.nu + 1
        };
        let sheet_verts = cols
            .checked_mul(self.nv + 1)
            .ok_or("shell vertex count overflow")?;
        if sheet_verts * 2 > MAX_PRIMITIVE_VERTICES {
            return Err("shell grid exceeds primitive vertex budget".into());
        }
        Ok(cols)
    }
}

fn validate_thickness_val(t: f32) -> Result<(), String> {
    if !t.is_finite() || !(MIN_SHELL_THICKNESS..=MAX_SHELL_THICKNESS).contains(&t) {
        return Err(format!(
            "invalid shell thickness {t} (expected finite value in [{MIN_SHELL_THICKNESS}, {MAX_SHELL_THICKNESS}])"
        ));
    }
    Ok(())
}

/// Core assembler sealing an active cell subset `(i, j)` between pre-sampled `outer_grid` and `inner_grid`
/// (`cols × (nv + 1)` vertices each).
pub(crate) fn assemble_sealed_shell(
    spec: ShellGridSpec,
    cols: usize,
    outer_grid: &[Vec3],
    inner_grid: &[Vec3],
    cell_active: impl Fn(usize, usize) -> bool,
) -> Result<Mesh, String> {
    let nu = spec.nu;
    let nv = spec.nv;
    let mut active = vec![false; nu * nv];
    let mut any_active = false;
    for j in 0..nv {
        for i in 0..nu {
            let on = cell_active(i, j);
            active[j * nu + i] = on;
            any_active |= on;
        }
    }
    if !any_active {
        return Err("shell has zero active cells after cutout filtering".into());
    }

    let grid_idx = |i: usize, j: usize| -> usize {
        let col = if spec.periodic_u { i % nu } else { i };
        j * cols + col
    };

    // Check against thickness inversion / sheet collapse on every active cell BEFORE emitting faces!
    for j in 0..nv {
        for i in 0..nu {
            if !active[j * nu + i] {
                continue;
            }
            let ia = grid_idx(i, j);
            let ib = grid_idx(i + 1, j);
            let ic = grid_idx(i + 1, j + 1);
            let id = grid_idx(i, j + 1);

            for &g in &[ia, ib, ic, id] {
                if dist(outer_grid[g], inner_grid[g]) < MIN_SHELL_THICKNESS * 0.25 {
                    return Err("collapsed wall thickness detected at active shell vertex".into());
                }
            }

            // Compare unflipped sheet normal `(b - a) × (c - a)` + `(c - a) × (d - a)` on outer vs inner:
            let out_n = add(
                cross(
                    sub(outer_grid[ib], outer_grid[ia]),
                    sub(outer_grid[ic], outer_grid[ia]),
                ),
                cross(
                    sub(outer_grid[ic], outer_grid[ia]),
                    sub(outer_grid[id], outer_grid[ia]),
                ),
            );
            let in_n = add(
                cross(
                    sub(inner_grid[ib], inner_grid[ia]),
                    sub(inner_grid[ic], inner_grid[ia]),
                ),
                cross(
                    sub(inner_grid[ic], inner_grid[ia]),
                    sub(inner_grid[id], inner_grid[ia]),
                ),
            );
            if dot(out_n, out_n) <= 1e-16 || dot(in_n, in_n) <= 1e-16 {
                return Err(format!(
                    "degenerate outer or inner shell quad at cell ({i}, {j})"
                ));
            }
            if dot(out_n, in_n) <= 0.0 {
                return Err(format!(
                    "shell thickness inversion (inner sheet folded past focal center) at cell ({i}, {j})"
                ));
            }
        }
    }

    // Compact vertex table: index `(is_inner, grid_idx)` -> compacted `u32` vertex index.
    let mut vmap = BTreeMap::<(bool, usize), u32>::new();
    let mut positions = Vec::new();
    let mut get_v = |inner: bool, g: usize| -> u32 {
        if let Some(&idx) = vmap.get(&(inner, g)) {
            idx
        } else {
            let idx = positions.len() as u32;
            positions.push(if inner { inner_grid[g] } else { outer_grid[g] });
            vmap.insert((inner, g), idx);
            idx
        }
    };

    let is_neighbor_active = |ni: isize, nj: isize| -> bool {
        if nj < 0 || nj >= nv as isize {
            return false;
        }
        let col = if spec.periodic_u {
            ni.rem_euclid(nu as isize) as usize
        } else if ni < 0 || ni >= nu as isize {
            return false;
        } else {
            ni as usize
        };
        active[(nj as usize) * nu + col]
    };

    let mut triangles: Vec<Triangle> = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            if !active[j * nu + i] {
                continue;
            }
            let ga = grid_idx(i, j);
            let gb = grid_idx(i + 1, j);
            let gc = grid_idx(i + 1, j + 1);
            let gd = grid_idx(i, j + 1);

            let a = get_v(false, ga);
            let b = get_v(false, gb);
            let c = get_v(false, gc);
            let d = get_v(false, gd);

            let a_in = get_v(true, ga);
            let b_in = get_v(true, gb);
            let c_in = get_v(true, gc);
            let d_in = get_v(true, gd);

            // Outer sheet (CCW in (u, v)) + inner sheet (reversed)
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            triangles.push([a_in, c_in, b_in]);
            triangles.push([a_in, d_in, c_in]);

            // Seal any exposed boundary edge `(p -> q)` where adjacent cell is inactive/outside:
            let ii = i as isize;
            let jj = j as isize;
            for (exposed, (p, q, p_in, q_in)) in [
                (!is_neighbor_active(ii, jj - 1), (a, b, a_in, b_in)),
                (!is_neighbor_active(ii + 1, jj), (b, c, b_in, c_in)),
                (!is_neighbor_active(ii, jj + 1), (c, d, c_in, d_in)),
                (!is_neighbor_active(ii - 1, jj), (d, a, d_in, a_in)),
            ] {
                if exposed {
                    triangles.push([p, p_in, q_in]);
                    triangles.push([p, q_in, q]);
                }
            }

            if triangles.len() > MAX_PRIMITIVE_TRIANGLES {
                return Err("shell exceeds primitive triangle budget".into());
            }
        }
    }

    let mut mesh = Mesh {
        positions,
        triangles,
    };
    // Orient positive signed volume per component (if parameterization had inward `∂S/∂u × ∂S/∂v`, flip once before checking).
    crate::validate::validate_surface_mesh(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    if mesh.signed_volume() < 0.0 {
        for t in &mut mesh.triangles {
            t.swap(1, 2);
        }
    }
    validate_closed_solid(&mesh, MAX_PRIMITIVE_VERTICES, MAX_PRIMITIVE_TRIANGLES)?;
    Ok(mesh)
}

/// Build a variable-thickness shell using **profile/radial offset** (`surface(u, v, signed_offset)`
/// evaluated at `0.0` for outer and `-thickness(u, v)` for inner), with optional `periodic_u` seam
/// welding and `cell_active` domain cutouts.
pub fn profile_offset_shell(
    spec: ShellGridSpec,
    surface: impl Fn(f32, f32, f32) -> Vec3,
    thickness: impl Fn(f32, f32) -> f32,
    cell_active: impl Fn(usize, usize) -> bool,
) -> Result<Mesh, String> {
    let cols = spec.validate()?;
    let nu = spec.nu;
    let nv = spec.nv;

    if spec.periodic_u {
        for j in 0..=nv {
            let v = (j as f32) / (nv as f32);
            let t0 = thickness(0.0, v);
            let t1 = thickness(1.0, v);
            validate_thickness_val(t0)?;
            validate_thickness_val(t1)?;
            if (t0 - t1).abs() > PERIODIC_SEAM_TOL {
                return Err("periodic_u shell thickness mismatch across u=0 and u=1 seam".into());
            }
            let p0 = surface(0.0, v, 0.0);
            let p1 = surface(1.0, v, 0.0);
            if !finite3(p0) || !finite3(p1) || dist(p0, p1) > PERIODIC_SEAM_TOL {
                return Err(
                    "periodic_u shell outer surface does not close across u=0 and u=1".into(),
                );
            }
            let q0 = surface(0.0, v, -t0);
            let q1 = surface(1.0, v, -t1);
            if !finite3(q0) || !finite3(q1) || dist(q0, q1) > PERIODIC_SEAM_TOL {
                return Err(
                    "periodic_u shell inner surface does not close across u=0 and u=1".into(),
                );
            }
        }
    }

    let n_sheet = cols * (nv + 1);
    let mut outer_grid = Vec::with_capacity(n_sheet);
    let mut inner_grid = Vec::with_capacity(n_sheet);
    for j in 0..=nv {
        let v = (j as f32) / (nv as f32);
        for i in 0..cols {
            let u = (i as f32) / (nu as f32);
            let th = thickness(u, v);
            validate_thickness_val(th)?;
            let p_out = surface(u, v, 0.0);
            let p_in = surface(u, v, -th);
            if !finite3(p_out) || !finite3(p_in) {
                return Err("non-finite vertex sample in profile_offset_shell".into());
            }
            outer_grid.push(p_out);
            inner_grid.push(p_in);
        }
    }

    assemble_sealed_shell(spec, cols, &outer_grid, &inner_grid, cell_active)
}

/// Build a variable-thickness shell using **true surface-normal offset**:
/// `S_in(u, v) = S(u, v) - thickness(u, v) * N(u, v)` where `N(u, v) = normalize(∂S/∂u × ∂S/∂v)`
/// points along the outward sheet orientation (`normal_sign = +1.0` if `∂S/∂u × ∂S/∂v` points
/// outward, `-1.0` if inward).
pub fn normal_offset_shell(
    spec: ShellGridSpec,
    normal_sign: f32,
    outer_surface: impl Fn(f32, f32) -> Vec3,
    thickness: impl Fn(f32, f32) -> f32,
    cell_active: impl Fn(usize, usize) -> bool,
) -> Result<Mesh, String> {
    if !normal_sign.is_finite() || (normal_sign.abs() - 1.0).abs() > 1e-4 {
        return Err("normal_sign must be +1.0 or -1.0".into());
    }
    let cols = spec.validate()?;
    let nu = spec.nu;
    let nv = spec.nv;

    if spec.periodic_u {
        for j in 0..=nv {
            let v = (j as f32) / (nv as f32);
            let t0 = thickness(0.0, v);
            let t1 = thickness(1.0, v);
            validate_thickness_val(t0)?;
            validate_thickness_val(t1)?;
            if (t0 - t1).abs() > PERIODIC_SEAM_TOL {
                return Err("periodic_u normal_offset_shell thickness mismatch across seam".into());
            }
            let p0 = outer_surface(0.0, v);
            let p1 = outer_surface(1.0, v);
            if !finite3(p0) || !finite3(p1) || dist(p0, p1) > PERIODIC_SEAM_TOL {
                return Err(
                    "periodic_u normal_offset_shell surface does not close across seam".into(),
                );
            }
        }
    }

    let eps_u = (0.25 / (nu as f32)).min(1e-3);
    let eps_v = (0.25 / (nv as f32)).min(1e-3);

    let eval_normal = |u: f32, v: f32| -> Result<Vec3, String> {
        let (u0, u1) = if spec.periodic_u {
            ((u - eps_u).rem_euclid(1.0), (u + eps_u).rem_euclid(1.0))
        } else {
            ((u - eps_u).max(0.0), (u + eps_u).min(1.0))
        };
        let du_span = if spec.periodic_u {
            2.0 * eps_u
        } else {
            (u1 - u0).max(1e-6)
        };
        let v0 = (v - eps_v).max(0.0);
        let v1 = (v + eps_v).min(1.0);
        let dv_span = (v1 - v0).max(1e-6);

        let d_du = scale(
            sub(outer_surface(u1, v), outer_surface(u0, v)),
            1.0 / du_span,
        );
        let d_dv = scale(
            sub(outer_surface(u, v1), outer_surface(u, v0)),
            1.0 / dv_span,
        );
        let raw = scale(cross(d_du, d_dv), normal_sign);
        normalize(raw).ok_or_else(|| format!("singular surface Jacobian at (u={u:.4}, v={v:.4})"))
    };

    let n_sheet = cols * (nv + 1);
    let mut outer_grid = Vec::with_capacity(n_sheet);
    let mut inner_grid = Vec::with_capacity(n_sheet);
    for j in 0..=nv {
        let v = (j as f32) / (nv as f32);
        for i in 0..cols {
            let u = (i as f32) / (nu as f32);
            let th = thickness(u, v);
            validate_thickness_val(th)?;
            let p_out = outer_surface(u, v);
            if !finite3(p_out) {
                return Err("non-finite outer surface point in normal_offset_shell".into());
            }
            let n = eval_normal(u, v)?;
            let p_in = sub(p_out, scale(n, th));
            outer_grid.push(p_out);
            inner_grid.push(p_in);
        }
    }

    assemble_sealed_shell(spec, cols, &outer_grid, &inner_grid, cell_active)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn constant_variable_periodic_aperture_and_inversion_rejection() {
        // 1. Constant normal-offset flat plate: 10 x 8 x thickness 1.5 => exact volume 120.0!
        let plate = normal_offset_shell(
            ShellGridSpec {
                nu: 8,
                nv: 6,
                periodic_u: false,
            },
            1.0,
            |u, v| [10.0 * u, 8.0 * v, 5.0],
            |_, _| 1.5,
            |_, _| true,
        )
        .unwrap();
        let prep = validate_closed_solid(&plate, 10_000, 10_000).unwrap();
        assert!(
            (prep.total_volume - 120.0).abs() < 1e-3,
            "got {}",
            prep.total_volume
        );

        // 2. Variable-thickness periodic cylinder with open rectangular window aperture!
        let cyl = normal_offset_shell(
            ShellGridSpec {
                nu: 24,
                nv: 8,
                periodic_u: true,
            },
            1.0,
            |u, v| {
                let a = TAU * u;
                [6.0 * a.cos(), 6.0 * a.sin(), 12.0 * v]
            },
            |_, v| 0.8 + 0.4 * v,
            |i, j| !((2..6).contains(&i) && (2..6).contains(&j)),
        )
        .unwrap();
        let crep = validate_closed_solid(&cyl, 20_000, 40_000).unwrap();
        assert_eq!(crep.component_count, 1);
        assert!(crep.total_volume > 250.0);

        // 3. Determinism check: repeated call produces identical Mesh
        let cyl2 = normal_offset_shell(
            ShellGridSpec {
                nu: 24,
                nv: 8,
                periodic_u: true,
            },
            1.0,
            |u, v| {
                let a = TAU * u;
                [6.0 * a.cos(), 6.0 * a.sin(), 12.0 * v]
            },
            |_, v| 0.8 + 0.4 * v,
            |i, j| !((2..6).contains(&i) && (2..6).contains(&j)),
        )
        .unwrap();
        assert_eq!(cyl, cyl2);

        // 4. Reject negative/zero thickness
        assert!(normal_offset_shell(
            ShellGridSpec {
                nu: 4,
                nv: 4,
                periodic_u: false
            },
            1.0,
            |u, v| [u, v, 0.0],
            |_, _| -0.5,
            |_, _| true,
        )
        .is_err());

        // 5. Reject thickness inversion when thickness > cylinder radius (r = 3.0, thickness = 4.5 -> inner radius -1.5 inverted!)
        let inverted = normal_offset_shell(
            ShellGridSpec {
                nu: 16,
                nv: 4,
                periodic_u: true,
            },
            1.0,
            |u, v| {
                let a = TAU * u;
                [3.0 * a.cos(), 3.0 * a.sin(), 5.0 * v]
            },
            |_, _| 4.5,
            |_, _| true,
        );
        assert!(
            inverted.is_err(),
            "thickness > curvature radius must be rejected!"
        );

        // 6. Reject checkerboard corner-touching holes (pinched non-manifold vertex!)
        let checker = normal_offset_shell(
            ShellGridSpec {
                nu: 4,
                nv: 4,
                periodic_u: false,
            },
            1.0,
            |u, v| [4.0 * u, 4.0 * v, 0.0],
            |_, _| 0.5,
            |i, j| !((i == 1 && j == 1) || (i == 2 && j == 2)),
        );
        assert!(
            checker.is_err(),
            "pinched checkerboard hole corner must be rejected!"
        );
    }
}
