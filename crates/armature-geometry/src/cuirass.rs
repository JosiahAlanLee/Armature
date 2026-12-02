//! Original structural Cuirass 01 fixture preserved verbatim from Wave 1 (`aa9426c`)
//! to guarantee byte-for-byte GLB and conditioning non-regression.

use armature_core::{Material, Mesh, Part, Role, Scene, Vec3};
use std::f32::consts::PI;

/// Sample matching outer/inner surfaces, seal perimeter, orient positive volume.
/// `u, v in [0, 1]`; `inner` flag identifies the inner sheet. No self-intersection check.
pub fn closed_grid(
    nu: usize,
    nv: usize,
    f: impl Fn(f32, f32, bool) -> Vec3,
) -> Result<Mesh, String> {
    if !(1..=512).contains(&nu) || !(1..=512).contains(&nv) {
        return Err("grid subdivisions out of range".into());
    }
    let n = (nu + 1) * (nv + 1);
    if n > 125_000 {
        return Err("grid vertex budget exceeded".into());
    }
    let mut m = Mesh {
        positions: Vec::with_capacity(n * 2),
        triangles: Vec::with_capacity(4 * nu * nv + 4 * (nu + nv)),
    };
    for inner in [false, true] {
        for j in 0..=nv {
            for i in 0..=nu {
                m.positions
                    .push(f(i as f32 / nu as f32, j as f32 / nv as f32, inner));
            }
        }
    }
    let stride = (nu + 1) as u32;
    let nn = n as u32;
    for j in 0..nv {
        for i in 0..nu {
            let a = (j * (nu + 1) + i) as u32;
            let b = a + 1;
            let c = b + stride;
            let d = a + stride;
            m.triangles.extend([
                [a, b, c],
                [a, c, d],
                [a + nn, c + nn, b + nn],
                [a + nn, d + nn, c + nn],
            ]);
        }
    }
    let mut rim: Vec<u32> = (0..=nu as u32).collect();
    rim.extend((1..=nv).map(|j| (j * (nu + 1) + nu) as u32));
    rim.extend((0..nu).rev().map(|i| (nv * (nu + 1) + i) as u32));
    rim.extend((1..nv).rev().map(|j| (j * (nu + 1)) as u32));
    for i in 0..rim.len() {
        let a = rim[i];
        let b = rim[(i + 1) % rim.len()];
        m.triangles.extend([[a, a + nn, b + nn], [a, b + nn, b]]);
    }
    if m.signed_volume() < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    if !m.positions.iter().flatten().all(|x| x.is_finite())
        || !m.signed_volume().is_finite()
        || m.signed_volume() <= 1e-8
    {
        return Err("invalid or zero-volume shell".into());
    }
    Ok(m)
}

fn surf(a: f32, z: f32, offset: f32) -> Vec3 {
    let zs = [49., 53., 58., 63., 68., 72., 76.];
    let widths = [8., 9.4, 11.4, 12.3, 13.1, 12.6, 9.];
    let depths = [5.3, 6.2, 7.1, 7.7, 8.2, 7.5, 5.3];
    let i = (0..6).find(|&i| z <= zs[i + 1]).unwrap_or(5);
    let t = ((z - zs[i]) / (zs[i + 1] - zs[i])).clamp(0., 1.);
    let w = widths[i] + t * (widths[i + 1] - widths[i]) + offset;
    let d = depths[i] + t * (depths[i + 1] - depths[i]) + offset;
    [d * a.cos(), w * a.sin(), z]
}

struct CuirassPanelSpec {
    a0: f32,
    a1: f32,
    nu: usize,
    nv: usize,
    offset: f32,
    thickness: f32,
}

fn panel(
    spec: CuirassPanelSpec,
    bottom: impl Fn(f32) -> f32,
    top: impl Fn(f32) -> f32,
) -> Result<Mesh, String> {
    closed_grid(spec.nu, spec.nv, |u, v, inner| {
        let z = bottom(u) * (1. - v) + top(u) * v;
        surf(
            spec.a0 + (spec.a1 - spec.a0) * u,
            z,
            spec.offset - if inner { spec.thickness } else { 0. },
        )
    })
}

/// First port of Cuirass 01: structural shells (`22` parts; `8,152` game / `39,584` master triangles).
pub fn cuirass(master: bool) -> Result<Scene, String> {
    let mut s = Scene {
        materials: vec![
            Material {
                name: "bronze".into(),
                base_color: [0.36, 0.19, 0.08, 1.],
                emissive: [0.0; 3],
                metallic: 0.82,
                roughness: 0.42,
            },
            Material {
                name: "ceramic".into(),
                base_color: [0.04, 0.27, 0.28, 1.],
                emissive: [0.0; 3],
                metallic: 0.14,
                roughness: 0.30,
            },
            Material {
                name: "cobalt".into(),
                base_color: [0.025, 0.045, 0.13, 1.],
                emissive: [0.0; 3],
                metallic: 0.12,
                roughness: 0.34,
            },
        ],
        parts: vec![],
    };
    let mut add = |name: String, mesh: Mesh, material: usize, attachment: &str| {
        s.parts.push(Part {
            name,
            mesh,
            material,
            face_materials: Vec::new(),
            role: Role::Surface,
            attachment: Some(attachment.into()),
        });
    };
    let (n, v) = if master { (48, 20) } else { (20, 7) };
    for (side, sign) in [("L", 1.), ("R", -1.)] {
        for (region, base, mat) in [("front", 0., 1), ("back", PI, 2)] {
            let a0 = base + sign * 0.065;
            let a1 = base + sign * 1.48;
            let bot = |u: f32| 62. + 3.5 * u;
            let top = |u: f32| 73.4 + 2.3 * (PI * u).sin() - 3.3 * u.powi(3);
            add(
                format!("{region}_{side}_shell"),
                panel(
                    CuirassPanelSpec {
                        a0,
                        a1,
                        nu: n,
                        nv: v,
                        offset: 0.38,
                        thickness: 1.,
                    },
                    bot,
                    top,
                )?,
                0,
                "chest",
            );
            add(
                format!("{region}_{side}_inlay"),
                panel(
                    CuirassPanelSpec {
                        a0: a0 + sign * 0.085,
                        a1: a1 - sign * 0.085,
                        nu: n,
                        nv: v,
                        offset: 0.90,
                        thickness: 0.42,
                    },
                    |u| bot(0.07 + 0.86 * u) + 0.92,
                    |u| top(0.07 + 0.86 * u) - 0.95,
                )?,
                mat,
                "chest",
            );
        }
        for k in 0..4 {
            let a0 = sign * 0.055;
            let a1 = sign * (PI - 0.055);
            let center = |u: f32| {
                52.2 + k as f32 * 3.05
                    + 2.55 * (PI * u).sin().max(0.).powf(0.9)
                    + 0.35 * (2. * PI * u).sin()
            };
            add(
                format!("rib_{k}_{side}"),
                panel(
                    CuirassPanelSpec {
                        a0,
                        a1,
                        nu: n,
                        nv: 2,
                        offset: 0.44,
                        thickness: 0.88,
                    },
                    |u| center(u) - 0.75,
                    |u| center(u) + 0.75,
                )?,
                0,
                "chest",
            );
        }
    }
    for (name, a) in [("front", 0.), ("back", PI)] {
        add(
            format!("{name}_keel"),
            panel(
                CuirassPanelSpec {
                    a0: a - 0.10,
                    a1: a + 0.10,
                    nu: 4,
                    nv: v,
                    offset: 0.86,
                    thickness: 1.2,
                },
                |u| 49.4 + (u - 0.5).abs() * 0.75,
                |_| 74.6,
            )?,
            0,
            "chest",
        );
    }
    for i in 0..4 {
        let a0 = i as f32 * PI / 2. + 0.025;
        let a1 = (i + 1) as f32 * PI / 2. - 0.025;
        let z = |u: f32| 49.5 + 1.5 * (a0 + (a1 - a0) * u).sin().abs();
        add(
            format!("waist_{i}"),
            panel(
                CuirassPanelSpec {
                    a0,
                    a1,
                    nu: n / 2,
                    nv: 2,
                    offset: 0.55,
                    thickness: 1.05,
                },
                |u| z(u) - 0.85,
                |u| z(u) + 0.85,
            )?,
            0,
            "spine",
        );
    }
    Ok(s)
}

pub fn cuirass_sockets() -> Vec<crate::socket::Socket> {
    use crate::socket::Socket;
    vec![
        Socket {
            name: "spine_waist".into(),
            attachment: "spine".into(),
            position: [0.0, 0.0, 49.5],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Lower cuirass waist ring reference socket.".into(),
        },
        Socket {
            name: "chest_core".into(),
            attachment: "chest".into(),
            position: [0.0, 0.0, 63.0],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Thoracic cuirass core reference socket.".into(),
        },
        Socket {
            name: "neck_collar".into(),
            attachment: "chest".into(),
            position: [0.0, 0.0, 74.5],
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            description: "Upper cuirass collar interface below gorget.".into(),
        },
    ]
}
