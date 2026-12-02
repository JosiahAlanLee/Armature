//! Static, world-space geometry contract, version 0.1.
use std::collections::{BTreeMap, BTreeSet};

pub type Vec3 = [f32; 3];
pub type Triangle = [u32; 3];

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<Triangle>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Surface,
    ShaderProxy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    /// Linear, surface-local emissive RGB. Zero leaves ordinary PBR shading unchanged.
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    /// Zero-based material index; conditioning ID is index + 1.
    pub material: usize,
    /// Per-triangle material override. An empty vector uses the part default.
    pub face_materials: Vec<usize>,
    pub role: Role,
    /// Future rig/socket identifier, not an animated transform.
    pub attachment: Option<String>,
    pub mesh: Mesh,
}

impl Part {
    pub fn material_at(&self, triangle: usize) -> usize {
        self.face_materials
            .get(triangle)
            .copied()
            .unwrap_or(self.material)
    }

    pub fn material_runs(&self) -> impl Iterator<Item = (std::ops::Range<usize>, usize)> + '_ {
        let mut first = 0;
        std::iter::from_fn(move || {
            if first == self.mesh.triangles.len() {
                return None;
            }
            let material = self.material_at(first);
            let count = if self.face_materials.is_empty() {
                self.mesh.triangles.len()
            } else {
                self.face_materials[first..]
                    .iter()
                    .take_while(|&&m| m == material)
                    .count()
            };
            let run = first..first + count;
            first += count;
            Some((run, material))
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
    pub materials: Vec<Material>,
    pub parts: Vec<Part>,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_vertices: usize,
    pub max_triangles: usize,
    pub max_parts: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_vertices: 250_000,
            max_triangles: 400_000,
            max_parts: 4096,
        }
    }
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl Mesh {
    /// Signed volume; meaningful for a closed, consistently oriented mesh.
    pub fn signed_volume(&self) -> f64 {
        let origin = self.positions.first().copied().unwrap_or([0.; 3]);
        self.triangles
            .iter()
            .map(|t| {
                let a = sub(self.positions[t[0] as usize], origin);
                let b = sub(self.positions[t[1] as usize], origin);
                let c = sub(self.positions[t[2] as usize], origin);
                f64::from(dot(a, cross(b, c))) / 6.0
            })
            .sum()
    }

    /// Counts undirected edges, requiring two opposite directed uses per edge.
    /// Not a self-intersection or vertex-manifold test.
    pub fn closed_edges(&self) -> bool {
        let mut edges = BTreeMap::<(u32, u32), (u32, i32)>::new();
        for t in &self.triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (key, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
                let e = edges.entry(key).or_default();
                e.0 += 1;
                e.1 += sign;
            }
        }
        !edges.is_empty() && edges.values().all(|&(n, w)| n == 2 && w == 0)
    }
}

impl Scene {
    pub fn validate(&self, limits: Limits) -> Result<(), String> {
        if self.parts.is_empty() || self.parts.len() > limits.max_parts {
            return Err("empty scene or part budget exceeded".into());
        }
        let mut names = BTreeSet::new();
        for m in &self.materials {
            if !identifier(&m.name)
                || !names.insert(m.name.as_str())
                || !m
                    .base_color
                    .iter()
                    .chain(m.emissive.iter())
                    .chain([&m.metallic, &m.roughness])
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            {
                return Err(format!("invalid or duplicate material: {}", m.name));
            }
        }
        names.clear();
        let (mut nv, mut nt) = (0usize, 0usize);
        for p in &self.parts {
            if !identifier(&p.name)
                || !names.insert(p.name.as_str())
                || p.material >= self.materials.len()
                || p.attachment.as_deref().is_some_and(|s| !identifier(s))
            {
                return Err(format!("invalid or duplicate part: {}", p.name));
            }
            if !p.face_materials.is_empty()
                && (p.role != Role::Surface
                    || p.face_materials.len() != p.mesh.triangles.len()
                    || p.face_materials.iter().any(|&m| m >= self.materials.len()))
            {
                return Err(format!("invalid per-face materials: {}", p.name));
            }
            let m = &p.mesh;
            nv = nv
                .checked_add(m.positions.len())
                .ok_or("vertex count overflow")?;
            nt = nt
                .checked_add(m.triangles.len())
                .ok_or("triangle count overflow")?;
            if nv > limits.max_vertices || nt > limits.max_triangles {
                return Err("mesh budget exceeded".into());
            }
            if m.positions.is_empty()
                || m.triangles.is_empty()
                || !m.positions.iter().flatten().all(|v| v.is_finite())
            {
                return Err(format!("empty or nonfinite mesh: {}", p.name));
            }
            for t in &m.triangles {
                if t.iter().any(|&i| i as usize >= m.positions.len()) {
                    return Err(format!("index out of range: {}", p.name));
                }
                let [a, b, c] = t.map(|i| m.positions[i as usize]);
                let n = cross(sub(b, a), sub(c, a));
                let area2 = dot(n, n);
                if !area2.is_finite() || area2 <= 1e-16 {
                    return Err(format!("degenerate face: {}", p.name));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_index_and_budget() {
        let mut s = Scene {
            materials: vec![Material {
                name: "iron".into(),
                base_color: [1.; 4],
                emissive: [0.; 3],
                metallic: 0.,
                roughness: 1.,
            }],
            parts: vec![Part {
                name: "test".into(),
                material: 0,
                face_materials: Vec::new(),
                role: Role::Surface,
                attachment: None,
                mesh: Mesh {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    triangles: vec![[0, 1, 2]],
                },
            }],
        };
        assert!(s.validate(Limits::default()).is_ok());
        assert!(s
            .validate(Limits {
                max_triangles: 0,
                ..Limits::default()
            })
            .is_err());
        s.parts[0].mesh.triangles[0][2] = 3;
        assert!(s.validate(Limits::default()).is_err());
    }
}
