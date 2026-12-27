//! Lit perspective preview renderer: one small CPU ray tracer with a sun, soft sky light, contact
//! shadows on a ground plane, reflections of a plain studio and real see-through materials.
//!
//! This is for looking at an asset. The orthographic passes in this crate remain the calibrated
//! source for conditioning and comparison.
use armature_core::{cross, dot, sub, Vec3};

/// Tiles in one sheet are capped so a typo cannot ask for hours of work.
pub const MAX_PREVIEW_TILES: usize = 64;
const MAX_PREVIEW_PIXELS: usize = 8192 * 8192;
const SAMPLES: usize = 8;
const SKY_RAYS: usize = 3;
const MAX_LAYERS: usize = 24;
const FOV_TAN: f32 = 0.268; // 30 degrees across the tile

#[derive(Clone, Copy, Debug)]
pub struct PreviewMaterial {
    /// Linear base color and opacity.
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub casts_shadow: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PreviewTriangle {
    pub positions: [Vec3; 3],
    pub normals: [Vec3; 3],
    /// UV and tangent per corner. `None` shades with the material's plain values.
    pub atlas: Option<[([f32; 2], [f32; 4]); 3]>,
    pub material: usize,
}

/// Square atlas pages, as written by `reproject`.
#[derive(Clone, Copy, Debug)]
pub struct PreviewAtlas<'a> {
    pub size: u32,
    pub base_color_srgb: &'a [[u8; 3]],
    pub normal_rgb: &'a [[u8; 3]],
    pub orm_rgb: &'a [[u8; 3]],
}

/// `azimuth` 0 looks at the asset's front (+X) and grows toward its left (+Y).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviewAngle {
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
}

#[derive(Clone, Debug)]
pub struct PreviewSheet {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[u8; 3]>,
}

struct Node {
    lo: Vec3,
    hi: Vec3,
    /// Leaf: first index into `order`. Inner: index of the right child (left is the next node).
    link: u32,
    count: u32,
}

struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Bvh {
    fn build(tris: &[PreviewTriangle]) -> Self {
        let boxes: Vec<(Vec3, Vec3)> = tris.iter().map(|t| bounds(&t.positions)).collect();
        let mut bvh = Bvh {
            nodes: Vec::with_capacity(tris.len()),
            order: (0..tris.len() as u32).collect(),
        };
        bvh.split(&boxes, 0, tris.len());
        bvh
    }

    fn split(&mut self, boxes: &[(Vec3, Vec3)], start: usize, end: usize) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &i in &self.order[start..end] {
            let (l, h) = boxes[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(l[k]);
                hi[k] = hi[k].max(h[k]);
            }
        }
        let at = self.nodes.len();
        let leaf = end - start <= 4;
        self.nodes.push(Node {
            lo,
            hi,
            link: start as u32,
            count: if leaf { (end - start) as u32 } else { 0 },
        });
        if leaf {
            return;
        }
        let size = sub(hi, lo);
        let axis = (0..3).fold(0, |a, k| if size[k] > size[a] { k } else { a });
        let mid = (start + end) / 2;
        let centre = |i: u32| boxes[i as usize].0[axis] + boxes[i as usize].1[axis];
        self.order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            centre(a).total_cmp(&centre(b)).then(a.cmp(&b))
        });
        self.split(boxes, start, mid);
        self.nodes[at].link = self.nodes.len() as u32;
        self.split(boxes, mid, end);
    }

    /// Visit triangles hit in `(t_min, limit)`. The visitor returns the new limit.
    fn visit(
        &self,
        tris: &[PreviewTriangle],
        o: Vec3,
        d: Vec3,
        mut limit: f32,
        mut hit: impl FnMut(usize, f32, f32, f32, f32) -> f32,
    ) {
        let inv = d.map(|c| 1.0 / if c.abs() < 1e-12 { 1e-12 } else { c });
        let mut stack = [0u32; 64];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            let at = stack[top] as usize;
            let node = &self.nodes[at];
            let (mut t0, mut t1) = (0.0f32, limit);
            for k in 0..3 {
                let a = (node.lo[k] - o[k]) * inv[k];
                let b = (node.hi[k] - o[k]) * inv[k];
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
            if t0 > t1 * 1.000_001 {
                continue;
            }
            if node.count == 0 {
                stack[top] = node.link;
                stack[top + 1] = at as u32 + 1;
                top += 2;
                continue;
            }
            let first = node.link as usize;
            for &i in &self.order[first..first + node.count as usize] {
                let [p0, p1, p2] = tris[i as usize].positions;
                let (e1, e2) = (sub(p1, p0), sub(p2, p0));
                let h = cross(d, e2);
                let det = dot(e1, h);
                if det == 0.0 {
                    continue;
                }
                let s = sub(o, p0);
                let u = dot(s, h) / det;
                let q = cross(s, e1);
                let v = dot(d, q) / det;
                if u < 0.0 || v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = dot(e2, q) / det;
                if t > 0.0 && t < limit {
                    // A positive determinant means the ray meets the outside of the face.
                    limit = hit(i as usize, t, u, v, det);
                }
            }
        }
    }
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k]))
}

fn along(o: Vec3, d: Vec3, t: f32) -> Vec3 {
    [0, 1, 2].map(|k| o[k] + d[k] * t)
}

fn unit(v: Vec3) -> Vec3 {
    let l = dot(v, v).sqrt().max(1e-20);
    v.map(|c| c / l)
}

fn blend(values: [Vec3; 3], w: [f32; 3]) -> Vec3 {
    [0, 1, 2].map(|k| values[0][k] * w[0] + values[1][k] * w[1] + values[2][k] * w[2])
}

fn to_srgb(x: f32) -> u8 {
    // Straight up to 0.7, then a shoulder, so highlights roll off and base colors stay true.
    let x = x.max(0.0);
    let x = if x > 0.7 {
        0.7 + 0.3 * (1.0 - (-(x - 0.7) / 0.3).exp())
    } else {
        x
    };
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let s = *seed;
    let word = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (((word >> 22) ^ word) >> 8) as f32 / (1u32 << 24) as f32
}

struct Camera {
    centre: Vec3,
    toward: Vec3,
    right: Vec3,
    up: Vec3,
    sun: Vec3,
}

impl Camera {
    fn new(centre: Vec3, angle: PreviewAngle) -> Self {
        let (sa, ca) = angle.azimuth_deg.to_radians().sin_cos();
        let (se, ce) = angle
            .elevation_deg
            .clamp(-89.0, 89.0)
            .to_radians()
            .sin_cos();
        let toward = [ca * ce, sa * ce, se];
        let right = [-sa, ca, 0.0];
        let up = cross(toward, right);
        // The sun follows the camera, over its left shoulder, so every angle is equally readable.
        let ground_toward = [ca, sa, 0.0];
        let sun =
            unit([0, 1, 2].map(|k| {
                0.55 * ground_toward[k] - 0.62 * right[k] + if k == 2 { 0.95 } else { 0.0 }
            }));
        Camera {
            centre,
            toward,
            right,
            up,
            sun,
        }
    }

    /// Distance at which every point is inside the frame with a small margin.
    fn fit(&self, points: impl Iterator<Item = Vec3>) -> f32 {
        let edge = FOV_TAN * 0.92;
        points.fold(0.0f32, |d, p| {
            let r = sub(p, self.centre);
            let off = dot(r, self.right).abs().max(dot(r, self.up).abs());
            d.max(dot(r, self.toward) + off / edge)
        })
    }
}

struct Tracer<'a> {
    tris: &'a [PreviewTriangle],
    materials: &'a [PreviewMaterial],
    atlas: Option<PreviewAtlas<'a>>,
    srgb: &'a [f32; 256],
    bvh: Bvh,
    ground: f32,
    /// Scale of the shot, for ray offsets and the reach of the soft shadows.
    radius: f32,
}

struct Shade {
    base: Vec3,
    normal: Vec3,
    ao: f32,
    rough: f32,
    metal: f32,
}

impl Tracer<'_> {
    /// Light arriving through see-through materials along a shadow ray.
    fn light(&self, o: Vec3, d: Vec3, reach: f32) -> f32 {
        let mut light = 1.0f32;
        self.bvh.visit(self.tris, o, d, reach, |i, _, _, _, det| {
            let m = &self.materials[self.tris[i].material];
            if m.casts_shadow && det > 0.0 {
                light *= 1.0 - m.base_color[3];
            }
            if light < 0.01 {
                0.0
            } else {
                reach
            }
        });
        light
    }

    /// Plain studio: pale overhead, dim floor and one broad softbox behind the camera's sun.
    fn studio(d: Vec3, rough: f32, cam: &Camera) -> f32 {
        let sky = 0.12 + 0.42 * (0.5 + 0.5 * d[2]);
        let sharp = 2.0 + 40.0 * (1.0 - rough) * (1.0 - rough);
        let glow =
            dot(d, cam.sun).max(0.0).powf(sharp) * (0.18 + 1.6 * (1.0 - rough) * (1.0 - rough));
        sky + glow
    }

    fn sky(&self, p: Vec3, n: Vec3, seed: &mut u32) -> f32 {
        let helper = if n[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let t = unit(cross(helper, n));
        let b = cross(n, t);
        let turn = random(seed);
        let mut open = 0.0;
        for s in 0..SKY_RAYS {
            let r2 = (s as f32 + random(seed)) / SKY_RAYS as f32;
            let phi = std::f32::consts::TAU * ((s as f32 * 0.618_034 + turn).fract());
            let (r, z) = (r2.sqrt(), (1.0 - r2).sqrt());
            let (sp, cp) = phi.sin_cos();
            let d = [0, 1, 2].map(|k| t[k] * r * cp + b[k] * r * sp + n[k] * z);
            open += self.light(p, d, self.radius * 0.8);
        }
        open / SKY_RAYS as f32
    }

    fn sample(&self, page: &[[u8; 3]], size: usize, uv: [f32; 2], srgb: bool) -> Vec3 {
        let at = uv.map(|c| (c.clamp(0.0, 1.0) * size as f32 - 0.5).max(0.0));
        let lo = at.map(|c| (c as usize).min(size - 1));
        let hi = lo.map(|c| (c + 1).min(size - 1));
        let f = [at[0] - lo[0] as f32, at[1] - lo[1] as f32];
        let texel = |x: usize, y: usize| {
            page[y * size + x].map(|c| {
                if srgb {
                    self.srgb[c as usize]
                } else {
                    f32::from(c) / 255.0
                }
            })
        };
        mix(
            mix(texel(lo[0], lo[1]), texel(hi[0], lo[1]), f[0]),
            mix(texel(lo[0], hi[1]), texel(hi[0], hi[1]), f[0]),
            f[1],
        )
    }

    fn surface(&self, tri: &PreviewTriangle, u: f32, v: f32) -> Shade {
        let w = [1.0 - u - v, u, v];
        let m = &self.materials[tri.material];
        let n = unit(blend(tri.normals, w));
        let (Some(atlas), Some(corners)) = (self.atlas, tri.atlas) else {
            let [r, g, b, _] = m.base_color;
            return Shade {
                base: [r, g, b],
                normal: n,
                ao: 1.0,
                rough: m.roughness,
                metal: m.metallic,
            };
        };
        let size = atlas.size as usize;
        let uv = [0, 1].map(|k| (0..3).map(|c| corners[c].0[k] * w[c]).sum());
        let t = unit(blend(
            [0, 1, 2].map(|c| [corners[c].1[0], corners[c].1[1], corners[c].1[2]]),
            w,
        ));
        let b = cross(n, t).map(|c| c * corners[0].1[3]);
        let bump = self
            .sample(atlas.normal_rgb, size, uv, false)
            .map(|c| c * 2.0 - 1.0);
        let orm = self.sample(atlas.orm_rgb, size, uv, false);
        Shade {
            base: self.sample(atlas.base_color_srgb, size, uv, true),
            normal: unit([0, 1, 2].map(|k| t[k] * bump[0] + b[k] * bump[1] + n[k] * bump[2])),
            ao: orm[0],
            rough: orm[1],
            metal: orm[2],
        }
    }

    fn trace(&self, cam: &Camera, o: Vec3, d: Vec3, background: Vec3, seed: &mut u32) -> Vec3 {
        let mut color = [0.0f32; 3];
        let mut through = 1.0f32;
        let mut start = o;
        let nudge = self.radius * 2e-5;
        for _ in 0..MAX_LAYERS {
            let mut best: Option<(usize, f32, f32, f32)> = None;
            self.bvh
                .visit(self.tris, start, d, f32::INFINITY, |i, t, u, v, det| {
                    if det > 0.0 {
                        best = Some((i, t, u, v));
                        t
                    } else {
                        best.map_or(f32::INFINITY, |b| b.1)
                    }
                });
            // Looking down at the ground from above; from below it is not drawn at all.
            let floor = if d[2] < -1e-4 && start[2] > self.ground {
                (self.ground - start[2]) / d[2]
            } else {
                f32::INFINITY
            };
            let Some((i, t, u, v)) = best.filter(|b| b.1 < floor) else {
                let mut back = background;
                if floor.is_finite() {
                    // The ground only darkens the backdrop where the asset shades it.
                    let p = along(start, d, floor);
                    let p = [p[0], p[1], p[2] + nudge];
                    let up = [0.0, 0.0, 1.0];
                    let sun = self.light(p, cam.sun, f32::INFINITY);
                    let shade = 0.45 + 0.30 * sun + 0.25 * self.sky(p, up, seed);
                    back = back.map(|c| c * shade);
                }
                return [0, 1, 2].map(|k| color[k] + through * back[k]);
            };
            let tri = &self.tris[i];
            let m = &self.materials[tri.material];
            let p = along(start, d, t);
            let [a, b, c] = tri.positions;
            let face = unit(cross(sub(b, a), sub(c, a)));
            let s = self.surface(tri, u, v);
            let view = d.map(|c| -c);
            let out = along(p, face, nudge);
            // Smoothed normals can tip past the horizon near a silhouette.
            let facing = dot(s.normal, view).max(0.02);
            let sun_cos = dot(s.normal, cam.sun).max(0.0);
            let sun = if sun_cos > 0.0 && dot(face, cam.sun) > 0.0 {
                sun_cos * self.light(out, cam.sun, f32::INFINITY)
            } else {
                0.0
            };
            let sky = self.sky(out, face, seed) * s.ao;
            let rough = s.rough.clamp(0.05, 1.0);
            let bounce = [0, 1, 2].map(|k| d[k] + 2.0 * dot(s.normal, view) * s.normal[k]);
            let reflected = Self::studio(bounce, rough, cam) * (0.25 + 0.75 * sky);
            let fade = (1.0 - facing).powi(5) * (1.0 - 0.8 * rough);
            let half = unit([0, 1, 2].map(|k| view[k] + cam.sun[k]));
            let a2 = rough.powi(4);
            let nh = dot(s.normal, half).max(0.0);
            let den = nh * nh * (a2 - 1.0) + 1.0;
            let glint = (a2 / (den * den)).min(12.0) * 0.25 * sun;
            let ambient = sky * (0.30 + 0.16 * s.normal[2]);
            let lit = [0, 1, 2].map(|k| {
                let f0 = 0.04 + s.metal * (s.base[k] - 0.04);
                let fresnel = f0 + (1.0 - f0) * fade;
                s.base[k] * (1.0 - s.metal) * (0.72 * sun + ambient)
                    + fresnel * (reflected + glint)
                    + m.emissive[k]
            });
            let alpha = m.base_color[3];
            let cover = if alpha < 1.0 {
                (alpha + (1.0 - alpha) * fade).clamp(0.0, 1.0)
            } else {
                1.0
            };
            for k in 0..3 {
                color[k] += through * cover * lit[k];
            }
            through *= 1.0 - cover;
            if through < 0.004 {
                return color;
            }
            start = along(p, d, nudge);
        }
        color
    }
}

/// Render `poses × angles` as one sheet: one row per pose when there are several angles, otherwise
/// the tiles wrap. Every tile shares one framing distance, so sizes can be compared across tiles.
/// `focus` (triangle indices, per pose) frames part of the asset without hiding the rest.
pub fn render_preview_sheet(
    poses: &[Vec<PreviewTriangle>],
    focus: Option<&[usize]>,
    materials: &[PreviewMaterial],
    atlas: Option<PreviewAtlas<'_>>,
    angles: &[PreviewAngle],
    size: u32,
) -> Result<PreviewSheet, String> {
    let tiles = poses.len() * angles.len();
    if tiles == 0 || tiles > MAX_PREVIEW_TILES {
        return Err(format!(
            "preview has {tiles} tiles; expected 1..={MAX_PREVIEW_TILES}"
        ));
    }
    let columns = if angles.len() > 1 && poses.len() > 1 {
        angles.len()
    } else {
        (1..=tiles).find(|c| c * c >= tiles).unwrap_or(1)
    };
    let rows = tiles.div_ceil(columns);
    let size = size as usize;
    if size < 16 || size * columns > 16384 || size * size * columns * rows > MAX_PREVIEW_PIXELS {
        return Err(format!(
            "a {columns}x{rows} preview sheet at {size} px per tile is out of range"
        ));
    }
    if let Some(a) = atlas {
        let n = a.size as usize * a.size as usize;
        if n == 0
            || [a.base_color_srgb, a.normal_rgb, a.orm_rgb]
                .iter()
                .any(|p| p.len() != n)
        {
            return Err("preview atlas pages do not match their size".into());
        }
    }
    for tris in poses {
        if tris.is_empty() || tris.iter().any(|t| t.material >= materials.len()) {
            return Err("preview pose has no triangles or an unknown material".into());
        }
    }
    let framed = |tris: &[PreviewTriangle]| -> Vec<Vec3> {
        match focus {
            Some(ids) => ids.iter().flat_map(|&i| tris[i].positions).collect(),
            None => tris.iter().flat_map(|t| t.positions).collect(),
        }
    };
    let points: Vec<Vec<Vec3>> = poses.iter().map(|t| framed(t)).collect();
    let all: Vec<Vec3> = points.iter().flatten().copied().collect();
    let (lo, hi) = bounds(&all);
    if !lo.iter().chain(&hi).all(|c| c.is_finite()) {
        return Err("preview needs finite, non-empty geometry".into());
    }
    let span = sub(hi, lo);
    let radius = 0.5 * dot(span, span).sqrt().max(1e-3);
    let ground = poses
        .iter()
        .flatten()
        .flat_map(|t| t.positions)
        .fold(f32::INFINITY, |z, p| z.min(p[2]))
        - radius * 1e-3;
    let centre = mix(lo, hi, 0.5);
    let cameras: Vec<Camera> = angles.iter().map(|&a| Camera::new(centre, a)).collect();
    let distance = cameras
        .iter()
        .fold(0.0f32, |d, c| d.max(c.fit(all.iter().copied())));

    let mut srgb = [0.0f32; 256];
    for (i, out) in srgb.iter_mut().enumerate() {
        let x = i as f32 / 255.0;
        *out = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
    }
    let tracers: Vec<Tracer<'_>> = poses
        .iter()
        .map(|tris| Tracer {
            tris,
            materials,
            atlas,
            srgb: &srgb,
            bvh: Bvh::build(tris),
            ground,
            radius,
        })
        .collect();

    let width = columns * size;
    let mut pixels = vec![[58u8, 62, 68]; width * rows * size];
    let row_at = |y: usize, row: &mut [[u8; 3]]| {
        for (x, out) in row.iter_mut().enumerate() {
            let tile = (y / size) * columns + x / size;
            if tile >= tiles {
                continue;
            }
            let cam = &cameras[tile % angles.len()];
            let tracer = &tracers[tile / angles.len()];
            let eye = along(cam.centre, cam.toward, distance);
            let (px, py) = (x % size, y % size);
            let back = mix(
                [0.40, 0.43, 0.47],
                [0.20, 0.22, 0.25],
                py as f32 / size as f32,
            );
            let mut seed = ((y * width + x) as u32).wrapping_mul(0x9e37_79b9) | 1;
            let mut sum = [0.0f32; 3];
            for s in 0..SAMPLES {
                let jx = (s as f32 + 0.5) / SAMPLES as f32;
                let jy = ((s * 5 % SAMPLES) as f32 + 0.5) / SAMPLES as f32;
                let sx = ((px as f32 + jx) / size as f32 * 2.0 - 1.0) * FOV_TAN;
                let sy = (1.0 - (py as f32 + jy) / size as f32 * 2.0) * FOV_TAN;
                let d = unit([0, 1, 2].map(|k| cam.right[k] * sx + cam.up[k] * sy - cam.toward[k]));
                let c = tracer.trace(cam, eye, d, back, &mut seed);
                for k in 0..3 {
                    // Clamp each sample so one bright glint cannot leave a jagged pixel.
                    sum[k] += c[k].min(4.0);
                }
            }
            *out = sum.map(|c| to_srgb(c / SAMPLES as f32));
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = std::sync::Mutex::new(pixels.chunks_mut(width).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let job = next.lock().ok().and_then(|mut rows| rows.next());
                let Some((y, row)) = job else { break };
                row_at(y, row);
            });
        }
    });
    Ok(PreviewSheet {
        width: width as u32,
        height: (rows * size) as u32,
        pixels,
    })
}
