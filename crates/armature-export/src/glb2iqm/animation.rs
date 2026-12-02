use armature_rig::{quat_normalize_checked, quat_slerp_shortest};

use super::{array, field, integer, string, Glb, Json, Node};
use crate::iqm::Trs;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Target {
    Translation,
    Rotation,
    Scale,
}
#[derive(Clone, Copy)]
enum Interpolation {
    Step,
    Linear,
    Cubic,
}

struct Channel {
    node: usize,
    target: Target,
    interpolation: Interpolation,
    keys: Vec<f32>,
    values: Vec<[f32; 4]>,
}
pub(super) struct Animation {
    pub name: String,
    pub looping: bool,
    pub period: f32,
    pub frames: usize,
    channels: Vec<Channel>,
}

impl Animation {
    pub fn source_name(source: &Json, index: usize) -> Result<String, String> {
        Ok(string(source, "name")?
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("animation_{index}"), str::to_owned))
    }

    pub fn load(
        glb: &Glb<'_>,
        source: &Json,
        name: String,
        nodes: &[Node],
        fps: f32,
        warnings: &mut std::collections::BTreeSet<String>,
    ) -> Result<Self, String> {
        let samplers = array(source, "samplers")?;
        let mut channels = Vec::new();
        let mut last: f32 = 0.0;
        let mut seen = std::collections::BTreeSet::new();
        for c in array(source, "channels")? {
            let target = field(c, "target")?;
            let path = target.req_str("path")?;
            if path == "weights" {
                warnings.insert("dropped animated morph weights".into());
                continue;
            }
            let node = integer(target, "node")?;
            if node >= nodes.len() {
                return Err("GLB animation node is out of range".into());
            }
            if nodes[node].matrix.is_some() {
                return Err("GLB animation targets a matrix node".into());
            }
            let target = match path {
                "translation" => Target::Translation,
                "rotation" => Target::Rotation,
                "scale" => Target::Scale,
                _ => return Err(format!("unsupported GLB animation target '{path}'")),
            };
            if !seen.insert((node, target)) {
                return Err("duplicate GLB animation target".into());
            }
            let s = samplers
                .get(integer(c, "sampler")?)
                .ok_or("GLB animation sampler out of range")?;
            let interpolation = match string(s, "interpolation")?.unwrap_or("LINEAR") {
                "STEP" => Interpolation::Step,
                "LINEAR" => Interpolation::Linear,
                "CUBICSPLINE" => Interpolation::Cubic,
                x => return Err(format!("unsupported GLB interpolation '{x}'")),
            };
            let input = glb.accessor::<1>(integer(s, "input")?, "SCALAR")?;
            if input.kind != 5126 {
                return Err("GLB animation times must be FLOAT".into());
            }
            let keys: Vec<_> = input.floats()?.into_iter().map(|[t]| t).collect();
            if keys[0] < 0.0 || keys.windows(2).any(|p| p[0] >= p[1]) {
                return Err(
                    "GLB animation times must be nonnegative and strictly increasing".into(),
                );
            }
            last = last.max(*keys.last().unwrap());
            let out = integer(s, "output")?;
            let values = if target == Target::Rotation {
                let a = glb.accessor::<4>(out, "VEC4")?;
                if a.kind != 5126 && !a.normalized {
                    return Err("invalid GLB rotation accessor".into());
                }
                a.floats()?
            } else {
                let a = glb.accessor::<3>(out, "VEC3")?;
                if a.kind != 5126 {
                    return Err("GLB translation and scale tracks must be FLOAT".into());
                }
                a.floats()?
                    .into_iter()
                    .map(|[x, y, z]| [x, y, z, 0.0])
                    .collect()
            };
            let factor = if matches!(interpolation, Interpolation::Cubic) {
                3
            } else {
                1
            };
            if keys.len() * factor != values.len() {
                return Err("GLB animation key/value counts differ".into());
            }
            channels.push(Channel {
                node,
                target,
                interpolation,
                keys,
                values,
            });
        }
        let extras = source.as_obj()?.get("extras").and_then(|e| e.as_obj().ok());
        let number = |key| {
            extras
                .and_then(|e| e.get(key))
                .and_then(|v| v.as_f64().ok())
        };
        let requested_loop = extras
            .and_then(|e| e.get("looping"))
            .and_then(|v| v.as_bool().ok())
            .unwrap_or(false);
        let authored_period = number("sample_count")
            .zip(number("fps"))
            .and_then(|(n, r)| {
                let p = (n / r) as f32;
                (n >= 1.0 && r > 0.0 && p > last && p.is_finite()).then_some(p)
            });
        let looping = requested_loop && authored_period.is_some();
        let period = if looping {
            authored_period.unwrap()
        } else {
            last
        };
        if requested_loop && !looping {
            warnings.insert("ignored loop metadata without valid fps and sample_count".into());
        }
        let ticks = f64::from(period) * f64::from(fps);
        let nearest = ticks.round();
        let intervals = if nearest >= 1.0 && (nearest - ticks).abs() < 1e-4 {
            nearest
        } else {
            ticks.ceil()
        };
        let frames = (intervals as usize)
            .saturating_add(usize::from(!looping))
            .max(1);
        if frames > 100_000 {
            return Err("GLB clip exceeds 100000 resampled frames".into());
        }
        Ok(Self {
            name,
            looping,
            period,
            frames,
            channels,
        })
    }

    pub fn rest() -> Self {
        Self {
            name: "REST".into(),
            looping: false,
            period: 0.0,
            frames: 1,
            channels: Vec::new(),
        }
    }

    pub fn locals(&self, nodes: &[Node], time: f32) -> Result<Vec<Trs>, String> {
        let mut local: Vec<_> = nodes.iter().map(|n| n.trs).collect();
        for c in &self.channels {
            let sample = c.sample(time, self.looping.then_some(self.period))?;
            let [x, y, z, _] = sample;
            let node = &mut local[c.node];
            match c.target {
                Target::Translation => node.t = [x, y, z],
                Target::Scale => node.s = [x, y, z],
                Target::Rotation => node.q = quat_normalize_checked(sample)?,
            }
        }
        Ok(local)
    }
}

impl Channel {
    fn sample(&self, time: f32, period: Option<f32>) -> Result<[f32; 4], String> {
        let cubic = matches!(self.interpolation, Interpolation::Cubic);
        let value = |key| self.values[if cubic { 3 * key + 1 } else { key }];
        let upper = self.keys.partition_point(|&t| t <= time);
        if upper == 0 {
            return Ok(value(0));
        }
        let a = upper - 1;
        if matches!(self.interpolation, Interpolation::Step) {
            return Ok(value(a));
        }
        let (b, end_time) = if upper < self.keys.len() {
            (upper, self.keys[upper])
        } else if let Some(p) = period {
            (0, p)
        } else {
            return Ok(value(a));
        };
        let span = end_time - self.keys[a];
        let t = ((time - self.keys[a]) / span).clamp(0.0, 1.0);
        let from = value(a);
        let to = value(b);
        if cubic {
            let t2 = t * t;
            let t3 = t2 * t;
            let a_tangent = self.values[3 * a + 2];
            let b_tangent = self.values[3 * b];
            Ok(std::array::from_fn(|k| {
                (2.0 * t3 - 3.0 * t2 + 1.0) * from[k]
                    + (t3 - 2.0 * t2 + t) * span * a_tangent[k]
                    + (-2.0 * t3 + 3.0 * t2) * to[k]
                    + (t3 - t2) * span * b_tangent[k]
            }))
        } else if self.target == Target::Rotation {
            quat_slerp_shortest(
                quat_normalize_checked(from)?,
                quat_normalize_checked(to)?,
                t,
            )
        } else {
            Ok(std::array::from_fn(|k| from[k] + (to[k] - from[k]) * t))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use armature_rig::{quat_from_axis_angle, quat_rotate_vec3};

    #[test]
    fn linear_quaternion_uses_shortest_arc_and_cubic_uses_authored_tangents() {
        let from = [0.0, 0.0, 0.0, 1.0];
        let to = quat_from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let mut c = Channel {
            node: 0,
            target: Target::Rotation,
            interpolation: Interpolation::Linear,
            keys: vec![0.0, 2.0],
            values: vec![from, to.map(|v| -v)],
        };
        let q = c.sample(1.0, None).unwrap();
        let v = quat_rotate_vec3(q, [1.0, 0.0, 0.0]);
        let h = std::f32::consts::FRAC_1_SQRT_2;
        assert!(armature_rig::dist3(v, [h, 0.0, -h]) < 1e-6);
        c.interpolation = Interpolation::Cubic;
        let tangent = [0.0, 1.0, 0.0, 0.0];
        c.values = vec![[0.0; 4], from, tangent, [0.0; 4], from, [0.0; 4]];
        assert_eq!(c.sample(1.0, None).unwrap(), [0.0, 0.25, 0.0, 1.0]);
    }
}
