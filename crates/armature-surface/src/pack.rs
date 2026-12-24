//! Shape-aware atlas packing (`armature unwrap --tight`).
//!
//! The default packer reserves each chart's whole bounding box. This one marks the cells a
//! chart really touches, so small charts can sit in the notches and holes of large ones, and
//! tries every quarter turn. Cells are `atlas / 512` texels wide. Charts keep the default
//! packer's spacing: at least `2 * pad` texels apart on one axis and `pad` from the edges.

use crate::trim_charts::UvTri;

/// Grid cells along one side of the atlas (fewer when the atlas itself is smaller).
const GRID: u32 = 512;
const WORDS: usize = (GRID / 64) as usize;
type Row = [u64; WORDS];

/// A chart to place: triangles from `[0, 0]` to `size`, in map units times importance.
pub(crate) struct Shape<'a> {
    pub tris: &'a [UvTri],
    pub size: [f32; 2],
    pub importance: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Placement {
    /// Texel position of the chart's top-left corner after turning.
    pub x_px: u32,
    pub y_px: u32,
    /// Quarter turns applied by [`turn`].
    pub quarter_turns: u8,
}

/// Turns `p` inside a box of `size` by quarter turns, keeping handedness.
pub(crate) fn turn(p: [f32; 2], size: [f32; 2], quarter_turns: u8) -> [f32; 2] {
    match quarter_turns {
        0 => p,
        1 => [size[1] - p[1], p[0]],
        2 => [size[0] - p[0], size[1] - p[1]],
        _ => [p[1], size[0] - p[0]],
    }
}

pub(crate) fn turned_size(size: [f32; 2], quarter_turns: u8) -> [f32; 2] {
    if quarter_turns % 2 == 0 {
        size
    } else {
        [size[1], size[0]]
    }
}

/// Texel size of a chart: never under 1.5 texels, so narrow bevel strips stay addressable.
pub(crate) fn texel_size(size: [f32; 2], scale: f32) -> [f32; 2] {
    size.map(|s| (s * scale).max(1.5))
}

/// The runs of touched cells in each row of a chart.
struct Mask {
    width: u32,
    rows: Vec<Vec<(u32, u32)>>,
}

impl Mask {
    fn new(shape: &Shape, texels: [f32; 2], quarter_turns: u8, cell: u32) -> Self {
        let cell_f = f64::from(cell);
        let size = turned_size(texels, quarter_turns);
        let cells = |s: f32| ((f64::from(s) / cell_f).ceil() as u32).max(1);
        let (width, height) = (cells(size[0]), cells(size[1]));
        let mut rows = vec![Vec::new(); height as usize];
        let to_cells = [
            f64::from(texels[0] / shape.size[0]) / cell_f,
            f64::from(texels[1] / shape.size[1]) / cell_f,
        ];
        let box_cells = [f64::from(texels[0]) / cell_f, f64::from(texels[1]) / cell_f];
        for tri in shape.tris {
            let p = tri.map(|c| {
                let c = [f64::from(c[0]) * to_cells[0], f64::from(c[1]) * to_cells[1]];
                match quarter_turns {
                    0 => c,
                    1 => [box_cells[1] - c[1], c[0]],
                    2 => [box_cells[0] - c[0], box_cells[1] - c[1]],
                    _ => [c[1], box_cells[0] - c[0]],
                }
            });
            // Round outwards: a cell the triangle only grazes still counts as touched.
            const GRAZE: f64 = 1e-3;
            let low = p.iter().fold(f64::INFINITY, |m, c| m.min(c[1])) - GRAZE;
            let high = p.iter().fold(f64::NEG_INFINITY, |m, c| m.max(c[1])) + GRAZE;
            let last_row = height - 1;
            for y in (low.max(0.0) as u32).min(last_row)..=(high.max(0.0) as u32).min(last_row) {
                let (top, bottom) = (f64::from(y) - GRAZE, f64::from(y) + 1.0 + GRAZE);
                let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
                let mut reach = |x: f64| {
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                };
                for i in 0..3 {
                    let (a, b) = (p[i], p[(i + 1) % 3]);
                    if (top..=bottom).contains(&a[1]) {
                        reach(a[0]);
                    }
                    for edge in [top, bottom] {
                        if (a[1] < edge) != (b[1] < edge) {
                            reach(a[0] + (b[0] - a[0]) * (edge - a[1]) / (b[1] - a[1]));
                        }
                    }
                }
                if x0 <= x1 {
                    let clamp = |x: f64| (x.max(0.0) as u32).min(width - 1);
                    rows[y as usize].push((clamp(x0 - GRAZE), clamp(x1 + GRAZE)));
                }
            }
        }
        for row in &mut rows {
            row.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(row.len());
            for &(a, b) in row.iter() {
                match merged.last_mut() {
                    Some(last) if a <= last.1 + 1 => last.1 = last.1.max(b),
                    _ => merged.push((a, b)),
                }
            }
            *row = merged;
        }
        Mask { width, rows }
    }

    fn cell_count(&self) -> u32 {
        self.rows.iter().flatten().map(|&(a, b)| b - a + 1).sum()
    }
}

/// `row` shifted so that bit `x` of the result is bit `x + by` of `row`.
fn shifted(row: &Row, by: u32) -> Row {
    let (words, bits) = ((by / 64) as usize, by % 64);
    let mut out = [0; WORDS];
    for i in 0..WORDS.saturating_sub(words) {
        out[i] = row[i + words] >> bits;
        if bits > 0 && i + words + 1 < WORDS {
            out[i] |= row[i + words + 1] << (64 - bits);
        }
    }
    out
}

fn or_into(out: &mut Row, other: &Row) {
    for (a, b) in out.iter_mut().zip(other) {
        *a |= b;
    }
}

fn set_run(row: &mut Row, from: u32, to: u32) {
    for x in from..=to {
        row[(x / 64) as usize] |= 1 << (x % 64);
    }
}

struct Atlas {
    side: u32,
    /// Cells a chart may not touch: other charts, widened by the spacing, and the border.
    blocked: Vec<Row>,
}

impl Atlas {
    /// Lowest, then leftmost position where `mask` touches only free cells.
    fn first_fit(&self, mask: &Mask, max_bottom: u32) -> Option<(u32, u32)> {
        let height = mask.rows.len() as u32;
        if mask.width > self.side || height > self.side {
            return None;
        }
        let last_x = self.side - mask.width;
        'rows: for y in 0..=self.side - height {
            if y + height > max_bottom {
                return None;
            }
            // Bit x of `bad` is set when the chart cannot stand at column x.
            let mut bad = [0u64; WORDS];
            for (dy, runs) in mask.rows.iter().enumerate() {
                let row = &self.blocked[y as usize + dy];
                for &(a, b) in runs {
                    // OR of the row shifted by a..=b, doubling the covered span each step.
                    let mut spread = shifted(row, a);
                    let (mut covered, wanted) = (1, b - a + 1);
                    while covered < wanted {
                        let step = covered.min(wanted - covered);
                        let more = shifted(&spread, step);
                        or_into(&mut spread, &more);
                        covered += step;
                    }
                    or_into(&mut bad, &spread);
                }
                if (0..=last_x / 64).all(|w| {
                    let used = if w == last_x / 64 && last_x % 64 < 63 {
                        (1u64 << (last_x % 64 + 1)) - 1
                    } else {
                        u64::MAX
                    };
                    bad[w as usize] & used == used
                }) {
                    continue 'rows;
                }
            }
            let x = (0..WORDS)
                .find(|&w| bad[w] != u64::MAX)
                .map(|w| w as u32 * 64 + bad[w].trailing_ones());
            if let Some(x) = x.filter(|&x| x <= last_x) {
                return Some((x, y));
            }
        }
        None
    }

    fn place(&mut self, mask: &Mask, x: u32, y: u32, spacing: u32) {
        for (dy, runs) in mask.rows.iter().enumerate() {
            let row = y + dy as u32;
            let mut wide = [0; WORDS];
            for &(a, b) in runs {
                let to = (x + b + spacing).min(self.side - 1);
                set_run(&mut wide, (x + a).saturating_sub(spacing), to);
            }
            for r in row.saturating_sub(spacing)..=(row + spacing).min(self.side - 1) {
                or_into(&mut self.blocked[r as usize], &wide);
            }
        }
    }
}

/// Places every shape at `scale` texels per unit, largest first, or returns `None`.
pub(crate) fn try_pack(
    shapes: &[Shape],
    atlas_size: u32,
    pad_px: u32,
    scale: f32,
) -> Option<Vec<Placement>> {
    let side = atlas_size.min(GRID);
    let cell = atlas_size / side;
    let spacing = (2 * pad_px).div_ceil(cell);
    let border = pad_px.div_ceil(cell);
    let mut atlas = Atlas {
        side,
        blocked: vec![[0; WORDS]; side as usize],
    };
    for (y, row) in atlas.blocked.iter_mut().enumerate() {
        let y = y as u32;
        if y < border || y >= side - border {
            *row = [u64::MAX; WORDS];
        } else {
            set_run(row, 0, border - 1);
            set_run(row, side - border, side - 1);
        }
    }

    let limit = (atlas_size - 2 * pad_px) as f32;
    let mut sized = Vec::with_capacity(shapes.len());
    let mut free_cells = u64::from(side - 2 * border).pow(2);
    for (index, shape) in shapes.iter().enumerate() {
        let texels = texel_size(shape.size, scale * shape.importance);
        if texels[0] > limit || texels[1] > limit {
            return None;
        }
        let upright = Mask::new(shape, texels, 0, cell);
        let cells = upright.cell_count();
        free_cells = free_cells.checked_sub(u64::from(cells))?;
        sized.push((cells, index, texels, upright));
    }
    sized.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut placed = vec![Placement::default(); shapes.len()];
    for (_, index, texels, upright) in sized {
        let turned = [1, 2, 3].map(|q| (q, Mask::new(&shapes[index], texels, q, cell)));
        // The lowest bottom edge wins, then the highest and leftmost position.
        let mut best: Option<(u32, u32, u32, u8, &Mask)> = None;
        for (q, mask) in std::iter::once((0, &upright)).chain(turned.iter().map(|(q, m)| (*q, m))) {
            let height = mask.rows.len() as u32;
            let max_bottom = best.map_or(side, |b| b.0);
            if let Some((x, y)) = atlas.first_fit(mask, max_bottom) {
                let found = (y + height, y, x, q, mask);
                if best.map_or(true, |b| (found.0, found.1, found.2) < (b.0, b.1, b.2)) {
                    best = Some(found);
                }
            }
        }
        let (_, y, x, quarter_turns, mask) = best?;
        atlas.place(mask, x, y, spacing);
        placed[index] = Placement {
            x_px: x * cell,
            y_px: y * cell,
            quarter_turns,
        };
    }
    Some(placed)
}
