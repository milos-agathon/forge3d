use ndarray::ArrayView2;
use std::collections::HashSet;

type Priorities<'a> = (&'a [u32], f64);

/// Full-resolution dense palette indices, with zero reserved for nodata.
/// Georeferenced callers may supply levels already reduced from source overlap areas.
pub(crate) struct CategoricalPyramid<'source, 'options, 'mip> {
    classes: ArrayView2<'source, u32>,
    prepared: Option<&'options [ArrayView2<'mip, u32>]>,
    palette_len: usize,
    priorities: Option<Priorities<'options>>,
    level_count: u32,
}

impl<'source, 'options, 'mip> CategoricalPyramid<'source, 'options, 'mip> {
    pub(crate) fn new(
        classes: ArrayView2<'source, u32>,
        prepared: Option<&'options [ArrayView2<'mip, u32>]>,
        palette_len: usize,
        priorities: Option<Priorities<'options>>,
    ) -> anyhow::Result<Self> {
        let (height, width) = classes.dim();
        anyhow::ensure!(
            width > 0 && height > 0,
            "categorical raster must be nonempty"
        );
        anyhow::ensure!(
            palette_len > 1,
            "categorical palette must include a valid class"
        );
        let valid_ids =
            |cells: &ArrayView2<'_, u32>| cells.iter().all(|&id| (id as usize) < palette_len);
        anyhow::ensure!(
            valid_ids(&classes),
            "categorical raster contains an index absent from the palette"
        );
        let level_count = usize::BITS - (width.max(height) - 1).leading_zeros() + 1;
        if let Some(levels) = prepared {
            anyhow::ensure!(
                priorities.is_none(),
                "precomputed levels already encode the reduction rule"
            );
            anyhow::ensure!(
                levels.len() + 1 == level_count as usize,
                "categorical mip pyramid must provide every coarser level"
            );
            for (index, cells) in levels.iter().enumerate() {
                let block = 1usize << (index + 1);
                anyhow::ensure!(
                    cells.dim() == (height.div_ceil(block), width.div_ceil(block))
                        && valid_ids(cells),
                    "categorical mip level has incorrect dimensions or an unknown palette index"
                );
            }
        }
        if let Some((order, fraction)) = priorities {
            anyhow::ensure!(!order.is_empty() && (0.0..=1.0).contains(&fraction), "categorical priority requires an ordered list and a finite coverage fraction in [0, 1]");
            let mut distinct = HashSet::with_capacity(order.len());
            anyhow::ensure!(
                order
                    .iter()
                    .all(|&id| id != 0 && (id as usize) < palette_len && distinct.insert(id)),
                "categorical priority indices must be unique non-nodata palette entries"
            );
        }
        Ok(Self {
            classes,
            prepared,
            palette_len,
            priorities,
            level_count,
        })
    }

    pub(crate) fn level_count(&self) -> u32 {
        self.level_count
    }

    pub(crate) fn scratch_indices(&self) -> usize {
        if self.prepared.is_none() {
            self.palette_len
        } else {
            0
        }
    }

    /// Iterate one level at a time so the resident uploader need not keep an
    /// additional copy of the complete pyramid in host memory.
    pub(crate) fn levels(
        &self,
    ) -> impl Iterator<Item = (usize, usize, Vec<u32>)> + use<'_, 'source, 'options, 'mip> {
        let (height, width) = self.classes.dim();
        let mut counts = vec![0; self.scratch_indices()];
        let mut used = Vec::with_capacity(self.scratch_indices());
        (0..self.level_count).map(move |level| {
            let block = 1usize << level;
            let ids = if level == 0 {
                self.classes.iter().copied().collect()
            } else if let Some(prepared) = self.prepared {
                prepared[level as usize - 1].iter().copied().collect()
            } else {
                reduce_level(self.classes, block, &mut counts, &mut used, self.priorities)
            };
            (width.div_ceil(block), height.div_ceil(block), ids)
        })
    }
}

fn reduce_level(
    classes: ArrayView2<'_, u32>,
    block: usize,
    counts: &mut [usize],
    used: &mut Vec<u32>,
    priorities: Option<Priorities<'_>>,
) -> Vec<u32> {
    if block == 1 {
        return classes.iter().copied().collect();
    }
    let (height, width) = classes.dim();
    let mut texels = Vec::with_capacity(width.div_ceil(block) * height.div_ceil(block));
    for y in (0..height).step_by(block) {
        for x in (0..width).step_by(block) {
            let mut winner = 0;
            let mut largest = 0;
            let mut valid = 0;
            for row in y..(y + block).min(height) {
                for col in x..(x + block).min(width) {
                    let id = classes[(row, col)];
                    if id == 0 {
                        continue;
                    }
                    valid += 1;
                    let count = &mut counts[id as usize];
                    if *count == 0 {
                        used.push(id);
                    }
                    *count += 1;
                    if *count > largest || (*count == largest && id < winner) {
                        winner = id;
                        largest = *count;
                    }
                }
            }
            if let Some((order, minimum)) = priorities {
                if let Some(&priority) = order.iter().find(|&&id| {
                    let count = counts[id as usize];
                    count != 0 && count as f64 / valid as f64 >= minimum
                }) {
                    winner = priority;
                }
            }
            texels.push(winner);
            for id in used.drain(..) {
                counts[id as usize] = 0;
            }
        }
    }
    texels
}

#[cfg(test)]
mod tests {
    use super::CategoricalPyramid;
    use ndarray::{array, Array2};
    use std::collections::BTreeMap;

    fn reference(classes: &Array2<u32>, block: usize, row: usize, col: usize) -> u32 {
        let mut coverage = BTreeMap::new();
        for ((y, x), &class) in classes.indexed_iter() {
            if class != 0 && (y / block, x / block) == (row, col) {
                *coverage.entry(class).or_insert(0) += 1;
            }
        }
        coverage
            .into_iter()
            .max_by_key(|&(class, area)| (area, std::cmp::Reverse(class)))
            .map_or(0, |(class, _)| class)
    }

    #[test]
    fn categorical_pyramid_matches_full_resolution_coverage() {
        let mut checked = 0;
        let fixtures = [
            array![[3, 3, 3], [3, 1, 3], [3, 3, 3]],
            array![[0, 0, 2, 1, 1], [0, 0, 1, 2, 0], [3, 3, 2, 2, 2]],
            array![[0, 0, 0, 0, 0]],
            // Three child winners are 1, but 2 covers ten of the 16 cells.
            array![[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 2, 2], [2, 1, 2, 2]],
            Array2::from_shape_fn((13, 17), |(y, x)| ((x * x + y * 7 + x * y) % 4) as u32),
        ];
        for classes in &fixtures {
            let (height, width) = classes.dim();
            let pyramid = CategoricalPyramid::new(classes.view(), None, 4, None).unwrap();
            for (level, (columns, rows, actual)) in pyramid.levels().enumerate() {
                let block = 1 << level;
                assert_eq!(
                    (columns, rows),
                    (width.div_ceil(block), height.div_ceil(block))
                );
                assert_eq!(actual.len(), rows * columns);
                for (index, id) in actual.into_iter().enumerate() {
                    assert_eq!(
                        id,
                        reference(classes, block, index / columns, index % columns)
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(
            CategoricalPyramid::new(fixtures[0].view(), None, 4, None)
                .unwrap()
                .levels()
                .nth(2)
                .unwrap()
                .2,
            [3]
        );
        assert_eq!(
            CategoricalPyramid::new(fixtures[1].view(), None, 4, None)
                .unwrap()
                .levels()
                .nth(1)
                .unwrap()
                .2[..2],
            [0, 1]
        );
        assert_eq!(
            CategoricalPyramid::new(fixtures[3].view(), None, 4, None)
                .unwrap()
                .levels()
                .nth(2)
                .unwrap()
                .2,
            [2]
        );
        println!("pyramid mismatches: 0 / {checked} cells");
    }
}
