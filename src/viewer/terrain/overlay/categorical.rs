use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::gis::raster_read::{integral_i64_marker, read_categorical_tiff};
use crate::terrain::{categorical_raster::CategoricalRaster, ColormapLUT};

#[derive(Deserialize)]
pub(super) struct CategoricalOverlaySpec {
    source: PathBuf,
    style: Style,
}

#[derive(Deserialize)]
struct Style {
    kind: String,
    display_sampling: String,
    classes: Vec<Class>,
    nodata: Option<serde_json::Number>,
    #[serde(default)]
    priority_classes: Vec<i64>,
    priority_min_coverage: Option<f64>,
}

#[derive(Deserialize)]
struct Class {
    class_id: i64,
    rgba: [u8; 4],
}

pub(super) struct CategoricalOverlay {
    pub(super) ids: CategoricalRaster,
    pub(super) palette: ColormapLUT,
    pub(super) source_ids: Vec<i64>,
    pub(super) extent: [f32; 4],
}

impl CategoricalOverlaySpec {
    pub(super) fn recognizes(path: &Path) -> bool {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".categoria.json"))
    }

    pub(super) fn read(path: &Path) -> Result<(Self, PathBuf)> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening categorical overlay {}", path.display()))?;
        let spec: Self = serde_json::from_reader(std::io::BufReader::new(file))?;
        ensure!(
            spec.style.kind == "categorical" && spec.style.display_sampling == "area_majority",
            "categorical overlay requires an area-majority categorical style"
        );
        let source = path
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .join(&spec.source);
        Ok((spec, source))
    }

    pub(super) fn upload(
        self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &Path,
        extent: [f32; 4],
    ) -> Result<CategoricalOverlay> {
        ensure!(
            extent.iter().all(|value| value.is_finite())
                && extent[0] < extent[2]
                && extent[1] < extent[3],
            "categorical overlay requires a finite, nonempty extent"
        );
        let loaded = read_categorical_tiff(source)?;
        let mut colors = BTreeMap::new();
        for class in self.style.classes {
            ensure!(
                colors.insert(class.class_id, class.rgba).is_none(),
                "duplicate categorical class ID {}",
                class.class_id
            );
        }
        ensure!(!colors.is_empty(), "categorical overlay has no palette");
        let (palette_width, palette_height) = palette_size(device, colors.len() + 1)?;
        let source_ids = colors.keys().copied().collect::<Vec<_>>();
        let dense = |id: i64| -> Result<u32> {
            let index = source_ids
                .binary_search(&id)
                .map_err(|_| anyhow::anyhow!("categorical palette has no class ID {id}"))?;
            Ok(u32::try_from(index + 1)?)
        };
        let priorities = self
            .style
            .priority_classes
            .into_iter()
            .map(dense)
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            priorities.is_empty() == self.style.priority_min_coverage.is_none(),
            "categorical priorities require a minimum coverage fraction"
        );
        let rule = self
            .style
            .priority_min_coverage
            .map(|minimum| (priorities.as_slice(), minimum));
        let metadata_nodata = loaded.nodata;
        let authored_nodata = self.style.nodata.as_ref().and_then(|marker| {
            marker.as_i64().or_else(|| marker.as_f64().and_then(integral_i64_marker))
        });
        let mask = loaded.explicit_mask.as_deref();
        let indices = loaded.values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                if mask.is_some_and(|mask| !mask[index])
                    || authored_nodata == Some(value)
                    || metadata_nodata == Some(value)
                {
                    Ok(0)
                } else {
                    dense(value)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let classes =
            ndarray::ArrayView2::from_shape((loaded.height, loaded.width), indices.as_slice())?;
        let mut rgba = vec![[0u8; 4]; palette_width as usize * palette_height as usize];
        for (entry, color) in rgba[1..].iter_mut().zip(colors.into_values()) {
            *entry = color;
        }
        let palette = ColormapLUT::new_raster_rgba(
            device,
            queue,
            palette_width,
            palette_height,
            bytemuck::cast_slice(&rgba),
        )
        .map_err(|error| anyhow::anyhow!("categorical palette upload: {error}"))?;
        let ids = CategoricalRaster::upload_with_rule(
            device,
            queue,
            classes,
            None,
            source_ids.len() + 1,
            rule,
            &mut Sha256::new(),
        )?;
        Ok(CategoricalOverlay {
            ids,
            palette,
            source_ids,
            extent,
        })
    }
}

fn palette_size(device: &wgpu::Device, entries: usize) -> Result<(u32, u32)> {
    let limit = device.limits().max_texture_dimension_2d as usize;
    let width = entries.min(limit);
    let height = entries.div_ceil(width);
    ensure!(
        height <= limit && entries <= u32::MAX as usize,
        "categorical palette exceeds the device texture contract"
    );
    Ok((width as u32, height as u32))
}
