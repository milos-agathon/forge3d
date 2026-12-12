use super::*;

#[pymethods]
impl TerrainSpike {
    // E1: Enable GPU height mosaic (R32Float atlas) and bind it as the active height texture
    #[pyo3(
        text_signature = "($self, tile_px, tiles_x, tiles_y, fixed_lod=None, filter_linear=True)"
    )]
    pub fn enable_height_mosaic(
        &mut self,
        tile_px: u32,
        tiles_x: u32,
        tiles_y: u32,
        fixed_lod: Option<u32>,
        filter_linear: Option<bool>,
    ) -> PyResult<()> {
        let want_linear = filter_linear.unwrap_or(true);
        let cfg = crate::terrain::stream::MosaicConfig {
            tile_size_px: tile_px,
            tiles_x,
            tiles_y,
            fixed_lod,
        };
        let mosaic = crate::terrain::stream::HeightMosaic::new(&self.device, cfg, want_linear)?;

        // If filter policy changed (e.g., RG16F fallback enables filtering), recreate pipeline accordingly
        let mosaic_filterable = want_linear;
        if mosaic_filterable != self.height_filterable {
            self.tp = crate::terrain::pipeline::TerrainPipeline::create_spike(
                &self.device,
                TEXTURE_FORMAT,
                NORMAL_FORMAT,
                mosaic_filterable,
            );
            // Recreate dependent bind groups with the new layouts
            self.bg0_globals = self.tp.make_bg_globals(&self.device, &self.ubo);
            self.bg2_lut = self.tp.make_bg_lut(
                &self.device,
                &self.colormap_lut.view,
                &self.colormap_lut.sampler,
            );
            let pt_buf_opt = self.page_table.as_ref().map(|pt| pt.buffer.inner());
            self.bg5_tile = self.tp.make_bg_tile(
                &self.device,
                &self.tile_ubo,
                pt_buf_opt,
                &self.tile_slot_ubo,
                &self.mosaic_params_ubo,
            )?;
            self.height_filterable = mosaic_filterable;
        }

        // Rebind group(1) to the mosaic texture/sampler
        self.bg1_height = self.tp.make_bg_height_covered(
            &self.device,
            &mosaic.view,
            &mosaic.sampler,
            &mosaic.coverage_view,
        );
        // Upload mosaic params (inv tiles and dims)
        let inv_tiles_x = if tiles_x > 0 {
            1.0 / tiles_x as f32
        } else {
            1.0
        };
        let inv_tiles_y = if tiles_y > 0 {
            1.0 / tiles_y as f32
        } else {
            1.0
        };
        let mp = MosaicParamsCPU {
            inv_tiles_x,
            inv_tiles_y,
            tiles_x,
            // WGPU texture dimensions use fewer than 31 bits. The high bit
            // selects the independent coverage atlas in the existing tile ABI.
            tiles_y: tiles_y | (1 << 31),
        };
        self.queue
            .write_buffer(&self.mosaic_params_ubo, 0, bytemuck::bytes_of(&mp));
        // We no longer mirror handles in height_view/sampler (bind group is authoritative)
        assign_fields!(self; value None => height_view, height_sampler);
        self.height_mosaic = Some(mosaic);
        Ok(())
    }

    // E1: Stream tiles visible at a fixed LOD into the height mosaic; returns list of visible tiles
    #[pyo3(
        text_signature = "($self, camera_pos, camera_dir, lod, fov_deg=45.0, aspect=1.0, near=0.1, far=1000.0, max_uploads=8)"
    )]
    pub fn stream_tiles_to_height_mosaic_at_lod(
        &mut self,
        camera_pos: (f32, f32, f32),
        camera_dir: (f32, f32, f32),
        lod: u32,
        fov_deg: Option<f32>,
        aspect: Option<f32>,
        near: Option<f32>,
        far: Option<f32>,
        max_uploads: Option<usize>,
    ) -> PyResult<Vec<(u32, u32, u32)>> {
        let tiling = require_tiling(self.tiling_system.as_mut())?;
        let mosaic = require_height_mosaic(self.height_mosaic.as_mut())?;

        let frustum = camera_frustum(camera_pos, camera_dir, fov_deg, aspect, near, far);

        let visible_ids = ordered_visible_tiles(tiling, &frustum, lod);
        // E1e: Cancel height requests that left visibility.
        apply_if!(let Some(loader) = self.async_loader.as_ref() =>
            cancel_stale_tiles(&self.prev_visible_height, &visible_ids, |stale| {
                loader.cancel(stale)
            }));
        let max_uploads = max_uploads.unwrap_or(8);
        let mut uploaded = 0usize;

        // Request loads for missing tiles (non-blocking) and upload any cached tiles immediately
        for id in &visible_ids {
            let present = mosaic.slot_of(id).is_some();
            if !present {
                // Request async load if not in cache yet
                let in_cache = tiling.get_tile_data(id).is_some();
                if !in_cache {
                    if let Some(loader) = self.async_loader.as_ref() {
                        let _ = loader.request(*id);
                    } else {
                        // Fallback: synchronous load
                        tiling
                            .load_tile(*id)
                            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
                    }
                }
                // If now in cache and budget allows, upload
                if uploaded < max_uploads {
                    if let Some(td) = tiling.get_tile_data(id) {
                        reject_if!((td.width * td.height) as usize != td.height_data.len() =>
                            pyo3::exceptions::PyRuntimeError::new_err(
                                "Tile height buffer size mismatch",
                            ));
                        mosaic
                            .upload_tile(&self.queue, *id, &td.height_data)
                            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
                        uploaded += 1;
                    }
                }
            }
            apply_if!(mosaic.slot_of(id).is_some() => mosaic.mark_used(*id))
        }

        // Drain async completions and upload under remaining budget
        if let Some(loader) = self.async_loader.as_ref() {
            let to_drain = max_uploads.saturating_sub(uploaded);
            if to_drain > 0 {
                let completed = loader.drain_completed(to_drain);
                for td in completed {
                    let id = td.tile_id;
                    // Insert into cache (ignore errors, continue)
                    let _ = tiling.insert_tile_data(td);
                    // Upload if visible and not yet present
                    break_if!(uploaded >= max_uploads);
                    if visible_ids.iter().any(|t| *t == id) && mosaic.slot_of(&id).is_none() {
                        if let Some(td2) = tiling.get_tile_data(&id) {
                            if (td2.width * td2.height) as usize == td2.height_data.len() {
                                mosaic
                                    .upload_tile(&self.queue, id, &td2.height_data)
                                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
                                uploaded += 1;
                                mosaic.mark_used(id);
                            }
                        }
                    }
                }
            }

            // E1g: Prefetch four-neighbor tiles under the in-flight budget.
            let candidates = prefetch_candidates(&visible_ids, lod);
            let (pending, max_in_flight, _pool) = loader.stats();
            prefetch_tiles(candidates, max_in_flight.saturating_sub(pending), |id| {
                mosaic.slot_of(&id).is_none()
                    && tiling.get_tile_data(&id).is_none()
                    && loader.request(id)
            });
        }

        // E1: If page table is enabled, sync it from the current mosaic state
        if let Some(ref mut pt) = self.page_table {
            apply_if!(let Some(ref mosaic) = self.height_mosaic =>
                pt.sync_from_mosaic(&self.queue, mosaic));
        }

        // Update previous visible set for cancellation
        let metrics = global_tracker().get_metrics();
        reject_if!(!metrics.within_budget =>
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Host-visible memory budget exceeded: {} / {} bytes",
                metrics.host_visible_bytes, metrics.limit_bytes
            )));

        self.prev_visible_height = visible_ids.iter().copied().collect();
        Ok(visible_ids.iter().map(tile_key).collect())
    }
}
