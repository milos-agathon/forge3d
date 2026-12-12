use crate::core::error::OrError as _;
use super::*;

#[pymethods]
impl TerrainSpike {
    // E3/E1 parity: stream overlay tiles asynchronously into ColorMosaic
    #[pyo3(
        text_signature = "($self, camera_pos, camera_dir, lod, fov_deg=45.0, aspect=1.0, near=0.1, far=1000.0, max_uploads=8)"
    )]
    pub fn stream_tiles_to_overlay_mosaic_at_lod(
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
        let tiling = require_tiling(self.tiling_system.as_ref())?;
        let mosaic = self.overlay_mosaic.as_mut()
            .or_runtime_error("Overlay mosaic not enabled. Call enable_overlay_mosaic() first.")?;
        let loader = self.async_overlay_loader.as_ref().or_runtime_error(
            "Async overlay loader not enabled. Call enable_async_overlay_loader() first.",
        )?;

        let frustum = camera_frustum(camera_pos, camera_dir, fov_deg, aspect, near, far);

        let visible_ids = ordered_visible_tiles(tiling, &frustum, lod);
        // Cancel requests that are no longer visible.
        {
            let previous = self.prev_visible_overlay.clone();
            cancel_stale_tiles(&previous, &visible_ids, |stale| loader.cancel(stale));
        }

        // Request loads for missing tiles and drain/upload under budget
        let max_uploads = max_uploads.unwrap_or(8);
        let mut uploaded = 0usize;

        for id in &visible_ids {
            if mosaic.slot_of(id).is_none() {
                let _ = loader.request(*id); // dedup/backpressure inside
            } else {
                mosaic.mark_used(*id);
            }
        }

        // Drain and upload
        let completed = loader.drain_completed(max_uploads);
        for td in completed {
            break_if!(uploaded >= max_uploads);
            if visible_ids.iter().any(|t| *t == td.tile_id) && mosaic.slot_of(&td.tile_id).is_none()
            {
                mosaic
                    .upload_tile(&self.queue, td.tile_id, &td.rgba_data)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
                mosaic.mark_used(td.tile_id);
                uploaded += 1;
            }
        }

        // Prefetch neighboring overlay tiles under the in-flight budget.
        let (pending, max_in_flight, _pool) = loader.stats();
        let in_flight_budget = max_in_flight.saturating_sub(pending);
        apply_if!(in_flight_budget > 0 =>
            prefetch_tiles(
                prefetch_candidates(&visible_ids, lod),
                in_flight_budget,
                |id| mosaic.slot_of(&id).is_none() && loader.request(id),
            ));

        // Update previous visible overlay set
        self.prev_visible_overlay = visible_ids.iter().copied().collect();
        Ok(visible_ids.iter().map(tile_key).collect())
    }

    // E1: Enable page table scaffolding (GPU buffer updated from current height mosaic)
    #[pyo3(text_signature = "($self)")]
    pub fn enable_page_table(&mut self) -> PyResult<()> {
        let mosaic = require_height_mosaic(self.height_mosaic.as_ref())?;
        let capacity = (mosaic.config.tiles_x * mosaic.config.tiles_y) as usize;
        let pt = PageTable::new(&self.device, capacity)?;
        // initial sync
        let mut pt = pt;
        pt.sync_from_mosaic(&self.queue, mosaic);
        self.page_table = Some(pt);
        // Recreate tile bind group to include the page table buffer at binding(1)
        let pt_buf_opt = self.page_table.as_ref().map(|pt| pt.buffer.inner());
        self.bg5_tile = self.tp.make_bg_tile(
            &self.device,
            &self.tile_ubo,
            pt_buf_opt,
            &self.tile_slot_ubo,
            &self.mosaic_params_ubo,
        )?;
        Ok(())
    }
}
