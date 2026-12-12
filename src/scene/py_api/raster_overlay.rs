use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::*;
use crate::core::{overlays::OverlayRenderer, resource_tracker::AllocationOwner};

#[pymethods]
impl Scene {
    pub fn set_raster_overlay(
        &mut self,
        image: &pyo3::types::PyAny,
        alpha: Option<f32>,
        offset_xy: Option<(i32, i32)>,
        scale: Option<f32>,
    ) -> PyResult<()> {
        let gpu = self.gpu_generation.checked_lease()?;
        RasterOverlayTarget {
            gpu: &gpu,
            allocation_owner: &self.allocation_owner,
            renderer: self.overlay_renderer.as_mut(),
            width: self.width,
            height: self.height,
            height_view: self.height_view.as_ref(),
        }
        .set_raster_overlay(image, alpha, offset_xy, scale)?;
        apply_if!(self.overlay_renderer.is_some() => self.overlay_enabled = true);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_overlay(&mut self) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_enabled(false);
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        self.overlay_enabled = false;
        Ok(())
    }

    #[pyo3(text_signature = "($self, alpha)")]
    pub fn set_overlay_alpha(&mut self, alpha: f32) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_overlay_alpha(alpha);
            ov.set_enabled(true);
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        self.overlay_enabled = true;
        Ok(())
    }

    #[pyo3(text_signature = "($self, alpha=0.35)")]
    pub fn enable_altitude_overlay(&mut self, alpha: Option<f32>) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_altitude_enabled(true);
            apply_if!(let Some(a) = alpha => ov.set_altitude_alpha(a));
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_altitude_overlay(&mut self) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_altitude_enabled(false);
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_terrain(&mut self) -> PyResult<()> {
        self.terrain_enabled = false;
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn enable_terrain(&mut self) -> PyResult<()> {
        self.terrain_enabled = true;
        Ok(())
    }

    #[pyo3(text_signature = "($self, alpha)")]
    pub fn set_altitude_overlay_alpha(&mut self, alpha: f32) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_altitude_alpha(alpha);
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        Ok(())
    }

    // GPU contour overlay using height texture
    #[pyo3(text_signature = "($self, interval, thickness_mul=1.0, r=0.0, g=0.0, b=0.0, a=0.75)")]
    pub fn enable_gpu_contours(
        &mut self,
        interval: f32,
        thickness_mul: Option<f32>,
        r: Option<f32>,
        g: Option<f32>,
        b: Option<f32>,
        a: Option<f32>,
    ) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_contours_enabled(true);
            ov.set_contour_interval(interval);
            ov.set_contour_thickness_mul(thickness_mul.unwrap_or(1.0));
            let cr = r.unwrap_or(0.0);
            let cg = g.unwrap_or(0.0);
            let cb = b.unwrap_or(0.0);
            let ca = a.unwrap_or(0.75);
            ov.set_contour_color(cr, cg, cb, ca);
            let gctx = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&gctx.queue);
        }
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_gpu_contours(&mut self) -> PyResult<()> {
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.set_contours_enabled(false);
            let g = self.gpu_generation.checked_lease()?;
            ov.upload_uniforms(&g.queue);
        }
        Ok(())
    }
}

// Keep these bounded raster conversions in their reviewed inventory owner.
// Scene and the private label compositor share this upload implementation.
pub(in crate::scene) struct RasterOverlayTarget<'a> {
    pub gpu: &'a crate::core::gpu::GpuContext,
    pub allocation_owner: &'a AllocationOwner,
    pub renderer: Option<&'a mut OverlayRenderer>,
    pub width: u32,
    pub height: u32,
    pub height_view: Option<&'a wgpu::TextureView>,
}

impl RasterOverlayTarget<'_> {
    pub fn set_raster_overlay(
        mut self,
        image: &pyo3::types::PyAny,
        alpha: Option<f32>,
        offset_xy: Option<(i32, i32)>,
        scale: Option<f32>,
    ) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let (h, w, c, data) = ImageInput::Overlay("overlay image must be HxWxC uint8").read(image)?;
        let rgba = rgba8_pixels(h, w, c, data);

        // Source bytes are straight sRGB. Compatibility shaders consume the
        // bytes as displayed. The linear compositor samples premultiplied
        // floats so interpolation and fragment coverage share one convention.
        let linear;
        let (format, bytes_per_texel, bytes) = if self.renderer.as_ref().is_some_and(|renderer| renderer.linear_light) {
            linear = rgba.chunks_exact(4).map(|p| {
                crate::core::color_composite::LinearPremultiplied::from_srgb8(p).rgba16f_bits()
            }).collect::<Vec<_>>();
            (wgpu::TextureFormat::Rgba16Float, 8, bytemuck::cast_slice(&linear))
        } else {
            (wgpu::TextureFormat::Rgba8Unorm, 4, rgba.as_slice())
        };
        let g = self.gpu;
        let tex = g.device.tracked_sampled_upload("scene-overlay-rgba8", [w, h], format)?;
        let row_bytes = w * bytes_per_texel;
        let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
        let padded = crate::core::texture_layout::stage_image_rows(bytes, row_bytes, padded_bpr, h);
        g.queue.write_image_2d(&tex, &padded, padded_bpr, w, h);
        let view = tex.default_view();

        // Update overlay renderer state
        if let Some(ref mut ov) = self.renderer {
            // Keep GPU resources alive
            ov.set_overlay_texture(tex, view);
            // Rebind with current height view for altitude/contours
            ov.recreate_bind_group(&g.device, None, self.height_view, None, None)?;

            // Set params
            ov.set_enabled(true);
            apply_if!(let Some(a) = alpha => ov.set_overlay_alpha(a));
            let (off_x, off_y) = offset_xy.unwrap_or((0, 0));
            let scale_v = scale.unwrap_or(1.0).max(1e-3);
            let sample_s = 1.0 / scale_v;
            let uv_off_x = (off_x as f32 / self.width.max(1) as f32) * sample_s;
            let uv_off_y = (off_y as f32 / self.height.max(1) as f32) * sample_s;
            ov.set_overlay_uv(uv_off_x, uv_off_y, sample_s, sample_s);
            ov.upload_uniforms(&g.queue);
        }

        Ok(())
    }
}
