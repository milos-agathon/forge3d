//! Shared atlas upload and validated glyph geometry for native text paths.
use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use crate::core::resource_tracker::AllocationOwner;
use crate::core::text_overlay::{TextInstance, TextOverlayRenderer};
use super::py_api::{rgba8_pixels, ImageInput};
use pyo3::prelude::*;

pub(super) fn upload_atlas(
    g: &crate::core::gpu::GpuContext,
    allocation_owner: &AllocationOwner,
    renderer: Option<&mut TextOverlayRenderer>,
    atlas: &pyo3::types::PyAny,
    channels: Option<u32>,
    smoothing: Option<f32>,
    px_range: f32,
) -> PyResult<()> {
    reject_if!(!px_range.is_finite() || px_range <= 0.0 =>
        pyo3::exceptions::PyValueError::new_err("atlas px_range must be finite and positive"));
    let _allocation_scope = allocation_owner.activate();
    let (h, w, c, data) = ImageInput::Atlas.read(atlas)?;
    reject_if!(channels == Some(4) && c != 4 => pyo3::exceptions::PyValueError::new_err(
        "channels=4 requires RGBA MSDF data with the scalar SDF in alpha",
    ));
    let rgba = rgba8_pixels(h, w, c, data);
    let row_bytes = w * 4;
    let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
    let padded = crate::core::texture_layout::stage_image_rows(&rgba, row_bytes, padded_bpr, h);
    let tex =
        g.device.tracked_sampled_upload("text_msdf_atlas", [w, h], wgpu::TextureFormat::Rgba8Unorm)?;
    g.queue.write_image_2d(&tex, &padded, padded_bpr, w, h);
    let view = tex.default_view();

    // Update text overlay renderer state
    if let Some(tr) = renderer {
        tr.set_atlas(tex, view);
        tr.set_distance_range(px_range);
        tr.recreate_bind_group(&g.device, None)?;
        apply_if! {
            let Some(ch) = channels => tr.set_channels(ch),
            let Some(sm) = smoothing => tr.set_smoothing(sm),
        }
        tr.upload_uniforms(&g.queue);
    }

    Ok(())
}

pub(super) fn glyph_instance(
    rect: [f32; 4],
    uv: [f32; 4],
    color: [f32; 4],
    halo_color: [f32; 4],
    halo_width: f32,
    rotation: f32,
) -> PyResult<TextInstance> {
    let [x, y, w, h] = rect;
    let [u0, v0, u1, v1] = uv;
    reject_if!(
        !rotation.is_finite() => pyo3::exceptions::PyValueError::new_err("text rotation must be finite")
    );
    // A rotated quad can be entirely visible even when its unrotated
    // rectangle crosses an edge. Let the GPU clip after rotation.
    let (rect_min, rect_max) = if rotation == 0.0 {
        (
            [x.max(0.0), y.max(0.0)],
            [(x + w).max(0.0), (y + h).max(0.0)],
        )
    } else {
        ([x, y], [x + w, y + h])
    };
    let uv_min = [u0, v0];
    let uv_max = [u1, v1];
    let clamp_color = |rgba: [f32; 4]| rgba.map(|channel| channel.clamp(0.0, 1.0));
    let color = clamp_color(color);
    let halo_color = clamp_color(halo_color);
    let mut instance =
        crate::core::text_overlay::TextInstance::new(rect_min, rect_max, uv_min, uv_max, color)
            .with_halo(halo_color, halo_width);
    instance.rotation = rotation;
    Ok(instance)
}

// Keep the shared glyph declaration in its original position in each Python class.
macro_rules! native_text_methods {
    ($owner:ident { $($before:item)* }
        @glyph $glyph:ident, |$this:ident| $linear:expr;
        $($after:item)*
    ) => {
        #[pyo3::pymethods]
        impl $owner {
            $($before)*

            #[allow(clippy::too_many_arguments)]
            #[pyo3(name = "add_native_text_rect_uv_halo", signature = (x, y, w, h, u0, v0, u1, v1, r, g, b, a,
                halo_r, halo_g, halo_b, halo_a, halo_width, rotation=0.0))]
            fn $glyph(
                &mut $this,
                x: f32,
                y: f32,
                w: f32,
                h: f32,
                u0: f32,
                v0: f32,
                u1: f32,
                v1: f32,
                r: f32,
                g: f32,
                b: f32,
                a: f32,
                halo_r: f32,
                halo_g: f32,
                halo_b: f32,
                halo_a: f32,
                halo_width: f32,
                rotation: f32,
            ) -> pyo3::PyResult<()> {
                let paint = |rgba| {
                    if $linear {
                        $crate::core::color_composite::decode_straight_srgb(rgba)
                    } else {
                        rgba
                    }
                };
                let fill = paint([r, g, b, a]);
                let halo = paint([halo_r, halo_g, halo_b, halo_a]);
                $this.text_instances.push($crate::scene::text_upload::glyph_instance(
                    [x, y, w, h],
                    [u0, v0, u1, v1],
                    fill,
                    halo,
                    halo_width,
                    rotation,
                )?);
                Ok(())
            }

            $($after)*
        }
    };
}

pub(super) use native_text_methods;
