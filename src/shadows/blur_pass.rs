// src/shadows/blur_pass.rs
// P0.2/M3: Separable Gaussian blur pass for VSM/EVSM/MSM moment maps
// Applies two-pass blur (horizontal then vertical) to smooth moment statistics

use crate::core::{error::{OrError as _, RenderError, RenderResult}, gpu_types::DeviceSetup as _};
use super::moment_pass::{
    dispatch_moments, moment_array_view, moment_bind_group, moment_bind_group_layout,
};
#[cfg(test)]
use crate::core::resource_tracker::tracked_create_texture;
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer, TrackedTexture};
use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupLayout, ComputePipeline, Device,
    Queue, TextureDimension, TextureFormat,
    TextureUsages, TextureView,
};
#[cfg(test)]
use wgpu::Extent3d;

pub const DEFAULT_MOMENT_BLUR_RADIUS: u32 = 3;
pub const MAX_MOMENT_BLUR_RADIUS: u32 = 4;

/// Parameters for shadow blur pass
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BlurParams {
    direction: [f32; 2], // (1,0) for horizontal, (0,1) for vertical
    kernel_radius: u32,
    cascade_count: u32,
    texture_size: u32,
    technique: u32,
    evsm_positive_exp: f32,
    evsm_depth_sigma: f32,
    _padding: [u32; 4],
}

/// Shadow blur pass for VSM/EVSM/MSM moment maps
pub struct ShadowBlurPass {
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    params_buffers: [TrackedBuffer; 2],
    // Intermediate texture for two-pass blur
    intermediate_texture: Option<TrackedTexture>,
    intermediate_view: Option<TextureView>,
    moment_view: Option<TextureView>,
    bind_groups: Option<[BindGroup; 2]>,
    current_atlas_id: Option<u64>,
    current_size: u32,
    current_cascades: u32,
}

impl ShadowBlurPass {
    /// Create a new shadow blur pass
    pub fn new(device: &Device) -> RenderResult<Self> {
        use crate::core::gpu_types::layout;
        let shader = device.registered_shader(
            "shadow_blur_shader", include_str!("../shaders/shadow_blur.wgsl"),
        );

        let bind_group_layout = moment_bind_group_layout(
            device,
            "shadow_blur_bind_group_layout",
            layout::UNFILTERABLE_FLOAT,
        );

        let pipeline_layout = device.layout_for("shadow_blur_pipeline_layout", &bind_group_layout);

        let pipeline = device.compute_entry(
            "shadow_blur_pipeline",
            &pipeline_layout,
            &shader,
            "cs_blur",
        );

        let create_params_buffer = |label| {
            tracked_empty_uniform_buffer::<BlurParams>(device, label)
        };
        let params_buffers = [
            create_params_buffer("shadow_blur_horizontal_params")?,
            create_params_buffer("shadow_blur_vertical_params")?,
        ];

        Ok(record_fields! { Self;
            (fields
                pipeline,
                bind_group_layout,
                params_buffers,
            )
            (value None;
                intermediate_texture, intermediate_view, moment_view, bind_groups, current_atlas_id,
            )
            (value 0; current_size, current_cascades)
        })
    }

    /// Ensure intermediate texture is allocated with correct size
    fn ensure_intermediate_texture(
        &mut self,
        device: &Device,
        size: u32,
        cascades: u32,
    ) -> RenderResult<()> {
        return_if!(self.current_size == size && self.current_cascades == cascades => Ok(()));

        let texture = device.tracked_sampled_storage(
            "shadow_blur_intermediate",
            (crate::core::texture_layout::extent_3d(size, size, cascades), TextureDimension::D2),
            TextureFormat::Rgba16Float,
        )?;

        let view = moment_array_view(&texture, "shadow_blur_intermediate_view", cascades);

        // Bind groups retain both the old intermediate and moment views.
        // Release every dependent handle before dropping the tracked owner.
        self.bind_groups = None;
        self.intermediate_view = None;
        self.moment_view = None;
        self.current_atlas_id = None;
        self.intermediate_texture = Some(texture);
        self.intermediate_view = Some(view);
        self.current_size = size;
        self.current_cascades = cascades;
        Ok(())
    }

    /// Execute two-pass separable Gaussian blur on moment maps
    pub fn execute(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut wgpu::CommandEncoder,
        moment_texture: &TrackedTexture,
        cascade_count: u32,
        shadow_map_size: u32,
        kernel_radius: u32,
        technique: crate::lighting::types::ShadowTechnique,
        evsm_positive_exp: f32,
    ) -> RenderResult<()> {
        reject_if! {
            via RenderError::render;
            moment_texture.format() != TextureFormat::Rgba16Float =>
                "moment blur requires an Rgba16Float atlas",
            moment_texture.dimension() != TextureDimension::D2 =>
                "moment blur requires a D2 texture or D2 array atlas",
            moment_texture.sample_count() != 1 => "moment blur requires a single-sampled atlas",
        }
        let required_usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
        reject_if! {
            !moment_texture.usage().contains(required_usage) => RenderError::render(
                "moment blur atlas requires TEXTURE_BINDING and STORAGE_BINDING usage",
            ),
            shadow_map_size == 0 || cascade_count == 0 => RenderError::render(
                "moment blur dimensions and cascade count must be nonzero",
            ),
            cascade_count > 4 => RenderError::render(
                "moment blur supports at most four cascades",
            ),
            kernel_radius > MAX_MOMENT_BLUR_RADIUS => RenderError::render(format!(
                "moment blur radius {kernel_radius} exceeds maximum {MAX_MOMENT_BLUR_RADIUS}"
            )),
            technique == crate::lighting::types::ShadowTechnique::EVSM
                && (!evsm_positive_exp.is_finite() || evsm_positive_exp <= 0.0) =>
                RenderError::render(
                    "EVSM moment blur exponent must be finite and greater than zero",
                ),
            moment_texture.width() != shadow_map_size
                || moment_texture.height() != shadow_map_size
                || moment_texture.depth_or_array_layers() != cascade_count =>
                RenderError::render(format!(
                    "moment blur atlas mismatch: texture={}x{}x{}, requested={}x{}x{}",
                    moment_texture.width(),
                    moment_texture.height(),
                    moment_texture.depth_or_array_layers(),
                    shadow_map_size,
                    shadow_map_size,
                    cascade_count
                )),
        }
        let evsm_positive_exp = super::clamp_evsm_exponent(evsm_positive_exp);

        self.ensure_intermediate_texture(device, shadow_map_size, cascade_count)?;
        self.ensure_bind_groups(device, moment_texture)?;

        let groups = self.bind_groups.as_ref().expect("bind groups prepared");
        for (index, (label, direction)) in [
            ("shadow_blur_horizontal", [1.0, 0.0]),
            ("shadow_blur_vertical", [0.0, 1.0]),
        ]
        .into_iter()
        .enumerate()
        {
            let params = BlurParams {
                direction,
                kernel_radius,
                cascade_count,
                texture_size: shadow_map_size,
                technique: technique.as_u32(),
                evsm_positive_exp,
                evsm_depth_sigma: 0.01,
                _padding: [0; 4],
            };
            queue.write_buffer(&self.params_buffers[index], 0, bytemuck::bytes_of(&params));
            dispatch_moments(
                encoder,
                label,
                &self.pipeline,
                &groups[index],
                shadow_map_size,
                cascade_count,
            );
        }

        Ok(())
    }

    fn ensure_bind_groups(
        &mut self,
        device: &Device,
        moment_texture: &TrackedTexture,
    ) -> RenderResult<()> {
        let atlas_id = moment_texture.ledger_id();
        return_if!(self.current_atlas_id == Some(atlas_id) && self.bind_groups.is_some() => Ok(()));

        let moment_view = moment_array_view(
            moment_texture,
            "shadow_blur_moment_view",
            self.current_cascades,
        );
        let intermediate_view = self.intermediate_view.as_ref()
            .or_render_error("moment blur intermediate is unavailable")?;
        repeat_calls! { bind [function moment_bind_group; before (device, &self.bind_group_layout)];
            horizontal => (
                "shadow_blur_horizontal",
                &moment_view,
                intermediate_view,
                &self.params_buffers[0],
            ),
            vertical => (
                "shadow_blur_vertical",
                intermediate_view,
                &moment_view,
                &self.params_buffers[1],
            ),
        };
        self.moment_view = Some(moment_view);
        self.bind_groups = Some([horizontal, vertical]);
        self.current_atlas_id = Some(atlas_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_moment_texture(device: &Device, size: u32, cascades: u32) -> TrackedTexture {
        tracked_create_texture(
            device,
            &crate::core::gpu_types::single_level_texture_descriptor(
                "shadow_blur_test_moments",
                Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: cascades,
                },
                TextureDimension::D2,
                TextureFormat::Rgba16Float,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::STORAGE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
            ),
        )
        .expect("moment texture")
    }

    fn test_texture(
        device: &Device,
        format: TextureFormat,
        usage: TextureUsages,
        dimension: TextureDimension,
        sample_count: u32,
    ) -> TrackedTexture {
        tracked_create_texture(
            device,
            &wgpu::TextureDescriptor {
                label: Some("shadow_blur_invalid_moments"),
                size: Extent3d {
                    width: 4,
                    height: if dimension == TextureDimension::D1 {
                        1
                    } else {
                        4
                    },
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension,
                format,
                usage,
                view_formats: &[],
            },
        )
        .expect("invalid-contract texture")
    }

    #[test]
    fn test_blur_params_size() {
        assert_eq!(
            std::mem::size_of::<BlurParams>(),
            48,
            "BlurParams must match WGSL's 48-byte uniform layout"
        );
    }

    #[test]
    fn intermediate_texture_is_cached_and_resized_with_the_atlas() {
        let Some(device) = crate::core::gpu::create_device_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "shadow blur intermediate lifecycle",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");

        blur.ensure_intermediate_texture(device, 9, 1)
            .expect("initial intermediate");
        let initial_id = blur
            .intermediate_texture
            .as_ref()
            .expect("intermediate texture")
            .ledger_id();

        blur.ensure_intermediate_texture(device, 9, 1)
            .expect("cached intermediate");
        assert_eq!(
            blur.intermediate_texture
                .as_ref()
                .expect("intermediate texture")
                .ledger_id(),
            initial_id,
            "unchanged atlas dimensions must reuse the intermediate texture"
        );

        blur.ensure_intermediate_texture(device, 13, 2)
            .expect("resized intermediate");
        assert_ne!(
            blur.intermediate_texture
                .as_ref()
                .expect("intermediate texture")
                .ledger_id(),
            initial_id,
            "atlas resize must recreate the intermediate texture"
        );
        assert_eq!((blur.current_size, blur.current_cascades), (13, 2));
    }

    #[test]
    fn separable_blur_filters_both_axes() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "separable shadow blur",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let queue = &queue;

        let size = 9u32;
        let texture = test_moment_texture(device, size, 1);
        let mut values = vec![0.0f32; (size * size * 4) as usize];
        let center = ((size / 2 * size + size / 2) * 4) as usize;
        values[center..center + 4].fill(1.0);
        let bytes = values
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect::<Vec<_>>();
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(size * 8),
                rows_per_image: Some(size),
            },
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");
        crate::core::gpu::wait_for_device_idle(&device);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            panic!("blur pipeline raised a GPU validation error: {error}");
        }
        let mut encoder = crate::core::gpu_types::labeled_encoder(device, "shadow_blur_test");
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        blur.execute(
            device,
            queue,
            &mut encoder,
            &texture,
            1,
            size,
            2,
            crate::lighting::types::ShadowTechnique::VSM,
            crate::shadows::EVSM_MAX_EXPONENT_RGBA16F,
        )
        .expect("blur execute");
        queue.submit(Some(encoder.finish()));
        crate::core::gpu::wait_for_device_idle(&device);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            panic!("blur dispatch raised a GPU validation error: {error}");
        }

        let output = crate::core::hdr::read_hdr_texture(
            device,
            queue,
            &texture,
            size,
            size,
            TextureFormat::Rgba16Float,
        )
        .expect("read blurred moments");
        let sample = |x: u32, y: u32| output[((y * size + x) * 4) as usize];
        let center_value = sample(size / 2, size / 2);
        let horizontal = sample(size / 2 + 1, size / 2);
        let vertical = sample(size / 2, size / 2 + 1);
        println!(
            "blur impulse center={center_value}, horizontal={horizontal}, vertical={vertical}"
        );
        assert!(
            horizontal > 0.08,
            "horizontal pass was not applied: {horizontal}"
        );
        assert!(vertical > 0.08, "vertical pass was not applied: {vertical}");
        assert!(
            (horizontal - vertical).abs() < 0.01,
            "separable blur is anisotropic: horizontal={horizontal}, vertical={vertical}"
        );
    }

    #[test]
    fn execute_rejects_invalid_or_mismatched_atlas_dimensions() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "shadow blur dimension validation",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let queue = &queue;
        let texture = test_moment_texture(device, 9, 1);
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");

        for (cascades, size, radius) in [(0, 9, 2), (1, 0, 2), (5, 9, 2), (1, 9, 5)] {
            let mut encoder =
                crate::core::gpu_types::labeled_encoder(device, "shadow_blur_invalid");
            assert!(
                blur.execute(
                    device,
                    queue,
                    &mut encoder,
                    &texture,
                    cascades,
                    size,
                    radius,
                    crate::lighting::types::ShadowTechnique::VSM,
                    crate::shadows::EVSM_MAX_EXPONENT_RGBA16F,
                )
                .is_err(),
                "invalid ({cascades}, {size}, {radius}) was accepted"
            );
        }

        let mut encoder = crate::core::gpu_types::labeled_encoder(device, "shadow_blur_mismatch");
        assert!(blur
            .execute(
                device,
                queue,
                &mut encoder,
                &texture,
                1,
                8,
                2,
                crate::lighting::types::ShadowTechnique::VSM,
                crate::shadows::EVSM_MAX_EXPONENT_RGBA16F,
            )
            .is_err());
    }

    #[test]
    fn execute_rejects_invalid_texture_contracts_before_view_creation() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "shadow blur texture contract validation",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let queue = &queue;
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");
        let cases = [
            test_texture(
                device,
                TextureFormat::Rgba8Unorm,
                TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                TextureDimension::D2,
                1,
            ),
            test_texture(
                device,
                TextureFormat::Rgba16Float,
                TextureUsages::TEXTURE_BINDING,
                TextureDimension::D2,
                1,
            ),
            test_texture(
                device,
                TextureFormat::Rgba16Float,
                TextureUsages::TEXTURE_BINDING,
                TextureDimension::D1,
                1,
            ),
            test_texture(
                device,
                TextureFormat::Rgba16Float,
                TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                TextureDimension::D2,
                4,
            ),
        ];

        for texture in &cases {
            let mut encoder =
                crate::core::gpu_types::labeled_encoder(device, "shadow_blur_invalid_contract");
            assert!(blur
                .execute(
                    device,
                    queue,
                    &mut encoder,
                    texture,
                    1,
                    4,
                    2,
                    crate::lighting::types::ShadowTechnique::VSM,
                    crate::shadows::EVSM_MAX_EXPONENT_RGBA16F,
                )
                .is_err());
        }
    }

    #[test]
    fn execute_rejects_invalid_evsm_exponents() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "shadow blur EVSM exponent validation",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let queue = &queue;
        let texture = test_moment_texture(device, 9, 1);
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");

        for exponent in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut encoder = crate::core::gpu_types::labeled_encoder(
                device,
                "shadow_blur_invalid_evsm_exponent",
            );
            assert!(
                blur.execute(
                    device,
                    queue,
                    &mut encoder,
                    &texture,
                    1,
                    9,
                    2,
                    crate::lighting::types::ShadowTechnique::EVSM,
                    exponent,
                )
                .is_err(),
                "invalid EVSM exponent {exponent:?} was accepted"
            );
        }
    }

    #[test]
    fn bind_groups_follow_atlas_resource_identity() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "shadow blur atlas identity",
                include_str!("../shaders/shadow_blur.wgsl"),
            );
            return;
        };
        let device = &device;
        let queue = &queue;
        let first = test_moment_texture(device, 9, 1);
        let second = test_moment_texture(device, 9, 1);
        let mut blur = ShadowBlurPass::new(device).expect("blur pass");

        let execute = |blur: &mut ShadowBlurPass, texture: &TrackedTexture| {
            let mut encoder =
                crate::core::gpu_types::labeled_encoder(device, "shadow_blur_identity");
            blur.execute(
                device,
                queue,
                &mut encoder,
                texture,
                1,
                9,
                2,
                crate::lighting::types::ShadowTechnique::VSM,
                crate::shadows::EVSM_MAX_EXPONENT_RGBA16F,
            )
            .expect("blur execute");
        };
        execute(&mut blur, &first);
        assert_eq!(blur.current_atlas_id, Some(first.ledger_id()));
        execute(&mut blur, &second);
        assert_eq!(blur.current_atlas_id, Some(second.ledger_id()));
    }
}
