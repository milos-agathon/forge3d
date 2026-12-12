use crate::core::{error::OrError as _, gpu_types::{DeviceSetup as _, layout as gpu_layout}};
use super::*;
use crate::core::atmosphere::{
    tracked_lut_upload_bytes, AtmosphereLutHandle, AtmosphereLuts, LutUpload,
    ACCUMULATED_SCATTERING_LUT_SEMANTICS, AETHER_RADIOMETRIC_SCALE_MAX,
};
use crate::core::gpu_types::layout::compute::uniform as uniform_entry;
use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrometheusAetherUniforms {
    dimensions_frames: [u32; 4],
    camera_origin_exposure: [f32; 4],
    camera_right_tan_half_fov: [f32; 4],
    camera_up_aspect: [f32; 4],
    camera_forward_ground: [f32; 4],
    sun_direction_intensity: [f32; 4],
    planet_radii_path: [f32; 4],
    mie_turbidity_scales: [f32; 4],
    lut_dimensions0: [u32; 4],
    lut_dimensions1: [u32; 4],
}

pub(super) struct AetherPostPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: TrackedBuffer,
    uniform_template: PrometheusAetherUniforms,
    depth_copy_texture: TrackedTexture,
    visibility_copy_texture: TrackedTexture,
    _transmittance_texture: TrackedTexture,
    _scattering_texture: TrackedTexture,
    _aerial_texture: TrackedTexture,
    width: u32,
    height: u32,
    gpu_bytes: u64,
}

impl AetherPostPass {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lut_handle: &AtmosphereLutHandle,
        width: u32,
        height: u32,
        cam_origin: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        cam_forward: [f32; 3],
        fov_y_radians: f32,
        exposure: f32,
        light_dir: [f32; 3],
        sun_intensity: f32,
        accum_buffer: &wgpu::Buffer,
        output_view: &wgpu::TextureView,
    ) -> Result<Self, RenderError> {
        use crate::core::gpu_types::binding;
        let config = lut_handle.config();
        config
            .validate()
            .map_err(|error| RenderError::Render(format!("invalid AETHER PT settings: {error}")))?;
        let exposure = exposure.clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX);
        let sun_intensity = sun_intensity.clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX);
        let luts = lut_handle.luts();
        validate_luts(luts)?;

        let [transmittance, scattering, aerial] = luts.gpu_uploads();
        let upload = |label, lut| upload_lut(device, queue, label, lut);
        let (transmittance_texture, transmittance_view) =
            upload("hybrid-pt-aether-transmittance", transmittance)?;
        let (scattering_texture, scattering_view) =
            upload("hybrid-pt-aether-accumulated-scattering", scattering)?;
        let (aerial_texture, aerial_view) =
            upload("hybrid-pt-aether-aerial", aerial)?;
        let depth_copy_texture = device.tracked_sampled_upload(
            "hybrid-pt-aether-authoritative-depth-copy",
            [width, height], wgpu::TextureFormat::R32Float,
        )?;
        let depth_copy_view =
            depth_copy_texture.default_view();
        let visibility_copy_texture = device.tracked_sampled_upload(
            "hybrid-pt-aether-authoritative-visibility-copy",
            [width, height], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let visibility_copy_view =
            visibility_copy_texture.default_view();

        let dims = luts.metadata.dimensions;
        let uniform_template = PrometheusAetherUniforms {
            dimensions_frames: [width, height, 0, 11],
            camera_origin_exposure: [cam_origin[0], cam_origin[1], cam_origin[2], exposure],
            camera_right_tan_half_fov: [
                cam_right[0],
                cam_right[1],
                cam_right[2],
                (0.5 * fov_y_radians).tan(),
            ],
            camera_up_aspect: [
                cam_up[0],
                cam_up[1],
                cam_up[2],
                width as f32 / height as f32,
            ],
            camera_forward_ground: [
                cam_forward[0],
                cam_forward[1],
                cam_forward[2],
                config.ground_albedo,
            ],
            sun_direction_intensity: [light_dir[0], light_dir[1], light_dir[2], sun_intensity],
            planet_radii_path: [
                config.bottom_radius_m,
                config.top_radius_m,
                config.max_aerial_distance_m,
                config.ozone_du,
            ],
            mie_turbidity_scales: [
                config.mie_g,
                config.turbidity,
                config.rayleigh_scale_height_m,
                config.mie_scale_height_m,
            ],
            lut_dimensions0: [
                dims.transmittance_mu,
                dims.transmittance_height,
                dims.scattering_height,
                dims.scattering_nu,
            ],
            lut_dimensions1: [
                dims.aerial_distance,
                dims.aerial_mu_view,
                dims.aerial_height,
                0,
            ],
        };
        let uniform_buffer = device
            .tracked_updatable_uniform("hybrid-pt-aether-uniforms", &uniform_template)?;

        let bind_group_layout = device.bind_group_layout(
            "hybrid-pt-aether-post-bgl",
            &[
                storage_buffer_entry(0),
                sampled_texture_entry(1, wgpu::TextureViewDimension::D2),
                sampled_texture_entry(2, wgpu::TextureViewDimension::D2),
                sampled_texture_entry(3, wgpu::TextureViewDimension::D3),
                sampled_texture_entry(4, wgpu::TextureViewDimension::D3),
                uniform_entry(5),
                storage_texture_entry(6),
                sampled_texture_entry(7, wgpu::TextureViewDimension::D2),
            ],
        );
        let bind_group = binding::group!(device, "hybrid-pt-aether-post-bg", &bind_group_layout;
            buffer 0 => accum_buffer,
            texture 1 => &depth_copy_view,
            texture 2 => &transmittance_view,
            texture 3 => &scattering_view,
            texture 4 => &aerial_view,
            buffer 5 => uniform_buffer,
            texture 6 => output_view,
            texture 7 => &visibility_copy_view,
        );
        let shader = device.registered_shader(
            "hybrid-pt-aether-post", &crate::shader_sources::prometheus_aerial(),
        );
        let pipeline_layout = device.layout_for("hybrid-pt-aether-post-layout", &bind_group_layout);
        let pipeline = crate::core::shader_registry::try_create_compute_pipeline_for_entry(
            device,
            "hybrid-pt-aether-post-pipeline",
            Some(&pipeline_layout),
            &shader,
            "main",
        )
        .map_err(format_error!(block error => RenderError::Render;
            "PROMETHEUS AETHER post pipeline validation failed: {error}"
        ))?;

        let gpu_bytes = luts.transmittance.byte_size()
            + luts.multiple_scattering.byte_size()
            + luts.aerial_perspective.byte_size()
            + u64::from(width) * u64::from(height) * 8
            + uniform_buffer.size();
        Ok(Self {
            pipeline,
            bind_group,
            uniform_buffer,
            uniform_template,
            depth_copy_texture,
            visibility_copy_texture,
            _transmittance_texture: transmittance_texture,
            _scattering_texture: scattering_texture,
            _aerial_texture: aerial_texture,
            width,
            height,
            gpu_bytes,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.gpu_bytes
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        authoritative_depth: &wgpu::Texture,
        authoritative_visibility: &wgpu::Texture,
        frames: u32,
    ) {
        use crate::core::gpu_types::{descriptor, extent_2d};
        let mut uniforms = self.uniform_template;
        uniforms.dimensions_frames[2] = frames;
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        encoder.copy_texture_to_texture(
            authoritative_depth.as_image_copy(),
            self.depth_copy_texture.as_image_copy(),
            extent_2d(self.width, self.height),
        );
        encoder.copy_texture_to_texture(
            authoritative_visibility.as_image_copy(),
            self.visibility_copy_texture.as_image_copy(),
            extent_2d(self.width, self.height),
        );
        let mut pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("hybrid-pt-aether-post-pass"));
        crate::core::shader_registry::record_shader_use("hybrid-pt-aether-post");
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }
}

fn validate_luts(luts: &AtmosphereLuts) -> Result<(), RenderError> {
    reject_if!(luts.metadata.storage_format != "rgba16float"
        || luts.metadata.scattering_lut_semantics != ACCUMULATED_SCATTERING_LUT_SEMANTICS =>
        RenderError::render("PROMETHEUS AETHER requires rgba16float accumulated-scattering LUTs"));
    let [transmittance, _, scattering, aerial] = luts.metadata.dimensions.expected_lut_shapes()
        .or_render_error("AETHER scattering depth overflow")?;
    reject_if! {
        luts.transmittance.dimensions != transmittance
            || luts.multiple_scattering.dimensions != scattering
            || luts.aerial_perspective.dimensions != aerial =>
                RenderError::render("PROMETHEUS AETHER LUT dimensions do not match metadata"),
    }
    Ok(())
}

fn upload_lut(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &'static str,
    (data, dimension, view_dimension): LutUpload<'_>,
) -> Result<(TrackedTexture, wgpu::TextureView), RenderError> {
    let [width, height, depth] = data.dimensions;
    let expected = u64::from(width) * u64::from(height) * u64::from(depth) * 8;
    let bytes = tracked_lut_upload_bytes(data, "hybrid-pt-aether.lut-upload-staging")?;
    reject_if! {
        width == 0 || height == 0 || depth == 0 || bytes.as_slice().len() as u64 != expected =>
            RenderError::Render(format!("{label} has an invalid RGBA16F payload")),
    }
    bytes.upload(device, queue, label, data.dimensions, dimension, view_dimension)
}

fn storage_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    gpu_layout::read_only_storage(binding, wgpu::ShaderStages::COMPUTE)
}

fn sampled_texture_entry(
    binding: u32,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    gpu_layout::sampled_texture(
        binding, wgpu::ShaderStages::COMPUTE, view_dimension, gpu_layout::UNFILTERABLE_FLOAT,
    )
}

fn storage_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    gpu_layout::compute::write_only_texture_2d(binding, wgpu::TextureFormat::Rgba16Float)
}
