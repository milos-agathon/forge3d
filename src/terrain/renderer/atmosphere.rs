use crate::core::{error::OrError as _, gpu_types::DeviceSetup as _};
use super::*;
use crate::core::atmosphere::AETHER_RADIOMETRIC_SCALE_MAX;
use crate::core::resource_tracker::{tracked_create_texture, tracked_sampled_texel, TrackedTexture};
use crate::terrain::hosek_sky::hosek_rgb_sky;

pub(super) mod luts;

use luts::{AtmosphereGpuLuts, AETHER_LUT_CACHE_CAPACITY};

pub(super) struct AtmosphereInitResources {
    pub(super) sky_bind_group_layout0: wgpu::BindGroupLayout,
    pub(super) sky_bind_group_layout1: wgpu::BindGroupLayout,
    pub(super) sky_pipeline: wgpu::ComputePipeline,
    pub(super) aether_sky_bind_group_layout2: wgpu::BindGroupLayout,
    pub(super) aether_sky_pipeline: wgpu::ComputePipeline,
    pub(super) atmosphere_lut_cache: Mutex<Vec<AtmosphereGpuLuts>>,
    pub(super) sky_fallback_texture: TrackedTexture,
    pub(super) sky_fallback_view: wgpu::TextureView,
    pub(super) scattering_fallback_texture: TrackedTexture,
    pub(super) scattering_fallback_view: wgpu::TextureView,
}

pub(crate) struct RenderedSky {
    pub(crate) texture: TrackedTexture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) directional_texture: TrackedTexture,
    pub(crate) scattering_view: Option<wgpu::TextureView>,
    /// True only for AETHER. Legacy analytic skies retain their historical
    /// display-referred resolve even though they share the rgba16float target.
    pub(crate) linear_hdr: bool,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainSkyUniforms {
    sun_direction_turbidity: [f32; 4],
    ground_albedo_sun_size_sun_intensity_exposure: [f32; 4],
    model_pad: [u32; 4],
    hosek_coeffs_a_d: [[f32; 4]; 3],
    hosek_coeffs_e_h: [[f32; 4]; 3],
    hosek_coeff_i: [f32; 4],
    hosek_radiance: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainSkyCameraUniforms {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    inv_view: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    eye_position: [f32; 3],
    _pad0: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AtmosphereScatteringUniforms {
    planet_radii_path: [f32; 4],
    mie_ground_scales: [f32; 4],
    sun_direction_intensity: [f32; 4],
    camera_exposure_density_model: [f32; 4],
    lut_dimensions0: [u32; 4],
    lut_dimensions1: [u32; 4],
}

pub(super) fn create_atmosphere_init_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<AtmosphereInitResources> {
    use crate::core::gpu_types::{extent_2d, layout};
    let sky_bind_group_layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("terrain.sky.bgl0"),
        entries: &[
            layout::compute::uniform(0),
            layout::layout_entry(
                1,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            ),
        ],
    });

    let sky_bind_group_layout1 =
        device.bind_group_layout("terrain.sky.bgl1", &[layout::compute::uniform(0)]);

    let sky_shader = device.registered_shader(
        "terrain.sky.shader", &crate::shader_sources::sky_module(),
    );

    let sky_pipeline_layout = device.pipeline_layout(
        "terrain.sky.pipeline_layout", &[&sky_bind_group_layout0, &sky_bind_group_layout1],
    );

    let sky_pipeline = crate::core::shader_registry::try_create_compute_pipeline_scoped(
        device,
        &wgpu::ComputePipelineDescriptor {
            label: Some("terrain.sky.pipeline"),
            layout: Some(&sky_pipeline_layout),
            module: &sky_shader,
            entry_point: "cs_render_sky",
        },
    )
    .map_err(|message| anyhow!("terrain.sky.pipeline: {message}"))?;

    let aether_sky_bind_group_layout2 = device.bind_group_layout(
        "terrain.aether.sky.bgl2",
        &repeat_calls! { array
            before [
                layout::compute::uniform(0),
                layout::compute::unfilterable_texture_2d(1)
            ];
            using [function layout::sampled_texture;
                after (
                    wgpu::ShaderStages::COMPUTE, wgpu::TextureViewDimension::D3,
                    layout::UNFILTERABLE_FLOAT,
                )
            ];
            (2),
            (3),
        },
    );
    let aether_source = crate::shader_sources::aether_sky();
    let aether_shader = device.registered_shader("terrain.aether.sky.shader", &aether_source);
    let aether_pipeline_layout = device.pipeline_layout("terrain.aether.sky.pipeline_layout", &[
        &sky_bind_group_layout0,
        &sky_bind_group_layout1,
        &aether_sky_bind_group_layout2,
    ]);
    let aether_sky_pipeline = crate::core::shader_registry::try_create_compute_pipeline_scoped(
        device,
        &wgpu::ComputePipelineDescriptor {
            label: Some("terrain.aether.sky.pipeline"),
            layout: Some(&aether_pipeline_layout),
            module: &aether_shader,
            entry_point: "cs_render_aether_sky",
        },
    )
    .map_err(|error| anyhow!("AETHER sky pipeline validation failed: {error}"))?;

    let sky_fallback_texture = tracked_sampled_texel(
        device,
        queue,
        "terrain.sky.fallback",
        wgpu::TextureFormat::Rgba8Unorm,
        &[26, 26, 38, 255],
    )?;
    let sky_fallback_view =
        sky_fallback_texture.default_view();
    let scattering_fallback_texture = device.tracked_sampled_texture(
        "terrain.aether.scattering.fallback",
        (extent_2d(1, 1), wgpu::TextureDimension::D3), wgpu::TextureFormat::Rgba16Float,
    )?;
    let scattering_fallback_view =
        scattering_fallback_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("terrain.aether.scattering.fallback-view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

    Ok(AtmosphereInitResources {
        sky_bind_group_layout0,
        sky_bind_group_layout1,
        sky_pipeline,
        aether_sky_bind_group_layout2,
        aether_sky_pipeline,
        atmosphere_lut_cache: Mutex::new(Vec::new()),
        sky_fallback_texture,
        sky_fallback_view,
        scattering_fallback_texture,
        scattering_fallback_view,
    })
}

impl TerrainScene {
    pub(in crate::terrain) fn render_sky_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        view_matrix: glam::Mat4,
        proj_matrix: glam::Mat4,
        eye: glam::Vec3,
        width: u32,
        height: u32,
    ) -> Result<Option<RenderedSky>> {
        use crate::core::gpu_types::{binding, descriptor, extent_2d, texture_usage};
        return_if!(!decoded.sky.enabled || width == 0 || height == 0 => Ok(None));
        let aether_sun_intensity = decoded
            .sky
            .sun_intensity
            .clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX);
        let aether_exposure = decoded
            .sky
            .sky_exposure
            .clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX);
        let sky_sun_y = decoded.light.direction[2].clamp(0.0, 1.0);
        let solar_elevation = sky_sun_y.asin().clamp(0.0, std::f32::consts::FRAC_PI_2);
        let hosek = hosek_rgb_sky(
            decoded.sky.turbidity.clamp(1.0, 10.0),
            decoded.sky.ground_albedo.clamp(0.0, 1.0),
            solar_elevation,
        );
        let sky_uniforms = TerrainSkyUniforms {
            // sky.wgsl is authored in a Y-up frame while terrain lighting is Z-up.
            // Swizzle the decoded terrain light so the sky disk still tracks the
            // terrain sun direction on screen.
            sun_direction_turbidity: [
                decoded.light.direction[0],
                decoded.light.direction[2],
                decoded.light.direction[1],
                decoded.sky.turbidity.clamp(1.0, 10.0),
            ],
            ground_albedo_sun_size_sun_intensity_exposure: [
                decoded.sky.ground_albedo.clamp(0.0, 1.0),
                decoded.sky.sun_size.max(0.0),
                aether_sun_intensity,
                aether_exposure,
            ],
            model_pad: [decoded.sky.model, 0, 0, 0],
            hosek_coeffs_a_d: hosek.uniform_a_d(),
            hosek_coeffs_e_h: hosek.uniform_e_h(),
            hosek_coeff_i: hosek.uniform_i(),
            hosek_radiance: hosek.uniform_radiance(),
        };
        let sky_params = self.device.tracked_uniform("terrain.sky.params", &sky_uniforms)?;
        let mut directional_uniforms = sky_uniforms;
        directional_uniforms.model_pad[1] = 1;
        let directional_params = self.device
            .tracked_uniform("terrain.sky.directional.params", &directional_uniforms)?;

        let sky_camera_uniforms = TerrainSkyCameraUniforms {
            view: view_matrix.to_cols_array_2d(),
            proj: proj_matrix.to_cols_array_2d(),
            inv_view: view_matrix.inverse().to_cols_array_2d(),
            inv_proj: proj_matrix.inverse().to_cols_array_2d(),
            eye_position: eye.to_array(),
            _pad0: 0.0,
        };
        let sky_camera = self.device.tracked_uniform("terrain.sky.camera", &sky_camera_uniforms)?;

        let sky_texture = tracked_create_texture(
            &self.device,
            &wgpu::TextureDescriptor {
                label: Some("terrain.sky.output"),
                size: extent_2d(width, height),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: texture_usage::SAMPLED_STORAGE_READBACK,
                view_formats: &[],
            },
        )?;
        let sky_view = sky_texture.default_view();
        let directional_texture = self.device.tracked_storage_readback(
            "terrain.sky.directional.output", [width, height], wgpu::TextureFormat::Rgba16Float,
        )?;
        let directional_view =
            directional_texture.default_view();

        let sky_bg0 = binding::group!(self.device, "terrain.sky.bg0", &self.sky_bind_group_layout0;
            buffer 0 => sky_params, texture 1 => &sky_view,
        );
        let sky_bg1 = self.device.bind_buffers(
            "terrain.sky.bg1", &self.sky_bind_group_layout1,
            [(0, &sky_camera)],
        );
        let directional_bg0 = binding::group!(
            self.device, "terrain.sky.directional.bg0", &self.sky_bind_group_layout0;
            buffer 0 => directional_params, texture 1 => &directional_view,
        );

        let gx = (width + 7) / 8;
        let gy = (height + 7) / 8;
        let mut material_scattering_view = None;
        if decoded.sky.model == 3 {
            let lut_handle = decoded.sky.lut_handle.as_ref().ok_or_else(|| {
                anyhow!(
                    "AETHER TerrainRenderer has no typed LUT handle; refusing to render with an implicit or legacy atmosphere"
                )
            })?;
            let config = lut_handle.config();
            let mut cache = self.atmosphere_lut_cache.lock()
                .or_failure("AETHER LUT cache mutex poisoned")?;
            let key = lut_handle.deterministic_sha256();
            let cache_index = value_or!(
                cache
                    .iter()
                    .position(|entry| entry.deterministic_sha256 == key),
                index => {
                    if cache.len() >= AETHER_LUT_CACHE_CAPACITY {
                        return Err(anyhow!(
                            "AETHER LUT cache capacity ({AETHER_LUT_CACHE_CAPACITY}) exhausted; refusing an untracked fallback"
                        ));
                    }
                    let uploaded = AtmosphereGpuLuts::upload(
                        self.device.as_ref(),
                        self.queue.as_ref(),
                        lut_handle,
                    )?;
                    log::debug!(
                        "uploaded {} bytes of tracked AETHER LUT textures for {} payload {}",
                        uploaded.byte_size(),
                        if lut_handle.luts().metadata.precomputed {
                            "shipped"
                        } else {
                            "custom-baked"
                        },
                        lut_handle.deterministic_sha256_hex(),
                    );
                    cache.push(uploaded);
                    cache.len() - 1
                },
            );
            let gpu_luts = &cache[cache_index];
            material_scattering_view = Some(gpu_luts.scattering_view());
            let dimensions = gpu_luts.dimensions;
            let atmosphere_uniforms = AtmosphereScatteringUniforms {
                planet_radii_path: field_values!(config;
                    bottom_radius_m, top_radius_m, max_aerial_distance_m, ozone_du,
                ),
                mie_ground_scales: field_values!(config;
                    mie_g, ground_albedo, rayleigh_scale_height_m, mie_scale_height_m,
                ),
                sun_direction_intensity: [
                    decoded.light.direction[0],
                    decoded.light.direction[2],
                    decoded.light.direction[1],
                    aether_sun_intensity,
                ],
                // Terrain world space is Z-up; the sky module's radiometric
                // lookup is authored Y-up, hence eye.z supplies altitude.
                camera_exposure_density_model: [
                    eye.z.max(0.0),
                    aether_exposure,
                    decoded.sky.aerial_density,
                    3.0,
                ],
                lut_dimensions0: field_values!(dimensions;
                    transmittance_mu, transmittance_height, scattering_mu_view, scattering_mu_sun,
                ),
                lut_dimensions1: field_values!(dimensions;
                    scattering_height, scattering_nu, aerial_distance, aerial_mu_view,
                ),
            };
            let atmosphere_buffer = self.device
                .tracked_uniform("terrain.aether.sky.uniforms", &atmosphere_uniforms)?;
            let aether_bg2 = binding::group!(
                self.device, "terrain.aether.sky.bg2", &self.aether_sky_bind_group_layout2;
                buffer 0 => atmosphere_buffer,
                texture 1 => &gpu_luts.transmittance_view,
                texture 2 => &gpu_luts.scattering_view,
                texture 3 => &gpu_luts.aerial_view,
            );
            let mut cpass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.aether.sky.compute"));
            crate::core::shader_registry::record_shader_use("terrain.aether.sky.shader");
            cpass.set_pipeline(&self.aether_sky_pipeline);
            bind_groups!(cpass; 0 => &sky_bg0, 1 => &sky_bg1, 2 => &aether_bg2);
            cpass.dispatch_workgroups(gx, gy, 1);
            cpass.set_bind_group(0, &directional_bg0, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
        } else {
            let mut cpass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.sky.compute"));
            crate::core::shader_registry::record_shader_use("terrain.sky.shader");
            cpass.set_pipeline(&self.sky_pipeline);
            bind_groups!(cpass; 0 => &sky_bg0, 1 => &sky_bg1);
            cpass.dispatch_workgroups(gx, gy, 1);
            cpass.set_bind_group(0, &directional_bg0, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
        }

        Ok(Some(RenderedSky {
            texture: sky_texture,
            view: sky_view,
            directional_texture,
            scattering_view: material_scattering_view,
            linear_hdr: decoded.sky.model == 3,
        }))
    }
}
