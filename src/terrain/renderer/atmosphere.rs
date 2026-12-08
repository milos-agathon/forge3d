use super::*;
use crate::core::atmosphere::AETHER_RADIOMETRIC_SCALE_MAX;
use crate::core::resource_tracker::{
    tracked_create_buffer_init, tracked_create_texture, TrackedTexture,
};
use crate::formats::hdr::HdrImage;
use crate::terrain::hosek_sky::hosek_rgb_sky;
use std::sync::Arc;

pub(super) mod luts;

/// Sky model id of the project HDRI background (`SkySettings(model="hdri")`).
pub(crate) const SKY_MODEL_HDRI: u32 = 4;

/// The environment an HDRI sky draws: the decoded HDR the IBL was built from
/// and the IBL's rotation about the environment's vertical axis.
#[derive(Clone, Copy)]
pub(crate) struct SkyEnvironment<'a> {
    pub(crate) image: &'a Arc<HdrImage>,
    pub(crate) rotation_rad: f32,
}

impl<'a> SkyEnvironment<'a> {
    pub(crate) fn from_ibl(ibl: &'a crate::lighting::ibl_wrapper::IBL) -> Option<Self> {
        ibl.hdr_image().map(|image| Self {
            image,
            rotation_rad: ibl.rotation_rad(),
        })
    }
}

/// Terrain geometry frame -> environment frame (+X east, +Y up, +Z south).
///
/// Row-major 3x3, the composition the terrain shader applies before every IBL
/// lookup: `terrain_to_env` (a Y/Z swap, or identity for `mesh:yup` and the
/// ORBIS globe frame) followed by `rotate_y` by the IBL rotation. Using the
/// same transform keeps the visible HDRI aligned with the light it casts.
pub(crate) fn hdri_world_to_env_rows(identity_frame: bool, rotation_rad: f32) -> [[f32; 4]; 3] {
    let to_env = if identity_frame {
        glam::Mat3::IDENTITY
    } else {
        glam::Mat3::from_cols(glam::Vec3::X, glam::Vec3::Z, glam::Vec3::Y)
    };
    let (sin_theta, cos_theta) = rotation_rad.sin_cos();
    // rotate_y(v) = (x cos + z sin, y, -x sin + z cos), as rows.
    let rotate = glam::Mat3::from_cols(
        glam::Vec3::new(cos_theta, 0.0, -sin_theta),
        glam::Vec3::Y,
        glam::Vec3::new(sin_theta, 0.0, cos_theta),
    );
    let combined = rotate * to_env;
    let row = |index: usize| {
        let r = combined.row(index);
        [r.x, r.y, r.z, 0.0]
    };
    [row(0), row(1), row(2)]
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HdriSkyUniforms {
    world_to_env_rows: [[f32; 4]; 3],
}

/// One uploaded equirect environment for the HDRI sky.
struct HdriSkyTexture {
    /// Identity of the decoded image: its address, pinned alive by `_image`
    /// so it cannot be reused while this entry exists, and its size.
    key: (usize, u32, u32),
    _image: Arc<HdrImage>,
    _texture: TrackedTexture,
    view: wgpu::TextureView,
}

/// Pipeline and texture of the HDRI sky, built on first use so scenes that
/// never draw an HDRI background pay nothing.
pub(crate) struct HdriSkyState {
    bind_group_layout2: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    texture: Option<HdriSkyTexture>,
}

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
    let sky_bind_group_layout0 =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain.sky.bgl0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

    let sky_bind_group_layout1 =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain.sky.bgl1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

    let sky_shader = crate::core::shader_registry::create_labeled_shader_module(
        device,
        "terrain.sky.shader",
        &crate::shader_sources::sky_module(),
    );

    let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("terrain.sky.pipeline_layout"),
        bind_group_layouts: &[&sky_bind_group_layout0, &sky_bind_group_layout1],
        push_constant_ranges: &[],
    });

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

    let aether_sky_bind_group_layout2 =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain.aether.sky.bgl2"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
    let aether_source = crate::shader_sources::aether_sky();
    let aether_shader = crate::core::shader_registry::create_labeled_shader_module(
        device,
        "terrain.aether.sky.shader",
        &aether_source,
    );
    let aether_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("terrain.aether.sky.pipeline_layout"),
        bind_group_layouts: &[
            &sky_bind_group_layout0,
            &sky_bind_group_layout1,
            &aether_sky_bind_group_layout2,
        ],
        push_constant_ranges: &[],
    });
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

    let sky_fallback_texture = tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some("terrain.sky.fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    )?;
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &sky_fallback_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[26, 26, 38, 255],
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let sky_fallback_view =
        sky_fallback_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let scattering_fallback_texture = tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some("terrain.aether.scattering.fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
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
    fn create_hdri_sky_state(&self) -> Result<HdriSkyState> {
        let device = self.device.as_ref();
        let bind_group_layout2 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain.sky.hdri.bgl2"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "terrain.sky.hdri.shader",
            &crate::shader_sources::sky_hdri(),
        );
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain.sky.hdri.pipeline_layout"),
            bind_group_layouts: &[
                &self.sky_bind_group_layout0,
                &self.sky_bind_group_layout1,
                &bind_group_layout2,
            ],
            push_constant_ranges: &[],
        });
        let pipeline = crate::core::shader_registry::try_create_compute_pipeline_scoped(
            device,
            &wgpu::ComputePipelineDescriptor {
                label: Some("terrain.sky.hdri.pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: "cs_render_hdri_sky",
            },
        )
        .map_err(|message| anyhow!("terrain.sky.hdri.pipeline: {message}"))?;
        // Longitude wraps; latitude clamps at the poles (ibl_equirect.wgsl).
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain.sky.hdri.sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Ok(HdriSkyState {
            bind_group_layout2,
            pipeline,
            sampler,
            texture: None,
        })
    }

    /// Upload `image` as the HDRI sky texture unless it is already resident.
    fn ensure_hdri_sky_texture(
        &self,
        state: &mut HdriSkyState,
        image: &Arc<HdrImage>,
    ) -> Result<()> {
        let key = (Arc::as_ptr(image) as usize, image.width, image.height);
        if state.texture.as_ref().is_some_and(|entry| entry.key == key) {
            return Ok(());
        }
        let max = self.device.limits().max_texture_dimension_2d;
        if image.width == 0 || image.height == 0 || image.width > max || image.height > max {
            return Err(anyhow!(
                "the HDRI sky environment is {}x{}; it must be non-empty and at most {max}x{max}",
                image.width,
                image.height
            ));
        }
        let pixel_count = image.pixel_count();
        if image.data.len() != pixel_count * 3 {
            return Err(anyhow!(
                "the HDRI sky environment holds {} floats, expected {} (RGB)",
                image.data.len(),
                pixel_count * 3
            ));
        }
        if !image
            .data
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err(anyhow!(
                "the HDRI sky environment contains negative or non-finite radiance"
            ));
        }
        // RGBA16F rows padded to wgpu's copy alignment: half floats keep the
        // radiance range and stay filterable on every adapter.
        let width = image.width as usize;
        let unpadded = width * 8;
        let padded = unpadded.div_ceil(256) * 256;
        let mut bytes = vec![0u8; padded * image.height as usize];
        let one = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        for (y, row) in image.data.chunks_exact(width * 3).enumerate() {
            for (x, rgb) in row.chunks_exact(3).enumerate() {
                let target = y * padded + x * 8;
                for (channel, value) in rgb.iter().enumerate() {
                    let encoded = half::f16::from_f32(*value).to_bits().to_le_bytes();
                    bytes[target + channel * 2..target + channel * 2 + 2].copy_from_slice(&encoded);
                }
                bytes[target + 6..target + 8].copy_from_slice(&one);
            }
        }
        let extent = wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        };
        let texture = tracked_create_texture(
            &self.device,
            &wgpu::TextureDescriptor {
                label: Some("terrain.sky.hdri.environment"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )?;
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(u32::try_from(padded)?),
                rows_per_image: Some(image.height),
            },
            extent,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // Replacing the entry frees the previous environment's texture.
        state.texture = Some(HdriSkyTexture {
            key,
            _image: Arc::clone(image),
            _texture: texture,
            view,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain) fn render_sky_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        environment: Option<SkyEnvironment<'_>>,
        camera_mode: &str,
        view_matrix: glam::Mat4,
        proj_matrix: glam::Mat4,
        eye: glam::Vec3,
        width: u32,
        height: u32,
    ) -> Result<Option<RenderedSky>> {
        if !decoded.sky.enabled || width == 0 || height == 0 {
            return Ok(None);
        }
        let hdri_environment = if decoded.sky.model == SKY_MODEL_HDRI {
            Some(environment.ok_or_else(|| {
                anyhow!(
                    "sky model 'hdri' draws the scene's environment map, but this frame's IBL was \
                     not built from an HDR image; build it with IBL.from_hdr(path)"
                )
            })?)
        } else {
            None
        };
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
        let sky_params = tracked_create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.sky.params"),
                contents: bytemuck::bytes_of(&sky_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;
        let mut directional_uniforms = sky_uniforms;
        directional_uniforms.model_pad[1] = 1;
        let directional_params = tracked_create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.sky.directional.params"),
                contents: bytemuck::bytes_of(&directional_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;

        let sky_camera_uniforms = TerrainSkyCameraUniforms {
            view: view_matrix.to_cols_array_2d(),
            proj: proj_matrix.to_cols_array_2d(),
            inv_view: view_matrix.inverse().to_cols_array_2d(),
            inv_proj: proj_matrix.inverse().to_cols_array_2d(),
            eye_position: eye.to_array(),
            _pad0: 0.0,
        };
        let sky_camera = tracked_create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.sky.camera"),
                contents: bytemuck::bytes_of(&sky_camera_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;

        let sky_texture = tracked_create_texture(
            &self.device,
            &wgpu::TextureDescriptor {
                label: Some("terrain.sky.output"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )?;
        let sky_view = sky_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let directional_texture = tracked_create_texture(
            &self.device,
            &wgpu::TextureDescriptor {
                label: Some("terrain.sky.directional.output"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )?;
        let directional_view =
            directional_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let sky_bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain.sky.bg0"),
            layout: &self.sky_bind_group_layout0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sky_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sky_view),
                },
            ],
        });
        let sky_bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain.sky.bg1"),
            layout: &self.sky_bind_group_layout1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_camera.as_entire_binding(),
            }],
        });
        let directional_bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain.sky.directional.bg0"),
            layout: &self.sky_bind_group_layout0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: directional_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&directional_view),
                },
            ],
        });

        let gx = (width + 7) / 8;
        let gy = (height + 7) / 8;
        let mut material_scattering_view = None;
        if let Some(environment) = hdri_environment {
            let mut guard = self
                .sky_hdri
                .lock()
                .map_err(|_| anyhow!("HDRI sky state mutex poisoned"))?;
            if guard.is_none() {
                *guard = Some(self.create_hdri_sky_state()?);
            }
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("HDRI sky state was not created"))?;
            self.ensure_hdri_sky_texture(state, environment.image)?;
            let identity_frame = crate::terrain::is_yup_camera_mode(camera_mode)
                || self.orbis_render_frame_latitude().is_some();
            let hdri_uniforms = HdriSkyUniforms {
                world_to_env_rows: hdri_world_to_env_rows(identity_frame, environment.rotation_rad),
            };
            let hdri_buffer = tracked_create_buffer_init(
                &self.device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("terrain.sky.hdri.uniforms"),
                    contents: bytemuck::bytes_of(&hdri_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            )?;
            let texture_view = &state
                .texture
                .as_ref()
                .ok_or_else(|| anyhow!("HDRI sky texture was not uploaded"))?
                .view;
            let hdri_bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain.sky.hdri.bg2"),
                layout: &state.bind_group_layout2,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&state.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hdri_buffer.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain.sky.hdri.compute"),
                timestamp_writes: None,
            });
            crate::core::shader_registry::record_shader_use("terrain.sky.hdri.shader");
            cpass.set_pipeline(&state.pipeline);
            cpass.set_bind_group(0, &sky_bg0, &[]);
            cpass.set_bind_group(1, &sky_bg1, &[]);
            cpass.set_bind_group(2, &hdri_bg2, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
            cpass.set_bind_group(0, &directional_bg0, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
        } else if decoded.sky.model == 3 {
            let lut_handle = decoded.sky.lut_handle.as_ref().ok_or_else(|| {
                anyhow!(
                    "AETHER TerrainRenderer has no typed LUT handle; refusing to render with an implicit or legacy atmosphere"
                )
            })?;
            let config = lut_handle.config();
            let mut cache = self
                .atmosphere_lut_cache
                .lock()
                .map_err(|_| anyhow!("AETHER LUT cache mutex poisoned"))?;
            let key = lut_handle.deterministic_sha256();
            let cache_index = match cache
                .iter()
                .position(|entry| entry.deterministic_sha256 == key)
            {
                Some(index) => index,
                None => {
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
                }
            };
            let gpu_luts = &cache[cache_index];
            material_scattering_view = Some(gpu_luts.scattering_view());
            let dimensions = gpu_luts.dimensions;
            let atmosphere_uniforms = AtmosphereScatteringUniforms {
                planet_radii_path: [
                    config.bottom_radius_m,
                    config.top_radius_m,
                    config.max_aerial_distance_m,
                    config.ozone_du,
                ],
                mie_ground_scales: [
                    config.mie_g,
                    config.ground_albedo,
                    config.rayleigh_scale_height_m,
                    config.mie_scale_height_m,
                ],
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
                lut_dimensions0: [
                    dimensions.transmittance_mu,
                    dimensions.transmittance_height,
                    dimensions.scattering_mu_view,
                    dimensions.scattering_mu_sun,
                ],
                lut_dimensions1: [
                    dimensions.scattering_height,
                    dimensions.scattering_nu,
                    dimensions.aerial_distance,
                    dimensions.aerial_mu_view,
                ],
            };
            let atmosphere_buffer = tracked_create_buffer_init(
                &self.device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("terrain.aether.sky.uniforms"),
                    contents: bytemuck::bytes_of(&atmosphere_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            )?;
            let aether_bg2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain.aether.sky.bg2"),
                layout: &self.aether_sky_bind_group_layout2,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: atmosphere_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gpu_luts.transmittance_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gpu_luts.scattering_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&gpu_luts.aerial_view),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain.aether.sky.compute"),
                timestamp_writes: None,
            });
            crate::core::shader_registry::record_shader_use("terrain.aether.sky.shader");
            cpass.set_pipeline(&self.aether_sky_pipeline);
            cpass.set_bind_group(0, &sky_bg0, &[]);
            cpass.set_bind_group(1, &sky_bg1, &[]);
            cpass.set_bind_group(2, &aether_bg2, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
            cpass.set_bind_group(0, &directional_bg0, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
        } else {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain.sky.compute"),
                timestamp_writes: None,
            });
            crate::core::shader_registry::record_shader_use("terrain.sky.shader");
            cpass.set_pipeline(&self.sky_pipeline);
            cpass.set_bind_group(0, &sky_bg0, &[]);
            cpass.set_bind_group(1, &sky_bg1, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
            cpass.set_bind_group(0, &directional_bg0, &[]);
            cpass.dispatch_workgroups(gx, gy, 1);
        }

        Ok(Some(RenderedSky {
            texture: sky_texture,
            view: sky_view,
            directional_texture,
            scattering_view: material_scattering_view,
            // AETHER and the HDRI both carry linear radiance; the background
            // blit applies the tonemap and sRGB encode exactly once.
            linear_hdr: decoded.sky.model == 3 || hdri_environment.is_some(),
        }))
    }
}

#[cfg(test)]
mod hdri_frame_tests {
    use super::hdri_world_to_env_rows;
    use glam::Vec3;

    /// Independent transcription of the terrain shader's IBL lookup frame.
    fn shader_lookup(v: Vec3, identity_frame: bool, rotation: f32) -> Vec3 {
        let env = if identity_frame {
            v
        } else {
            Vec3::new(v.x, v.z, v.y)
        };
        let (s, c) = rotation.sin_cos();
        Vec3::new(env.x * c + env.z * s, env.y, -env.x * s + env.z * c)
    }

    fn apply(rows: [[f32; 4]; 3], v: Vec3) -> Vec3 {
        let dot = |r: [f32; 4]| r[0] * v.x + r[1] * v.y + r[2] * v.z;
        Vec3::new(dot(rows[0]), dot(rows[1]), dot(rows[2]))
    }

    #[test]
    fn hdri_rows_match_the_terrain_ibl_lookup() {
        let samples = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.3, -0.8, 0.52).normalize(),
            Vec3::new(-0.6, 0.1, -0.79).normalize(),
        ];
        for identity_frame in [false, true] {
            for rotation in [0.0f32, 0.5, 1.7, -2.4, std::f32::consts::PI] {
                let rows = hdri_world_to_env_rows(identity_frame, rotation);
                for v in samples {
                    let expected = shader_lookup(v, identity_frame, rotation);
                    let got = apply(rows, v);
                    assert!(
                        (got - expected).length() < 1e-5,
                        "{v:?} {rotation}: {got:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn zup_terrain_up_is_the_environment_zenith() {
        // Z-up geometry: +Z (up) must sample the equirect's first row (env +Y).
        let rows = hdri_world_to_env_rows(false, 0.0);
        let zenith = apply(rows, Vec3::Z);
        assert!((zenith - Vec3::Y).length() < 1e-6, "{zenith:?}");
        // +Y in the mesh frame is south: the environment's +Z.
        let south = apply(rows, Vec3::Y);
        assert!((south - Vec3::Z).length() < 1e-6, "{south:?}");
    }
}
