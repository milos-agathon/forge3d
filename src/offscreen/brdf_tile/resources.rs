use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use crate::core::resource_tracker::{
    tracked_create_buffer_from_bytes, tracked_uniform_buffer, StorageBufferUsage, TrackedBuffer,
    TrackedTexture,
};

use super::math::{create_look_at_matrix, create_perspective_matrix, identity_matrix};
use super::request::PreparedBrdfTileRequest;

mod render_pass;
mod timestamps;

pub(super) use render_pass::encode_render_pass;
pub(super) use timestamps::TimestampResources;

const CAMERA_POS: [f32; 3] = [0.0, 0.0, 2.0];
const LOOK_AT: [f32; 3] = [0.0, 0.0, 0.0];
const UP: [f32; 3] = [0.0, 1.0, 0.0];
const PARAMS_MIN_SIZE: usize = 256;

pub(super) struct RenderTargets {
    pub(super) render_target: TrackedTexture,
    render_view: wgpu::TextureView,
    _depth_texture: TrackedTexture,
    depth_view: wgpu::TextureView,
}

pub(super) struct MeshBuffers {
    vertex_buffer: TrackedBuffer,
    index_buffer: TrackedBuffer,
    num_indices: u32,
}

pub(super) struct UniformResources {
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) debug_buffer: TrackedBuffer,
}

impl RenderTargets {
    pub(super) fn new(device: &wgpu::Device, width: u32, height: u32) -> RenderResult<Self> {
        let render_target = device.tracked_readback_target(
            "offscreen.brdf_tile.render_target", [width, height], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let depth_texture = device.tracked_attachment(
            "offscreen.brdf_tile.depth", [width, height], wgpu::TextureFormat::Depth24Plus,
        )?;

        Ok(Self {
            render_view: render_target.default_view(),
            depth_view: depth_texture.default_view(),
            render_target,
            _depth_texture: depth_texture,
        })
    }
}

impl MeshBuffers {
    pub(super) fn new(
        device: &wgpu::Device,
        sphere_sectors: u32,
        sphere_stacks: u32,
    ) -> RenderResult<Self> {
        let (vertices, indices) =
            crate::offscreen::sphere::generate_uv_sphere(sphere_sectors, sphere_stacks, 1.0);

        let vertex_buffer = tracked_create_buffer_from_bytes(
            device,
            "offscreen.brdf_tile.vertex_buffer",
            bytemuck::cast_slice(&vertices),
            wgpu::BufferUsages::VERTEX,
        )?;
        let index_buffer = tracked_create_buffer_from_bytes(
            device,
            "offscreen.brdf_tile.index_buffer",
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
        )?;

        Ok(Self {
            vertex_buffer,
            index_buffer,
            num_indices: indices.len() as u32,
        })
    }
}

impl UniformResources {
    pub(super) fn new(
        device: &wgpu::Device,
        pipeline: &crate::offscreen::pipeline::BrdfTilePipeline,
        request: &PreparedBrdfTileRequest,
    ) -> RenderResult<Self> {
        repeat_calls! { bind [function tracked_uniform_buffer; before (device) then (?)];
            uniforms_buffer => (
                "offscreen.brdf_tile.uniforms",
                bytemuck::cast_slice(&[camera_uniforms(request.width, request.height)]),
            ),
            params_buffer => ("offscreen.brdf_tile.params", &padded_params_bytes(request)),
            shading_buffer => (
                "offscreen.brdf_tile.shading",
                bytemuck::cast_slice(&[shading_params(request)]),
            ),
            debug_push_buffer => (
                "offscreen.brdf_tile.debug_push",
                bytemuck::bytes_of(&debug_push(request)),
            ),
        };
        let debug_buffer = StorageBufferUsage::COPY_SRC.initialize(
            device,
            "offscreen.brdf_tile.debug_buffer",
            bytemuck::cast_slice(&[u32::MAX, 0, u32::MAX, 0]),
        )?;
        let bind_group = pipeline.create_bind_group(
            device,
            &uniforms_buffer,
            &params_buffer,
            &shading_buffer,
            &debug_buffer,
            &debug_push_buffer,
        );

        Ok(Self {
            bind_group,
            debug_buffer,
        })
    }
}

fn camera_uniforms(width: u32, height: u32) -> crate::offscreen::pipeline::Uniforms {
    let view_matrix = create_look_at_matrix(CAMERA_POS, LOOK_AT, UP);
    let aspect = width as f32 / height as f32;
    let projection_matrix = create_perspective_matrix(60.0_f32.to_radians(), aspect, 0.1, 100.0);

    crate::offscreen::pipeline::Uniforms {
        model_matrix: identity_matrix(),
        view_matrix,
        projection_matrix,
    }
}

fn padded_params_bytes(request: &PreparedBrdfTileRequest) -> Vec<u8> {
    let params = brdf_tile_params(request);
    let params_bytes = bytemuck::bytes_of(&params);
    let target_len = params_bytes.len().max(PARAMS_MIN_SIZE);
    let mut padded = vec![0u8; target_len];
    padded[..params_bytes.len()].copy_from_slice(params_bytes);
    padded
}

fn brdf_tile_params(
    request: &PreparedBrdfTileRequest,
) -> crate::offscreen::pipeline::BrdfTileParams {
    let f0 = compute_f0(request.base_color, request.metallic_override);

    record_fields! { crate::offscreen::pipeline::BrdfTileParams;
        (fields
            light_dir: request.overrides.light_dir,
            _pad0: 0.0,
            light_color: [1.0, 1.0, 1.0],
            light_intensity: request.light_intensity,
            camera_pos: CAMERA_POS,
            _pad1: 0.0,
            base_color: request.base_color,
            metallic: request.metallic_override,
            roughness: request.roughness,
            ndf_only: flag(request.ndf_only),
            g_only: flag(request.g_only),
            dfg_only: flag(request.dfg_only),
            spec_only: flag(request.spec_only),
            roughness_visualize: flag(request.roughness_visualize),
            f0,
            _pad_f0: 0.0,
            clearcoat: request.clearcoat.clamp(0.0, 1.0),
            clearcoat_roughness: request.clearcoat_roughness.clamp(0.0, 1.0),
            sheen: request.sheen.clamp(0.0, 1.0),
            sheen_tint: request.sheen_tint.clamp(0.0, 1.0),
            specular_tint: request.specular_tint.clamp(0.0, 1.0),
            debug_lambert_only: flag(request.debug_lambert_only),
            debug_diffuse_only: flag(request.debug_diffuse_only),
            debug_energy: flag(request.debug_energy),
            debug_d: flag(request.debug_d),
            debug_g_dbg: 0,
            debug_spec_no_nl: flag(request.debug_spec_no_nl),
            debug_angle_sweep: flag(request.debug_angle_sweep),
            debug_angle_component: request.debug_angle_component,
            debug_no_srgb: flag(request.debug_no_srgb),
            debug_kind: request.overrides.debug_kind,
            _pad_debug_kind: [0, 0, 0],
        )
        (value 0; _pad2, _pad3, _pad4, _pad5, _pad6, _pad7)
    }
}

fn shading_params(
    request: &PreparedBrdfTileRequest,
) -> crate::offscreen::pipeline::ShadingParamsGPU {
    record_fields! { crate::offscreen::pipeline::ShadingParamsGPU;
        (fields
            brdf: request.model_u32,
            metallic: request.metallic_override,
            roughness: request.roughness,
        )
        (value 0.0; sheen, clearcoat, subsurface, anisotropy)
        (from request; exposure, output_mode)
        (value 0; _pad_out0, _pad_out1, _pad_out2)
    }
}

fn debug_push(request: &PreparedBrdfTileRequest) -> crate::offscreen::pipeline::DebugPush {
    crate::offscreen::pipeline::DebugPush {
        mode: request.wi3_debug_mode,
        roughness: request.wi3_debug_roughness,
        _pad: [0.0, 0.0],
    }
}

fn compute_f0(base_color: [f32; 3], metallic: f32) -> [f32; 3] {
    let dielectric_f0 = [0.04f32, 0.04, 0.04];
    [0, 1, 2].map(|i| dielectric_f0[i] * (1.0 - metallic) + base_color[i] * metallic)
}

fn flag(value: bool) -> u32 {
    flag_value!(integer value)
}

pub(super) fn record_runtime_contract_observation(
    request: &PreparedBrdfTileRequest,
    render_target: &[u8],
) -> RenderResult<()> {
    let params = brdf_tile_params(request);
    let shading = shading_params(request);
    let debug = debug_push(request);
    let mut observation = crate::core::shader_contract_runtime::RuntimeContractObservation::new(
        "render_brdf_tile",
        "brdf_tile.pipeline",
        "brdf_tile",
        "src/shaders/brdf_tile.wgsl",
        "fs_main",
        "shaders/contracts/brdf_tile.toml",
    );

    repeat_calls! { run [method observation => check_range; before ("value")];
        ("input.world_position", None, -1.0, 1.0, -10_000_000.0, 10_000_000.0),
        ("input.world_normal", None, -1.0, 1.0, -1.0, 1.0),
    };
    observation.check_range("value", "input.uv", None, 0.0, 1.0, 0.0, 1.0);

    observation.check_uniform_slice("params.base_color", 1, &params.base_color, 0.0, 1.0);
    observation.check_uniform_slice(
        "params.camera_pos", 1, &params.camera_pos, -10_000_000.0, 10_000_000.0,
    );
    repeat_calls! { run [method observation => check_uniform; after (0.0, 1.0)];
        ("params.clearcoat", 1, params.clearcoat),
        ("params.clearcoat_roughness", 1, params.clearcoat_roughness),
    };
    observation.check_range(
        "uniform",
        "params.debug_angle_component",
        Some(1),
        params.debug_angle_component as f32,
        params.debug_angle_component as f32,
        0.0,
        3.0,
    );
    for (name, value) in [
        ("params.debug_angle_sweep", params.debug_angle_sweep),
        ("params.debug_d", params.debug_d),
        ("params.debug_diffuse_only", params.debug_diffuse_only),
        ("params.debug_energy", params.debug_energy),
        ("params.debug_lambert_only", params.debug_lambert_only),
        ("params.debug_no_srgb", params.debug_no_srgb),
        ("params.debug_spec_no_nl", params.debug_spec_no_nl),
        ("params.dfg_only", params.dfg_only),
        ("params.g_only", params.g_only),
        ("params.ndf_only", params.ndf_only),
        ("params.roughness_visualize", params.roughness_visualize),
        ("params.spec_only", params.spec_only),
    ] {
        observation.check_range(
            "uniform",
            name,
            Some(1),
            value as f32,
            value as f32,
            0.0,
            1.0,
        );
    }
    observation.check_range(
        "uniform",
        "params.debug_kind",
        Some(1),
        params.debug_kind as f32,
        params.debug_kind as f32,
        0.0,
        32.0,
    );
    observation.check_uniform_slice("params.f0", 1, &params.f0, 0.0, 1.0);
    observation.check_uniform_slice("params.light_color", 1, &params.light_color, 0.0, 65_536.0);
    observation.check_uniform_slice("params.light_dir", 1, &params.light_dir, -1.0, 1.0);
    repeat_calls! { run [method observation => check_uniform];
        ("params.light_intensity", 1, params.light_intensity, 0.0, 65_536.0),
        ("params.metallic", 1, params.metallic, 0.0, 1.0),
    };
    observation.check_uniform("params.roughness", 1, params.roughness, 0.0, 1.0);
    observation.check_uniform("params.sheen", 1, params.sheen, 0.0, 1.0);
    observation.check_uniform("params.sheen_tint", 1, params.sheen_tint, 0.0, 1.0);

    observation.check_range(
        "uniform",
        "shading.brdf",
        Some(2),
        shading.brdf as f32,
        shading.brdf as f32,
        0.0,
        32.0,
    );
    observation.check_uniform("shading.exposure", 2, shading.exposure, 0.0, 65_536.0);
    observation.check_uniform("shading.metallic", 2, shading.metallic, 0.0, 1.0);
    observation.check_range(
        "uniform",
        "shading.output_mode",
        Some(2),
        shading.output_mode as f32,
        shading.output_mode as f32,
        0.0,
        32.0,
    );
    observation.check_uniform("shading.roughness", 2, shading.roughness, 0.0, 1.0);

    observation.check_range(
        "buffer",
        "debug_buffer",
        Some(3),
        0.0,
        u32::MAX as f32,
        0.0,
        4_294_967_296.0,
    );
    observation.check_length("buffer", "debug_buffer", Some(3), 4, 4);
    observation.check_range(
        "uniform",
        "debug_push.mode",
        Some(7),
        debug.mode as f32,
        debug.mode as f32,
        0.0,
        32.0,
    );
    observation.check_uniform("debug_push.roughness", 7, debug.roughness, 0.0, 1.0);

    let (min, max) = render_target
        .iter()
        .copied()
        .fold((u8::MAX, u8::MIN), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    observation.check_range(
        "texture_readback",
        "render_target.samples",
        Some(0),
        min as f32 / 255.0,
        max as f32 / 255.0,
        0.0,
        1.0,
    );
    observation.check_length(
        "texture_readback",
        "render_target.bytes",
        Some(0),
        render_target.len() as u64,
        request.expected_buffer_size() as u64,
    );

    crate::core::shader_contract_runtime::record_observation(observation)
        .map_err(crate::core::error::RenderError::render)
}
