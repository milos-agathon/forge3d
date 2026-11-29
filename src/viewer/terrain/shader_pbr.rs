// src/viewer/terrain/shader_pbr.rs
// Enhanced PBR-like shader for terrain rendering with better lighting

pub const TERRAIN_PBR_SHADER: &str = concat!(
    include_str!("../../shaders/includes/determinism.wgsl"),
    "\n",
    include_str!("../../shaders/includes/shadow_moments.wgsl"),
    "\n",
    include_str!("../../shaders/includes/rgba_source_over.wgsl"),
    "\n",
    include_str!("../../shaders/includes/rgba_composite.wgsl"),
    "\n",
    include_str!("shader_pbr/masked_grid.wgsl"),
    include_str!("shader_pbr/terrain_pbr.wgsl")
);

pub(crate) fn default_viewer_pcss_technique_params() -> [f32; 4] {
    [
        crate::shadows::DEFAULT_PCSS_BLOCKER_RADIUS_TEXELS,
        crate::shadows::DEFAULT_PCSS_FILTER_RADIUS_TEXELS,
        0.0005,
        crate::shadows::DEFAULT_PCSS_LIGHT_SIZE,
    ]
}

const SMOOTH_NORMALS_LINE: &str = "const SMOOTH_NORMALS: bool = false;";
const RIDGE_GAIN_LINE: &str = "const RIDGE_GAIN: f32 = 1.0;";

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| matches!(v.trim(), "1" | "true" | "on"))
        .unwrap_or(false)
}

fn env_ridge_gain() -> Option<f32> {
    std::env::var("FORGE3D_TERRAIN_RIDGE_GAIN")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|g| g.is_finite() && *g >= 0.0)
}

/// The terrain shader with its load-time switches applied.
///
/// `FORGE3D_TERRAIN_SMOOTH_NORMALS=1` blends per-texel normals bilinearly
/// (smooth shading; no per-texel streaks up steep walls).
/// `FORGE3D_TERRAIN_RIDGE_GAIN=<f32>` scales the screen-space ridge term in the
/// preserve-colours path (0 disables it). Unset, the source is unchanged.
pub fn terrain_pbr_shader_source() -> std::borrow::Cow<'static, str> {
    apply_switches(env_flag("FORGE3D_TERRAIN_SMOOTH_NORMALS"), env_ridge_gain())
}

fn apply_switches(smooth: bool, ridge: Option<f32>) -> std::borrow::Cow<'static, str> {
    if !smooth && ridge.is_none() {
        return std::borrow::Cow::Borrowed(TERRAIN_PBR_SHADER);
    }
    let mut src = TERRAIN_PBR_SHADER.to_string();
    if smooth {
        src = src.replacen(SMOOTH_NORMALS_LINE, "const SMOOTH_NORMALS: bool = true;", 1);
    }
    if let Some(gain) = ridge {
        src = src.replacen(
            RIDGE_GAIN_LINE,
            &format!("const RIDGE_GAIN: f32 = {gain:?};"),
            1,
        );
    }
    std::borrow::Cow::Owned(src)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
    }

    #[test]
    fn viewer_shader_has_valid_blocker_dependent_pcss_dispatch() {
        validate(TERRAIN_PBR_SHADER);

        assert!(TERRAIN_PBR_SHADER.contains("if (technique == 2u)"));
        assert!(TERRAIN_PBR_SHADER.contains("pcss_blocker_search("));
        assert!(TERRAIN_PBR_SHADER.contains("avg_blocker_depth"));
        assert!(TERRAIN_PBR_SHADER.contains("csm_uniforms.technique_params.w"));
    }

    #[test]
    fn viewer_uploads_nonzero_pcss_defaults() {
        assert_eq!(
            default_viewer_pcss_technique_params(),
            [6.0, 4.0, 0.0005, 1.0]
        );
    }

    #[test]
    fn switch_lines_exist_once() {
        for line in [SMOOTH_NORMALS_LINE, RIDGE_GAIN_LINE] {
            assert_eq!(TERRAIN_PBR_SHADER.matches(line).count(), 1, "{line}");
        }
    }

    #[test]
    fn switches_off_leave_shader_unchanged() {
        assert!(matches!(
            apply_switches(false, None),
            std::borrow::Cow::Borrowed(s) if s == TERRAIN_PBR_SHADER
        ));
    }

    #[test]
    fn switched_shader_is_valid() {
        let src = apply_switches(true, Some(0.0));
        assert!(src.contains("const SMOOTH_NORMALS: bool = true;"));
        assert!(src.contains("const RIDGE_GAIN: f32 = 0.0;"));
        validate(&src);
    }

    #[test]
    fn viewer_shared_rgba_over_on_gpu() {
        use crate::core::resource_tracker::tracked_create_texture;
        use crate::core::shader_registry::try_create_render_pipeline_scoped;
        use crate::core::texture_readback::read_texture_sync;
        let gpu = crate::core::gpu::try_ctx().expect("ALPHA shader probe needs a GPU");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let src = format!(
            "{TERRAIN_PBR_SHADER}\n{}",
            r#"
@vertex
fn alpha_probe_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var vertices = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(vertices[i], 0.0, 1.0);
}

fn alpha_probe_pixel(i: u32) -> vec4<f32> {
    let state = i * 747796405u + 2891336453u;
    let bits = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let rgba = vec4<f32>(vec4<u32>(bits, bits >> 8u, bits >> 16u, bits >> 24u) & vec4<u32>(255u)) / 255.0;
    return vec4<f32>(rgba.rgb * rgba.a, rgba.a);
}

@fragment
fn alpha_probe_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let black = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let white = vec4<f32>(1.0);
    let half_white = vec4<f32>(0.5);
    if pos.x < 1.0 { return rgba_over(half_white, black); }
    if pos.x < 2.0 { return rgba_over(half_white, white); }
    // One over has three operations. Propagating the inner error through
    // either grouping gives a combined bound of 15 binary32 unit roundoffs.
    var max_error = 0.0;
    for (var i = 0u; i < 256u; i += 1u) {
        let a = alpha_probe_pixel(i * 3u);
        let b = alpha_probe_pixel(i * 3u + 1u);
        let c = alpha_probe_pixel(i * 3u + 2u);
        let e = abs(rgba_over(a, rgba_over(b, c)) - rgba_over(rgba_over(a, b), c));
        max_error = max(max_error, max(max(e.x, e.y), max(e.z, e.w)));
    }
    return select(black, white, max_error <= 15.0 * 0.00000011920928955078125 / 2.0);
}
"#
        );
        validate(&src);
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("alpha.viewer.probe"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let pipeline = try_create_render_pipeline_scoped(
            &gpu.device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("alpha.viewer.probe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "alpha_probe_vs",
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: "alpha_probe_fs",
                    targets: &[Some(format.into())],
                }),
                multiview: None,
            },
        )
        .expect("ALPHA viewer probe pipeline must validate");
        let texture = tracked_create_texture(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("alpha.viewer.probe"),
                size: wgpu::Extent3d {
                    width: 3,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )
        .unwrap();
        let view = texture.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let bytes = read_texture_sync(
            &gpu.device,
            &gpu.queue,
            &texture,
            3,
            1,
            format,
            "alpha.viewer.probe",
        )
        .unwrap();
        assert_eq!(
            bytes,
            [188, 188, 188, 255, 255, 255, 255, 255, 255, 255, 255, 255]
        );
    }
}
