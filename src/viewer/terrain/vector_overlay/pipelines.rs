use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::*;
use crate::core::resource_tracker::tracked_empty_uniform_buffer;

impl VectorOverlayStack {
    /// Initialize the vector overlay render pipelines
    pub fn init_pipelines(&mut self, surface_format: wgpu::TextureFormat) -> anyhow::Result<()> {
        use crate::core::gpu_types::{descriptor, layout};
        // Create bind group layout with texture/sampler for shadow integration
        let bind_group_layout = self.device.bind_group_layout(
            "vector_overlay_bind_group_layout",
            &[
                // Uniforms
                layout::uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                // Sun visibility texture (non-filterable for R32Float compatibility)
                layout::unfilterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
                // Sampler (non-filtering for R32Float compatibility)
                layout::nonfiltering_sampler(2, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        // Create uniform buffer
        let uniform_buffer = tracked_empty_uniform_buffer::<VectorOverlayUniforms>(
            &self.device,
            "vector_overlay_uniforms",
        )?;

        // Compile shader
        let shader = self.device.registered_shader("vector_overlay_shader", VECTOR_OVERLAY_SHADER);

        // Create pipeline layout
        let pipeline_layout =
            self.device.layout_for("vector_overlay_pipeline_layout", &bind_group_layout);

        create_overlay_pipelines(
            &self.device,
            &shader,
            &pipeline_layout,
            "fs_main",
            &[Some(descriptor::blended_color_target(
                surface_format,
                wgpu::BlendState::ALPHA_BLENDING,
            ))],
            [
                (
                    &mut self.pipeline_triangles,
                    "vector_overlay_triangles_pipeline",
                ),
                (&mut self.pipeline_lines, "vector_overlay_lines_pipeline"),
                (&mut self.pipeline_points, "vector_overlay_points_pipeline"),
            ],
        );

        self.bind_group_layout = Some(bind_group_layout);
        self.uniform_buffer = Some(uniform_buffer);

        create_overlay_pipelines(
            &self.device,
            &shader,
            &pipeline_layout,
            "fs_main_oit",
            &crate::vector::oit::get_mrt_color_targets(),
            [
                (
                    &mut self.oit_pipeline_triangles,
                    "vector_overlay_oit_triangles_pipeline",
                ),
                (
                    &mut self.oit_pipeline_lines,
                    "vector_overlay_oit_lines_pipeline",
                ),
                (
                    &mut self.oit_pipeline_points,
                    "vector_overlay_oit_points_pipeline",
                ),
            ],
        );
        println!("[vector_overlay] OIT pipelines initialized");
        Ok(())
    }
    /// Check if pipelines are initialized
    pub fn pipelines_ready(&self) -> bool {
        self.pipeline_triangles.is_some() && self.bind_group_layout.is_some()
    }

    /// P0.1/M1: Check if OIT pipelines are ready
    pub fn oit_pipelines_ready(&self) -> bool {
        self.oit_pipeline_triangles.is_some()
    }

    /// P0.1/M1: Render a layer using OIT pipelines to WBOIT accumulation buffers
    pub fn render_layer_oit<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        params: RenderLayerParams,
    ) -> bool {
        let visible_layers: Vec<_> = self.visible_layers().collect();
        return_if!(params.layer_index >= visible_layers.len() => false);

        let layer = visible_layers[params.layer_index];
        return_if!(layer.index_count == 0 => false);

        // Update uniforms
        let uniforms = VectorOverlayUniforms {
            view_proj: params.view_proj,
            sun_dir: [params.sun_dir[0], params.sun_dir[1], params.sun_dir[2], 0.0],
            lighting: params.lighting,
            layer_params: [layer.config.opacity, 0.0, 0.0, 0.0],
            selected_feature_id: params.selected_feature_id,
            highlight_color: params.highlight_color,
            _pad: [0; 7],
            render_origin_span: params.render_origin_span,
        };

        apply_if!(let Some(ref buf) = self.uniform_buffer => self.queue.write_value(buf, &uniforms));

        // Set bind group
        if let Some(ref bg) = self.bind_group {
            pass.set_bind_group(0, bg, &[]);
        } else {
            return false;
        }

        // Select OIT pipeline based on primitive type
        let pipeline = match layer.config.primitive {
            OverlayPrimitive::Triangles | OverlayPrimitive::TriangleStrip => {
                self.oit_pipeline_triangles.as_ref()
            }
            OverlayPrimitive::Lines | OverlayPrimitive::LineStrip => {
                self.oit_pipeline_lines.as_ref()
            }
            OverlayPrimitive::Points => self.oit_pipeline_points.as_ref(),
        };

        if let Some(pipe) = pipeline {
            pass.set_pipeline(pipe);
            pass.set_vertex_buffer(0, layer.vertex_buffer.slice(..));
            pass.set_index_buffer(layer.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..layer.index_count, 0, 0..1);
            true
        } else {
            false
        }
    }

    /// Prepare bind group for rendering (call before render pass)
    /// Creates bind group with sun visibility texture for shadow integration
    pub fn prepare_bind_group(&mut self, sun_vis_view: &wgpu::TextureView) {
        use crate::core::gpu_types::descriptor;
        let bind_group_layout = value_or!(&self.bind_group_layout, layout => return);

        let uniform_buffer = value_or!(&self.uniform_buffer, buf => return);

        // Create sampler if not already created (non-filtering for R32Float)
        if self.sampler.is_none() {
            self.sampler = Some(self.device.create_sampler(&descriptor::labeled_sampler("vector_overlay_sampler")));
        }

        let sampler = self.sampler.as_ref().unwrap();

        // Create bind group with uniforms, sun visibility texture, and sampler
        self.bind_group = Some(self.device.bind_buffer_texture(
            "vector_overlay_bind_group", bind_group_layout,
            &uniform_buffer, sun_vis_view, sampler,
        ));
    }

    /// Get count of visible layers
    pub fn visible_layer_count(&self) -> usize {
        self.layers.iter().filter(|l| l.config.visible).count()
    }

    /// Render a single layer with highlight support for picking
    pub fn render_layer_with_highlight<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        params: RenderLayerParams,
    ) -> bool {
        let RenderLayerParams {
            layer_index,
            view_proj,
            sun_dir,
            lighting,
            render_origin_span,
            selected_feature_id,
            highlight_color,
        } = params;

        return_if!(!self.enabled => false);

        let bind_group = value_or!(&self.bind_group, bg => return false);

        let uniform_buffer = value_or!(&self.uniform_buffer, buf => return false);

        let visible_layers: Vec<_> = self.layers.iter().filter(|l| l.config.visible).collect();

        return_if!(layer_index >= visible_layers.len() => false);

        let layer = visible_layers[layer_index];

        let uniforms = VectorOverlayUniforms {
            view_proj,
            sun_dir: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
            lighting,
            layer_params: [
                layer.config.opacity * self.global_opacity,
                layer.config.depth_bias,
                layer.config.line_width,
                layer.config.point_size,
            ],
            highlight_color,
            selected_feature_id,
            _pad: [0; 7],
            render_origin_span,
        };

        self.queue.write_slice(uniform_buffer, &[uniforms]);

        let pipeline = match layer.config.primitive {
            OverlayPrimitive::Triangles | OverlayPrimitive::TriangleStrip => {
                self.pipeline_triangles.as_ref()
            }
            OverlayPrimitive::Lines | OverlayPrimitive::LineStrip => self.pipeline_lines.as_ref(),
            OverlayPrimitive::Points => self.pipeline_points.as_ref(),
        };

        if let Some(pipeline) = pipeline {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.set_vertex_buffer(0, layer.vertex_buffer.slice(..));

            if layer.index_count > 0 {
                pass.set_index_buffer(layer.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..layer.index_count, 0, 0..1);
            } else {
                pass.draw(0..layer.vertex_count, 0..1);
            }
            true
        } else {
            false
        }
    }
}

fn create_overlay_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    fragment_entry: &str,
    targets: &[Option<wgpu::ColorTargetState>],
    slots: [(&mut Option<wgpu::RenderPipeline>, &str); 3],
) {
    use crate::core::gpu_types::descriptor;
    use wgpu::PrimitiveTopology;

    // Read terrain depth without updating it. Bias the overlays toward the camera.
    let depth_stencil = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: false,
        depth_compare: wgpu::CompareFunction::LessEqual,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState {
            constant: -100,
            slope_scale: -10.0,
            clamp: 0.0,
        },
    };
    let topologies = [
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::PointList,
    ];
    for ((slot, label), topology) in slots.into_iter().zip(topologies) {
        *slot = Some(crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: descriptor::vertex_stage(shader, "vs_main", &[VectorVertex::desc()]),
                fragment: Some(descriptor::fragment_stage(shader, fragment_entry, targets)),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(depth_stencil.clone()),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            },
        ));
    }
}
