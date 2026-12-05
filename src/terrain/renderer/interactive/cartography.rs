use super::*;

/// Accumulate premultiplied layers in FP32. GPU raster sources use a blendable
/// attachment and complete framebuffer-sized images can be sampled directly.
pub(super) struct Cartography {
    pub(super) output: Arc<TrackedTexture>,
    working: Option<FloatStack>,
}

impl Cartography {
    pub(super) fn new(output: Arc<TrackedTexture>) -> Self {
        Self {
            output,
            working: None,
        }
    }

    pub(super) fn layer(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        opacity: f32,
        rasterize: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::TextureView) -> Result<()>,
    ) -> Result<()> {
        let stack = self.stack(scene)?;
        let source = stack.raster_source(scene)?;
        rasterize(encoder, source)?;
        stack.blend(scene, encoder, opacity, None)
    }

    pub(super) fn blend_image(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
    ) -> Result<()> {
        self.stack(scene)?.blend(scene, encoder, 1.0, Some(source))
    }

    fn stack(&mut self, scene: &TerrainScene) -> Result<&mut FloatStack> {
        match &mut self.working {
            Some(stack) => Ok(stack),
            slot @ None => Ok(slot.insert(FloatStack::new(
                scene,
                self.output.width(),
                self.output.height(),
            )?)),
        }
    }

    pub(super) fn publish(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        if let Some(stack) = self.working.take() {
            self.output = stack.publish(scene, encoder, &self.output)?;
        }
        Ok(())
    }

    pub(super) fn has_work(&self) -> bool {
        self.working.is_some()
    }
}

struct FloatStack {
    extent: [u32; 2],
    source: Option<(TrackedTexture, wgpu::TextureView)>,
    layers: [wgpu::TextureView; 2],
    _layer_textures: [TrackedTexture; 2],
    front: usize,
    accumulate: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
}

const SHADER: &str = "concordia.label_fade.linear.shader";
pub(super) const SOURCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

impl FloatStack {
    fn new(scene: &TerrainScene, width: u32, height: u32) -> Result<Self> {
        let texture = |label, format, usage| {
            tracked_create_texture(
                &scene.device,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let accumulation = || {
            texture(
                "concordia.cartography.accumulation",
                ACCUMULATION_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING,
            )
        };
        // WebGPU initializes the first sampled accumulation texture to zero.
        let layers = [accumulation()?, accumulation()?];
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            &scene.device,
            SHADER,
            crate::shader_sources::CONCORDIA_LABEL_FADE_LINEAR,
        );
        Ok(Self {
            extent: [width, height],
            source: None,
            layers: layers
                .each_ref()
                .map(|layer| layer.create_view(&Default::default())),
            _layer_textures: layers,
            front: 0,
            accumulate: pipeline(scene, &shader, "main", 3, ACCUMULATION_FORMAT),
            publish: pipeline(
                scene,
                &shader,
                "publish",
                4,
                wgpu::TextureFormat::Rgba8Unorm,
            ),
        })
    }

    fn raster_source(&mut self, scene: &TerrainScene) -> Result<&wgpu::TextureView> {
        match &mut self.source {
            Some((_, view)) => Ok(view),
            slot @ None => {
                let [width, height] = self.extent;
                let image = tracked_create_texture(
                    &scene.device,
                    &wgpu::TextureDescriptor {
                        label: Some("concordia.cartography.source"),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: SOURCE_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                )?;
                let view = image.create_view(&Default::default());
                Ok(&slot.insert((image, view)).1)
            }
        }
    }

    fn blend(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        opacity: f32,
        source: Option<&wgpu::TextureView>,
    ) -> Result<()> {
        let next = 1 - self.front;
        let source = source
            .or_else(|| self.source.as_ref().map(|(_, view)| view))
            .ok_or_else(|| anyhow!("cartography blend requires a raster source"))?;
        self.dispatch(
            scene,
            encoder,
            &self.accumulate,
            opacity,
            [&self.layers[self.front], source],
            (3, &self.layers[next]),
        )?;
        self.front = next;
        Ok(())
    }

    fn publish(
        &self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        base: &TrackedTexture,
    ) -> Result<Arc<TrackedTexture>> {
        let [width, height] = self.extent;
        let output =
            super::labels::ldr_texture(scene, width, height, "concordia.cartography.output")?;
        let base = base.create_view(&Default::default());
        let view = output.create_view(&Default::default());
        self.dispatch(
            scene,
            encoder,
            &self.publish,
            1.0,
            [&base, &self.layers[self.front]],
            (4, &view),
        )?;
        Ok(output)
    }

    fn dispatch(
        &self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        opacity: f32,
        input: [&wgpu::TextureView; 2],
        output: (u32, &wgpu::TextureView),
    ) -> Result<()> {
        let [width, height] = self.extent;
        let params = tracked_create_buffer_init(
            &scene.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("concordia.cartography.params"),
                contents: bytemuck::bytes_of(&[opacity.to_bits(), width, height, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;
        let group = scene.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(SHADER),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(input[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(input[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: output.0,
                    resource: wgpu::BindingResource::TextureView(output.1),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(SHADER),
            timestamp_writes: None,
        });
        crate::core::shader_registry::record_shader_use(SHADER);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        Ok(())
    }
}

fn pipeline(
    scene: &TerrainScene,
    shader: &wgpu::ShaderModule,
    entry: &str,
    output_binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::ComputePipeline {
    let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let sampled = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: false },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let group = scene
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(SHADER),
            entries: &[
                binding(0, sampled),
                binding(1, sampled),
                binding(
                    2,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                ),
                binding(
                    output_binding,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ],
        });
    let layout = scene
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(SHADER),
            bind_group_layouts: &[&group],
            push_constant_ranges: &[],
        });
    crate::core::shader_registry::create_compute_pipeline_scoped(
        &scene.device,
        &wgpu::ComputePipelineDescriptor {
            label: Some(SHADER),
            layout: Some(&layout),
            module: shader,
            entry_point: entry,
        },
    )
}
