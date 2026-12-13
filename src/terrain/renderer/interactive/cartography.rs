use super::*;
use crate::core::gpu_types::layout as gpu_layout;
use once_cell::sync::OnceCell;

crate::core::record_with_constructor! {
    /// Accumulate premultiplied layers in FP32. GPU raster sources use a blendable
    /// attachment and complete framebuffer-sized images can be sampled directly.
    pub(super) struct Cartography {
        pub(super) output: Arc<TrackedTexture>,
    }
    => defaults {
        working: Option<FloatStack> = None,
    }
    pub(super) fn new(fields);
}

impl Cartography {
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
        stack.front = stack.blend(scene, encoder, opacity, source)?;
        Ok(())
    }

    pub(super) fn blend_image(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
    ) -> Result<()> {
        let stack = self.stack(scene)?;
        stack.front = stack.blend(scene, encoder, 1.0, source)?;
        Ok(())
    }

    fn stack(&mut self, scene: &TerrainScene) -> Result<&mut FloatStack> {
        Ok(match self.working {
            Some(ref mut stack) => stack,
            None => self.working.insert(FloatStack::new(
                scene,
                self.output.width(),
                self.output.height(),
            )?),
        })
    }

    pub(super) fn publish(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        apply_if!(let Some(stack) = self.working.take() =>
            self.output = stack.publish(scene, encoder, &self.output)?);
        Ok(())
    }

    pub(super) fn has_work(&self) -> bool {
        self.working.is_some()
    }
}

struct FloatStack {
    extent: [u32; 2],
    source: OnceCell<(TrackedTexture, wgpu::TextureView)>,
    layers: [wgpu::TextureView; 2],
    _layer_textures: [TrackedTexture; 2],
    front: usize,
    accumulate: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
}

const SHADER: &str = "concordia.label_fade.linear.shader";
pub(super) const SOURCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(super) fn source_format(linear_light: bool) -> wgpu::TextureFormat {
    select_value!(linear_light => SOURCE_FORMAT; otherwise wgpu::TextureFormat::Rgba8Unorm)
}
const ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

impl FloatStack {
    fn new(scene: &TerrainScene, width: u32, height: u32) -> Result<Self> {
        let texture = |label, format, usage| {
            crate::core::resource_tracker::tracked_texture_2d(
                &scene.device,
                label,
                width,
                height,
                format,
                usage | wgpu::TextureUsages::TEXTURE_BINDING,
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
        let shader = scene
            .device
            .registered_shader(SHADER, crate::shader_sources::CONCORDIA_LABEL_FADE_LINEAR);
        Ok(Self {
            extent: [width, height],
            source: OnceCell::new(),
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

    fn raster_source(&self, scene: &TerrainScene) -> Result<&wgpu::TextureView> {
        let (_, view) = self.source.get_or_try_init(|| -> Result<_> {
            let [width, height] = self.extent;
            let image = scene.device.tracked_sampled_target(
                "concordia.cartography.source",
                [width, height],
                SOURCE_FORMAT,
            )?;
            let view = image.create_view(&Default::default());
            Ok((image, view))
        })?;
        Ok(view)
    }

    fn blend(
        &self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        opacity: f32,
        source: &wgpu::TextureView,
    ) -> Result<usize> {
        let next = 1 - self.front;
        self.dispatch(
            scene,
            encoder,
            &self.accumulate,
            opacity,
            [&self.layers[self.front], source],
            (3, &self.layers[next]),
        )?;
        Ok(next)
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
        use crate::core::gpu_types::{binding, descriptor};
        let [width, height] = self.extent;
        let params = scene.device.tracked_uniform(
            "concordia.cartography.params",
            &[opacity.to_bits(), width, height, 0],
        )?;
        let group = scene.device.bind_group(
            SHADER,
            &pipeline.get_bind_group_layout(0),
            &[
                binding::texture(0, input[0]),
                binding::texture(1, input[1]),
                binding::resource(2, params.as_entire_binding()),
                binding::texture(output.0, output.1),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(SHADER));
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
    use crate::core::gpu_types::{descriptor, layout::compute};
    let group = scene.device.bind_group_layout(
        SHADER,
        &[
            sampled(0),
            sampled(1),
            gpu_layout::uniform_with_size(
                2,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BufferSize::new(16),
            ),
            compute::write_only_texture_2d(output_binding, format),
        ],
    );
    let layout = scene.device.pipeline_layout(SHADER, &[&group]);
    crate::core::shader_registry::create_compute_pipeline_scoped(
        &scene.device,
        &descriptor::compute_pipeline(SHADER, Some(&layout), shader, entry),
    )
}
