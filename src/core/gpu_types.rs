//! Shared GPU type aliases and small helper structs.
//!
//! Centralizes wgpu re-exports and common descriptors to keep render code
//! consistent and reduce repetitive imports.

pub(crate) use super::texture_layout::extent_2d;

// Re-export commonly used wgpu types for consistency
pub use wgpu::{
    BindGroup, BindGroupLayout, Buffer, BufferUsages, CommandEncoder, Device, Queue, RenderPass,
    RenderPipeline, Texture, TextureFormat, TextureView,
};

/// Bind a resource at the slot declared by a pipeline layout.
pub(crate) mod binding {
    /// Bind textures, samplers and whole buffers in declaration order. Keep
    /// sparse slot numbers explicit so each entry can be checked against WGSL.
    macro_rules! group {
        ($device:expr, $label:expr, $layout:expr;
            $($kind:ident $slot:literal => $value:expr),+ $(,)?) => {
            $device.bind_group($label, $layout, &[
                $($crate::core::gpu_types::binding::group!(@entry $kind $slot, $value),)+
            ])
        };
        (@entry buffer $slot:literal, $buffer:expr) => {
            $crate::core::gpu_types::binding::resource($slot, $buffer.as_entire_binding())
        };
        (@entry $kind:ident $slot:literal, $resource:expr) => {
            $crate::core::gpu_types::binding::$kind($slot, $resource)
        };
    }
    pub(crate) use group;

    use wgpu::{BindGroupEntry, BindingResource, Sampler, TextureView};

    pub(crate) fn resource(binding: u32, resource: BindingResource<'_>) -> BindGroupEntry<'_> {
        BindGroupEntry { binding, resource }
    }

    /// Bind whole buffers at the slots declared by the pipeline.
    pub(crate) fn buffers<const N: usize>(
        slots: [(u32, &wgpu::Buffer); N],
    ) -> [BindGroupEntry<'_>; N] {
        slots.map(|(slot, buffer)| resource(slot, buffer.as_entire_binding()))
    }

    pub(crate) fn texture(binding: u32, view: &TextureView) -> BindGroupEntry<'_> {
        resource(binding, BindingResource::TextureView(view))
    }

    pub(crate) fn sampler(binding: u32, sampler: &Sampler) -> BindGroupEntry<'_> {
        resource(binding, BindingResource::Sampler(sampler))
    }

    pub(crate) fn texture_sampler<'a>(
        view: &'a TextureView,
        filter: &'a Sampler,
    ) -> [BindGroupEntry<'a>; 2] {
        [texture(0, view), sampler(1, filter)]
    }

    pub(crate) fn buffer_texture_sampler<'a>(
        buffer: &'a wgpu::Buffer,
        view: &'a TextureView,
        filter: &'a Sampler,
    ) -> [BindGroupEntry<'a>; 3] {
        [resource(0, buffer.as_entire_binding()), texture(1, view), sampler(2, filter)]
    }

    pub(crate) fn buffer_texture_sampler_view<'a>(
        buffer: &'a wgpu::Buffer,
        first: &'a TextureView,
        filter: &'a Sampler,
        second: &'a TextureView,
    ) -> [BindGroupEntry<'a>; 4] {
        let [buffer, first, filter] = buffer_texture_sampler(buffer, first, filter);
        [buffer, first, filter, texture(3, second)]
    }
}

/// Shared layout entries with a single resource at each binding.
pub(crate) mod layout {
    /// Layout for entries with a common shader stage. Each constructor
    /// supplies the same visibility and keeps the original slot explicit.
    macro_rules! for_stage {
        ($device:expr, $label:expr, $stage:expr;
            $($slot:literal => $kind:ident $(($($arg:expr),+ $(,)?))?),+ $(,)?) => {
            $device.bind_group_layout($label, &[
                $($crate::core::gpu_types::layout::$kind($slot, $stage $(, $($arg),+)?),)+
            ])
        };
    }
    pub(crate) use for_stage;

    pub(crate) const fn layout_entry(
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::BindingType,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        }
    }

    pub(crate) const fn buffer(
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::BufferBindingType,
    ) -> wgpu::BindGroupLayoutEntry {
        buffer_with_options(binding, visibility, ty, false, None)
    }

    pub(crate) const fn buffer_with_options(
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::BufferBindingType,
        has_dynamic_offset: bool,
        min_binding_size: Option<wgpu::BufferSize>,
    ) -> wgpu::BindGroupLayoutEntry {
        layout_entry(
            binding,
            visibility,
            wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            },
        )
    }

    pub(crate) const FILTERABLE_FLOAT: wgpu::TextureSampleType =
        wgpu::TextureSampleType::Float { filterable: true };
    pub(crate) const UNFILTERABLE_FLOAT: wgpu::TextureSampleType =
        wgpu::TextureSampleType::Float { filterable: false };

    pub(crate) const fn sampled_texture(
        binding: u32,
        visibility: wgpu::ShaderStages,
        view_dimension: wgpu::TextureViewDimension,
        sample_type: wgpu::TextureSampleType,
    ) -> wgpu::BindGroupLayoutEntry {
        layout_entry(
            binding,
            visibility,
            wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled: false,
            },
        )
    }

    pub(crate) const fn sampler(
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::SamplerBindingType,
    ) -> wgpu::BindGroupLayoutEntry {
        layout_entry(binding, visibility, wgpu::BindingType::Sampler(ty))
    }

    pub(crate) const fn uniform(
        binding: u32,
        visibility: wgpu::ShaderStages,
    ) -> wgpu::BindGroupLayoutEntry {
        buffer(binding, visibility, wgpu::BufferBindingType::Uniform)
    }

    pub(crate) const fn storage_texture(
        binding: u32,
        visibility: wgpu::ShaderStages,
        format: wgpu::TextureFormat,
        view_dimension: wgpu::TextureViewDimension,
        access: wgpu::StorageTextureAccess,
    ) -> wgpu::BindGroupLayoutEntry {
        layout_entry(
            binding,
            visibility,
            wgpu::BindingType::StorageTexture {
                access,
                format,
                view_dimension,
            },
        )
    }

    pub(crate) const fn filterable_texture(
        binding: u32,
        visibility: wgpu::ShaderStages,
        dimension: wgpu::TextureViewDimension,
    ) -> wgpu::BindGroupLayoutEntry {
        sampled_texture(binding, visibility, dimension, FILTERABLE_FLOAT)
    }

    pub(crate) const fn depth_texture(
        binding: u32,
        visibility: wgpu::ShaderStages,
        dimension: wgpu::TextureViewDimension,
    ) -> wgpu::BindGroupLayoutEntry {
        sampled_texture(binding, visibility, dimension, wgpu::TextureSampleType::Depth)
    }

    /// Resource kinds with a fixed type and caller-supplied slot and visibility.
    macro_rules! fixed_layouts {
        ($($name:ident => $constructor:ident($($arg:expr),+ $(,)?)),+ $(,)?) => {
            $(
                pub(crate) const fn $name(
                    binding: u32,
                    visibility: wgpu::ShaderStages,
                ) -> wgpu::BindGroupLayoutEntry {
                    $constructor(binding, visibility, $($arg),+)
                }
            )+
        };
    }

    fixed_layouts! {
        filtering_sampler => sampler(wgpu::SamplerBindingType::Filtering),
        nonfiltering_sampler => sampler(wgpu::SamplerBindingType::NonFiltering),
        comparison_sampler => sampler(wgpu::SamplerBindingType::Comparison),
        depth_texture_2d => depth_texture(wgpu::TextureViewDimension::D2),
        depth_texture_array => depth_texture(wgpu::TextureViewDimension::D2Array),
        filterable_texture_2d => filterable_texture(wgpu::TextureViewDimension::D2),
        filterable_cubemap => filterable_texture(wgpu::TextureViewDimension::Cube),
        filterable_volume => filterable_texture(wgpu::TextureViewDimension::D3),
        filterable_array => filterable_texture(wgpu::TextureViewDimension::D2Array),
        uint_texture_2d => sampled_texture(
            wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Uint,
        ),
        unfilterable_texture_2d => sampled_texture(
            wgpu::TextureViewDimension::D2, UNFILTERABLE_FLOAT,
        ),
        read_only_storage => buffer(wgpu::BufferBindingType::Storage { read_only: true }),
        writable_storage => buffer(wgpu::BufferBindingType::Storage { read_only: false }),
    }

    pub(crate) const fn float_texture_2d(
        binding: u32,
        visibility: wgpu::ShaderStages,
        filterable: bool,
    ) -> wgpu::BindGroupLayoutEntry {
        sampled_texture(
            binding, visibility, wgpu::TextureViewDimension::D2,
            wgpu::TextureSampleType::Float { filterable },
        )
    }

    pub(crate) const fn uniform_with_size(
        binding: u32,
        visibility: wgpu::ShaderStages,
        min_binding_size: Option<wgpu::BufferSize>,
    ) -> wgpu::BindGroupLayoutEntry {
        buffer_with_options(
            binding, visibility, wgpu::BufferBindingType::Uniform, false, min_binding_size,
        )
    }

    /// Common single-resource layouts for compute passes.
    pub(crate) mod compute {
        use wgpu::{BindGroupLayoutEntry, BufferBindingType, ShaderStages, TextureFormat};
        use wgpu::{StorageTextureAccess, TextureViewDimension};

        pub(crate) const fn uniform(binding: u32) -> BindGroupLayoutEntry {
            super::uniform(binding, ShaderStages::COMPUTE)
        }

        pub(crate) const fn storage(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
            super::buffer(
                binding,
                ShaderStages::COMPUTE,
                BufferBindingType::Storage { read_only },
            )
        }

        pub(crate) const fn unfilterable_texture_2d(binding: u32) -> BindGroupLayoutEntry {
            super::unfilterable_texture_2d(binding, ShaderStages::COMPUTE)
        }

        pub(crate) const fn write_only_texture_2d(
            binding: u32,
            format: TextureFormat,
        ) -> BindGroupLayoutEntry {
            super::storage_texture(
                binding,
                ShaderStages::COMPUTE,
                format,
                TextureViewDimension::D2,
                StorageTextureAccess::WriteOnly,
            )
        }
    }

    pub(crate) const fn fragment_texture_sampler() -> [wgpu::BindGroupLayoutEntry; 2] {
        [
            filterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
            filtering_sampler(1, wgpu::ShaderStages::FRAGMENT),
        ]
    }

    pub(crate) const fn uniform_fragment_texture_sampler(
        uniform_visibility: wgpu::ShaderStages,
    ) -> [wgpu::BindGroupLayoutEntry; 3] {
        [
            uniform(0, uniform_visibility),
            filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
            filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
        ]
    }
}

/// Create an empty command encoder with a diagnostic label.
pub(crate) fn labeled_encoder(device: &wgpu::Device, label: &str) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
}

pub(crate) fn dispatch_single_group<'pass>(
    pass: &mut wgpu::ComputePass<'pass>,
    pipeline: &'pass wgpu::ComputePipeline,
    group: &'pass wgpu::BindGroup,
    workgroups: [u32; 3],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    let [x, y, z] = workgroups;
    pass.dispatch_workgroups(x, y, z);
}

pub(crate) fn draw_fullscreen<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    pipeline: &'pass wgpu::RenderPipeline,
    group: &'pass wgpu::BindGroup,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

/// Recurrent transfer, sampling and attachment contracts for tracked textures.
/// Keep the exact usage mask at allocation time, including readback capability.
pub(crate) mod texture_usage {
    use wgpu::TextureUsages as Usage;

    pub(crate) const SAMPLED_UPLOAD: Usage = Usage::TEXTURE_BINDING.union(Usage::COPY_DST);
    pub(crate) const SAMPLED_TARGET: Usage = Usage::TEXTURE_BINDING.union(Usage::RENDER_ATTACHMENT);
    pub(crate) const SAMPLED_STORAGE: Usage = Usage::TEXTURE_BINDING.union(Usage::STORAGE_BINDING);
    pub(crate) const READBACK_TARGET: Usage = Usage::RENDER_ATTACHMENT.union(Usage::COPY_SRC);
    pub(crate) const STORAGE_READBACK: Usage = Usage::STORAGE_BINDING.union(Usage::COPY_SRC);
    pub(crate) const SAMPLED_TARGET_READBACK: Usage = SAMPLED_TARGET.union(Usage::COPY_SRC);
    pub(crate) const SAMPLED_STORAGE_READBACK: Usage = SAMPLED_STORAGE.union(Usage::COPY_SRC);
    pub(crate) const SAMPLED_TARGET_TRANSFER: Usage = SAMPLED_TARGET_READBACK.union(Usage::COPY_DST);
    pub(crate) const SAMPLED_STORAGE_TRANSFER: Usage = SAMPLED_STORAGE_READBACK.union(Usage::COPY_DST);
    #[cfg(feature = "extension-module")]
    pub(crate) const TRANSFER: Usage = Usage::COPY_DST.union(Usage::COPY_SRC);
    pub(crate) const SAMPLED_TRANSFER: Usage = SAMPLED_UPLOAD.union(Usage::COPY_SRC);
    pub(crate) const STORAGE_TARGET_TRANSFER: Usage = SAMPLED_TARGET_TRANSFER.union(Usage::STORAGE_BINDING);
    pub(crate) const STORAGE_TARGET_READBACK: Usage = SAMPLED_TARGET_READBACK.union(Usage::STORAGE_BINDING);
}

/// Typed uploads at byte offset zero. Partial writes keep their explicit byte offsets.
pub(crate) trait QueueUpload {
    fn write_value<T: bytemuck::NoUninit>(&self, buffer: &Buffer, value: &T);
    fn write_slice<T: bytemuck::NoUninit>(&self, buffer: &Buffer, values: &[T]);

    /// Upload uncompressed images with row padding and no gap between layers.
    fn write_image(&self, texture: &Texture, bytes: &[u8], row_bytes: u32, size: wgpu::Extent3d);

    /// Upload the whole base level of an uncompressed 2D image, including row padding.
    fn write_image_2d(
        &self,
        texture: &Texture,
        bytes: &[u8],
        row_bytes: u32,
        width: u32,
        height: u32,
    );
}

impl QueueUpload for Queue {
    fn write_value<T: bytemuck::NoUninit>(&self, buffer: &Buffer, value: &T) {
        self.write_buffer(buffer, 0, bytemuck::bytes_of(value));
    }

    fn write_slice<T: bytemuck::NoUninit>(&self, buffer: &Buffer, values: &[T]) {
        self.write_buffer(buffer, 0, bytemuck::cast_slice(values));
    }

    fn write_image(&self, texture: &Texture, bytes: &[u8], row_bytes: u32, size: wgpu::Extent3d) {
        self.write_texture(
            texture.as_image_copy(),
            bytes,
            descriptor::image_data_layout(row_bytes, size.height),
            size,
        );
    }

    /// Upload the whole base level of an uncompressed 2D image, including row padding.
    fn write_image_2d(
        &self,
        texture: &Texture,
        bytes: &[u8],
        row_bytes: u32,
        width: u32,
        height: u32,
    ) {
        self.write_image(texture, bytes, row_bytes, extent_2d(width, height));
    }
}

use super::{error::RenderError, resource_tracker::TrackedBuffer};
use wgpu::PipelineLayout;

/// A 2D size implies a single image. Layered images and volumes supply
/// both their extent and dimension, even for a depth of one.
pub(crate) struct TextureShape(wgpu::Extent3d, wgpu::TextureDimension);

impl From<[u32; 2]> for TextureShape {
    fn from([width, height]: [u32; 2]) -> Self {
        Self(extent_2d(width, height), wgpu::TextureDimension::D2)
    }
}

impl From<(wgpu::Extent3d, wgpu::TextureDimension)> for TextureShape {
    fn from((size, dimension): (wgpu::Extent3d, wgpu::TextureDimension)) -> Self {
        Self(size, dimension)
    }
}

/// Allocate a single-mip image for each declared usage.
/// Keep the original creation site visible to the allocation ledger.
macro_rules! texture_roles {
    ($($(#[$attr:meta])* $name:ident => $usage:expr),+ $(,)?) => {
        $(
            $(#[$attr])*
            #[track_caller]
            fn $name(
                &self,
                label: &str,
                shape: impl Into<TextureShape>,
                format: TextureFormat,
            ) -> Result<super::resource_tracker::TrackedTexture, RenderError> {
                let TextureShape(size, dimension) = shape.into();
                super::resource_tracker::tracked_single_level_texture(
                    self.borrow(), label, size, dimension, format, $usage,
                )
            }
        )+
    };
}

/// Repeated unmapped buffer usages. Keep allocation errors, labels and
/// ledger call sites on the same path as an explicit usage mask.
macro_rules! buffer_roles {
    ($($name:ident => $usage:expr),+ $(,)?) => {
        $(
            #[track_caller]
            fn $name(&self, label: &str, size: u64) -> Result<TrackedBuffer, RenderError> {
                super::resource_tracker::tracked_create_unmapped_buffer(
                    self.borrow(), label, size, $usage,
                )
            }
        )+
    };
}

/// Labeled setup on the owning device. Shaders go through the registry and
/// tracked allocations retain the call site's ledger identity and upload flags.
pub(crate) trait DeviceSetup: std::borrow::Borrow<Device> {
    fn bind_group_layout(
        &self,
        label: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> wgpu::BindGroupLayout {
        self.borrow().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
    }

    fn bind_group(
        &self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        self.borrow().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries,
        })
    }

    fn pipeline_layout(&self, label: &str, groups: &[&wgpu::BindGroupLayout]) -> PipelineLayout {
        self.borrow().create_pipeline_layout(&descriptor::pipeline_layout(label, groups))
    }

    fn registered_shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        super::shader_registry::create_labeled_shader_module(self.borrow(), label, source)
    }

    fn compute_entry(
        &self,
        label: &str,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
    ) -> wgpu::ComputePipeline {
        super::shader_registry::create_compute_pipeline_for_entry(
            self.borrow(),
            label,
            Some(layout),
            module,
            entry,
        )
    }

    #[track_caller]
    fn tracked_uniform<T: bytemuck::NoUninit>(
        &self,
        label: &str,
        value: &T,
    ) -> Result<TrackedBuffer, RenderError> {
        super::resource_tracker::tracked_uniform_buffer(self.borrow(), label, bytemuck::bytes_of(value))
    }

    #[track_caller]
    fn tracked_updatable_uniform<T: bytemuck::NoUninit>(
        &self,
        label: &str,
        value: &T,
    ) -> Result<TrackedBuffer, RenderError> {
        super::resource_tracker::tracked_updatable_uniform_buffer(
            self.borrow(), label, bytemuck::bytes_of(value),
        )
    }

    fn layout_for(&self, label: &str, group: &BindGroupLayout) -> PipelineLayout {
        self.pipeline_layout(label, &[group])
    }

    fn bind_buffers<const N: usize>(
        &self,
        label: &str,
        layout: &BindGroupLayout,
        buffers: [(u32, &Buffer); N],
    ) -> BindGroup {
        self.bind_group(label, layout, &binding::buffers(buffers))
    }

    /// Bind one whole buffer, the sampled view and its sampler at slots 0..=2.
    fn bind_buffer_texture(
        &self,
        label: &str,
        layout: &BindGroupLayout,
        buffer: &Buffer,
        view: &TextureView,
        sampler: &wgpu::Sampler,
    ) -> BindGroup {
        self.bind_group(label, layout, &binding::buffer_texture_sampler(buffer, view, sampler))
    }

    /// Use the same sampled slots and a second texture view at slot 3.
    fn bind_buffer_texture_pair(
        &self,
        label: &str,
        layout: &BindGroupLayout,
        buffer: &Buffer,
        first: &TextureView,
        sampler: &wgpu::Sampler,
        second: &TextureView,
    ) -> BindGroup {
        let entries = binding::buffer_texture_sampler_view(buffer, first, sampler, second);
        self.bind_group(label, layout, &entries)
    }

    fn linear_sampler(&self, label: &str, mipmap: wgpu::FilterMode) -> wgpu::Sampler {
        self.borrow().create_sampler(&descriptor::linear_sampler(label, mipmap))
    }

    fn deterministic_sampler(
        &self,
        label: &str,
        filter: wgpu::FilterMode,
        mipmap: wgpu::FilterMode,
    ) -> wgpu::Sampler {
        self.borrow().create_sampler(&descriptor::deterministic_sampler(label, filter, mipmap))
    }

    buffer_roles! {
        tracked_storage_buffer => BufferUsages::STORAGE,
        tracked_storage_upload => BufferUsages::COPY_DST | BufferUsages::STORAGE,
        tracked_storage_transfer => BufferUsages::COPY_DST |
            BufferUsages::COPY_SRC |
            BufferUsages::STORAGE,
        tracked_vertex_upload => BufferUsages::VERTEX | BufferUsages::COPY_DST,
        tracked_index_upload => BufferUsages::INDEX | BufferUsages::COPY_DST,
        tracked_uniform_upload => BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        tracked_query_resolve => BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
    }

    #[track_caller]
    fn tracked_readback(&self, label: &str, size: u64) -> Result<TrackedBuffer, RenderError> {
        super::resource_tracker::tracked_readback_buffer(self.borrow(), label, size)
    }

    texture_roles! {
        /// A sampled image initialized by a copy into its single mip level.
        tracked_sampled_upload => texture_usage::SAMPLED_UPLOAD,
        tracked_sampled_target => texture_usage::SAMPLED_TARGET,
        tracked_sampled_readback_target => texture_usage::SAMPLED_TARGET_READBACK,
        tracked_readback_target => texture_usage::READBACK_TARGET,
        tracked_sampled_storage => texture_usage::SAMPLED_STORAGE,
        tracked_storage_readback => texture_usage::STORAGE_READBACK,
        tracked_attachment => wgpu::TextureUsages::RENDER_ATTACHMENT,
        tracked_sampled_texture => wgpu::TextureUsages::TEXTURE_BINDING,
        tracked_sampled_target_transfer => texture_usage::SAMPLED_TARGET_TRANSFER,
        tracked_sampled_storage_readback => texture_usage::SAMPLED_STORAGE_READBACK,
        tracked_storage_texture => wgpu::TextureUsages::STORAGE_BINDING,
        tracked_sampled_transfer => texture_usage::SAMPLED_TRANSFER,
        tracked_storage_target_transfer => texture_usage::STORAGE_TARGET_TRANSFER,
        tracked_storage_target_readback => texture_usage::STORAGE_TARGET_READBACK,
        #[cfg(feature = "extension-module")]
        tracked_transfer_texture => texture_usage::TRANSFER,
    }
}

impl DeviceSetup for Device {}

/// Copies between the first bytes of two buffers.
pub(crate) trait EncoderCopies {
    fn copy_buffer_prefix(&mut self, source: &Buffer, target: &Buffer, bytes: u64);
}

impl EncoderCopies for wgpu::CommandEncoder {
    fn copy_buffer_prefix(&mut self, source: &Buffer, target: &Buffer, bytes: u64) {
        self.copy_buffer_to_buffer(source, 0, target, 0, bytes);
    }
}

/// Begin passes whose timestamps and occlusion queries are managed separately.
pub(crate) trait RenderPassExt {
    fn render_pass<'pass>(
        &'pass mut self,
        label: &str,
        colors: &[Option<wgpu::RenderPassColorAttachment<'pass>>],
        depth: Option<wgpu::RenderPassDepthStencilAttachment<'pass>>,
    ) -> wgpu::RenderPass<'pass>;

    fn single_color_pass<'pass>(
        &'pass mut self,
        label: &str,
        view: &'pass TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> wgpu::RenderPass<'pass> {
        self.color_pass(label, &[Some(color_attachment(view, load))])
    }

    fn depth_pass<'pass>(
        &'pass mut self,
        label: &str,
        view: &'pass TextureView,
        load: wgpu::LoadOp<f32>,
    ) -> wgpu::RenderPass<'pass> {
        self.render_pass(label, &[], Some(depth_attachment(view, load)))
    }

    fn color_pass<'pass>(
        &'pass mut self,
        label: &str,
        colors: &[Option<wgpu::RenderPassColorAttachment<'pass>>],
    ) -> wgpu::RenderPass<'pass> {
        self.render_pass(label, colors, None)
    }
}

impl RenderPassExt for wgpu::CommandEncoder {
    fn render_pass<'pass>(
        &'pass mut self,
        label: &str,
        colors: &[Option<wgpu::RenderPassColorAttachment<'pass>>],
        depth: Option<wgpu::RenderPassDepthStencilAttachment<'pass>>,
    ) -> wgpu::RenderPass<'pass> {
        self.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: colors,
            depth_stencil_attachment: depth,
            ..Default::default()
        })
    }
}

pub(crate) mod descriptor {
    pub(crate) use crate::core::texture_layout::image_data_layout;
    use wgpu::{
        BindGroupLayout, BlendState, BufferUsages, ColorTargetState, FilterMode, SamplerDescriptor,
        Texture, TextureFormat, TextureView, VertexAttribute, VertexBufferLayout,
    };

    pub(crate) const CUBE_FACE_COUNT: u32 = 6;

    pub(crate) fn labeled_view_descriptor(label: &str) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            label: Some(label),
            ..Default::default()
        }
    }

    pub(crate) fn mip_chain(
        label: Option<&str>,
        size: wgpu::Extent3d,
        mip_level_count: u32,
        format: TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::TextureDescriptor<'_> {
        wgpu::TextureDescriptor {
            label,
            size,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        }
    }

    #[cfg(any(feature = "enable-hdr-offscreen", feature = "extension-module"))]
    pub(crate) fn render_attachment(
        label: &str,
        size: wgpu::Extent3d,
        sample_count: u32,
        format: TextureFormat,
    ) -> wgpu::TextureDescriptor<'_> {
        wgpu::TextureDescriptor {
            sample_count,
            ..mip_chain(Some(label), size, 1, format, wgpu::TextureUsages::RENDER_ATTACHMENT)
        }
    }

    #[cfg(feature = "extension-module")]
    pub(crate) fn formatted_2d_view(
        label: &str,
        format: TextureFormat,
    ) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..labeled_view_descriptor(label)
        }
    }

    pub(crate) fn cube_view_descriptor(
        label: &str,
        format: TextureFormat,
        mip_level_count: Option<u32>,
    ) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            mip_level_count,
            array_layer_count: Some(CUBE_FACE_COUNT),
            ..labeled_view_descriptor(label)
        }
    }

    pub(crate) fn single_mip_array_view(
        label: &str,
        format: TextureFormat,
        layers: u32,
    ) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            mip_level_count: Some(1),
            array_layer_count: Some(layers),
            ..labeled_view_descriptor(label)
        }
    }

    /// Buffer side of a rectangular image copy starting at byte zero.
    pub(crate) fn image_copy_buffer(
        buffer: &wgpu::Buffer,
        bytes_per_row: u32,
        rows_per_image: u32,
    ) -> wgpu::ImageCopyBuffer<'_> {
        wgpu::ImageCopyBuffer {
            buffer,
            layout: image_data_layout(bytes_per_row, rows_per_image),
        }
    }

    /// Full mip face or layer, starting at its top left.
    pub(crate) fn image_layer(
        texture: &wgpu::Texture,
        mip_level: u32,
        layer: u32,
    ) -> wgpu::ImageCopyTexture<'_> {
        wgpu::ImageCopyTexture {
            mip_level,
            origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
            ..texture.as_image_copy()
        }
    }

    pub(crate) fn image_copy_aspect(
        texture: &wgpu::Texture,
        aspect: wgpu::TextureAspect,
    ) -> wgpu::ImageCopyTexture<'_> {
        wgpu::ImageCopyTexture {
            aspect,
            ..texture.as_image_copy()
        }
    }

    /// Row layout for callers that require both dimensions to be nonzero.
    #[track_caller]
    pub(crate) fn nonzero_image_data_layout(
        bytes_per_row: u32,
        rows_per_image: u32,
    ) -> wgpu::ImageDataLayout {
        use std::num::NonZeroU32;
        image_data_layout(
            NonZeroU32::new(bytes_per_row).unwrap().get(),
            NonZeroU32::new(rows_per_image).unwrap().get(),
        )
    }

    pub(crate) fn buffer_init<'a>(
        label: &'a str,
        contents: &'a [u8],
        usage: BufferUsages,
    ) -> wgpu::util::BufferInitDescriptor<'a> {
        wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        }
    }

    /// A labeled sampler with wgpu's default addressing and filtering.
    pub(crate) fn labeled_sampler(label: &str) -> wgpu::SamplerDescriptor<'_> {
        wgpu::SamplerDescriptor {
            label: Some(label),
            ..Default::default()
        }
    }

    /// Apply the canonical-path filter policy to all three sampler filters.
    pub(crate) fn deterministic_sampler(
        label: &str,
        filter: wgpu::FilterMode,
        mipmap_filter: wgpu::FilterMode,
    ) -> wgpu::SamplerDescriptor<'_> {
        use crate::core::gpu::deterministic_filter_mode;
        wgpu::SamplerDescriptor {
            label: Some(label),
            mag_filter: deterministic_filter_mode(filter),
            min_filter: deterministic_filter_mode(filter),
            mipmap_filter: deterministic_filter_mode(mipmap_filter),
            ..Default::default()
        }
    }

    pub(crate) fn height_sampler(label: &str, filterable: bool) -> wgpu::SamplerDescriptor<'_> {
        if filterable {
            linear_sampler(label, wgpu::FilterMode::Nearest)
        } else {
            labeled_sampler(label)
        }
    }

    /// Trilinear material and cloud textures repeat along every axis.
    pub(crate) fn repeating_sampler(label: &str) -> SamplerDescriptor<'_> {
        SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            ..linear_sampler(label, FilterMode::Linear)
        }
    }

    /// Spherical images wrap in longitude only.
    pub(crate) fn longitude_sampler(label: &str) -> SamplerDescriptor<'_> {
        SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            ..linear_sampler(label, FilterMode::Nearest)
        }
    }

    /// Linearly filtered depth comparison for the native shadow maps.
    pub(crate) fn comparison_sampler(label: &str) -> SamplerDescriptor<'_> {
        SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..linear_sampler(label, FilterMode::Nearest)
        }
    }

    /// The default clamped sampler with linear minification and magnification.
    pub(crate) fn linear_sampler(label: &str, mipmap_filter: FilterMode) -> SamplerDescriptor<'_> {
        wgpu::SamplerDescriptor {
            label: Some(label),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter,
            ..Default::default()
        }
    }

    /// A labeled compute pass with no automatic timestamp writes.
    pub(crate) fn compute_pass(label: &str) -> wgpu::ComputePassDescriptor<'_> {
        wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        }
    }

    /// A labeled pipeline layout with no push constants.
    pub(crate) fn pipeline_layout<'a>(
        label: &'a str,
        bind_group_layouts: &'a [&'a BindGroupLayout],
    ) -> wgpu::PipelineLayoutDescriptor<'a> {
        wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts,
            push_constant_ranges: &[],
        }
    }

    pub(crate) fn compute_pipeline<'a>(
        label: &'a str,
        layout: Option<&'a wgpu::PipelineLayout>,
        module: &'a wgpu::ShaderModule,
        entry_point: &'a str,
    ) -> wgpu::ComputePipelineDescriptor<'a> {
        wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout,
            module,
            entry_point,
        }
    }

    pub(crate) fn compute_main<'a>(
        label: &'a str,
        layout: Option<&'a wgpu::PipelineLayout>,
        module: &'a wgpu::ShaderModule,
    ) -> wgpu::ComputePipelineDescriptor<'a> {
        compute_pipeline(label, layout, module, "main")
    }

    /// Configure only the depth test, leaving stencil and depth bias disabled.
    pub(crate) fn depth_test(
        format: TextureFormat,
        depth_write_enabled: bool,
        depth_compare: wgpu::CompareFunction,
    ) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format,
            depth_write_enabled,
            depth_compare,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }
    }

    pub(crate) fn vertex_layout<T>(attributes: &[VertexAttribute]) -> VertexBufferLayout<'_> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<T>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes,
        }
    }

    pub(crate) fn instance_layout<T>(attributes: &[VertexAttribute]) -> VertexBufferLayout<'_> {
        wgpu::VertexBufferLayout {
            step_mode: wgpu::VertexStepMode::Instance,
            ..vertex_layout::<T>(attributes)
        }
    }

    /// Interleaved position, UV and normal for the procedural surfaces.
    pub(crate) fn surface_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x3];
        vertex_layout::<[f32; 8]>(&ATTRIBUTES)
    }

    pub(crate) fn rgb(r: f64, g: f64, b: f64) -> wgpu::Color {
        wgpu::Color { r, g, b, a: 1.0 }
    }

    pub(crate) fn depth_view(label: &str) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            label: Some(label),
            format: Some(TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        }
    }

    pub(crate) fn depth_layer(label: &str, layer: u32) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            base_array_layer: layer,
            array_layer_count: Some(1),
            mip_level_count: Some(1),
            ..depth_view(label)
        }
    }

    pub(crate) fn cascade_views(texture: &Texture, layers: u32, prefix: &str) -> Vec<TextureView> {
        crate::util::map_collect(0..layers, |i| {
            texture.create_view(&depth_layer(&format!("{prefix}{i}"), i))
        })
    }

    pub(crate) fn shadow_sampler(label: &str) -> wgpu::SamplerDescriptor<'_> {
        use wgpu::FilterMode::{Linear, Nearest};
        wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..deterministic_sampler(label, Linear, Nearest)
        }
    }

    pub(crate) fn depth_array(label: &str, layers: u32) -> wgpu::TextureViewDescriptor<'_> {
        wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(layers),
            mip_level_count: Some(1),
            ..depth_view(label)
        }
    }

    pub(crate) fn vertex_stage<'a>(
        module: &'a wgpu::ShaderModule,
        entry_point: &'a str,
        buffers: &'a [wgpu::VertexBufferLayout<'a>],
    ) -> wgpu::VertexState<'a> {
        wgpu::VertexState { module, entry_point, buffers }
    }

    pub(crate) fn fragment_stage<'a>(
        module: &'a wgpu::ShaderModule,
        entry_point: &'a str,
        targets: &'a [Option<ColorTargetState>],
    ) -> wgpu::FragmentState<'a> {
        wgpu::FragmentState { module, entry_point, targets }
    }

    /// A single-sample, depth-free triangle pass with vertices generated by the shader.
    pub(crate) fn fullscreen_pipeline(
        device: &wgpu::Device,
        label: &str,
        layout: Option<&wgpu::PipelineLayout>,
        module: &wgpu::ShaderModule,
        vertex_entry: &str,
        fragment_entry: &str,
        target: impl Into<ColorTargetState>,
    ) -> wgpu::RenderPipeline {
        let targets = [Some(target.into())];
        let descriptor = wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout,
            vertex: vertex_stage(module, vertex_entry, &[]),
            fragment: Some(fragment_stage(module, fragment_entry, &targets)),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        };
        crate::core::shader_registry::create_render_pipeline_scoped(device, &descriptor)
    }

    pub(crate) fn fullscreen_main(
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        target: impl Into<ColorTargetState>,
    ) -> wgpu::RenderPipeline {
        fullscreen_pipeline(device, label, Some(layout), module, "vs_main", "fs_main", target)
    }

    pub(crate) fn blend_add(src_factor: wgpu::BlendFactor, dst_factor: wgpu::BlendFactor) -> wgpu::BlendState {
        let component = wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        wgpu::BlendState {
            color: component,
            alpha: component,
        }
    }

    pub(crate) fn additive_target(format: TextureFormat) -> ColorTargetState {
        blended_color_target(format, blend_add(wgpu::BlendFactor::One, wgpu::BlendFactor::One))
    }

    /// Back-face-culled mesh triangles with a color pass and a 32-bit depth buffer.
    pub(crate) fn mesh_color_pipeline<'a>(
        label: &'a str,
        layout: &'a wgpu::PipelineLayout,
        vertex: wgpu::VertexState<'a>,
        fragment: wgpu::FragmentState<'a>,
        depth_write_enabled: bool,
        depth_compare: wgpu::CompareFunction,
    ) -> wgpu::RenderPipelineDescriptor<'a> {
        wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex,
            fragment: Some(fragment),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(depth_test(
                wgpu::TextureFormat::Depth32Float, depth_write_enabled, depth_compare,
            )),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        }
    }

    pub(crate) fn blended_color_target(
        format: TextureFormat,
        blend: BlendState,
    ) -> ColorTargetState {
        ColorTargetState {
            blend: Some(blend),
            ..format.into()
        }
    }
}

pub(crate) fn unmapped_buffer_descriptor(
    label: &str,
    size: wgpu::BufferAddress,
    usage: BufferUsages,
) -> wgpu::BufferDescriptor<'_> {
    wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    }
}

pub(crate) fn color_attachment(
    view: &TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        ops: wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        },
    }
}

pub(crate) fn depth_attachment(
    view: &TextureView,
    load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

/// Descriptor for a single-layer, single-sample 2D texture with one mip level.
pub(crate) fn texture_2d_descriptor(
    label: &str,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureDescriptor<'_> {
    single_level_texture_descriptor(
        label,
        extent_2d(width, height),
        wgpu::TextureDimension::D2,
        format,
        usage,
    )
}

/// A texture with one mip, one sample and no alternative view formats.
pub(crate) fn single_level_texture_descriptor(
    label: &str,
    size: wgpu::Extent3d,
    dimension: wgpu::TextureDimension,
    format: TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureDescriptor<'_> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format,
        usage,
        view_formats: &[],
    }
}

/// Common texture format used throughout the renderer
pub const RENDER_TARGET_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

/// Opaque handle for higher-level GPU resource tracking.
#[derive(Debug, Clone, Copy)]
pub struct GpuResourceId(pub u32);

/// GPU buffer descriptor with common defaults
#[derive(Debug, Clone)]
pub struct GpuBufferDesc {
    pub label: Option<String>,
    pub size: u64,
    pub usage: BufferUsages,
}

impl GpuBufferDesc {
    /// Create a new buffer descriptor
    pub fn new(size: u64, usage: BufferUsages) -> Self {
        Self {
            label: None,
            size,
            usage,
        }
    }

    /// Set a debug label
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}
