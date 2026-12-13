use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use super::*;
use crate::core::{gpu_types::binding, resource_tracker::{tracked_create_texture, TrackedTexture}};

const HZB_BUILD_SOURCE: &str = include_str!("../../shaders/hzb_build.wgsl");

/// Hierarchical Z-Buffer depth pyramid for accelerated occlusion queries
pub struct HzbPyramid {
    pub(crate) tex: TrackedTexture,
    pub(crate) mip_count: u32,
    width: u32,
    height: u32,
    bgl_copy: BindGroupLayout,
    bgl_down: BindGroupLayout,
    pipe_copy: ComputePipeline,
    pipe_down: ComputePipeline,
    linear_depth: bool,
}

pub(crate) struct PreparedHzbTargets {
    tex: TrackedTexture,
    mip_count: u32,
    width: u32,
    height: u32,
}

impl HzbPyramid {
    pub(crate) fn new(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        Self::new_with_copy_entry(device, width, height, "cs_copy", false)
    }

    pub(crate) fn new_max_reduced(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        Self::new_with_copy_entry(device, width, height, "cs_copy_max_reduce", false)
    }

    pub(crate) fn new_linear(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        Self::new_with_copy_entry(device, width, height, "cs_copy", true)
    }

    pub(crate) fn prepare_resize(
        &self,
        device: &Device,
        width: u32,
        height: u32,
    ) -> RenderResult<PreparedHzbTargets> {
        Self::allocate_targets(device, width, height)
    }

    pub(crate) fn install_resize(&mut self, prepared: PreparedHzbTargets) {
        assign_fields!(self; from prepared => tex, mip_count, width, height);
    }

    fn allocate_targets(
        device: &Device,
        width: u32,
        height: u32,
    ) -> RenderResult<PreparedHzbTargets> {
        use crate::core::gpu_types::extent_2d;
        let mip_count = crate::core::mipmap::calculate_mip_levels(width, height).max(1);
        let tex = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::mip_chain(
                Some("p5.hzb.pyramid"), extent_2d(width, height),
                mip_count, TextureFormat::R32Float,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::STORAGE_BINDING
                    | TextureUsages::COPY_SRC,
            ),
        )?;
        Ok(PreparedHzbTargets {
            tex,
            mip_count,
            width,
            height,
        })
    }

    fn new_with_copy_entry(
        device: &Device,
        width: u32,
        height: u32,
        copy_entry: &str,
        linear: bool,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let PreparedHzbTargets { tex, mip_count, .. } =
            Self::allocate_targets(device, width, height)?;

        let source = select_value!(linear =>
            linear_depth_source(); otherwise HZB_BUILD_SOURCE.to_owned());
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            select_value!(linear => "concordia.hzb.shader"; otherwise "p5.hzb.build.shader"),
            &source,
        );

        let bgl_copy = device.bind_group_layout(
            "p5.hzb.bgl.copy",
            &[
                gpu_layout::layout_entry(
                    0,
                    ShaderStages::COMPUTE,
                    BindingType::Texture {
                        sample_type: if linear {
                            TextureSampleType::Float { filterable: false }
                        } else {
                            TextureSampleType::Depth
                        },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout::compute::write_only_texture_2d(1, TextureFormat::R32Float),
            ],
        );

        let bgl_down = device.bind_group_layout(
            "p5.hzb.bgl.down",
            &[
                layout::compute::unfilterable_texture_2d(0),
                layout::compute::write_only_texture_2d(1, TextureFormat::R32Float),
                layout::compute::uniform(2),
            ],
        );

        let pl_copy = device.pipeline_layout("p5.hzb.pl.copy", &[&bgl_copy]);
        let pl_down = device.pipeline_layout("p5.hzb.pl.down", &[&bgl_down]);
        let pipe_copy = crate::core::shader_registry::create_compute_pipeline_scoped(
            device,
            &descriptor::compute_pipeline("p5.hzb.pipe.copy", Some(&pl_copy), &shader, copy_entry),
        );
        let pipe_down = device.compute_entry("p5.hzb.pipe.down", &pl_down, &shader, "cs_downsample");
        Ok(Self {
            tex,
            mip_count,
            width,
            height,
            bgl_copy,
            bgl_down,
            pipe_copy,
            pipe_down,
            linear_depth: linear,
        })
    }

    /// Build HZB from a source DEPTH view (mip 0), limiting to `levels` mips (including level 0).
    /// Produces a pyramid in `self.tex` up to the requested number of levels.
    pub fn build_n(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        src_depth: &TextureView,
        levels: u32,
        reversed_z: bool,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        crate::core::shader_registry::record_shader_use(if self.linear_depth {
            "concordia.hzb.shader"
        } else {
            "p5.hzb.build.shader"
        });
        // Copy/reduce depth into HZB level 0.
        let dst0 = self.tex.create_view(&TextureViewDescriptor {
            label: Some("p5.hzb.mip0"),
            dimension: Some(TextureViewDimension::D2),
            mip_level_count: Some(1),
            array_layer_count: Some(1),
            ..Default::default()
        });
        let bg_copy = binding::group!(device, "p5.hzb.bg.copy", &self.bgl_copy;
            texture 0 => src_depth, texture 1 => &dst0,
        );
        let mut pass0 = encoder.begin_compute_pass(&descriptor::compute_pass("p5.hzb.pass.copy"));
        pass0.set_pipeline(&self.pipe_copy);
        pass0.set_bind_group(0, &bg_copy, &[]);
        let mut level_w = self.width;
        let mut level_h = self.height;
        let gx0 = level_w.div_ceil(8);
        let gy0 = level_h.div_ceil(8);
        pass0.dispatch_workgroups(gx0, gy0, 1);
        drop(pass0);

        // Downsample chain up to requested levels
        let build_to = levels.min(self.mip_count).saturating_sub(1);
        // Create uniform buffer for reversed_z flag
        let reversed_z_val: u32 = if reversed_z { 1 } else { 0 };
        let params_buf = device.tracked_uniform("p5.hzb.params", &[reversed_z_val])?;
        for level in 1..=build_to {
            let src_view = self.tex.create_view(&TextureViewDescriptor {
                label: Some("p5.hzb.src.prev"),
                dimension: Some(TextureViewDimension::D2),
                base_mip_level: level - 1,
                mip_level_count: Some(1),
                array_layer_count: Some(1),
                ..Default::default()
            });
            let dst_view = self.tex.create_view(&TextureViewDescriptor {
                label: Some("p5.hzb.dst.curr"),
                dimension: Some(TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                array_layer_count: Some(1),
                ..Default::default()
            });
            let bg_down = binding::group!(device, "p5.hzb.bg.down", &self.bgl_down;
                texture 0 => &src_view,
                texture 1 => &dst_view,
                buffer 2 => params_buf,
            );
            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("p5.hzb.pass.down"));
            pass.set_pipeline(&self.pipe_down);
            pass.set_bind_group(0, &bg_down, &[]);
            level_w = (level_w / 2).max(1);
            level_h = (level_h / 2).max(1);
            let gx = (level_w + 7) / 8;
            let gy = (level_h + 7) / 8;
            pass.dispatch_workgroups(gx, gy, 1);
            drop(pass);
        }
        Ok(())
    }

    /// Build HZB from a source DEPTH view (mip 0). Produces a full pyramid in self.tex
    pub(crate) fn build(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        src_depth: &TextureView,
        reversed_z: bool,
    ) -> RenderResult<()> {
        self.build_n(device, encoder, src_depth, self.mip_count, reversed_z)
    }

    pub(crate) fn texture_view(&self) -> TextureView {
        self.tex.default_view()
    }
}

#[cfg(test)]
#[path = "hzb_tests.rs"]
mod tests;

pub(crate) fn linear_depth_source() -> String {
    HZB_BUILD_SOURCE
        .replace(
            "var depth_in: texture_depth_2d;",
            "var depth_in: texture_2d<f32>;",
        )
        .replace(
            "textureLoad(depth_in, gid.xy, 0)",
            "textureLoad(depth_in, gid.xy, 0).r",
        )
        .replace(
            "textureLoad(depth_in, vec2<u32>(x, y), 0)",
            "textureLoad(depth_in, vec2<u32>(x, y), 0).r",
        )
        // Background zero is a miss, not a near-plane occluder. Reduction is
        // over positive view depth, whose domain extends beyond NDC's [0,1].
        .replace(
            "vec4<f32>(depth, 0.0, 0.0, 0.0)",
            "vec4<f32>(select(depth, 3.402823466e38, depth == 0.0), 0.0, 0.0, 0.0)",
        )
        .replace(
            "select(1.0, 0.0, reversed)",
            "select(3.402823466e38, 0.0, reversed)",
        )
}
