use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, tracked_create_texture};
use crate::viewer::{viewer_struct::SkySnapshotResources, Viewer};

impl Viewer {
    /// Cache the dimension-specific sky resources used only for snapshots.
    ///
    /// Snapshot camera state must not share the window camera buffer: queue
    /// writes are observed when submitted commands execute, so two writes to
    /// one buffer before submission can make both sky passes see the last one.
    pub(crate) fn ensure_snapshot_sky_resources(
        &mut self,
        width: u32,
        height: u32,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::binding;
        return_if! {
            self
                .sky_snapshot_cache
                .as_ref()
                .is_some_and(|cache| cache.width == width && cache.height == height) => Ok(()),
        }

        let camera_data = [0.0_f32; 72];
        let camera = tracked_updatable_uniform_buffer(
            &self.device,
            "viewer.sky.snapshot.camera",
            bytemuck::cast_slice(&camera_data),
        )?;
        let output = tracked_create_texture(
            &self.device,
            &crate::viewer::init::sky_output_descriptor(width, height),
        )?;
        let output_view = output.default_view();
        let compute_bind_group = binding::group!(
            self.device, "viewer.sky.snapshot.compute_bg", &self.sky_resources.sky_bind_group_layout0;
            buffer 0 => self.sky_resources.sky_params, texture 1 => &output_view,
        );
        let camera_bind_group = self.device.bind_buffers(
            "viewer.sky.snapshot.camera_bg", &self.sky_resources.sky_bind_group_layout1,
            [(0, &camera)],
        );
        let present_bind_group = self.device.bind_group(
            "viewer.sky.snapshot.present_bg", &self.sky_resources.sky_present_bind_group_layout,
            &binding::texture_sampler(&output_view, &self.sky_resources.sky_present_sampler),
        );
        self.sky_snapshot_cache = Some(SkySnapshotResources {
            width,
            height,
            camera,
            _output: output,
            output_view,
            compute_bind_group,
            camera_bind_group,
            present_bind_group,
        });
        Ok(())
    }
}
