use crate::core::gpu_types::labeled_encoder;
use super::*;
use crate::core::error::RenderResult;

pub(super) fn dispatch(resources: &DispatchResources, width: u32, height: u32) -> RenderResult<()> {
    use crate::core::gpu_types::descriptor;
    let g = try_ctx()?;
    let mut enc = labeled_encoder(&g.device, "pt-encoder");

    {
        let mut cpass = enc.begin_compute_pass(&descriptor::compute_pass("pt-cpass"));
        cpass.set_pipeline(&resources.pipeline);
        cpass.set_bind_group(0, &resources.bg0, &[]);
        cpass.set_bind_group(1, &resources.bg1, &[]);
        cpass.set_bind_group(2, &resources.bg2, &[]);
        cpass.set_bind_group(3, &resources.bg3, &[]);
        cpass.set_bind_group(4, &resources.bg4, &[]);
        cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
    }

    g.queue.submit([enc.finish()]);
    crate::core::gpu::wait_for_device_idle(&g.device);
    Ok(())
}
