use crate::core::{error::runtime_context, gpu_types::labeled_encoder};
use crate::core::screen_space_effects::ScreenSpaceEffect as SSE;
use super::super::*;

// P5: Screen-space GI Python bindings
#[pyclass(module = "forge3d._forge3d", name = "ScreenSpaceGI")]
pub struct PyScreenSpaceGI {
    gpu_generation: Arc<crate::core::gpu::GpuGeneration>,
    manager: crate::core::screen_space_effects::ScreenSpaceEffectsManager,
    width: u32,
    height: u32,
}

impl PyScreenSpaceGI {
    fn enable(&mut self, effect: SSE, context: &'static str) -> PyResult<()> {
        let g = self.gpu_generation.checked_lease()?;
        self.manager.enable_effect(g.device.as_ref(), effect).map_err(runtime_context(context))
    }
}

#[pymethods]
impl PyScreenSpaceGI {
    #[new]
    #[pyo3(signature = (width=1280, height=720))]
    pub fn new(width: u32, height: u32) -> PyResult<Self> {
        let g = crate::core::gpu::try_ctx_generation()?;
        let manager = crate::core::screen_space_effects::ScreenSpaceEffectsManager::new(
            g.device.as_ref(),
            width,
            height,
        ).map_err(runtime_context("failed to create GI manager"))?;
        g.check_handle()?;
        Ok(Self {
            gpu_generation: g,
            manager,
            width,
            height,
        })
    }

    /// Enable SSAO
    pub fn enable_ssao(&mut self) -> PyResult<()> {
        self.enable(SSE::SSAO, "enable_ssao failed")
    }

    /// Enable SSGI
    pub fn enable_ssgi(&mut self) -> PyResult<()> {
        self.enable(SSE::SSGI, "enable_ssgi failed")
    }

    /// Enable SSR
    pub fn enable_ssr(&mut self) -> PyResult<()> {
        self.enable(SSE::SSR, "enable_ssr failed")
    }

    /// Disable an effect by name: "ssao", "ssgi", or "ssr"
    pub fn disable(&mut self, effect: &str) -> PyResult<()> {
        let eff = match effect.to_lowercase().as_str() {
            "ssao" => SSE::SSAO,
            "ssgi" => SSE::SSGI,
            "ssr" => SSE::SSR,
            _ => return Err(PyValueError::new_err(format!("unknown effect: {effect}"))),
        };
        self.manager.disable_effect(eff);
        Ok(())
    }

    /// Resize underlying GBuffer to a new size
    pub fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        let g = self.gpu_generation.checked_lease()?;
        self.manager
            .gbuffer_mut()
            .resize(g.device.as_ref(), width, height).map_err(runtime_context("resize failed"))?;
        assign_fields!(self; locals => width, height);
        Ok(())
    }

    /// Execute enabled GI passes for the current frame
    pub fn execute(&mut self) -> PyResult<()> {
        let g = self.gpu_generation.checked_lease()?;
        let mut encoder = labeled_encoder(&g.device, "PyScreenSpaceGI.execute");
        self.manager
            .execute(g.device.as_ref(), &mut encoder, None, None)
            .map_err(runtime_context("execute failed"))?;
        g.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
