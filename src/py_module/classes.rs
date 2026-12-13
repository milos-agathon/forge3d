use super::super::*;
use crate::py_types::*;

macro_rules! add_classes {
    ($module:ident; $($(#[$attr:meta])* $class:ty),+ $(,)?) => {
        $(
            $(#[$attr])*
            $module.add_class::<$class>()?;
        )+
    };
}

pub(crate) fn register_py_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_classes! { m;
        PyScreenSpaceGI,
        crate::core::session::Session,
        crate::colormap::colormap1d::Colormap1D,
        crate::core::overlay_layer::OverlayLayer,
        crate::core::raster_recipe::ResidentRasterRecipe,
        crate::py_types::PyAtmosphereLutHandle,
        crate::terrain::render_params::TerrainRenderParams,
        crate::py_functions::chronos::CompiledFrame,
        crate::terrain::renderer::TerrainRenderer,
        crate::render::material_set::MaterialSet,
        crate::lighting::ibl_wrapper::IBL,
        crate::scene::Scene,
        crate::terrain::TerrainSpike,
        crate::lighting::PyLight, crate::lighting::PyMaterialShading,
        crate::lighting::PyShadowSettings, crate::lighting::PyGiSettings,
        crate::lighting::PyAtmosphere, crate::lighting::PySSAOSettings,
        crate::lighting::PySSGISettings, crate::lighting::PySSRSettings,
        crate::lighting::PySkySettings, crate::lighting::PyVolumetricSettings,
        crate::lighting::py_bindings::PySunPosition,
        AovFrame, Frame, HdrFrame, OfflineBatchResult, OfflineMetrics, PySdfPrimitive, PySdfScene,
        PySdfSceneBuilder, PyPickResult, PyTerrainQueryResult, PySelectionStyle, PyRichPickResult,
        PyHighlightStyle, PyLassoState, PyHeightfieldHit, PyPointBuffer,
        #[cfg(feature = "splat-fusion")]
        crate::py_functions::splat::PyGaussianSplatCloud,
        crate::animation::CameraKeyframe, crate::animation::CameraAnimation,
        crate::animation::CameraState,
        crate::labels::py_bindings::PyLabelStyle, crate::labels::py_bindings::PyLabelFlags,
        crate::labels::py_bindings::PyLabelRationale,
        crate::labels::py_bindings::PyLabelDepthHostAllocation,
        crate::smoke::py::PySmokeDomain, crate::smoke::py::PySmokeEmitter,
        crate::smoke::py::PySmokeStepSettings, crate::smoke::py::PySmokeRenderSettings,
        crate::gis::RasterInfo, crate::gis::VectorInfo, crate::gis::AffineTransform,
        crate::gis::CrsTransform,
        crate::py_functions::mesh_bvh::GpuMeshHandle,
    }
    Ok(())
}
