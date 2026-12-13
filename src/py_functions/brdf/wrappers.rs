use super::{
    render::{parse_tile_model, render_brdf_tile_impl},
    *,
};
use crate::offscreen::brdf_tile::{BrdfTileOverrides, BrdfTileRenderRequest};

macro_rules! brdf_tile_binding {
    ($name:ident, [$($extra:ident: $ty:ty = $default:tt),*], $light_dir:expr, $debug_kind:expr) => {
        py_signature! { raw
        #[cfg(feature = "extension-module")]
        #[pyfunction]
        pub(crate) fn $name<'py>(
            #[python] py: Python<'py>,
            model: [&str],
            roughness: [f32],
            width: [u32],
            height: [u32],
            ndf_only: [bool] = [false],
            g_only: [bool] = [false],
            dfg_only: [bool] = [false],
            spec_only: [bool] = [false],
            roughness_visualize: [bool] = [false],
            exposure: [f32] = [1.0],
            light_intensity: [f32] = [0.8],
            base_color: [(f32, f32, f32)] = [(0.5, 0.5, 0.5)],
            clearcoat: [f32] = [0.0],
            clearcoat_roughness: [f32] = [0.0],
            sheen: [f32] = [0.0],
            sheen_tint: [f32] = [0.0],
            specular_tint: [f32] = [0.0],
            debug_dot_products: [bool] = [false],
            debug_lambert_only: [bool] = [false],
            debug_diffuse_only: [bool] = [false],
            debug_d: [bool] = [false],
            debug_spec_no_nl: [bool] = [false],
            debug_energy: [bool] = [false],
            debug_angle_sweep: [bool] = [false],
            debug_angle_component: [u32] = [2],
            debug_no_srgb: [bool] = [false],
            output_mode: [u32] = [1],
            metallic_override: [f32] = [0.0],
            mode: [Option<&str>] = [None],
            wi3_debug_mode: [u32] = [0],
            wi3_debug_roughness: [f32] = [0.0],
            sphere_sectors: [u32] = [64],
            sphere_stacks: [u32] = [32],
            $($extra: [$ty] = [$default],)*
            certificate: [Option<Bound<'py, PyAny>>] = [None],
            cache: [Option<Bound<'py, PyAny>>] = [None],
        ) -> PyResult<Bound<'py, PyArray3<u8>>> {
            let _ = cache;
            let model_u32 = parse_tile_model(model)?;
            let light_dir: Option<(f32, f32, f32)> = $light_dir;
            let debug_kind: u32 = $debug_kind;
            let overrides = BrdfTileOverrides {
                light_dir: light_dir.map(|(x, y, z)| [x, y, z]),
                debug_kind: Some(debug_kind.min(3)),
            };
            let request = BrdfTileRenderRequest {
                model_u32,
                roughness,
                width,
                height,
                ndf_only,
                g_only,
                dfg_only,
                spec_only,
                roughness_visualize,
                exposure,
                light_intensity,
                base_color: [base_color.0, base_color.1, base_color.2],
                clearcoat,
                clearcoat_roughness,
                sheen,
                sheen_tint,
                specular_tint,
                debug_dot_products,
                debug_lambert_only,
                debug_diffuse_only,
                debug_d,
                debug_spec_no_nl,
                debug_energy,
                debug_angle_sweep,
                debug_angle_component,
                debug_no_srgb,
                output_mode,
                metallic_override,
                wi3_debug_mode,
                wi3_debug_roughness,
                sphere_sectors,
                sphere_stacks,
                overrides,
            };
            render_brdf_tile_impl(py, request, mode, certificate.as_ref())
        }
        }
    };
}

brdf_tile_binding!(render_brdf_tile, [], None, 0);
brdf_tile_binding!(
    render_brdf_tile_overrides,
    [light_dir: Option<(f32, f32, f32)> = None, debug_kind: u32 = 0],
    light_dir,
    debug_kind
);
