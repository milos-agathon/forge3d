use anyhow::{ensure, Result};

use super::params::{normalize_light_dir, BrdfTileOverrides, DEFAULT_LIGHT_DIR};

macro_rules! brdf_tile_parameters {
    ($consumer:ident) => {
        $consumer! {
            model_u32: u32,
            roughness: f32,
            width: u32,
            height: u32,
            ndf_only: bool,
            g_only: bool,
            dfg_only: bool,
            spec_only: bool,
            roughness_visualize: bool,
            exposure: f32,
            light_intensity: f32,
            base_color: [f32; 3],
            clearcoat: f32,
            clearcoat_roughness: f32,
            sheen: f32,
            sheen_tint: f32,
            specular_tint: f32,
            debug_dot_products: bool,
            debug_lambert_only: bool,
            debug_diffuse_only: bool,
            debug_d: bool,
            debug_spec_no_nl: bool,
            debug_energy: bool,
            debug_angle_sweep: bool,
            debug_angle_component: u32,
            debug_no_srgb: bool,
            output_mode: u32,
            metallic_override: f32,
            wi3_debug_mode: u32,
            wi3_debug_roughness: f32,
            sphere_sectors: u32,
            sphere_stacks: u32,
        }
    };
}
pub(super) use brdf_tile_parameters;

macro_rules! tile_request {
    ($($field:ident: $ty:ty),+ $(,)?) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct BrdfTileRequest<O> {
            $(pub(crate) $field: $ty,)+
            pub(crate) overrides: O,
        }

        impl BrdfTileRenderRequest {
            fn with_prepared_overrides(self, light_dir: [f32; 3], debug_kind: u32) -> PreparedBrdfTileRequest {
                PreparedBrdfTileRequest {
                    $($field: self.$field,)+
                    overrides: PreparedOverrides { light_dir, debug_kind },
                }
            }
        }
    };
}
brdf_tile_parameters!(tile_request);

pub(crate) type BrdfTileRenderRequest = BrdfTileRequest<BrdfTileOverrides>;
pub(super) type PreparedBrdfTileRequest = BrdfTileRequest<PreparedOverrides>;

#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedOverrides {
    pub(super) light_dir: [f32; 3],
    pub(super) debug_kind: u32,
}

impl BrdfTileRenderRequest {
    pub(super) fn prepare(self) -> Result<PreparedBrdfTileRequest> {
        ensure!(
            self.width > 0 && self.height > 0,
            "tile dimensions must be positive"
        );
        ensure!(
            self.width <= 4096 && self.height <= 4096,
            "tile dimensions must be <= 4096 to avoid GPU timeouts"
        );
        ensure!(
            self.sphere_sectors >= 8 && self.sphere_sectors <= 1024,
            "sphere sectors must be in [8, 1024]"
        );
        ensure!(
            self.sphere_stacks >= 4 && self.sphere_stacks <= 512,
            "sphere stacks must be in [4, 512]"
        );
        ensure!(
            matches!(self.model_u32, 0 | 1 | 4 | 6),
            "invalid BRDF model index: {}. Allowed: 0(Lambert),1(Phong),4(GGX),6(Disney)",
            self.model_u32
        );

        let roughness = self.roughness.clamp(0.0, 1.0);
        let exposure = self.exposure.max(1e-6);
        let light_intensity = self.light_intensity.max(1e-6);
        let metallic = self.metallic_override.clamp(0.0, 1.0);
        let wi3_mode = self.wi3_debug_mode;
        let wi3_roughness = select_value!(wi3_mode != 0 =>
            self.wi3_debug_roughness.clamp(0.0, 1.0); otherwise roughness);
        let light_dir = self
            .overrides
            .light_dir
            .and_then(normalize_light_dir)
            .unwrap_or(DEFAULT_LIGHT_DIR);
        let debug_kind = match self.overrides.debug_kind.unwrap_or(0) {
            0 | 1 | 2 | 3 => self.overrides.debug_kind.unwrap_or(0),
            _ => 0,
        };

        Ok(PreparedBrdfTileRequest {
            roughness,
            exposure,
            light_intensity,
            metallic_override: metallic,
            wi3_debug_roughness: wi3_roughness,
            ..self.with_prepared_overrides(light_dir, debug_kind)
        })
    }
}

impl PreparedBrdfTileRequest {
    pub(super) fn expected_buffer_size(&self) -> usize {
        (self.height * self.width * 4) as usize
    }
}
