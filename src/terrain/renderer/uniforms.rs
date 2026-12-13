use super::*;

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ShadowPassUniforms {
    pub(super) light_view_proj: [[f32; 4]; 4],
    pub(super) terrain_params: [f32; 4],
    pub(super) grid_params: [f32; 4],
    pub(super) height_curve: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct OverlayUniforms {
    pub(super) params0: [f32; 4],
    pub(super) params1: [f32; 4],
    pub(super) params2: [f32; 4],
    pub(super) params3: [f32; 4],
    pub(super) params4: [f32; 4],
    pub(super) params5: [f32; 4],
    /// x=material slope bias, y=no-data threshold, z=no-data enabled,
    /// w=thematic raster.
    pub(super) params6: [f32; 4],
    pub(super) params7: [f32; 4],
    /// Original width and height of the categorical raster before GPU mip padding.
    pub(super) categorical_dimensions: [u32; 4],
}

crate::core::record_with_constructor! {
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub(super) struct FogUniforms {
        pub(super) params0: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) fog_inscatter: [f32; 4] = [1.0, 1.0, 1.0, 0.0],
        pub(super) sky_params0: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) sky_params1: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) aether_sun_direction: [f32; 4] = [0.0, 0.0, 1.0, 0.0],
        pub(super) aether_planet_lut: [f32; 4] = [6_360_000.0, 6_460_000.0, 2.0, 2.0],
        /// x=enabled, y/z=visible froxel width/height, w=froxel depth.
        pub(super) media_params: [f32; 4] = [0.0, 1.0, 1.0, 0.0],
        /// x=near, y=far, z=log(far/near), w=off-axis border.
        pub(super) media_depth: [f32; 4] = [0.1, 1.0, std::f32::consts::LN_10, 1.0],
    }

    pub(super) fn disabled();
}

crate::core::record_with_constructor! {
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub(super) struct MaterialLayerUniforms {
        pub(super) snow_params0: [f32; 4] = [2000.0, 500.0, 0.785, 0.262],
        pub(super) snow_params1: [f32; 4] = [0.3, 0.4, 0.0, 0.0],
        pub(super) snow_color: [f32; 4] = [0.95, 0.95, 0.98, 0.0],
        pub(super) snow_sss_tint: [f32; 4] = [1.0, 1.0, 1.0, 0.0],
        pub(super) rock_params: [f32; 4] = [0.785, 0.175, 0.8, 0.0],
        pub(super) rock_color: [f32; 4] = [0.35, 0.32, 0.28, 0.0],
        pub(super) rock_sss_tint: [f32; 4] = [1.0, 1.0, 1.0, 0.0],
        pub(super) wetness_params: [f32; 4] = [0.3, 0.5, 0.0, 0.0],
        pub(super) wetness_sss_tint: [f32; 4] = [1.0, 1.0, 1.0, 0.0],
        pub(super) variation_params0: [f32; 4] = [3.5, 18.0, 4.0, 0.0],
        pub(super) snow_variation: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) rock_variation: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) wetness_variation: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
        pub(super) map_flags: [f32; 4] = [0.0, 0.0, 0.0, 0.0],
    }

    pub(super) fn disabled();
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct HeightAoUniforms {
    pub(super) params0: [f32; 4],
    pub(super) params1: [f32; 4],
    pub(super) params2: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SunVisUniforms {
    pub(super) params0: [f32; 4],
    pub(super) params1: [f32; 4],
    pub(super) params2: [f32; 4],
    pub(super) params3: [f32; 4],
}
