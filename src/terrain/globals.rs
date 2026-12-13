use super::*;

// T2.1 Global state
settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct Globals {
        pub sun_dir: glam::Vec3 = glam::Vec3::new(0.5, 0.8, 0.6).normalize(),
        pub exposure: f32 = 1.0,
        pub spacing: f32 = 1.0,
        // choose a sane range matching our analytic spike heights (~±0.5)
        pub h_min: f32 = -0.5,
        pub h_max: f32 = 0.5,
        pub exaggeration: f32 = 1.0,
        pub view_world_position: glam::Vec3 = glam::Vec3::new(0.0, 0.0, 5.0), // Default camera position
        // L2: Palette selection index
        pub palette_index: u32 = 0, // Default to first palette
        // E2: LOD morphing & skirts
        // E2 defaults: no morphing, no skirts
        pub lod_morph: f32 = 1.0,     // [0..1], 1=full detail, 0=coarse
        pub coarse_factor: f32 = 1.0, // >=1, quantization factor for coarse sampling
        pub skirt_depth: f32 = 0.0,   // >=0, units to pull skirt vertices down
        // bitmask: 1=left,2=right,4=bottom,8=top
        pub skirt_mask: u32 = 0xF, // default: enable skirts on all edges
    }
}

impl Globals {
    pub fn to_uniforms(&self, view: glam::Mat4, proj: glam::Mat4) -> TerrainUniforms {
        let h_range = self.h_max - self.h_min;
        let mut u = TerrainUniforms::new_with_palette(
            view,
            proj,
            self.sun_dir,
            self.exposure,
            self.spacing,
            h_range,
            self.exaggeration,
            self.palette_index,
        );
        // E2: write morphing/skirts into tail padding [X=morph, Y=coarse_factor, Z=skirt_depth, W=0]
        u._pad_tail = [
            self.lod_morph,
            self.coarse_factor.max(1.0),
            self.skirt_depth.max(0.0),
            self.skirt_mask as f32,
        ];
        u
    }
}
