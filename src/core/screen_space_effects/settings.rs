settings_with_defaults! {
    /// SSAO/GTAO settings
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct SsaoSettings {
        pub radius: f32 = 0.5,
        pub intensity: f32 = 1.5, // Higher default intensity for stronger AO effect
        pub bias: f32 = 0.025,
        pub num_samples: u32 = 16,
        pub technique: u32 = 0,   // 0=SSAO, 1=GTAO
        pub frame_index: u32 = 0, // frame counter for noise
        pub inv_resolution: [f32; 2] = [1.0 / 1920.0, 1.0 / 1080.0],
        pub proj_scale: f32 = 0.5 * 1080.0 * (1.0 / (45.0_f32.to_radians() * 0.5).tan()), // 0.5 * height / tan(fov/2) = 0.5 * height * P[1][1]
        // Allow stronger crease darkening while keeping a floor
        pub ao_min: f32 = 0.05,     // minimum AO value to prevent full black (default 0.35)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SsaoTemporalParamsUniform {
    pub(crate) temporal_alpha: f32,
    pub(crate) _pad: [f32; 7],
}

settings_with_defaults! {
    /// SSGI settings
    /// Note: Size must be 80 bytes to match WGSL std140 layout where vec3<u32> is aligned to 16 bytes
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct SsgiSettings {
        pub radius: f32 = 1.0,
        pub intensity: f32 = 0.5,
        pub num_steps: u32 = 16,
        pub step_size: f32 = 0.1,
        pub inv_resolution: [f32; 2] = [1.0 / 1920.0, 1.0 / 1080.0],
        pub temporal_alpha: f32 = 0.1,
        pub temporal_enabled: u32 = 1,
        pub use_half_res: u32 = 0,
        pub upsample_depth_sigma: f32 = 0.02,
        // Normal sigma controls bilateral falloff (radians)
        pub upsample_normal_sigma: f32 = 0.25,
        pub use_edge_aware: u32 = 1,
        pub _pad1: u32 = 0,
        pub frame_index: u32 = 0,
        pub _pad3: u32 = 0,
        pub _pad4: u32 = 0,
        pub _pad5: u32 = 0,
        pub _pad6: [u32; 4] = [0; 4],
        pub _pad7: [u32; 3] = [0; 3],
        pub _pad8: [u32; 4] = [0; 4],
        pub _pad9: [u32; 8] = [0; 8],
    }
}

settings_with_defaults! {
    /// SSR settings
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct SsrSettings {
        pub max_steps: u32 = 96,
        pub thickness: f32 = 0.1,
        pub max_distance: f32 = 32.0,
        pub intensity: f32 = 5.0,
        pub inv_resolution: [f32; 2] = [1.0 / 1920.0, 1.0 / 1080.0],
        pub _pad0: [f32; 2] = [0.0; 2],
    }
}

/// Aggregated statistics emitted by the SSR pipeline.
#[derive(Debug, Clone, Default)]
pub struct SsrStats {
    pub num_rays: u32,
    pub num_hits: u32,
    pub total_steps: u32,
    pub num_misses: u32,
    pub miss_ibl_samples: u32,
    pub trace_ms: f32,
    pub shade_ms: f32,
    pub fallback_ms: f32,
}

impl SsrStats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn hit_rate(&self) -> f32 {
        if self.num_rays == 0 {
            0.0
        } else {
            self.num_hits as f32 / self.num_rays as f32
        }
    }

    pub fn avg_steps(&self) -> f32 {
        if self.num_rays == 0 {
            0.0
        } else {
            self.total_steps as f32 / self.num_rays as f32
        }
    }

    pub fn miss_ibl_ratio(&self) -> f32 {
        if self.num_misses == 0 {
            0.0
        } else {
            self.miss_ibl_samples as f32 / self.num_misses as f32
        }
    }

    pub fn perf_ms(&self) -> f32 {
        self.trace_ms + self.shade_ms + self.fallback_ms
    }
}

/// Camera parameters for screen-space effects
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraParams {
    pub view_matrix: [[f32; 4]; 4],
    pub inv_view_matrix: [[f32; 4]; 4],
    pub proj_matrix: [[f32; 4]; 4],
    pub inv_proj_matrix: [[f32; 4]; 4],
    /// P1.1: Previous frame's view_proj matrix for motion vector computation
    pub prev_view_proj_matrix: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    /// Frame index for temporal effects
    pub frame_index: u32,
    /// P1.2: Sub-pixel jitter offset for TAA (in pixel units, [-0.5, 0.5])
    pub jitter_offset: [f32; 2],
    /// Padding to maintain 16-byte alignment
    pub _pad_jitter: [f32; 2],
}

impl Default for CameraParams {
    fn default() -> Self {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            view_matrix: identity,
            inv_view_matrix: identity,
            proj_matrix: identity,
            inv_proj_matrix: identity,
            prev_view_proj_matrix: identity,
            camera_pos: [0.0, 0.0, 0.0],
            frame_index: 0,
            jitter_offset: [0.0, 0.0],
            _pad_jitter: [0.0, 0.0],
        }
    }
}
