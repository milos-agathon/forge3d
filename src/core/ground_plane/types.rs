use glam::{Mat4, Vec3};

/// Ground plane rendering modes
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroundPlaneMode {
    Disabled,     // No ground plane
    Solid,        // Solid color ground plane
    Grid,         // Grid pattern with major/minor lines
    CheckerBoard, // Checkerboard pattern (future extension)
}

settings_with_defaults! {
    /// Ground plane configuration parameters
    #[derive(Debug, Clone)]
    pub struct GroundPlaneParams {
        pub mode: GroundPlaneMode = GroundPlaneMode::Grid,
        // Size of the ground plane
        pub size: f32 = 1000.0, // Large ground plane
        // Y position of the ground plane
        pub height: f32 = 0.0, // At ground level
        // Z-bias to prevent z-fighting
        pub z_bias: f32 = 0.0001, // Small bias to prevent z-fighting

        // Grid parameters

        // Grid settings - metric-style grid
        // Spacing between major grid lines
        pub major_spacing: f32 = 10.0, // 10 unit major grid
        // Spacing between minor grid lines
        pub minor_spacing: f32 = 1.0, // 1 unit minor grid
        // Width of major grid lines
        pub major_width: f32 = 2.0, // Moderate major line width
        // Width of minor grid lines
        pub minor_width: f32 = 1.0, // Thin minor lines

        // Colors

        // Colors - neutral grid
        // Base ground color (RGB)
        pub albedo: Vec3 = Vec3::new(0.2, 0.2, 0.2), // Dark gray ground
        pub alpha: f32 = 0.8,             // Base ground alpha
        // Major grid line color
        pub major_grid_color: Vec3 = Vec3::new(0.6, 0.6, 0.6), // Light gray major lines
        pub major_grid_alpha: f32 = 0.8,  // Major grid line alpha
        // Minor grid line color
        pub minor_grid_color: Vec3 = Vec3::new(0.4, 0.4, 0.4), // Medium gray minor lines
        pub minor_grid_alpha: f32 = 0.4,  // Minor grid line alpha

        // Fading

        // Fading to prevent grid noise at distance
        // Distance at which ground plane starts fading
        pub fade_distance: f32 = 500.0, // Start fading ground at 500 units
        // Power curve for ground plane fading
        pub fade_power: f32 = 2.0, // Quadratic falloff
        // Distance at which grid lines start fading
        pub grid_fade_distance: f32 = 200.0, // Fade grid lines earlier
        // Power curve for grid line fading
        pub grid_fade_power: f32 = 1.5, // Slightly less aggressive fade
    }
}

impl GroundPlaneParams {
    pub fn engineering_grid() -> Self {
        Self {
            mode: GroundPlaneMode::Grid,
            major_spacing: 10.0,
            minor_spacing: 1.0,
            major_grid_color: Vec3::new(0.0, 0.8, 0.0), // Green major lines
            minor_grid_color: Vec3::new(0.0, 0.4, 0.0), // Dark green minor lines
            albedo: Vec3::new(0.05, 0.05, 0.05),        // Nearly black background
            ..Default::default()
        }
    }

    pub fn architectural_grid() -> Self {
        Self {
            mode: GroundPlaneMode::Grid,
            major_spacing: 5.0, // 5 meter grid for architecture
            minor_spacing: 1.0, // 1 meter subdivisions
            major_grid_color: Vec3::new(0.6, 0.6, 0.8), // Light blue major lines
            minor_grid_color: Vec3::new(0.4, 0.4, 0.6), // Darker blue minor lines
            albedo: Vec3::new(0.9, 0.9, 0.95), // Light background
            major_width: 1.5,
            minor_width: 0.8,
            ..Default::default()
        }
    }

    pub fn simple_ground() -> Self {
        Self {
            mode: GroundPlaneMode::Solid,
            albedo: Vec3::new(0.3, 0.25, 0.2), // Brown earth color
            alpha: 1.0,
            ..Default::default()
        }
    }
}

/// Ground plane uniforms structure (must match WGSL exactly)
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GroundPlaneUniforms {
    pub view_proj: [[f32; 4]; 4],       // 64 bytes - View-projection matrix
    pub world_transform: [[f32; 4]; 4], // 64 bytes - World transformation matrix
    pub plane_params: [f32; 4], // 16 bytes - size (x), height (y), grid_enabled (z), z_bias (w)
    pub grid_params: [f32; 4], // 16 bytes - major_spacing (x), minor_spacing (y), major_width (z), minor_width (w)
    pub color_params: [f32; 4], // 16 bytes - albedo (rgb) + alpha (w)
    pub grid_color_params: [f32; 4], // 16 bytes - major_grid_color (rgb) + major_alpha (w)
    pub minor_grid_color_params: [f32; 4], // 16 bytes - minor_grid_color (rgb) + minor_alpha (w)
    pub fade_params: [f32; 4], // 16 bytes - fade_distance (x), fade_power (y), grid_fade_distance (z), grid_fade_power (w)
}

impl Default for GroundPlaneUniforms {
    fn default() -> Self {
        // Set world transform to position the ground plane, with the grid enabled.
        Self::from_params(&GroundPlaneParams::default(), Mat4::IDENTITY.to_cols_array_2d(), 1.0)
    }
}

impl GroundPlaneUniforms {
    pub fn update_from_params(&mut self, params: &GroundPlaneParams) {
        let grid_enabled = flag_value!(float params.mode == GroundPlaneMode::Grid);
        *self = Self::from_params(params, self.view_proj, grid_enabled);
    }

    fn from_params(p: &GroundPlaneParams, view_proj: [[f32; 4]; 4], grid_enabled: f32) -> Self {
        // Update world transform
        let world = Mat4::from_translation(Vec3::new(0.0, p.height, 0.0));
        Self {
            view_proj,
            world_transform: world.to_cols_array_2d(),
            // Update plane parameters
            plane_params: [p.size, p.height, grid_enabled, p.z_bias],
            // Update grid parameters
            grid_params: [p.major_spacing, p.minor_spacing, p.major_width, p.minor_width],
            // Update color parameters
            color_params: p.albedo.extend(p.alpha).to_array(),
            grid_color_params: p.major_grid_color.extend(p.major_grid_alpha).to_array(),
            minor_grid_color_params: p.minor_grid_color.extend(p.minor_grid_alpha).to_array(),
            // Update fade parameters
            fade_params: [p.fade_distance, p.fade_power, p.grid_fade_distance, p.grid_fade_power],
        }
    }
}
