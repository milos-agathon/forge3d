// B16-BEGIN: Light data structures
settings_with_defaults! {
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct PointLight {
        pub position: [f32; 3] = [0.0, 0.0, 0.0],
        pub _pad0: f32 = 0.0,
        pub color: [f32; 3] = [1.0, 1.0, 1.0],
        pub intensity: f32 = 1.0,
        pub radius: f32 = 10.0,
        pub _pad1: [f32; 3] = [0.0; 3],
    }
}

settings_with_defaults! {
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct SpotLight {
        pub position: [f32; 3] = [0.0, 0.0, 0.0],
        pub _pad0: f32 = 0.0,
        pub direction: [f32; 3] = [0.0, -1.0, 0.0], // Point downward
        pub _pad1: f32 = 0.0,
        pub color: [f32; 3] = [1.0, 1.0, 1.0],
        pub intensity: f32 = 1.0,
        pub radius: f32 = 10.0,
        pub inner_cone: f32 = 0.2, // ~11.5 degrees
        pub outer_cone: f32 = 0.4, // ~23 degrees
        pub _pad2: f32 = 0.0,
    }
}

// [methods moved into impl TerrainSpike]
// B16-END: Light data structures
