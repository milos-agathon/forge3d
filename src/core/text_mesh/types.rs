use bytemuck::{Pod, Zeroable};
use glam::Mat4;

settings_with_defaults! {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub struct MeshUniforms {
        pub model: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub view: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub proj: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub color: [f32; 4] = [1.0, 1.0, 1.0, 1.0],
        pub light_dir_ws: [f32; 4] = [0.0, -1.0, 0.0, 0.0],
        pub mr: [f32; 2] = [0.0, 1.0], // metallic, roughness
        pub _pad_mr: [f32; 2] = [0.0, 0.0],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VertexPN {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}
