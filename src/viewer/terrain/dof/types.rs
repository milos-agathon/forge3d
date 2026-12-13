/// DoF uniforms for the blur shader
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DofUniforms {
    pub screen_dims: [f32; 4],
    pub dof_params: [f32; 4],
    pub dof_params2: [f32; 4],
    pub camera_params: [f32; 4],
}
