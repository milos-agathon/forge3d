use bytemuck::{Pod, Zeroable};

// The fourth word has a different purpose in the two kernels. Keep the
// remaining host offsets and full-sensor defaults in one place.
macro_rules! path_uniforms {
    ($(#[$attr:meta])* $vis:vis struct $name:ident { $control:ident } $(; $gate:meta)?) => {
        $(#[$attr])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
        $vis struct $name {
            $vis width: u32,
            $vis height: u32,
            $vis frame_index: u32,
            $vis $control: u32,
            $vis cam_origin: [f32; 3],
            $vis cam_fov_y: f32,
            $vis cam_right: [f32; 3],
            $vis cam_aspect: f32,
            $vis cam_up: [f32; 3],
            $vis cam_exposure: f32,
            $vis cam_forward: [f32; 3],
            $vis seed_hi: u32,
            $vis seed_lo: u32,
            // The ReSTIR temporal/spatial shaders share the hybrid kernel's camera
            // block (128-byte struct); the other wavefront shaders read only the
            // first 96 bytes. Single-pass pinhole values keep the legacy paths:
            // full sensor == render, no offset, camera_flags 0.
            $vis camera_model: u32,
            $vis full_width: u32,
            $vis full_height: u32,
            $vis pixel_offset_x: u32,
            $vis pixel_offset_y: u32,
            $vis ortho_half_height: f32,
            $vis camera_flags: u32,
            $vis sensor_rect: [f32; 4],
        }

        $(#[$gate])?
        impl $name {
            /// Single-pass pinhole sensor without a crop or pixel offset.
            pub(crate) fn full_frame(width: u32, height: u32) -> Self {
                Self {
                    width,
                    height,
                    full_width: width,
                    full_height: height,
                    ortho_half_height: 1.0,
                    sensor_rect: [0.0, 0.0, 1.0, 1.0],
                    ..bytemuck::Zeroable::zeroed()
                }
            }
        }
    };
}
pub(super) use path_uniforms;

path_uniforms! { pub struct Uniforms { aov_flags } }

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Sphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub roughness: f32,
    pub ior: f32,
    pub ax: f32,
    pub ay: f32,
    pub _pad1: f32,
}
