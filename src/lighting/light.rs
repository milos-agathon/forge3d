// src/lighting/light.rs
// Light type definitions with GPU-aligned layouts
// Split from types.rs for single-responsibility

use bytemuck::{Pod, Zeroable};

/// Light type enumeration (P0/P1)
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightType {
    Directional = 0,
    Point = 1,
    Spot = 2,
    Environment = 3,
    AreaRect = 4,
    AreaDisk = 5,
    AreaSphere = 6,
}

impl LightType {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

settings_with_defaults! {
    /// Light configuration (P1 extended)
    /// GPU-aligned struct for SSBO upload (std430 layout)
    /// Size: 80 bytes (5 vec4s), Alignment: 16 bytes
    #[repr(C, align(16))]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct Light {
        pub kind: u32 = LightType::Directional.as_u32(),
        pub intensity: f32 = 3.0,
        pub range: f32 = 1000.0,
        pub env_texture_index: u32 = 0,
        pub color: [f32; 3] = [1.0, 1.0, 1.0],
        pub _pad1: f32 = 0.0,
        pub pos_ws: [f32; 3] = [0.0, 0.0, 0.0],
        pub _pad2: f32 = 0.0,
        pub dir_ws: [f32; 3] = [0.0, -1.0, 0.0],
        pub _pad3: f32 = 0.0,
        pub cone_cos: [f32; 2] = [0.939, 0.819],
        pub area_half: [f32; 2] = [1.0, 1.0],
    }
}

impl Light {
    /// Start with inactive geometry and texture fields. A cone is active only
    /// for spot lights. The author's default light has different values.
    fn emitter(kind: LightType, intensity: f32, color: [f32; 3]) -> Self {
        Self {
            kind: kind.as_u32(),
            intensity,
            color,
            cone_cos: [1.0; 2],
            ..Self::zeroed()
        }
    }

    pub fn directional(
        azimuth_deg: f32,
        elevation_deg: f32,
        intensity: f32,
        color: [f32; 3],
    ) -> Self {
        let az_rad = azimuth_deg.to_radians();
        let el_rad = elevation_deg.to_radians();
        let x = el_rad.cos() * az_rad.sin();
        let y = -el_rad.sin();
        let z = -el_rad.cos() * az_rad.cos();
        Self {
            dir_ws: [x, y, z],
            ..Self::emitter(LightType::Directional, intensity, color)
        }
    }

    pub fn point(position: [f32; 3], range: f32, intensity: f32, color: [f32; 3]) -> Self {
        Self {
            range,
            pos_ws: position,
            ..Self::emitter(LightType::Point, intensity, color)
        }
    }

    pub fn spot(
        position: [f32; 3],
        direction: [f32; 3],
        range: f32,
        inner_angle_deg: f32,
        outer_angle_deg: f32,
        intensity: f32,
        color: [f32; 3],
    ) -> Self {
        Self {
            range,
            pos_ws: position,
            dir_ws: direction,
            cone_cos: [
                inner_angle_deg.to_radians().cos(),
                outer_angle_deg.to_radians().cos(),
            ],
            ..Self::emitter(LightType::Spot, intensity, color)
        }
    }

    pub fn environment(intensity: f32, env_texture_index: u32) -> Self {
        Self {
            env_texture_index,
            ..Self::emitter(LightType::Environment, intensity, [1.0; 3])
        }
    }

    pub fn area_rect(
        position: [f32; 3],
        normal: [f32; 3],
        half_width: f32,
        half_height: f32,
        intensity: f32,
        color: [f32; 3],
    ) -> Self {
        Self {
            range: 100.0,
            pos_ws: position,
            dir_ws: normal,
            area_half: [half_width, half_height],
            ..Self::emitter(LightType::AreaRect, intensity, color)
        }
    }

    pub fn area_disk(
        position: [f32; 3],
        normal: [f32; 3],
        radius: f32,
        intensity: f32,
        color: [f32; 3],
    ) -> Self {
        Self {
            range: 100.0,
            pos_ws: position,
            dir_ws: normal,
            area_half: [radius, 0.0],
            ..Self::emitter(LightType::AreaDisk, intensity, color)
        }
    }

    pub fn area_sphere(position: [f32; 3], radius: f32, intensity: f32, color: [f32; 3]) -> Self {
        Self {
            range: 100.0,
            pos_ws: position,
            area_half: [radius, 0.0],
            ..Self::emitter(LightType::AreaSphere, intensity, color)
        }
    }
}
