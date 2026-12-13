//! Soft area lights with parametric penumbra control
//!
//! Implements A20 requirements for area lights with radius-controlled
//! penumbra softness and multi-light support with energy conservation.

use glam::Vec3;

/// Area light types supported by the system
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AreaLightType {
    /// Rectangular area light
    Rectangle,
    /// Circular/disc area light
    Disc,
    /// Spherical area light
    Sphere,
    /// Cylindrical area light
    Cylinder,
}

settings_with_defaults! {
    /// Area light configuration
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct AreaLight {
        /// Light position in world space
        pub position: [f32; 3] = [0.0, 5.0, 0.0],
        /// Light type (0=Rectangle, 1=Disc, 2=Sphere, 3=Cylinder)
        pub light_type: u32 = AreaLightType::Disc as u32,

        /// Light direction/normal
        pub direction: [f32; 3] = [0.0, -1.0, 0.0],
        /// Light radius for penumbra control
        pub radius: f32 = 1.0,

        /// Light color (RGB)
        pub color: [f32; 3] = [1.0, 1.0, 1.0],
        /// Light intensity
        pub intensity: f32 = 10.0,

        /// Light size parameters (width, height, depth, unused)
        pub size: [f32; 4] = [2.0, 2.0, 0.0, 0.0],

        /// Penumbra softness factor (0.0 = hard, 1.0 = very soft)
        pub softness: f32 = 0.5,
        /// Energy normalization factor
        pub energy_factor: f32 = 1.0,
        /// Shadow bias
        pub shadow_bias: f32 = 0.001,
        /// Padding for alignment
        pub _padding: f32 = 0.0,
    }
}

impl AreaLight {
    /// Create new rectangular area light
    pub fn rectangle(position: Vec3, direction: Vec3, width: f32, height: f32,
                    color: Vec3, intensity: f32, radius: f32) -> Self {
        Self {
            position: position.to_array(),
            light_type: AreaLightType::Rectangle as u32,
            direction: direction.normalize().to_array(),
            radius,
            color: color.to_array(),
            intensity,
            size: [width, height, 0.0, 0.0],
            energy_factor: Self::compute_energy_factor(AreaLightType::Rectangle, radius, width * height),
            ..Default::default()
        }
    }

    /// Create new disc area light
    pub fn disc(position: Vec3, direction: Vec3, radius: f32,
               color: Vec3, intensity: f32, penumbra_radius: f32) -> Self {
        Self {
            position: position.to_array(),
            light_type: AreaLightType::Disc as u32,
            direction: direction.normalize().to_array(),
            radius: penumbra_radius,
            color: color.to_array(),
            intensity,
            size: [radius, radius, 0.0, 0.0],
            energy_factor: Self::compute_energy_factor(AreaLightType::Disc, penumbra_radius,
                                                      std::f32::consts::PI * radius * radius),
            ..Default::default()
        }
    }

    /// Create new spherical area light
    pub fn sphere(position: Vec3, radius: f32, color: Vec3, intensity: f32,
                 penumbra_radius: f32) -> Self {
        Self {
            position: position.to_array(),
            light_type: AreaLightType::Sphere as u32,
            direction: [0.0, 0.0, 0.0], // Omnidirectional
            radius: penumbra_radius,
            color: color.to_array(),
            intensity,
            size: [radius, radius, radius, 0.0],
            energy_factor: Self::compute_energy_factor(AreaLightType::Sphere, penumbra_radius,
                                                      4.0 * std::f32::consts::PI * radius * radius),
            ..Default::default()
        }
    }

    /// Compute energy normalization factor
    fn compute_energy_factor(light_type: AreaLightType, penumbra_radius: f32, base_area: f32) -> f32 {
        // Energy should remain approximately constant as penumbra radius changes
        // Larger penumbra = more spread = need higher normalization
        let penumbra_factor = 1.0 + (penumbra_radius * 0.1);

        match light_type {
            AreaLightType::Rectangle => 1.0 / (base_area * penumbra_factor),
            AreaLightType::Disc => 1.0 / (base_area * penumbra_factor),
            AreaLightType::Sphere => 1.0 / (base_area * penumbra_factor),
            AreaLightType::Cylinder => 1.0 / (base_area * penumbra_factor),
        }
    }

    /// Set penumbra softness (0.0 = hard shadows, 1.0 = very soft)
    pub fn set_softness(&mut self, softness: f32) {
        self.softness = softness.clamp(0.0, 1.0);
    }

    /// Update energy factor based on current parameters
    pub fn update_energy_factor(&mut self) {
        let area = match AreaLightType::try_from(self.light_type).unwrap_or(AreaLightType::Disc) {
            AreaLightType::Rectangle => self.size[0] * self.size[1],
            AreaLightType::Disc => std::f32::consts::PI * self.size[0] * self.size[0],
            AreaLightType::Sphere => 4.0 * std::f32::consts::PI * self.size[0] * self.size[0],
            AreaLightType::Cylinder => 2.0 * std::f32::consts::PI * self.size[0] * self.size[1],
        };

        self.energy_factor = Self::compute_energy_factor(
            AreaLightType::try_from(self.light_type).unwrap_or(AreaLightType::Disc),
            self.radius,
            area
        );
    }

    /// Validate light parameters
    pub fn validate(&self) -> Result<(), String> {
        reject_if! {
            self.radius <= 0.0 => "Light radius must be positive".to_string(),
            self.intensity <= 0.0 => "Light intensity must be positive".to_string(),
            self.size[0] <= 0.0 || self.size[1] <= 0.0 =>
                "Light size dimensions must be positive".to_string(),
            self.softness < 0.0 || self.softness > 1.0 =>
                "Softness must be in range [0.0, 1.0]".to_string(),
        }

        Ok(())
    }
}

impl TryFrom<u32> for AreaLightType {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(AreaLightType::Rectangle),
            1 => Ok(AreaLightType::Disc),
            2 => Ok(AreaLightType::Sphere),
            3 => Ok(AreaLightType::Cylinder),
            _ => Err(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_area_light_creation() {
        let light = AreaLight::disc(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            2.0,
            Vec3::new(1.0, 0.8, 0.6),
            15.0,
            1.5
        );

        assert_eq!(light.light_type, AreaLightType::Disc as u32);
        assert_eq!(light.radius, 1.5);
        assert!(light.energy_factor > 0.0);
    }

    #[test]
    fn test_light_validation() {
        let mut light = AreaLight::default();
        assert!(light.validate().is_ok());

        light.radius = -1.0;
        assert!(light.validate().is_err());

        light.radius = 1.0;
        light.intensity = -5.0;
        assert!(light.validate().is_err());
    }

    #[test]
    fn test_energy_factor_calculation() {
        let light1 = AreaLight::disc(Vec3::ZERO, Vec3::Y, 1.0, Vec3::ONE, 10.0, 0.5);
        let light2 = AreaLight::disc(Vec3::ZERO, Vec3::Y, 1.0, Vec3::ONE, 10.0, 2.0);

        // Larger penumbra should have different energy factor
        assert_ne!(light1.energy_factor, light2.energy_factor);
    }

}
