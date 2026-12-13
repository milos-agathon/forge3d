use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::binding;

/// PBR material with GPU resources
#[derive(Debug)]
pub struct PbrMaterialGpu {
    /// Material properties
    pub material: PbrMaterial,

    /// Material uniform buffer
    pub uniform_buffer: TrackedBuffer,

    /// PBR textures
    pub textures: PbrTextures,

    /// Texture views for binding
    pub texture_views: HashMap<String, TextureView>,

    /// Material bind group
    pub bind_group: Option<BindGroup>,
}

macro_rules! material_texture_setter {
    ($(#[$doc:meta])* $method:ident, $slot:ident, $flag:ident, $format:ident) => {
        $(#[$doc])*
        pub fn $method(
            &mut self,
            device: &Device,
            queue: &Queue,
            texture_data: &[u8],
            width: u32,
            height: u32,
        ) -> RenderResult<()> {
            let texture = create_texture_from_data(
                device,
                queue,
                concat!("pbr_", stringify!($slot)),
                texture_data,
                width,
                height,
                TextureFormat::$format,
            )?;
            let view = texture.create_view(&TextureViewDescriptor::default());
            self.textures.$slot = Some(texture);
            self.texture_views.insert(stringify!($slot).to_string(), view);
            self.material.texture_flags |= texture_flags::$flag;
            Ok(())
        }
    };
}

impl PbrMaterialGpu {
    /// Create PBR material GPU resources
    pub fn new(device: &Device, material: PbrMaterial) -> RenderResult<Self> {
        // Create uniform buffer
        let uniform_buffer = device.tracked_updatable_uniform("pbr_material_uniforms", &material)?;

        Ok(Self {
            material,
            uniform_buffer,
            textures: record_fields!(PbrTextures; (value None;
                base_color, metallic_roughness, normal, occlusion, emissive,
            )),
            texture_views: HashMap::new(),
            bind_group: None,
        })
    }

    /// Update material properties on GPU
    pub fn update_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.material));
    }

    material_texture_setter! {
        /// Set base color texture
        set_base_color_texture, base_color, BASE_COLOR, Rgba8UnormSrgb
    }

    material_texture_setter! {
        /// Set metallic-roughness texture
        set_metallic_roughness_texture, metallic_roughness, METALLIC_ROUGHNESS, Rgba8Unorm
    }

    material_texture_setter! {
        /// Set normal map texture
        set_normal_texture, normal, NORMAL, Rgba8Unorm
    }

    material_texture_setter! {
        /// Set occlusion texture
        set_occlusion_texture, occlusion, OCCLUSION, R8Unorm
    }

    material_texture_setter! {
        /// Set emissive texture
        set_emissive_texture, emissive, EMISSIVE, Rgba8UnormSrgb
    }

    /// Create bind group for material
    pub fn create_bind_group(
        &mut self,
        device: &Device,
        queue: &Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &Sampler,
    ) -> RenderResult<()> {
        // Create default textures for missing ones
        let default_white =
            create_default_texture(device, queue, "default_white", [255, 255, 255, 255])?;
        let default_normal =
            create_default_texture(device, queue, "default_normal", [128, 128, 255, 255])?;
        let default_metallic_roughness =
            create_default_texture(device, queue, "default_mr", [0, 255, 0, 255])?; // No metallic, full roughness
        let default_black = create_default_texture(device, queue, "default_black", [0, 0, 0, 0])?;

        // Create views for default textures
        let default_white_view = default_white.create_view(&TextureViewDescriptor::default());
        let default_normal_view = default_normal.create_view(&TextureViewDescriptor::default());
        let default_mr_view =
            default_metallic_roughness.create_view(&TextureViewDescriptor::default());
        let default_black_view = default_black.create_view(&TextureViewDescriptor::default());

        let view = |slot, fallback| self.texture_views.get(slot).unwrap_or(fallback);

        let bind_group = device.bind_group("pbr_material_bind_group", layout, &[
            binding::resource(0, self.uniform_buffer.as_entire_binding()),
            binding::texture(1, view("base_color", &default_white_view)),
            binding::texture(2, view("metallic_roughness", &default_mr_view)),
            binding::texture(3, view("normal", &default_normal_view)),
            binding::texture(4, view("occlusion", &default_white_view)),
            binding::texture(5, view("emissive", &default_black_view)),
            binding::sampler(6, sampler),
        ]);

        self.bind_group = Some(bind_group);
        Ok(())
    }
}
