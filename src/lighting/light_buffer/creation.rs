use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use super::{r2::r2_sample, types::{LightBuffer, MAX_LIGHTS}};
use crate::core::resource_tracker::{StorageBufferUsage, TrackedBuffer};
use crate::lighting::types::Light;
use wgpu::Device;

impl LightBuffer {
    /// Create a new light buffer manager
    pub fn new(device: &Device) -> RenderResult<Self> {
        use crate::core::gpu_types::layout;
        // Create bind group layout
        let bind_group_layout = device.bind_group_layout("Light Buffer Bind Group Layout", &[
            // Binding 0: Light array (SSBO, read-only storage)
            layout::read_only_storage(3, wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE),
            // Binding 1: Light count (uniform)
            layout::uniform(
                4,
                wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ),
            layout::uniform(
                5,
                wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ),
        ]);

        // Create triple-buffered storage buffers
        let buffers = [
            Self::create_light_buffer(device, 0)?,
            Self::create_light_buffer(device, 1)?,
            Self::create_light_buffer(device, 2)?,
        ];

        // Create triple-buffered count buffers
        let count_buffers = [
            Self::create_count_buffer(device, 0)?,
            Self::create_count_buffer(device, 1)?,
            Self::create_count_buffer(device, 2)?,
        ];
        // P1-05: Environment params use zeros until full IBL data is wired.
        // vec4<f32>
        let environment_stub = device.tracked_uniform_upload("Light Environment Stub Buffer", 16)?;

        let mut lights = Self {
            buffers,
            count_buffers,
            environment_stub,
            frame_index: 0,
            frame_counter: 0,
            sequence_seed: r2_sample(0),
            light_count: 0,
            bind_group: None,
            bind_group_layout,
            last_uploaded_lights: Vec::new(),
        };
        lights.bind_current_frame(device, "Light Bind Group Default (Zero Lights)");
        Ok(lights)
    }

    /// Create a single light storage buffer
    fn create_light_buffer(device: &Device, index: usize) -> RenderResult<TrackedBuffer> {
        StorageBufferUsage::COPY_DST.allocate(
            device,
            &format!("Light Storage Buffer {}", index),
            (MAX_LIGHTS * std::mem::size_of::<Light>()) as u64,
        )
    }

    /// Create a single count uniform buffer
    fn create_count_buffer(device: &Device, index: usize) -> RenderResult<TrackedBuffer> {
        // Single u32 with padding to 16 bytes (uniform buffer alignment)
        device.tracked_uniform_upload(&format!("Light Count Buffer {}", index), 16)
    }
}
