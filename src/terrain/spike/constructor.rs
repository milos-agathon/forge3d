use crate::core::{gpu_types::DeviceSetup as _, resource_tracker::tracked_sampled_texel};
use super::*;

#[pymethods]
impl TerrainSpike {
    #[new]
    #[pyo3(text_signature = "(width, height, grid=128, colormap='viridis')")]
    pub fn new(
        width: u32,
        height: u32,
        grid: Option<u32>,
        colormap: Option<String>,
    ) -> PyResult<Self> {
        use crate::core::gpu_types::descriptor;
        let grid = grid.unwrap_or(128).max(2);

        let colormap_name = colormap.as_deref().unwrap_or("viridis");

        // Validate colormap against central SUPPORTED list
        reject_if!(!SUPPORTED.contains(&colormap_name) =>
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Unknown colormap '{}'. Supported: {}",
                colormap_name,
                SUPPORTED.join(", ")
            )));

        let which = map_name_to_type(colormap_name).map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Unknown colormap '{}'. Supported: {}",
                colormap_name,
                SUPPORTED.join(", ")
            ))
        })?;

        // Instance/adapter/device
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("No suitable GPU adapter"))?;

        let mut capabilities =
            crate::core::capabilities::CapabilitySet::negotiate(adapter.features());
        let requested_limits = adapter.limits();
        let first_request = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("terrain-device"),
                required_features: capabilities.granted,
                required_limits: requested_limits.clone(),
            },
            None,
        ));
        let (device, queue) = value_or!(
            first_request, pair, error => {
                capabilities.downgrade_after_request_failure(&error.to_string());
                pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("terrain-device"),
                        required_features: capabilities.granted,
                        required_limits: requested_limits,
                    },
                    None,
                ))
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
            },
        );
        let device = std::sync::Arc::new(device);
        let queue = std::sync::Arc::new(queue);

        // Offscreen color + depth
        let color = device.tracked_readback_target("terrain-color", [width, height], TEXTURE_FORMAT)?;
        let color_view = color.create_view(&Default::default());
        let normal = device.tracked_sampled_target("terrain-normal", [width, height], NORMAL_FORMAT)?;
        let normal_view = normal.create_view(&Default::default());

        // Shader + pipeline - using T33 shared pipeline

        // T33-BEGIN:remove-local-ubo-layout
        // Removed local, conflated layout; using shared tp.{bgl_globals,bgl_height,bgl_lut}
        // T33-END:remove-local-ubo-layout

        // T33-BEGIN:terrainspike-use-t33
        // Use shared T33 pipeline
        let init_height_filterable = device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE);
        let tp = crate::terrain::pipeline::TerrainPipeline::create_spike(
            &device,
            TEXTURE_FORMAT,
            NORMAL_FORMAT,
            init_height_filterable,
        );
        // T33-END:terrainspike-use-t33

        // Mesh + uniforms
        let (vbuf, ibuf, nidx) = build_grid_xyuv(&device, grid)?;
        let (view, proj, light) = build_view_matrices(width, height);

        let mut globals = Globals::default();
        // R4: Seed globals.sun_dir from computed light
        globals.sun_dir = light;
        // Use globals (with h_min/h_max) -> h_range is computed inside to_uniforms()
        let uniforms = globals.to_uniforms(view, proj);

        let ubo_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let uniform_size = std::mem::size_of::<TerrainUniforms>() as u64;

        // Runtime debug assertion to ensure uniform buffer matches WGSL expectations
        debug_assert_eq!(
            uniform_size, 176,
            "Uniform buffer size {} doesn't match WGSL expectation {}",
            uniform_size, 176
        );

        let ubo = tracked_create_buffer_init(
            &device,
            &descriptor::buffer_init("terrain-ubo", bytemuck::cast_slice(&[uniforms]), ubo_usage),
        )?;

        // E2: Create a default tile uniforms buffer
        let tile_init = TileUniformsCPU {
            world_remap: [globals.spacing, globals.spacing, 0.0, 0.0],
        };
        let tile_ubo = device.tracked_updatable_uniform("terrain-tile-ubo", &tile_init)?;

        // E1b: Create default tile slot and mosaic params UBOs
        let tile_slot_init = record_fields!(TileSlotCPU; (value 0; lod, x, y, slot));
        let tile_slot_ubo = device.tracked_updatable_uniform("terrain-tile-slot-ubo", &tile_slot_init)?;
        let mosaic_params_init = record_fields! { MosaicParamsCPU;
            (value 1.0; inv_tiles_x, inv_tiles_y)
            (value 1; tiles_x, tiles_y)
        };
        let mosaic_params_ubo = device
            .tracked_updatable_uniform("terrain-mosaic-params-ubo", &mosaic_params_init)?;

        // tracked_create_buffer_init already accounts for the UBO allocation;
        // no manual track_buffer_allocation here (it would double-count).

        let (lut, lut_format) = ColormapLUT::new(&device, &queue, &adapter, which)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        // T33-BEGIN:bg1-height-dummy
        // Provide a tiny dummy height if the spike has none yet (keeps validation clean)
        let (hview, hsamp) = {
            let tex = tracked_sampled_texel(
                &device,
                &queue,
                "dummy-height-r32f",
                wgpu::TextureFormat::R32Float,
                bytemuck::bytes_of(&0.0f32),
            )?;
            let view = tex.create_view(&Default::default());
            // Sampler type matches current pipeline expectation (filterable vs non-filterable)
            let samp = device.create_sampler(&descriptor::height_sampler(
                "dummy-height-sampler", init_height_filterable,
            ));
            (view, samp)
        };

        // Create bind groups
        let bg0_globals = tp.make_bg_globals(&device, &ubo);
        let bg1_height = tp.make_bg_height(&device, &hview, &hsamp);
        let bg2_lut = tp.make_bg_lut(&device, &lut.view, &lut.sampler);
        let bg5_tile =
            tp.make_bg_tile(&device, &tile_ubo, None, &tile_slot_ubo, &mosaic_params_ubo)?;

        return Ok(Self {
            width,
            height,
            _grid: grid,
            device,
            queue,
            tp,
            bg0_globals,
            bg1_height,
            bg2_lut,
            vbuf,
            ibuf,
            nidx,
            ubo,
            tile_ubo,
            tile_slot_ubo,
            mosaic_params_ubo,
            colormap_lut: lut,
            lut_format,
            color,
            color_view,
            _normal: normal,
            normal_view,
            globals,
            last_uniforms: uniforms,
            height_view: Some(hview),
            height_sampler: Some(hsamp),
            height_filterable: init_height_filterable,
            tiling_system: None,
            height_mosaic: None,
            overlay_mosaic: None,
            overlay_renderer: None,
            bg5_tile,
            page_table: None,
            async_loader: None,
            async_overlay_loader: None,
            prev_visible_height: HashSet::new(),
            prev_visible_overlay: HashSet::new(),
        });
    }
}
