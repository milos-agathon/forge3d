use crate::core::{error::OrError as _, gpu::read_mapped, gpu_types::labeled_encoder};
use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _, EncoderCopies as _};
use std::{cell::{Cell, RefCell}, sync::Arc};

use crate::core::{error::RenderResult, gpu::{try_ctx_generation, GpuGeneration}};
use crate::core::gpu_timing::OneShotTiming;
use crate::core::resource_tracker::{
    tracked_uniform_buffer, StorageBufferUsage, TrackedBuffer,
};
use crate::media::{
    ratio_track, trace_reference_rgb_sample, Bounds3, DensityField, DirectionalSun,
    EnvironmentDistribution, MediaError, Ray, ReferenceMediumInterval, ReferenceScene,
    ReferenceSurfaceHit, ReferenceTransportConfig, Rgb, SampleIdentity, TrackingContext,
};

use super::terrain_heightfield::{EarthCurvatureUniforms, TerrainPtScene};
use super::{
    HybridPathTracer, TerrainReferenceDesc,
};

const QUERY_SHADER: &str = include_str!("../../shaders/nephele_terrain_trace_adapter.wgsl");
const TERRAIN_TRACE_SHADER_LABEL: &str = "nephele.terrain_trace.adapter";
const TERRAIN_QUERY_REACH: f32 = 1.0e30;
const REALTIME_FROXEL_DEPTH_SLICES: f32 = 64.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuRay {
    origin_tmin: [f32; 4],
    direction_tmax: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuHit {
    point_t: [f32; 4],
    normal_hit: [f32; 4],
}

enum MediumDomain {
    Homogeneous { maximum_distance: f32 },
    Bounded(Bounds3),
}

pub struct TerrainMediaReferenceOutput {
    pub beauty: Vec<f32>,
    pub transmittance: Vec<f32>,
    pub in_scatter: Vec<f32>,
    pub cloud_shadow: Vec<f32>,
    pub optical_depth: Vec<f32>,
    pub terrain_slice: Vec<f32>,
    /// Exact primary-ray terrain classification: 0 = miss, 1 = hit.
    pub terrain_hit: Vec<u8>,
    /// Reference-only sun visibility at the camera-medium interval midpoint:
    /// 0 = no positive interval, 1 = terrain-blocked, 2 = terrain-visible.
    pub media_lighting_visibility: Vec<u8>,
    pub sample_count: u64,
    pub step_count: u64,
    pub majorant_proof: crate::media::MajorantProof,
    pub executed_multi_scatter: bool,
    pub host_visible_bytes: u64,
    pub adapter: String,
    pub backend: String,
    pub driver: String,
}

impl MediumDomain {
    fn new(context: &TrackingContext, homogeneous_reach: f32) -> Result<Self, MediaError> {
        match context.medium().density() {
            DensityField::Homogeneous(_) => {
                reject_if!(!homogeneous_reach.is_finite() || homogeneous_reach <= 0.0 =>
                    MediaError::transport(
                        "homogeneous reference medium reach must be finite and positive",
                    ));
                Ok(Self::Homogeneous {
                    maximum_distance: homogeneous_reach,
                })
            }
            DensityField::PerlinWorley(field) => Ok(Self::Bounded(field.transform.bounds)),
            DensityField::Grid3D(field) => Ok(Self::Bounded(field.transform().bounds)),
        }
    }

    fn interval(&self, ray: Ray, maximum_distance: f32) -> Option<ReferenceMediumInterval> {
        match self {
            Self::Homogeneous {
                maximum_distance: reach,
            } => Some(ReferenceMediumInterval {
                start: 0.0,
                end: maximum_distance.min(*reach),
            }),
            Self::Bounded(bounds) => ray_box_interval(ray, *bounds, maximum_distance),
        }
    }
}

/// Slow production adapter used by the integrated reference. Each geometry
/// query dispatches an entry that calls the exact assembled PROMETHEUS
/// `terrain_trace`; no CPU terrain marcher is substituted.
struct TerrainTraceReferenceScene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    empty0: wgpu::BindGroup,
    empty1: wgpu::BindGroup,
    terrain_group: wgpu::BindGroup,
    query_group: wgpu::BindGroup,
    ray_buffer: TrackedBuffer,
    hit_buffer: TrackedBuffer,
    readback: TrackedBuffer,
    _terrain_buffer: TrackedBuffer,
    _curvature_buffer: TrackedBuffer,
    _terrain_scene: TerrainPtScene,
    albedo: Rgb,
    medium_domain: MediumDomain,
    timing: RefCell<Option<OneShotTiming>>,
    timing_recorded: Cell<bool>,
}

impl TerrainTraceReferenceScene {
    fn new(
        gpu: &GpuGeneration,
        desc: &TerrainReferenceDesc,
        context: &TrackingContext,
        homogeneous_reach: f32,
    ) -> Result<Self, MediaError> {
        use crate::core::gpu_types::binding;
        reject_if!(desc.mesh.is_some() => MediaError::transport(
            "the terrain_trace media adapter accepts terrain-only reference scenes",
        ));
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let backend = gpu.adapter.get_info().backend;
        let terrain_scene = TerrainPtScene::new(
            &device,
            &queue,
            &desc.heights,
            desc.dem_width,
            desc.dem_height,
            desc.spacing,
            desc.exaggeration,
            desc.albedo,
            desc.env_map
                .as_ref()
                .map(|(data, width, height)| (data.as_slice(), *width, *height)),
            desc.env_intensity,
            None,
            desc.turbidity,
        )
        .map_err(render_error)?;
        let terrain_uniform = terrain_scene.uniforms(1, 2);
        let curvature_uniform = EarthCurvatureUniforms::new(
            desc.earth_model,
            desc.refraction_model,
            desc.observer_geodetic_deg,
            f64::from(desc.sun_azimuth_deg),
        )
        .map_err(render_error)?;
        repeat_calls! {
            bind [function tracked_uniform_buffer; before (&device) then (.map_err(render_error)?)];
            terrain_buffer => (
                "nephele-terrain-trace-uniform",
                bytemuck::bytes_of(&terrain_uniform),
            ),
            curvature_buffer => (
                "nephele-terrain-trace-curvature",
                bytemuck::bytes_of(&curvature_uniform),
            ),
        };
        let ray_buffer = StorageBufferUsage::COPY_DST
            .allocate(&device, "nephele-terrain-trace-ray", std::mem::size_of::<GpuRay>() as u64)
        .map_err(render_error)?;
        let hit_buffer = StorageBufferUsage::COPY_SRC
            .allocate(&device, "nephele-terrain-trace-hit", std::mem::size_of::<GpuHit>() as u64)
        .map_err(render_error)?;
        let readback = device.tracked_readback(
            "nephele-terrain-trace-readback", std::mem::size_of::<GpuHit>() as u64,
        )
        .map_err(render_error)?;

        let source = format!("{}\n{QUERY_SHADER}", crate::shader_sources::hybrid_kernel());
        let shader = device.registered_shader(TERRAIN_TRACE_SHADER_LABEL, &source);
        use crate::core::gpu_types::layout::compute::storage;
        let layout = super::layouts::terrain_trace_layout(&device, backend, [storage(8, true), storage(9, false)]);
        let pipeline = crate::core::shader_registry::try_create_compute_pipeline_for_entry(
            &device,
            "nephele-terrain-trace-adapter",
            layout.as_ref(),
            &shader,
            "main_nephele_terrain_trace_adapter",
        )
        .map_err(format_error!(block error => MediaError::InvalidTransport;
            "terrain_trace adapter pipeline validation failed: {error}"
        ))?;
        let empty0 = device.bind_group(
            "nephele-terrain-trace-empty0", &pipeline.get_bind_group_layout(0), &[],
        );
        let empty1 = device.bind_group(
            "nephele-terrain-trace-empty1", &pipeline.get_bind_group_layout(1), &[],
        );
        let height_view = terrain_scene.pyramid.height_texture.default_view();
        let minmax_view = terrain_scene.pyramid.minmax_texture.default_view();
        // wgpu 0.19's Metal auto-layout assigns these adjacent sampled-texture
        // slots in reverse for the assembled adapter entry. Keep the canonical
        // WGSL bindings on other backends and compensate only for that measured
        // backend behavior here.
        let (height_binding, minmax_binding) = select_value!(backend == wgpu::Backend::Metal =>
            (&minmax_view, &height_view); otherwise (&height_view, &minmax_view));
        let terrain_group = binding::group!(
            device, "nephele-terrain-trace-terrain", &pipeline.get_bind_group_layout(2);
            texture 1 => height_binding,
            texture 2 => minmax_binding,
            buffer 3 => terrain_buffer,
            buffer 10 => curvature_buffer,
        );
        let query_group = device.bind_buffers(
            "nephele-terrain-trace-query", &pipeline.get_bind_group_layout(3),
            [(8, &ray_buffer), (9, &hit_buffer)],
        );

        let timing = OneShotTiming::for_device(device.clone(), queue.clone());
        Ok(Self {
            device,
            queue,
            pipeline,
            empty0,
            empty1,
            terrain_group,
            query_group,
            ray_buffer,
            hit_buffer,
            readback,
            _terrain_buffer: terrain_buffer,
            _curvature_buffer: curvature_buffer,
            _terrain_scene: terrain_scene,
            albedo: Rgb::new(desc.albedo, "terrain albedo")?,
            medium_domain: MediumDomain::new(context, homogeneous_reach)?,
            timing: RefCell::new(Some(timing)),
            timing_recorded: Cell::new(false),
        })
    }

    fn query(&self, ray: Ray, maximum_distance: f32) -> Result<Option<GpuHit>, MediaError> {
        use crate::core::gpu_types::descriptor;
        reject_if!(!maximum_distance.is_finite() || maximum_distance < 0.0 =>
            MediaError::transport("terrain query reach must be finite and non-negative"));
        let input = GpuRay {
            origin_tmin: [ray.origin[0], ray.origin[1], ray.origin[2], 1.0e-3],
            direction_tmax: crate::util::with_w(ray.direction, maximum_distance),
        };
        self.queue.write_value(&self.ray_buffer, &input);
        crate::core::shader_registry::record_shader_use(TERRAIN_TRACE_SHADER_LABEL);
        let mut timing = select_value!(self.timing_recorded.get() =>
            None; otherwise self.timing.borrow_mut().take());
        let timing_live = timing.as_ref().is_some_and(OneShotTiming::is_live);
        let mut encoder = labeled_encoder(&self.device, "nephele-terrain-trace-query");
        let timing_scope = timing
            .as_mut()
            .and_then(|timing| timing.begin(&mut encoder, TERRAIN_TRACE_SHADER_LABEL));
        let mut pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("nephele-terrain-trace-query"));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.empty0, &[]);
        pass.set_bind_group(1, &self.empty1, &[]);
        pass.set_bind_group(2, &self.terrain_group, &[]);
        pass.set_bind_group(3, &self.query_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        if let Some(timing) = timing.as_mut() {
            timing.end(&mut encoder, timing_scope, 1);
            timing.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        self.device.poll(wgpu::Maintain::Wait);
        let mut copy_encoder =
            labeled_encoder(&self.device, "nephele-terrain-trace-readback-copy");
        copy_encoder.copy_buffer_prefix(
            &self.hit_buffer, &self.readback,
            std::mem::size_of::<GpuHit>() as u64,
        );
        self.queue.submit([copy_encoder.finish()]);
        let slice = self.readback.slice(..);
        let receiver = crate::core::gpu::map_read_channel(&slice);
        self.device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .map_err(|error| MediaError::InvalidTransport(error.to_string()))?
            .map_err(|error| MediaError::InvalidTransport(error.to_string()))?;
        let hit = read_mapped(&self.readback, &slice, |data| *bytemuck::from_bytes::<GpuHit>(data));
        if let Some(timing) = timing {
            self.timing_recorded.set(true);
            let recorded = timing_live && timing.record_into_certificate();
            if !recorded {
                apply_if!(!timing_live => crate::core::degradation::record_degradation(
                    "timing_unavailable",
                    TERRAIN_TRACE_SHADER_LABEL,
                    "timestamp query unavailable or failed for the media terrain-trace pass; certificate passes[].gpu_ms reported as 0",
                ));
                crate::core::certificate::record_pass(TERRAIN_TRACE_SHADER_LABEL, 0.0, 1);
            }
        }
        Ok((hit.normal_hit[3] > 0.5).then_some(hit))
    }
}

impl ReferenceScene for TerrainTraceReferenceScene {
    fn intersect(
        &self,
        ray: Ray,
        maximum_distance: f32,
    ) -> Result<Option<ReferenceSurfaceHit>, MediaError> {
        self.query(ray, maximum_distance)?.map_or(Ok(None), |hit| {
            Ok(Some(ReferenceSurfaceHit {
                distance: hit.point_t[3],
                position: [hit.point_t[0], hit.point_t[1], hit.point_t[2]],
                normal: [hit.normal_hit[0], hit.normal_hit[1], hit.normal_hit[2]],
                albedo: self.albedo,
            }))
        })
    }

    fn occluded(&self, ray: Ray, maximum_distance: f32) -> Result<bool, MediaError> {
        Ok(self.query(ray, maximum_distance)?.is_some())
    }

    fn geometry_reach(&self, _ray: Ray) -> Result<f32, MediaError> {
        Ok(TERRAIN_QUERY_REACH)
    }

    fn medium_interval(
        &self,
        ray: Ray,
        maximum_distance: f32,
    ) -> Result<Option<ReferenceMediumInterval>, MediaError> {
        Ok(self.medium_domain.interval(ray, maximum_distance))
    }
}

impl HybridPathTracer {
    /// Render the integrated terrain/media reference for every acceptance
    /// pixel and sample. The production `terrain_trace` adapter and canonical
    /// stochastic transport are both exercised by every beauty sample.
    ///
    /// This path builds its own GPU resources from the reference description
    /// and can run on the live device after the tracer's device is lost.
    pub fn render_terrain_media_reference(
        &self,
        terrain: &TerrainReferenceDesc,
        context: &TrackingContext,
        homogeneous_medium_reach: f32,
        environment: &EnvironmentDistribution,
        sun: DirectionalSun,
        samples_per_pixel: u64,
        froxel_depth_range: (f32, f32),
        config: ReferenceTransportConfig,
        full_viewport: [u32; 2],
        crop_origin: [u32; 2],
        camera_basis: [[f32; 3]; 3],
    ) -> Result<TerrainMediaReferenceOutput, MediaError> {
        let gpu = try_ctx_generation().map_err(render_error)?;
        Self::render_terrain_media_reference_on(
            &gpu,
            terrain,
            context,
            homogeneous_medium_reach,
            environment,
            sun,
            samples_per_pixel,
            froxel_depth_range,
            config,
            full_viewport,
            crop_origin,
            camera_basis,
        )
        .map_err(render_error)?
    }

    pub(crate) fn render_terrain_media_reference_on(
        gpu: &Arc<GpuGeneration>,
        terrain: &TerrainReferenceDesc,
        context: &TrackingContext,
        homogeneous_medium_reach: f32,
        environment: &EnvironmentDistribution,
        sun: DirectionalSun,
        samples_per_pixel: u64,
        froxel_depth_range: (f32, f32),
        config: ReferenceTransportConfig,
        full_viewport: [u32; 2],
        crop_origin: [u32; 2],
        camera_basis: [[f32; 3]; 3],
    ) -> RenderResult<Result<TerrainMediaReferenceOutput, MediaError>> {
        let output = gpu.run_on_live_device(|| -> RenderResult<_> {
            Ok(Self::dispatch_terrain_media_reference(
                gpu,
                terrain,
                context,
                homogeneous_medium_reach,
                environment,
                sun,
                samples_per_pixel,
                froxel_depth_range,
                config,
                full_viewport,
                crop_origin,
                camera_basis,
            ))
        })?;
        apply_if!(output.is_ok() => crate::core::certificate::observe_gpu_generation(gpu, false));
        Ok(output)
    }

    fn dispatch_terrain_media_reference(
        gpu: &GpuGeneration,
        terrain: &TerrainReferenceDesc,
        context: &TrackingContext,
        homogeneous_medium_reach: f32,
        environment: &EnvironmentDistribution,
        sun: DirectionalSun,
        samples_per_pixel: u64,
        froxel_depth_range: (f32, f32),
        config: ReferenceTransportConfig,
        full_viewport: [u32; 2],
        crop_origin: [u32; 2],
        camera_basis: [[f32; 3]; 3],
    ) -> Result<TerrainMediaReferenceOutput, MediaError> {
        reject_if!(terrain.width == 0 || terrain.height == 0 || samples_per_pixel == 0 =>
            MediaError::transport("reference width, height, and samples_per_pixel must be positive"));
        validate_reference_crop([terrain.width, terrain.height], full_viewport, crop_origin)?;
        let pixel_count = usize::try_from(
            u64::from(terrain.width).checked_mul(u64::from(terrain.height))
                .or_message(MediaError::InvalidTransport, "reference pixel count overflowed")?,
        )
        .map_err(|_| MediaError::transport("reference pixel count overflowed"))?;
        let scene =
            TerrainTraceReferenceScene::new(gpu, terrain, context, homogeneous_medium_reach)?;
        let [forward, right, up] = camera_basis.map(glam::Vec3::from);
        reject_if! {
            [forward, right, up]
                .iter()
                .any(|axis| !axis.is_finite() || *axis == glam::Vec3::ZERO) =>
                MediaError::transport("reference camera basis is degenerate"),
        }
        let tan_half_fov = (terrain.fov_y_deg.to_radians() * 0.5).tan();
        if !tan_half_fov.is_finite() || tan_half_fov <= 0.0 {
            return Err(MediaError::transport("reference fov_y_deg must be finite and in (0, 180)"));
        }
        let aspect = full_viewport[0] as f32 / full_viewport[1] as f32;
        let mut beauty = vec![0.0; pixel_count * 3];
        let mut transmittance = vec![0.0; pixel_count * 3];
        let mut in_scatter = vec![0.0; pixel_count * 3];
        let mut cloud_shadow = vec![0.0; pixel_count * 3];
        let mut terrain_slice = vec![0.0; pixel_count];
        let mut terrain_hit = vec![0; pixel_count];
        let mut media_lighting_visibility = vec![0; pixel_count];
        let mut step_count = 0u64;
        let mut executed_multi_scatter = false;
        for y in 0..terrain.height {
            for x in 0..terrain.width {
                let pixel = u64::from(y) * u64::from(terrain.width) + u64::from(x);
                let absolute_x = crop_origin[0] + x;
                let absolute_y = crop_origin[1] + y;
                let sample_pixel =
                    u64::from(absolute_y) * u64::from(full_viewport[0]) + u64::from(absolute_x);
                let ndc =
                    reference_pixel_ndc(full_viewport, crop_origin, [x, y], aspect, tan_half_fov);
                let ray = Ray {
                    origin: terrain.cam_origin,
                    direction: (forward + right * ndc.x + up * ndc.y)
                        .normalize()
                        .to_array(),
                };
                let maximum = scene.geometry_reach(ray)?;
                let surface = scene.intersect(ray, maximum)?;
                let distance = surface.map_or(maximum, |hit| hit.distance);
                terrain_hit[pixel as usize] = u8::from(surface.is_some());
                terrain_slice[pixel as usize] = if surface.is_some() {
                    froxel_slice_coordinate(distance, froxel_depth_range.0, froxel_depth_range.1)?
                } else {
                    REALTIME_FROXEL_DEPTH_SLICES
                };
                media_lighting_visibility[pixel as usize] =
                    classify_media_lighting(&scene, ray, distance, sun.direction_to_sun)?;
                for sample in 0..samples_per_pixel {
                    let identity = SampleIdentity {
                        frame: u64::from(terrain.seed),
                        pixel: sample_pixel,
                        sample,
                        bounce: 0,
                    };
                    let transport = trace_reference_rgb_sample(
                        context,
                        &scene,
                        environment,
                        sun,
                        ray,
                        identity,
                        config,
                    )?;
                    step_count = step_count.saturating_add(transport.tracking_step_count);
                    executed_multi_scatter |= transport.collision_count > 1;
                    let (camera_t, steps) = tracked_transmittance(
                        context,
                        &scene,
                        ray,
                        distance,
                        SampleIdentity {
                            sample: sample.wrapping_add(0x4000),
                            ..identity
                        },
                    )?;
                    step_count = step_count.saturating_add(steps);
                    let (sun_t, steps) = if let Some(hit) = surface {
                        let sun_ray = Ray {
                            origin: hit.position,
                            direction: sun.direction_to_sun,
                        };
                        tracked_transmittance(
                            context,
                            &scene,
                            sun_ray,
                            scene.geometry_reach(sun_ray)?,
                            SampleIdentity {
                                sample: sample.wrapping_add(0x5000),
                                ..identity
                            },
                        )?
                    } else {
                        (Rgb::ONE, 0)
                    };
                    step_count = step_count.saturating_add(steps);
                    let index = pixel as usize * 3;
                    for channel in 0..3 {
                        beauty[index + channel] += transport.radiance.components()[channel];
                        transmittance[index + channel] += camera_t.components()[channel];
                        cloud_shadow[index + channel] += sun_t.components()[channel];
                        if transport.collision_count > 0 {
                            in_scatter[index + channel] += transport.radiance.components()[channel];
                        }
                    }
                }
            }
        }
        let scale = 1.0 / samples_per_pixel as f32;
        for values in [
            &mut beauty,
            &mut transmittance,
            &mut in_scatter,
            &mut cloud_shadow,
        ] {
            for value in values {
                *value *= scale;
            }
        }
        let optical_depth = crate::util::map_collect(transmittance.iter(), |value| {
            -value.max(f32::MIN_POSITIVE).ln()
        });
        let info = gpu.adapter.get_info();
        Ok(TerrainMediaReferenceOutput {
            beauty,
            transmittance,
            in_scatter,
            cloud_shadow,
            optical_depth,
            terrain_slice,
            terrain_hit,
            media_lighting_visibility,
            sample_count: pixel_count as u64 * samples_per_pixel,
            step_count,
            majorant_proof: context.majorant().proof().clone(),
            executed_multi_scatter,
            host_visible_bytes: pixel_count as u64 * (5 * 3 * 4 + 4 + 2),
            adapter: info.name,
            backend: format!("{:?}", info.backend),
            driver: [info.driver, info.driver_info]
                .into_iter()
                .filter(|value| !value.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
        })
    }
}

fn classify_media_lighting<S: ReferenceScene>(
    scene: &S,
    camera_ray: Ray,
    maximum_distance: f32,
    direction_to_sun: [f32; 3],
) -> Result<u8, MediaError> {
    let_or!(Some(interval) = scene.medium_interval(camera_ray, maximum_distance)? => return Ok(0));
    return_if!(interval.end <= interval.start => Ok(0));
    let midpoint = interval.start + 0.5 * (interval.end - interval.start);
    let sun_ray = Ray {
        origin: [0, 1, 2].map(|i| camera_ray.origin[i] + camera_ray.direction[i] * midpoint),
        direction: direction_to_sun,
    };
    Ok(
        select_value!(scene.occluded(sun_ray, scene.geometry_reach(sun_ray)?)? => 1; otherwise 2),
    )
}

fn validate_reference_crop(
    output_size: [u32; 2],
    full_viewport: [u32; 2],
    crop_origin: [u32; 2],
) -> Result<(), MediaError> {
    reject_if!(full_viewport.contains(&0) =>
        MediaError::transport("reference full viewport dimensions must be positive"));
    let crop_end = [0, 1].map(|i| crop_origin[i].checked_add(output_size[i]));
    reject_if! {
        crop_end[0].is_none_or(|end| end > full_viewport[0])
            || crop_end[1].is_none_or(|end| end > full_viewport[1]) =>
            MediaError::transport("reference crop must lie within the full viewport"),
    }
    Ok(())
}

fn reference_pixel_ndc(
    full_viewport: [u32; 2],
    crop_origin: [u32; 2],
    output_pixel: [u32; 2],
    aspect: f32,
    tan_half_fov: f32,
) -> glam::Vec2 {
    let x = crop_origin[0] + output_pixel[0];
    let y = crop_origin[1] + output_pixel[1];
    glam::Vec2::new(
        (2.0 * (x as f32 + 0.5) / full_viewport[0] as f32 - 1.0) * aspect * tan_half_fov,
        (1.0 - 2.0 * (y as f32 + 0.5) / full_viewport[1] as f32) * tan_half_fov,
    )
}

fn froxel_slice_coordinate(distance: f32, near: f32, far: f32) -> Result<f32, MediaError> {
    reject_if! {
        !distance.is_finite()
            || distance < 0.0
            || !near.is_finite()
            || !far.is_finite()
            || near <= 0.0
            || far <= near => MediaError::transport(
                "froxel slice mapping requires finite distance >= 0 and 0 < near < far",
            ),
    }
    let unit = ((distance.max(near) / near).ln() / (far / near).ln()).clamp(0.0, 1.0);
    Ok((unit * REALTIME_FROXEL_DEPTH_SLICES).min(REALTIME_FROXEL_DEPTH_SLICES - 1.0))
}

#[cfg(test)]
mod froxel_slice_tests {
    use super::*;

    struct LightingScene {
        interval: Option<ReferenceMediumInterval>,
        blocked: bool,
    }

    impl ReferenceScene for LightingScene {
        fn intersect(
            &self,
            _ray: Ray,
            _maximum_distance: f32,
        ) -> Result<Option<ReferenceSurfaceHit>, MediaError> {
            Ok(None)
        }

        fn occluded(&self, _ray: Ray, _maximum_distance: f32) -> Result<bool, MediaError> {
            Ok(self.blocked)
        }

        fn geometry_reach(&self, _ray: Ray) -> Result<f32, MediaError> {
            Ok(100.0)
        }

        fn medium_interval(
            &self,
            _ray: Ray,
            _maximum_distance: f32,
        ) -> Result<Option<ReferenceMediumInterval>, MediaError> {
            Ok(self.interval)
        }
    }

    #[test]
    fn reference_terrain_distance_uses_realtime_logarithmic_slice_mapping() {
        let near = 0.1;
        let far = 1000.0;
        assert_eq!(froxel_slice_coordinate(near, near, far).unwrap(), 0.0);
        assert_eq!(froxel_slice_coordinate(far, near, far).unwrap(), 63.0);
        let geometric_midpoint = (near * far).sqrt();
        assert_eq!(
            froxel_slice_coordinate(geometric_midpoint, near, far).unwrap(),
            32.0
        );
    }

    #[test]
    fn crop_ray_matches_corresponding_full_frame_ray() {
        let aspect = 1.0;
        let tan_half_fov = (45.0f32.to_radians() * 0.5).tan();
        let full = reference_pixel_ndc([64, 64], [0, 0], [40, 45], aspect, tan_half_fov);
        let crop = reference_pixel_ndc([64, 64], [24, 24], [16, 21], aspect, tan_half_fov);
        let forward = glam::Vec3::NEG_Z;
        let right = glam::Vec3::X;
        let up = glam::Vec3::Y;
        assert_eq!(
            (forward + right * full.x + up * full.y).normalize(),
            (forward + right * crop.x + up * crop.y).normalize()
        );
    }

    #[test]
    fn invalid_reference_crop_bounds_fail_closed() {
        assert!(validate_reference_crop([16, 16], [64, 64], [48, 48]).is_ok());
        assert!(validate_reference_crop([16, 16], [64, 64], [49, 48]).is_err());
        assert!(validate_reference_crop([16, 16], [0, 64], [0, 0]).is_err());
        assert!(validate_reference_crop([16, 16], [64, 64], [u32::MAX, 0]).is_err());
    }

    #[test]
    fn media_lighting_classification_is_exact_and_reference_only() {
        let ray = Ray {
            origin: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
        };
        let no_medium = LightingScene {
            interval: None,
            blocked: true,
        };
        assert_eq!(
            classify_media_lighting(&no_medium, ray, 10.0, [0.0, 1.0, 0.0]).unwrap(),
            0
        );
        for (blocked, expected) in [(true, 1), (false, 2)] {
            let scene = LightingScene {
                interval: Some(ReferenceMediumInterval {
                    start: 2.0,
                    end: 6.0,
                }),
                blocked,
            };
            assert_eq!(
                classify_media_lighting(&scene, ray, 10.0, [0.0, 1.0, 0.0]).unwrap(),
                expected
            );
        }
    }
}

fn tracked_transmittance<S: ReferenceScene>(
    context: &TrackingContext,
    scene: &S,
    ray: Ray,
    maximum_distance: f32,
    identity: SampleIdentity,
) -> Result<(Rgb, u64), MediaError> {
    let Some(interval) = scene.medium_interval(ray, maximum_distance)? else {
        return Ok((Rgb::ONE, 0));
    };
    ratio_track(
        context,
        Ray {
            origin: [0, 1, 2].map(|i| ray.origin[i] + ray.direction[i] * interval.start),
            direction: ray.direction,
        },
        interval.end - interval.start,
        identity,
    )
}

fn ray_box_interval(
    ray: Ray,
    bounds: Bounds3,
    maximum_distance: f32,
) -> Option<ReferenceMediumInterval> {
    let mut start = 0.0f32;
    let mut end = maximum_distance;
    for axis in 0..3 {
        if ray.direction[axis] == 0.0 {
            return_if!(ray.origin[axis] < bounds.min[axis] || ray.origin[axis] > bounds.max[axis] =>
                None);
            continue;
        }
        let inverse = ray.direction[axis].recip();
        let a = (bounds.min[axis] - ray.origin[axis]) * inverse;
        let b = (bounds.max[axis] - ray.origin[axis]) * inverse;
        start = start.max(a.min(b));
        end = end.min(a.max(b));
        return_if!(end < start => None);
    }
    (end > start).then_some(ReferenceMediumInterval { start, end })
}

fn render_error(error: impl std::fmt::Display) -> MediaError {
    MediaError::InvalidTransport(format!("terrain_trace adapter failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{
        DensityMapping, Homogeneous, MajorantGrid, Medium, Phase, ReferenceTransportConfig,
    };

    fn flat_terrain_desc() -> TerrainReferenceDesc {
        TerrainReferenceDesc {
            heights: vec![0.0; 4],
            dem_width: 2,
            dem_height: 2,
            spacing: (2.0, 2.0),
            exaggeration: 1.0,
            albedo: [0.5; 3],
            cam_origin: [0.0, 2.0, 0.0],
            cam_look_at: [0.0, 0.0, 0.0],
            cam_up: [0.0, 0.0, -1.0],
            fov_y_deg: 45.0,
            exposure: 1.0,
            sun_azimuth_deg: 0.0,
            sun_elevation_deg: 45.0,
            sun_intensity: 0.0,
            sun_color: [0.0; 3],
            observer_geodetic_deg: [0.0; 2],
            earth_model: crate::geo::refraction::EarthModel::Flat,
            refraction_model: crate::geo::refraction::RefractionModel::None,
            env_map: None,
            env_intensity: 1.0,
            atmosphere: None,
            mesh: None,
            width: 1,
            height: 1,
            seed: 7,
            spp: 1,
            max_frames: 1,
            min_frames: 1,
            variance_threshold: 1.0,
            albedo_map: None,
            albedo_sampling: super::super::AlbedoSampling::Bilinear,
            turbidity: 1.0,
            camera_model: super::super::CameraModel::Pinhole,
            seamless_camera: false,
            ortho_half_height: 1.0,
            sensor_rect: [0.0, 0.0, 1.0, 1.0],
            full_width: 1,
            full_height: 1,
            pixel_offset_x: 0,
            pixel_offset_y: 0,
            sdf_scene: None,
        }
    }

    #[test]
    fn adapter_shader_calls_the_production_terrain_trace() {
        let source = format!("{}\n{QUERY_SHADER}", crate::shader_sources::hybrid_kernel());
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert!(QUERY_SHADER.contains("let hit = terrain_trace(ray, false, true);"));
        assert!(QUERY_SHADER.contains("nephele_terrain_hits[gid.x].point_t"));
    }

    #[test]
    fn bounded_medium_interval_is_distinct_from_geometry_reach() {
        let interval = ray_box_interval(
            Ray {
                origin: [0.0, 0.0, -4.0],
                direction: [0.0, 0.0, 1.0],
            },
            Bounds3 {
                min: [-1.0; 3],
                max: [1.0; 3],
            },
            TERRAIN_QUERY_REACH,
        )
        .unwrap();
        assert_eq!(
            interval,
            ReferenceMediumInterval {
                start: 3.0,
                end: 5.0
            }
        );
    }

    #[test]
    #[ignore = "requires an available GPU adapter; run in the exact-head physical lane"]
    fn production_terrain_adapter_drives_non_vacuum_transport() {
        let capture =
            crate::core::certificate::begin_render_capture("media.volumetric_reference.timing");
        let medium = Medium::new(
            [1.0e6; 3],
            [0.0; 3],
            Phase::Isotropic,
            DensityField::Homogeneous(Homogeneous {
                authored_density: 1.0,
                mapping: DensityMapping {
                    physical_density_per_authored_unit: 1.0,
                },
            }),
        )
        .unwrap();
        let context =
            TrackingContext::new(medium.clone(), MajorantGrid::construct(&medium, 1).unwrap())
                .unwrap();
        let gpu = try_ctx_generation().unwrap();
        let scene =
            TerrainTraceReferenceScene::new(&gpu, &flat_terrain_desc(), &context, 2.0).unwrap();
        let camera_ray = Ray {
            origin: [0.0, 2.0, 0.0],
            direction: [0.0, -1.0, 0.0],
        };
        assert!(scene
            .intersect(camera_ray, TERRAIN_QUERY_REACH)
            .unwrap()
            .is_some());
        let sample = trace_reference_rgb_sample(
            &context,
            &scene,
            &EnvironmentDistribution::new(1, 1, vec![Rgb::ONE]).unwrap(),
            DirectionalSun::new([0.0, 1.0, 0.0], [0.0; 3]).unwrap(),
            camera_ray,
            SampleIdentity {
                frame: 0,
                pixel: 0,
                sample: 0,
                bounce: 0,
            },
            ReferenceTransportConfig {
                roulette_start_bounce: 0,
                roulette_minimum_probability: 0.0,
            },
        )
        .unwrap();
        assert_eq!(sample.collision_count, 1);
        assert_eq!(sample.surface_count, 0);
        assert_eq!(sample.radiance, Rgb::ZERO);
        capture.finish();
        let report: serde_json::Value = serde_json::from_str(
            &crate::core::certificate::execution_report_json().expect("certificate assembles"),
        )
        .expect("certificate parses");
        let pass = &report["passes"][0];
        assert_eq!(pass["label"], TERRAIN_TRACE_SHADER_LABEL);
        let gpu_ms = pass["gpu_ms"].as_f64().expect("gpu_ms is numeric");
        eprintln!(
            "[media timing] backend={} gpu_ms={gpu_ms}",
            report["adapter"]["backend"]
        );
        if gpu_ms == 0.0 {
            assert!(report["degradations"].as_array().is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry["kind"] == "timing_unavailable"
                        && entry["name"] == TERRAIN_TRACE_SHADER_LABEL
                })
            }));
        } else {
            assert!(gpu_ms > 0.0, "live GPU timing must be positive");
        }
    }

    #[test]
    #[ignore = "requires an available GPU adapter; run in the exact-head physical lane"]
    fn oblique_crop_ray_hits_continuous_flat_y_up_heightfield() {
        let medium = Medium::new(
            [0.01; 3],
            [0.01; 3],
            Phase::Isotropic,
            DensityField::Homogeneous(Homogeneous {
                authored_density: 1.0,
                mapping: DensityMapping {
                    physical_density_per_authored_unit: 1.0,
                },
            }),
        )
        .unwrap();
        let context =
            TrackingContext::new(medium.clone(), MajorantGrid::construct(&medium, 1).unwrap())
                .unwrap();
        let mut terrain = flat_terrain_desc();
        terrain.heights = vec![10.0; 16 * 16];
        terrain.dem_width = 16;
        terrain.dem_height = 16;
        terrain.spacing = (4.0, 4.0);
        terrain.cam_origin = [0.0, 46.98463, 17.101007];
        terrain.cam_look_at = [0.0; 3];
        terrain.cam_up = [0.0, 1.0, 0.0];
        let gpu = try_ctx_generation().unwrap();
        let scene = TerrainTraceReferenceScene::new(&gpu, &terrain, &context, 120.0).unwrap();
        let origin = glam::Vec3::from(terrain.cam_origin);
        let forward = (glam::Vec3::from(terrain.cam_look_at) - origin).normalize();
        let right = forward.cross(glam::Vec3::Y).normalize();
        let up = right.cross(forward).normalize();
        let mut hits = 0;
        for local_y in 0..16 {
            for local_x in 0..16 {
                let ndc = reference_pixel_ndc(
                    [64, 64],
                    [0, 24],
                    [local_x, local_y],
                    1.0,
                    (45.0f32.to_radians() * 0.5).tan(),
                );
                let direction = (forward + right * ndc.x + up * ndc.y).normalize();
                let plane_t = (10.0 - origin.y) / direction.y;
                let plane_hit = origin + direction * plane_t;
                assert!((-30.0..=30.0).contains(&plane_hit.x));
                assert!((-30.0..=30.0).contains(&plane_hit.z));
                hits += usize::from(
                    scene
                        .intersect(
                            Ray {
                                origin: origin.to_array(),
                                direction: direction.to_array(),
                            },
                            TERRAIN_QUERY_REACH,
                        )
                        .unwrap()
                        .is_some(),
                );
            }
        }
        assert_eq!(hits, 16 * 16);
    }
}
