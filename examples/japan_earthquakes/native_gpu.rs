use crate::native_hud::{Hud, Overlay};
use anyhow::{anyhow, ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::mpsc;
use wgpu::util::DeviceExt;

const PICK: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Frame {
    pub view_projection: [[f32; 4]; 4],
    pub swath: [f32; 4],
    pub extent: [f32; 4],
    pub eye: [f32; 4],
    pub depth_range: [f32; 4],
    pub flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
    pub center: [f32; 3],
    pub size: f32,
    pub color: [f32; 3],
    pub pick: u32,
}

const _: () = assert!(std::mem::size_of::<Frame>() == 144);
const _: () = assert!(std::mem::size_of::<Vertex>() == 16);
const _: () = assert!(std::mem::size_of::<Instance>() == 32);
const GEOMETRY: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32];
const POINTS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Uint32];

pub struct Batch {
    buffer: wgpu::Buffer,
    count: u32,
}

pub struct Target {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

pub struct Attachments {
    pub pick: Target,
    depth: Target,
}

pub struct Relief {
    size: u32,
    half_extent: f32,
    heights: Vec<half::f16>,
}

impl Relief {
    pub fn load(directory: &Path, metadata: &serde_json::Value) -> Result<Self> {
        let bytes = std::fs::read(directory.join("japan-relief.png"))
            .context("Reading registered relief")?;
        ensure!(
            metadata["sha256"].as_str() == Some(&format!("{:x}", Sha256::digest(&bytes))),
            "Relief image differs from the registered source"
        );
        let map = image::load_from_memory(&bytes)?.into_luma16();
        let half_extent = metadata["extent_km"]
            .as_f64()
            .context("Missing terrain extent")? as f32;
        ensure!(
            half_extent.is_finite() && half_extent > 0.0 && map.width() == map.height(),
            "Invalid relief footprint"
        );
        Ok(Self {
            size: map.width(),
            half_extent,
            heights: map
                .into_raw()
                .into_iter()
                .map(|v| half::f16::from_f32((v as f32 - 32768.0) * 0.001))
                .collect(),
        })
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
    pub color: wgpu::TextureFormat,
    geo: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    dots: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    pub hud: Hud,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    land: Batch,
    slab: Batch,
    events: Batch,
    terrain: Batch,
    relief_extent: f32,
}

pub fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::util::backend_bits_from_env().unwrap_or(wgpu::Backends::PRIMARY),
        ..Default::default()
    })
}

pub async fn adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        })
        .await
        .context("No compatible native GPU adapter")?;
    ensure!(
        adapter.get_info().device_type != wgpu::DeviceType::Cpu,
        "A physical GPU is required for the native earthquake scene"
    );
    Ok(adapter)
}

fn layout(
    attrs: &[wgpu::VertexAttribute],
    stride: usize,
    instanced: bool,
) -> wgpu::VertexBufferLayout<'_> {
    wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: if instanced {
            wgpu::VertexStepMode::Instance
        } else {
            wgpu::VertexStepMode::Vertex
        },
        attributes: attrs,
    }
}

impl Gpu {
    pub async fn new(
        adapter: &wgpu::Adapter,
        color: wgpu::TextureFormat,
        land: &[Vertex],
        slab: &[Vertex],
        events: &[Instance],
        relief: Option<&Relief>,
    ) -> Result<Self> {
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Japan earthquake scene"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                },
                None,
            )
            .await?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Japan earthquake depth and picking"),
            source: wgpu::ShaderSource::Wgsl(include_str!("native_scene.wgsl").into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera, swath and selection"),
            size: std::mem::size_of::<Frame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Earthquake frame layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                std::mem::size_of::<Frame>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let side = relief.map_or(1, |r| r.size);
        let elevation = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Registered surface elevation in kilometres"),
            size: size_3d([side, side]),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let values = relief.map_or_else(
            || vec![0_u16],
            |r| r.heights.iter().map(|v| v.to_bits()).collect(),
        );
        queue.write_texture(
            elevation.as_image_copy(),
            bytemuck::cast_slice(&values),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(side * 2),
                rows_per_image: None,
            },
            size_3d([side, side]),
        );
        let height_view = elevation.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Earthquake frame binding"),
            layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&height_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Earthquake scene pipeline layout"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry,
                        fragment,
                        buffers: &[wgpu::VertexBufferLayout],
                        topology,
                        depth_write_enabled| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: entry,
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: fragment,
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: color,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: PICK,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
            })
        };
        let geometry = layout(&GEOMETRY, std::mem::size_of::<Vertex>(), false);
        let geo = pipeline(
            "geo_vs",
            "geo_fs",
            std::slice::from_ref(&geometry),
            wgpu::PrimitiveTopology::TriangleList,
            true,
        );
        let segments =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Float32x3, 3 => Uint32];
        let line = pipeline(
            "line_vs",
            "geo_fs",
            &[layout(&segments, std::mem::size_of::<Vertex>() * 2, true)],
            wgpu::PrimitiveTopology::TriangleList,
            false,
        );
        let dots = pipeline(
            "event_vs",
            "event_fs",
            &[layout(&POINTS, std::mem::size_of::<Instance>(), true)],
            wgpu::PrimitiveTopology::TriangleList,
            true,
        );
        let sky = pipeline(
            "sky_vs",
            "sky_fs",
            &[],
            wgpu::PrimitiveTopology::TriangleList,
            false,
        );
        let hud = Hud::new(&device, &queue, color)?;
        if let Some(error) = device.pop_error_scope().await {
            return Err(anyhow!("earthquake GPU pipeline: {error}"));
        }
        let land = upload(&device, "Land triangles", land);
        let slab = upload(&device, "Slab triangles", slab);
        let events = upload(&device, "Stable catalog instances", events);
        let mut mesh = Vec::new();
        if let Some(r) = relief {
            // Vertex samples are four DEM texels apart; fragments retain full-resolution relief.
            let cells = (r.size / 4).max(1);
            for z in 0..cells {
                for x in 0..cells {
                    for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)] {
                        let coord = |v: u32| (2.0 * v as f32 / cells as f32 - 1.0) * r.half_extent;
                        mesh.push(Vertex {
                            position: [coord(x + i), 0.0, coord(z + j)],
                            kind: 6,
                        });
                    }
                }
            }
        }
        let terrain = upload(&device, "Mapzen regional relief", &mesh);
        Ok(Self {
            device,
            queue,
            adapter: adapter.get_info(),
            color,
            geo,
            line,
            dots,
            sky,
            hud,
            terrain,
            relief_extent: relief.map_or(0.0, |r| r.half_extent),
            uniform,
            bind,
            land,
            slab,
            events,
        })
    }

    pub fn target(&self, size: [u32; 2], format: wgpu::TextureFormat, readable: bool) -> Target {
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if readable {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Earthquake scene attachment"),
            size: size_3d(size),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Target { texture, view }
    }

    pub fn attachments(&self, size: [u32; 2]) -> Attachments {
        Attachments {
            pick: self.target(size, PICK, true),
            depth: self.target(size, DEPTH, false),
        }
    }

    pub fn render(
        &self,
        target: &wgpu::TextureView,
        a: &Attachments,
        frame: &Frame,
        lines: &[Vertex],
        show_slab: bool,
        overlay: &Overlay,
    ) {
        let mut uniforms = *frame;
        uniforms.eye[3] = self.relief_extent;
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms));
        let lines = upload(&self.device, "Swath and selected event measurements", lines);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Earthquake geography, measurements and ID buffer"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: clear(wgpu::Color {
                            r: 0.016,
                            g: 0.027,
                            b: 0.043,
                            a: 1.0,
                        }),
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &a.pick.view,
                        resolve_target: None,
                        ops: clear(wgpu::Color::TRANSPARENT),
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &a.depth.view,
                    depth_ops: Some(clear(1.0)),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.geo);
            draw_batch(&mut pass, &self.terrain);
            draw_batch(&mut pass, &self.land);
            if show_slab {
                draw_batch(&mut pass, &self.slab);
            }
            pass.set_pipeline(&self.line);
            if lines.count != 0 {
                pass.set_vertex_buffer(0, lines.buffer.slice(..));
                pass.draw(0..6, 0..lines.count / 2);
            }
            pass.set_pipeline(&self.dots);
            pass.set_vertex_buffer(0, self.events.buffer.slice(..));
            pass.draw(0..6, 0..self.events.count);
        }
        self.hud
            .draw(&self.device, &mut encoder, target, &a.pick.view, overlay);
        self.queue.submit(Some(encoder.finish()));
    }

    pub fn read(&self, texture: &wgpu::Texture, xy: [u32; 2], size: [u32; 2]) -> Result<Vec<u8>> {
        let row = size[0] * 4;
        let padded =
            row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Earthquake attachment readback"),
            size: u64::from(padded) * u64::from(size[1]),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: xy[0],
                    y: xy[1],
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(size[1]),
                },
            },
            size_3d(size),
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        let (send, recv) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        recv.recv()??;
        let view = slice.get_mapped_range();
        Ok(view
            .chunks_exact(padded as usize)
            .flat_map(|bytes| bytes[..row as usize].iter().copied())
            .collect())
    }
}

fn draw_batch<'a>(pass: &mut wgpu::RenderPass<'a>, batch: &'a Batch) {
    if batch.count != 0 {
        pass.set_vertex_buffer(0, batch.buffer.slice(..));
        pass.draw(0..batch.count, 0..1);
    }
}

fn upload<T: Pod>(device: &wgpu::Device, label: &str, vertices: &[T]) -> Batch {
    let bytes = bytemuck::cast_slice(vertices);
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: if bytes.is_empty() { &[0; 16] } else { bytes },
        usage: wgpu::BufferUsages::VERTEX,
    });
    Batch {
        buffer,
        count: vertices.len() as u32,
    }
}

fn clear<V>(value: V) -> wgpu::Operations<V> {
    wgpu::Operations {
        load: wgpu::LoadOp::Clear(value),
        store: wgpu::StoreOp::Store,
    }
}

fn size_3d(size: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    }
}
