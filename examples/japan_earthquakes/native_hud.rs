//! Typography and map furniture for both native presentation targets.
use crate::{Scene, View};
use ab_glyph::{point, Font, FontArc, PxScale, ScaleFont};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

type Ink = [u8; 4];
const PAPER: Ink = [239, 237, 221, 255];
const MUTED: Ink = [164, 187, 188, 255];
const LINE: Ink = [95, 128, 132, 170];
const GOLD: Ink = [255, 204, 121, 255];
const TEAL: Ink = [118, 205, 195, 255];
const ROSE: Ink = [255, 153, 157, 255];
const PANEL: Ink = [12, 25, 32, 255];
const SANS: usize = 0;
const DISPLAY: usize = 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}
const ATTR: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0=>Float32x2,1=>Float32x2,2=>Float32x4];

#[derive(Clone, Copy, Default)]
struct Glyph {
    advance: f32,
    offset: [f32; 2],
    size: [f32; 2],
    uv: [f32; 4],
}
pub struct Overlay {
    vertices: Vec<Vertex>,
}
pub struct Hud {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    glyphs: HashMap<(usize, char), Glyph>,
    em: [f32; 2],
}

impl Hud {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Result<Self> {
        let sans = FontArc::try_from_slice(include_bytes!(
            "../../assets/fonts/NotoSansLatin-subset.ttf"
        ))
        .context("Atlas sans typeface")?;
        let mut display_faces = vec![];
        if let Some(win) = std::env::var_os("WINDIR") {
            display_faces.push(std::path::PathBuf::from(win).join("Fonts/georgia.ttf"));
        }
        display_faces.extend(
            [
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            ]
            .map(Into::into),
        );
        let display = display_faces
            .into_iter()
            .find_map(|path| FontArc::try_from_vec(std::fs::read(path).ok()?).ok())
            .unwrap_or_else(|| sans.clone());
        let em = [22.0, 60.0];
        let side = 1024usize;
        let mut mask = vec![0; side * side];
        // A white texel for solid lines, locator triangles and background panels.
        mask[0] = 255;
        let mut glyphs = HashMap::new();
        let (mut x, mut y, mut row_h) = (3usize, 2usize, 0usize);
        for (style, f) in [sans, display].into_iter().enumerate() {
            let scale = PxScale::from(f.pt_to_px_scale(em[style] * 0.75).context("Font units")?.x);
            let font = f.as_scaled(scale);
            for c in ' '..='~' {
                let id = font.glyph_id(c);
                let mut entry = Glyph {
                    advance: font.h_advance(id),
                    ..Default::default()
                };
                if let Some(outline) =
                    f.outline_glyph(id.with_scale_and_position(scale, point(0., 0.)))
                {
                    let b = outline.px_bounds();
                    let (w, h) = (b.width() as usize, b.height() as usize);
                    if x + w + 2 >= side {
                        x = 2;
                        y += row_h + 2;
                        row_h = 0;
                    }
                    anyhow::ensure!(y + h + 2 < side, "Typeface atlas is full");
                    outline.draw(|i, j, a| {
                        mask[(y + j as usize) * side + x + i as usize] = (a * 255.).round() as u8
                    });
                    entry.offset = [b.min.x, b.min.y];
                    entry.size = [w as f32, h as f32];
                    entry.uv = [
                        x as f32 / side as f32,
                        y as f32 / side as f32,
                        (x + w) as f32 / side as f32,
                        (y + h) as f32 / side as f32,
                    ];
                    x += w + 2;
                    row_h = row_h.max(h);
                }
                glyphs.insert((style, c), entry);
            }
        }
        let size = wgpu::Extent3d {
            width: side as u32,
            height: side as u32,
            depth_or_array_layers: 1,
        };
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Earthquake type atlas"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            atlas.as_image_copy(),
            &mask,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(side as u32),
                rows_per_image: None,
            },
            size,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Map typography"),
            source: wgpu::ShaderSource::Wgsl(include_str!("native_hud.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Cartographic labels"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "label_vs",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTR,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "label_fs",
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Map type atlas"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &atlas.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Ok(Self {
            pipeline,
            bind,
            glyphs,
            em,
        })
    }

    pub fn draw(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        pick: &wgpu::TextureView,
        overlay: &Overlay,
    ) {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Earthquake labels and locator"),
            contents: bytemuck::cast_slice(&overlay.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Map marginalia"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: pick,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..overlay.vertices.len() as u32, 0..1);
    }
}

struct Page<'a> {
    hud: &'a Hud,
    vertices: Vec<Vertex>,
    width: f32,
    height: f32,
}
const SOLID: [f32; 4] = [0.5 / 1024.0; 4];
impl Page<'_> {
    fn vertex(&mut self, p: [f32; 2], uv: [f32; 2], ink: Ink) {
        self.vertices.push(Vertex {
            pos: [2. * p[0] / self.width - 1., 1. - 2. * p[1] / self.height],
            uv,
            color: ink.map(|v| v as f32 / 255.),
        });
    }
    fn quad(&mut self, rect: [f32; 4], uv: [f32; 4], ink: Ink) {
        let [x, y, r, b] = rect;
        let [u, v, s, t] = uv;
        for (p, st) in [
            ([x, y], [u, v]),
            ([r, y], [s, v]),
            ([r, b], [s, t]),
            ([x, y], [u, v]),
            ([r, b], [s, t]),
            ([x, b], [u, t]),
        ] {
            self.vertex(p, st, ink);
        }
    }
    fn rect(&mut self, r: [f32; 4], ink: Ink) {
        self.quad(r, SOLID, ink);
    }
    fn text(
        &mut self,
        style: usize,
        mut x: f32,
        y: f32,
        px: f32,
        tracking: f32,
        ink: Ink,
        text: &str,
    ) {
        let k = px / self.hud.em[style];
        for ch in text.chars() {
            if let Some(g) = self.hud.glyphs.get(&(style, ch)).copied() {
                let left = x + k * g.offset[0];
                let top = y + k * g.offset[1];
                if g.size[0] > 0. {
                    self.quad(
                        [left, top, left + g.size[0] * k, top + g.size[1] * k],
                        g.uv,
                        ink,
                    );
                }
                x += g.advance * k + tracking;
            }
        }
    }
    fn small(&mut self, x: f32, y: f32, ink: Ink, text: &str) {
        self.text(SANS, x, y, 12., 1.55, ink, text);
    }
}

impl Hud {
    pub fn compose(&self, scene: &Scene, view: &View, size: [u32; 2]) -> Overlay {
        let scale = (size[0] as f32 / 1280.).min(size[1] as f32 / 805.);
        let (w, h) = (size[0] as f32 / scale, size[1] as f32 / scale);
        let mut p = Page {
            hud: self,
            vertices: vec![],
            width: w,
            height: h,
        };
        let margin = 32.;
        let bottom = h - 112.;
        // The locator is projected from the exact coastline used in the scene.
        // Keep the compact inset north-up as the perspective camera orbits.
        let (lx, ly) = (w - 104., 72.);
        p.rect([w - 185., 15., w - 24., 138.], PANEL);
        let map = |x: f32, z: f32| [lx + x * 0.057, ly + z * 0.057];
        for tri in scene.land.chunks_exact(3) {
            if tri.iter().all(|v| v[0].abs() < 1250. && v[2].abs() < 930.) {
                for v in tri {
                    p.vertex(map(v[0], v[2]), [SOLID[0]; 2], [103, 137, 132, 255]);
                }
            }
        }
        if view.swath.clip {
            let a = view.swath.direction() * view.swath.length / 2.;
            let b = view.swath.direction().perp() * view.swath.width / 2.;
            for delta in [-a - b, a - b, a + b, -a - b, a + b, -a + b] {
                let v = view.swath.center + delta;
                p.vertex(map(v.x, v.y), [SOLID[0]; 2], [249, 192, 95, 210]);
            }
        }
        if let Some(q) = scene.pick(view.selected) {
            let [x, y] = map(q.position[0], q.position[2]);
            p.rect([x - 2., y - 2., x + 2., y + 2.], PAPER);
        }
        p.small(w - 174., 34., PAPER, "JAPAN");
        p.text(SANS, w - 44., 34., 11., 0., MUTED, "N");
        // A dark backing preserves contrast over both bright islands and open water.
        for (left, right, a, b) in [(0., 316., 255, 250), (316., 425., 250, 0)] {
            for (top, base, opacity) in [(0., 100., 1.), (100., 157., 0.)] {
                for (x, y, alpha) in [
                    (left, top, a),
                    (right, top, b),
                    (right, base, b),
                    (left, top, a),
                    (right, base, b),
                    (left, base, a),
                ] {
                    let mut ink = PANEL;
                    ink[3] = if y == base {
                        (alpha as f32 * opacity) as u8
                    } else {
                        alpha
                    };
                    p.vertex([x, y], [SOLID[0]; 2], ink);
                }
            }
        }
        p.small(
            margin,
            38.,
            TEAL,
            if view.swath.clip {
                "HYPOCENTRES   /   CROSS SECTION"
            } else {
                "HYPOCENTRES   /   PACIFIC ARC"
            },
        );
        p.text(DISPLAY, margin, 79., 43., -0.8, PAPER, "Beneath Japan");
        let n = scene
            .events
            .iter()
            .filter(|q| view.swath.contains(q.position))
            .count();
        let count = if n >= 1000 {
            format!("{},{:03}", n / 1000, n % 1000)
        } else {
            n.to_string()
        };
        let section = if view.swath.clip {
            format!(
                "{count} events  /  {} km wide  /  {}-{} km deep  /  1x",
                view.swath.width, view.swath.depth[0], view.swath.depth[1]
            )
        } else {
            format!("{count} events   /   full catalog   /   1x")
        };
        p.text(SANS, margin, 101., 14., 0.1, MUTED, &section);
        if !view.swath.clip && view.camera.distance < 600. {
            let y = view.camera.eye().y;
            p.small(
                margin,
                129.,
                TEAL,
                &format!(
                    "CAMERA  {:.0} KM {} DATUM",
                    y.abs(),
                    if y < 0. { "BELOW" } else { "ABOVE" }
                ),
            );
        }
        // Locate the depth ticks on the measured west end of the swath.
        if view.swath.clip && view.camera.distance > 600. {
            let a = view.swath.direction() * view.swath.length / 2.;
            let c = view.swath.center + if a.x < 0. { a } else { -a };
            let matrix = view.camera.matrix(size);
            let corner = c;
            for depth in [100., 300., 500.] {
                let world = Vec3::new(corner.x, -depth, corner.y);
                let clip = matrix * world.extend(1.);
                if clip.w <= 0. {
                    continue;
                }
                let (x, y) = (
                    (clip.x / clip.w + 1.) * w * 0.5,
                    (1. - clip.y / clip.w) * h * 0.5,
                );
                if x > 70. && x < w - 40. && y > 145. && y < bottom - 16. {
                    p.rect([x - 6., y, x + 3., y + 1.], LINE);
                    p.text(
                        SANS,
                        x - 56.,
                        y + 4.,
                        12.,
                        0.,
                        MUTED,
                        &format!("{depth:.0} km"),
                    );
                }
            }
        }
        p.rect([0., bottom, w, h], PANEL);
        p.rect(
            [margin - 8., bottom - 29., margin + 548., bottom],
            [12, 25, 32, 230],
        );
        p.small(margin, bottom - 10., MUTED, "QUAKE DEPTH");
        for (i, (value, ink)) in [
            ("0 km", [255, 195, 109, 255]),
            ("150", [243, 121, 71, 255]),
            ("500+", [202, 113, 189, 255]),
        ]
        .iter()
        .enumerate()
        {
            let x = margin + 123. + i as f32 * 59.;
            p.rect([x, bottom - 16., x + 7., bottom - 9.], *ink);
            p.text(SANS, x + 12., bottom - 9., 12., 0., PAPER, value);
        }
        p.rect(
            [margin + 308., bottom - 14., margin + 328., bottom - 12.],
            TEAL,
        );
        p.text(
            SANS,
            margin + 335.,
            bottom - 9.,
            12.,
            0.,
            MUTED,
            "Slab contours every 25 km",
        );
        p.rect([margin, bottom, w - margin, bottom + 1.], LINE);
        let x1 = 0.29 * w;
        let x2 = 0.465 * w;
        let x3 = 0.635 * w;
        p.small(margin, bottom + 25., GOLD, "SELECTED EARTHQUAKE");
        if let Some(q) = scene.pick(view.selected) {
            p.text(DISPLAY, margin, bottom + 53., 26., -0.4, PAPER, &q.id);
            let pos = format!(
                "{:.2} N   {:.2} E{}",
                q.latitude,
                q.longitude,
                if view.swath.contains(q.position) {
                    ""
                } else {
                    "   /   clipped"
                }
            );
            p.text(SANS, margin, bottom + 73., 13., 0., MUTED, &pos);
            p.small(x1, bottom + 25., MUTED, "CATALOG DEPTH");
            p.text(
                DISPLAY,
                x1,
                bottom + 53.,
                26.,
                -0.4,
                PAPER,
                &format!("{:.3} km", q.reported_depth),
            );
            p.small(
                x2,
                bottom + 25.,
                TEAL,
                if scene.shared_zero() {
                    "EVENT - SLAB / EGM96"
                } else {
                    "NOMINAL EVENT - SLAB"
                },
            );
            let offset = q.slab_depth.map_or_else(
                || "No coverage".into(),
                |z| format!("{:+.3} km", q.reported_depth - z),
            );
            p.text(DISPLAY, x2, bottom + 53., 26., -0.4, PAPER, &offset);
            if let Some(z) = q.slab_depth {
                p.text(
                    SANS,
                    x2,
                    bottom + 73.,
                    13.,
                    0.,
                    MUTED,
                    &if scene.shared_zero() {
                        format!("Hirose Pacific {z:.3} km")
                    } else {
                        format!("Slab {z:.2} km / zero unverified")
                    },
                );
            }
            p.small(x3, bottom + 25., ROSE, "PHASE ARRIVAL");
            if let Some(ray) = &q.ray {
                p.text(
                    DISPLAY,
                    x3,
                    bottom + 53.,
                    26.,
                    -0.4,
                    PAPER,
                    &format!("{}   {:+.3} s", ray.phase, ray.observed_minus_predicted_s),
                );
                p.text(
                    SANS,
                    x3,
                    bottom + 73.,
                    13.,
                    0.,
                    MUTED,
                    &format!("{}   /   observed - predicted", ray.station),
                );
                let time = |s: &str| s.get(11..23).unwrap_or(s).to_owned();
                p.text(
                    SANS,
                    w - 210.,
                    bottom + 39.,
                    13.,
                    0.,
                    MUTED,
                    &format!("Predicted    {} UTC", time(&ray.predicted_utc)),
                );
                p.text(
                    SANS,
                    w - 210.,
                    bottom + 60.,
                    13.,
                    0.,
                    MUTED,
                    &format!("Observed   {} UTC", time(&ray.observed_utc)),
                );
            } else {
                p.text(
                    SANS,
                    x3,
                    bottom + 53.,
                    16.,
                    0.,
                    MUTED,
                    "No matched station pick",
                );
            }
        } else {
            p.text(
                DISPLAY,
                margin,
                bottom + 53.,
                24.,
                0.,
                PAPER,
                "Pick an earthquake",
            );
        }
        p.rect([margin, h - 27., w - margin, h - 26.], LINE);
        p.text(SANS,margin,h-9.,12.,0.25,MUTED,"Drag to orbit    /    Click to inspect    /    4 section    /    5 arc    /    6 dive    /    P print or edit section    /    H controls");
        p.text(SANS, w - 257., h - 9., 12., 0., MUTED, &scene.catalog);
        if view.help {
            let x = margin;
            let y = 130.;
            p.rect([x - 12., y - 9., x + 350., y + 224.], PANEL);
            p.small(x, y + 15., TEAL, "FLIGHT CONTROLS");
            for (i, (key, action)) in [
                ("Drag / scroll", "Orbit / dolly"),
                ("W A S D", "Fly forward, back or sideways"),
                ("Space / Shift", "Rise / descend"),
                ("1 2 3 / 4 5 6", "Above, side, below / section, arc, dive"),
                ("Arrows / J L", "Move / rotate the section"),
                ("[ ]  /  -  =", "Resize section width / length"),
                ("V  /  C  /  B", "Clip / open the land / show slab"),
                ("Click / F", "Pick / focus an earthquake"),
                ("P  /  R  /  H", "Print or edit section / reset / help"),
            ]
            .iter()
            .enumerate()
            {
                let baseline = y + 42. + 20. * i as f32;
                p.text(SANS, x, baseline, 13., 0., PAPER, key);
                p.text(SANS, x + 112., baseline, 13., 0., MUTED, action);
            }
        }
        Overlay {
            vertices: p.vertices,
        }
    }
}
