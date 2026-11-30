//! Native, true-scale Japan earthquake scene. Run with --help for controls.
#[path = "japan_earthquakes/handoff.rs"]
mod handoff;
#[path = "japan_earthquakes/native_gpu.rs"]
mod native_gpu;
#[path = "japan_earthquakes/native_hud.rs"]
mod native_hud;

use anyhow::{bail, ensure, Context, Result};
use glam::{Mat4, Vec2, Vec3};
use native_gpu::{Frame, Gpu, Instance, Vertex};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowBuilder;

const CONTROLS: &str = "Left drag orbits; left click picks a visible earthquake. Wheel dollies.
W/A/S/D flies, Space rises, Shift descends. 1/2/3 look from above/side/below. 4 opens the section, 5 the full arc, 6 dives beneath the mainshock.
F focuses the selected event. Arrow keys move the swath; J/L rotates it.
[ / ] change width; - / = change length. V toggles clipping; C toggles land cutaway.
B toggles the slab. P opens this section in the print editor, including its depth limits and pick. R resets. H shows controls. Escape exits.
Gold shows selected earthquake and vertical slab offset. Pink shows the station ray.
Selected event and both arrival timestamps also appear in the terminal.";

#[derive(Deserialize)]
struct Scene {
    catalog: String,
    sources: Value,
    world_reference: String,
    missing_depth_count: usize,
    featured_event: Option<String>,
    land_witness: Option<String>,
    start: [f32; 3],
    end: [f32; 3],
    width: f32,
    land: Vec<[f32; 3]>,
    slab: Vec<[f32; 3]>,
    events: Vec<Quake>,
    #[serde(skip)]
    relief: Option<native_gpu::Relief>,
}

#[derive(Deserialize)]
struct Quake {
    id: String,
    position: [f32; 3],
    longitude: f64,
    latitude: f64,
    origin_utc: String,
    reported_depth: f64,
    slab_depth: Option<f64>,
    color: [f32; 3],
    size: f32,
    ray: Option<Ray>,
}

#[derive(Deserialize)]
struct Ray {
    station: String,
    phase: String,
    model: String,
    observed_utc: String,
    predicted_utc: String,
    observed_minus_predicted_s: f64,
    line: Vec<[f32; 3]>,
}

impl Scene {
    fn shared_zero(&self) -> bool {
        self.sources["slab_depth_reference"] == "EGM96"
            && self.sources["catalog_depth_reference"] == "wgs84-geoid"
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.events.is_empty(),
            "Catalog has no positioned earthquakes"
        );
        ensure!(
            self.width.is_finite() && self.width > 0.0 && self.start != self.end,
            "Invalid swath geometry"
        );
        ensure!(
            self.land.chunks_exact(3).remainder().is_empty()
                && self.slab.chunks_exact(3).remainder().is_empty(),
            "Incomplete surface triangles"
        );
        ensure!(
            !self.land.is_empty() && !self.slab.is_empty(),
            "Land and slab surfaces are required"
        );
        let mut ids = BTreeSet::new();
        for q in &self.events {
            ensure!(ids.insert(&q.id), "Repeated catalog ID {}", q.id);
            ensure!(
                q.position[1] == -q.reported_depth as f32 && q.size.is_finite() && q.size > 0.0,
                "Invalid depth coordinate or symbol size for {}",
                q.id
            );
            if let Some(ray) = &q.ray {
                ensure!(
                    ray.line.len() > 1 && ray.line[0] == q.position,
                    "Ray origin mismatch for {}",
                    q.id
                );
            }
        }
        Ok(())
    }

    fn pick(&self, index: u32) -> Option<&Quake> {
        self.events.get(index.checked_sub(1)? as usize)
    }

    fn id(&self, key: Option<&str>) -> Option<u32> {
        key.and_then(|id| self.events.iter().position(|q| q.id == id))
            .map(|i| i as u32 + 1)
    }

    fn upload(&self, adapter: &wgpu::Adapter, color: wgpu::TextureFormat) -> Result<Gpu> {
        let vertices = |surface: &[[f32; 3]], kind| {
            surface
                .iter()
                .map(|&position| Vertex { position, kind })
                .collect::<Vec<_>>()
        };
        let events = self
            .events
            .iter()
            .enumerate()
            .map(|(i, q)| Instance {
                center: q.position,
                size: q.size,
                color: q.color,
                pick: i as u32 + 1,
            })
            .collect::<Vec<_>>();
        pollster::block_on(Gpu::new(
            adapter,
            color,
            &vertices(&self.land, 0),
            &vertices(&self.slab, 1),
            &events,
            self.relief.as_ref(),
        ))
    }
}

#[derive(Clone, Copy)]
struct Swath {
    center: Vec2,
    heading: f32,
    length: f32,
    width: f32,
    clip: bool,
    depth: [f64; 2],
}

impl Swath {
    fn new(data: &Scene) -> Self {
        let a = Vec3::from_array(data.start).xz();
        let b = Vec3::from_array(data.end).xz();
        let d = b - a;
        Self {
            center: (a + b) / 2.0,
            heading: d.y.atan2(d.x),
            length: d.length(),
            width: data.width,
            clip: true,
            depth: data.events.iter().fold([0.0, 0.0], |[lo, hi], q| {
                [lo.min(q.reported_depth), hi.max(q.reported_depth)]
            }),
        }
    }

    fn direction(self) -> Vec2 {
        Vec2::new(self.heading.cos(), self.heading.sin())
    }

    fn contains(self, pos: [f32; 3]) -> bool {
        let d = Vec3::from_array(pos).xz() - self.center;
        let axis = self.direction();
        !self.clip
            || (d.dot(axis).abs() <= self.length / 2.0
                && d.dot(axis.perp()).abs() <= self.width / 2.0
                && -pos[1] >= self.depth[0] as f32
                && -pos[1] <= self.depth[1] as f32)
    }

    fn record(self) -> Value {
        json!({"center_xz":self.center.to_array(),"direction_xz":self.direction().to_array(),
               "length_km":self.length,"width_km":self.width,"depth_km":self.depth,"enabled":self.clip})
    }
}

#[derive(Clone, Copy)]
struct Camera {
    pivot: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Camera {
    fn preset(swath: Swath, view: u8) -> Self {
        let (yaw, pitch) = match view {
            1 => (24.0_f32, 69.0_f32),
            2 => (5.0, 9.0),
            3 => (15.0, -37.0),
            4 => (-16.0, 18.0),
            _ => (-25.0, -18.0),
        };
        Self {
            pivot: Vec3::new(swath.center.x, -135.0, swath.center.y),
            yaw: yaw.to_radians(),
            pitch: pitch.to_radians(),
            distance: match view {
                4 => 1220.0,
                5 => 2330.0,
                _ => 1660.0,
            },
        }
    }

    fn eye(self) -> Vec3 {
        self.pivot
            + Vec3::new(
                self.yaw.sin() * self.pitch.cos(),
                self.pitch.sin(),
                self.yaw.cos() * self.pitch.cos(),
            ) * self.distance
    }

    fn orbit(&mut self, dx: f64, dy: f64) {
        self.yaw -= dx as f32 * 0.006;
        // The look-at basis is singular when viewing exactly along world up.
        self.pitch = (self.pitch + dy as f32 * 0.006).clamp(-1.569, 1.569);
    }

    fn dolly(&mut self, amount: f32) {
        self.distance = (self.distance * amount).max(4.0);
    }

    fn matrix(self, size: [u32; 2]) -> Mat4 {
        let far = self.eye().length() + 22_000.0;
        Mat4::perspective_rh(
            42_f32.to_radians(),
            size[0] as f32 / size[1] as f32,
            2.0,
            far,
        ) * Mat4::look_at_rh(self.eye(), self.pivot, Vec3::Y)
    }

    fn fly(&mut self, forward: f32, right: f32, up: f32) {
        let toward = (self.pivot - self.eye()).normalize();
        let lateral = toward.cross(Vec3::Y).normalize();
        let delta = toward * forward + lateral * right + Vec3::Y * up;
        self.pivot += delta * (self.distance / 32.0);
    }
}

use glam::Vec3Swizzles;

struct View {
    camera: Camera,
    swath: Swath,
    cut: bool,
    slab: bool,
    selected: u32,
    help: bool,
    expose_front: bool,
    imported: Option<(Swath, handoff::Selection)>,
}

impl View {
    fn new(scene: &Scene) -> Self {
        let mut swath = Swath::new(scene);
        swath.clip = false;
        Self {
            camera: Camera::preset(swath, 5),
            swath,
            cut: true,
            slab: true,
            selected: scene.id(scene.featured_event.as_deref()).unwrap_or(0),
            help: false,
            expose_front: true,
            imported: None,
        }
    }

    fn select(&mut self, scene: &Scene, pick: u32) -> bool {
        if scene.pick(pick).is_none() || pick == self.selected {
            return false;
        }
        self.selected = pick;
        true
    }

    fn frame(&self, size: [u32; 2]) -> Frame {
        let c = self.swath.center;
        let axis = self.swath.direction();
        Frame {
            view_projection: self.camera.matrix(size).to_cols_array_2d(),
            swath: [c.x, c.y, axis.x, axis.y],
            extent: [
                self.swath.length / 2.0,
                self.swath.width / 2.0,
                size[0] as f32,
                size[1] as f32,
            ],
            eye: self.camera.eye().extend(1.0).to_array(),
            depth_range: [
                self.swath.depth[0] as f32,
                self.swath.depth[1] as f32,
                0.0,
                0.0,
            ],
            flags: [
                u32::from(self.swath.clip),
                u32::from(self.cut),
                self.selected,
                u32::from(self.expose_front),
            ],
        }
    }

    fn lines(&self, scene: &Scene, size: [u32; 2]) -> Vec<Vertex> {
        let mut lines = Vec::new();
        let mut line = |a, b, kind| {
            lines.extend([Vertex { position: a, kind }, Vertex { position: b, kind }]);
        };
        if self.swath.clip {
            let along = self.swath.direction() * self.swath.length / 2.0;
            let side = self.swath.direction().perp() * self.swath.width / 2.0;
            let c = self.swath.center;
            let corners = [
                c - along - side,
                c + along - side,
                c + along + side,
                c - along + side,
            ];
            let floor = scene
                .events
                .iter()
                .map(|q| q.position[1])
                .fold(0.0, f32::min);
            for (i, a) in corners.iter().enumerate() {
                let b = corners[(i + 1) % corners.len()];
                line([a.x, 0.4, a.y], [b.x, 0.4, b.y], 2);
            }
            let west = c + if along.x < 0.0 { along } else { -along };
            line([west.x, 0.4, west.y], [west.x, floor, west.y], 2);
            let mut y = -100.0;
            while y > floor {
                line([west.x - 8.0, y, west.y], [west.x + 8.0, y, west.y], 7);
                y -= 100.0;
            }
        }
        if let Some(q) = scene
            .pick(self.selected)
            .filter(|q| self.swath.contains(q.position))
        {
            let center = Vec3::from_array(q.position);
            let normal = (self.camera.eye() - center).normalize_or_zero();
            let right = normal
                .cross(if normal.y.abs() > 0.995 {
                    Vec3::X
                } else {
                    Vec3::Y
                })
                .normalize_or_zero();
            let up = right.cross(normal);
            let km_per_pixel =
                2.0 * (21_f32.to_radians()).tan() * self.camera.eye().distance(center)
                    / size[1] as f32;
            let radius = (q.size * 1.63).min(km_per_pixel * size[1] as f32 * 12.0 / 950.0)
                + km_per_pixel * 8.0;
            for i in 0..4 {
                let angle = i as f32 * std::f32::consts::FRAC_PI_2;
                let point =
                    |t: f32| (center + (right * t.cos() + up * t.sin()) * radius).to_array();
                for j in 0..5 {
                    let a = angle - 0.25 + j as f32 * 0.1;
                    line(point(a), point(a + 0.1), 3);
                }
            }
            if let Some(depth) = q.slab_depth {
                let [x, _, z] = q.position;
                // Lift the tick by a fraction of a kilometre so it survives rounding on the slab face.
                let floor = [x, -depth as f32, z];
                line(q.position, floor, 3);
                let y = floor[1] + 0.2;
                line([x - 6.0, y, z], [x + 6.0, y, z], 5);
                line([x, y, z - 6.0], [x, y, z + 6.0], 5);
            }
            if let Some(ray) = &q.ray {
                for segment in ray.line.windows(2) {
                    line(segment[0], segment[1], 4);
                }
                let [x, y, z] = ray.line[ray.line.len() - 1];
                line([x - 9.0, y, z], [x + 9.0, y, z], 5);
                line([x, y, z - 9.0], [x, y, z + 9.0], 5);
                line([x, y, z], [x, y + 18.0, z], 5);
            }
        }
        lines
    }

    fn pick_details(&self, scene: &Scene) -> Value {
        if let Some(q) = scene.pick(self.selected) {
            json!({"id":q.id,"world_km":q.position,"longitude":q.longitude,"latitude":q.latitude,
                   "origin_utc":q.origin_utc, "depth_km":q.reported_depth, "slab_depth_km":q.slab_depth,
                   "event_minus_slab_km":q.slab_depth.map(|z| q.reported_depth-z),
                   "offset_reference":if scene.shared_zero() { "EGM96" } else { "Nominal shared zero" },
                   "slab_model":scene.sources["slab_source"],
                   "inside_swath":self.swath.contains(q.position),
                   "ray":q.ray.as_ref().map(|r| json!({"station":r.station,"phase":r.phase,"model":r.model,
                     "observed_utc":r.observed_utc,"predicted_utc":r.predicted_utc,
                     "observed_minus_predicted_s":r.observed_minus_predicted_s}))})
        } else {
            Value::Null
        }
    }

    fn title(&self, scene: &Scene) -> String {
        let mut title = format!("Japan in 3D  |  {:.0} km swath", self.swath.width);
        if let Some(q) = scene.pick(self.selected) {
            title.push_str(&format!("  |  {}  ·  {:.3} km", q.id, q.reported_depth));
            if !self.swath.contains(q.position) {
                title.push_str("  ·  clipped");
            }
            if let Some(slab) = q.slab_depth {
                title.push_str(&format!(
                    "  ·  slab {:.3} km  ·  {}Δ {:+.3} km",
                    slab,
                    if scene.shared_zero() {
                        "EGM96 "
                    } else {
                        "nominal "
                    },
                    q.reported_depth - slab
                ));
            } else {
                title.push_str("  ·  slab gap");
            }
            if let Some(ray) = &q.ray {
                title.push_str(&format!(
                    "  ·  {} {} O−P {:+.3} s",
                    ray.phase, ray.station, ray.observed_minus_predicted_s
                ));
            }
        }
        title
    }

    fn key(&mut self, key: KeyCode, scene: &Scene) -> bool {
        let shift = self.swath.width / 8.0;
        if matches!(key, KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3) {
            self.expose_front = false;
            self.swath.clip = true;
        }
        match key {
            KeyCode::Digit1 => self.camera = Camera::preset(self.swath, 1),
            KeyCode::Digit2 => self.camera = Camera::preset(self.swath, 2),
            KeyCode::Digit3 => self.camera = Camera::preset(self.swath, 3),
            KeyCode::Digit4 => {
                self.expose_front = true;
                self.swath.clip = true;
                self.cut = true;
                self.camera = Camera::preset(self.swath, 4);
            }
            KeyCode::Digit5 => {
                self.swath.clip = false;
                self.camera = Camera::preset(self.swath, 5);
            }
            KeyCode::Digit6 => {
                let anchor = scene
                    .id(scene.sources["tohoku_event"].as_str())
                    .and_then(|i| scene.pick(i))
                    .or_else(|| scene.pick(self.selected));
                if let Some(q) = anchor {
                    self.swath.clip = false;
                    self.camera = Camera {
                        // Look offshore from the space between the plate and
                        // northern Honshu, along the mainshock sequence.
                        pivot: Vec3::from_array(q.position) + Vec3::new(-45.0, -14.0, -35.0),
                        yaw: -0.92,
                        pitch: -0.10,
                        distance: 132.0,
                    };
                }
            }
            KeyCode::KeyW => self.camera.fly(1.0, 0.0, 0.0),
            KeyCode::KeyS => self.camera.fly(-1.0, 0.0, 0.0),
            KeyCode::KeyD => self.camera.fly(0.0, 1.0, 0.0),
            KeyCode::KeyA => self.camera.fly(0.0, -1.0, 0.0),
            KeyCode::Space => self.camera.fly(0.0, 0.0, 1.0),
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.camera.fly(0.0, 0.0, -1.0),
            KeyCode::ArrowLeft => self.swath.center.x -= shift,
            KeyCode::ArrowRight => self.swath.center.x += shift,
            KeyCode::ArrowUp => self.swath.center.y -= shift,
            KeyCode::ArrowDown => self.swath.center.y += shift,
            KeyCode::KeyJ => self.swath.heading -= 5_f32.to_radians(),
            KeyCode::KeyL => self.swath.heading += 5_f32.to_radians(),
            KeyCode::BracketLeft => self.swath.width /= 1.25,
            KeyCode::BracketRight => self.swath.width *= 1.25,
            KeyCode::Minus => self.swath.length /= 1.25,
            KeyCode::Equal => self.swath.length *= 1.25,
            KeyCode::KeyV => self.swath.clip = !self.swath.clip,
            KeyCode::KeyC => self.cut = !self.cut,
            KeyCode::KeyB => self.slab = !self.slab,
            KeyCode::KeyF => {
                if let Some(q) = scene.pick(self.selected) {
                    self.camera.pivot = Vec3::from_array(q.position);
                    self.camera.distance = 340.0;
                }
            }
            KeyCode::KeyR => {
                let picked = self.selected;
                *self = Self::new(scene);
                self.selected = picked;
            }
            KeyCode::KeyH => self.help = !self.help,
            _ => return false,
        }
        true
    }
}

fn window(
    scene: Scene,
    check: bool,
    dir: &Path,
    selection: Option<handoff::Selection>,
) -> Result<()> {
    let mut event_loop = EventLoop::new()?;
    let window = Arc::new(
        WindowBuilder::new()
            .with_inner_size(PhysicalSize::new(1280, 810))
            .with_title("Earthquakes beneath Japan")
            .build(&event_loop)?,
    );
    let instance = native_gpu::instance();
    let surface = instance.create_surface(Arc::clone(&window))?;
    let adapter = pollster::block_on(native_gpu::adapter(&instance, Some(&surface)))?;
    let inner = window.inner_size();
    let mut config = surface
        .get_default_config(&adapter, inner.width, inner.height)
        .context("GPU has no desktop surface configuration")?;
    let gpu = scene.upload(&adapter, config.format)?;
    surface.configure(&gpu.device, &config);
    let mut size = [config.width, config.height];
    let mut allocations = gpu.attachments(size);
    let mut state = View::new(&scene);
    if let Some(selection) = selection {
        selection.apply(&mut state, &scene)?;
    }
    let mut cursor = [0.0, 0.0];
    let mut drag: Option<[f64; 2]> = None;
    let mut pressed = false;
    let mut dragged = false;
    let mut pick_at = None;
    let mut fatal = None;

    println!(
        "{}  |  {} positioned events  |  {} missing depths excluded",
        scene.catalog,
        scene.events.len(),
        scene.missing_depth_count
    );
    println!("{CONTROLS}");
    println!("{}", state.pick_details(&scene));
    window.set_title(&state.title(&scene));

    event_loop.run_on_demand(|event, active| {
        active.set_control_flow(ControlFlow::Wait);
        let Event::WindowEvent { event, .. } = event else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => active.exit(),
            WindowEvent::Resized(new) => {
                size = [new.width, new.height];
                if size[0] != 0 && size[1] != 0 {
                    config.width = size[0];
                    config.height = size[1];
                    surface.configure(&gpu.device, &config);
                    allocations = gpu.attachments(size);
                    window.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                cursor = [position.x, position.y];
                if let Some(start) = drag {
                    let delta = [cursor[0] - start[0], cursor[1] - start[1]];
                    // Treat the platform's subpixel mouse jitter as a click.
                    if dragged || delta[0].hypot(delta[1]) >= 3.0 {
                        dragged = true;
                        state.camera.orbit(delta[0], delta[1]);
                        drag = Some(cursor);
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::MouseInput {
                state: input,
                button: MouseButton::Left,
                ..
            } => {
                if input == ElementState::Pressed {
                    pressed = true;
                    dragged = false;
                    drag = Some(cursor);
                } else if pressed {
                    pressed = false;
                    drag = None;
                    if !dragged {
                        pick_at = Some(cursor);
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::Focused(false) => {
                pressed = false;
                drag = None;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 100.0) as f32,
                };
                state.camera.dolly(0.86_f32.powf(y));
                window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape {
                        active.exit();
                    } else if key == KeyCode::KeyP && !event.repeat {
                        if !state.swath.clip {
                            state.key(KeyCode::Digit4, &scene);
                        }
                        let result = handoff::Selection::capture(&state, &scene)
                            .and_then(|s| s.open_print(dir));
                        match result {
                            Ok(()) => window.set_title(&state.title(&scene)),
                            Err(error) => {
                                eprintln!("{error:#}");
                                window.set_title(&format!("Print section: {error}"));
                            }
                        }
                        window.request_redraw();
                    } else if state.key(key, &scene) {
                        window.set_title(&state.title(&scene));
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested if size[0] > 0 && size[1] > 0 => {
                let frame = match surface.get_current_texture() {
                    Ok(frame) => frame,
                    Err(wgpu::SurfaceError::Timeout) => {
                        window.request_redraw();
                        return;
                    }
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        surface.configure(&gpu.device, &config);
                        window.request_redraw();
                        return;
                    }
                    Err(error) => {
                        fatal = Some(error.into());
                        active.exit();
                        return;
                    }
                };
                let image = frame.texture.create_view(&Default::default());
                gpu.render(
                    &image,
                    &allocations,
                    &state.frame(size),
                    &state.lines(&scene, size),
                    state.slab,
                    &gpu.hud.compose(&scene, &state, size),
                );
                frame.present();
                if let Some([x, y]) = pick_at.take() {
                    if x >= 0.0 && y >= 0.0 && x < f64::from(size[0]) && y < f64::from(size[1]) {
                        match gpu.read(&allocations.pick.texture, [x as u32, y as u32], [1, 1]) {
                            Ok(bytes) => {
                                let pick = u32::from_le_bytes(
                                    bytes.try_into().expect("one R32Uint pixel"),
                                );
                                if state.select(&scene, pick) {
                                    println!("{}", state.pick_details(&scene));
                                    window.set_title(&state.title(&scene));
                                    window.request_redraw();
                                }
                            }
                            Err(error) => {
                                fatal = Some(error);
                                active.exit();
                            }
                        }
                    }
                }
                if check {
                    let picked = (|| -> Result<Option<String>> {
                        let Some(event) = scene.pick(state.selected) else {
                            return Ok(None);
                        };
                        let position = Vec3::from_array(event.position);
                        let p = state.camera.matrix(size).project_point3(position);
                        let xy = [
                            ((p.x + 1.0) * size[0] as f32 / 2.0) as u32,
                            ((1.0 - p.y) * size[1] as f32 / 2.0) as u32,
                        ];
                        ensure!(
                            xy[0] < size[0] && xy[1] < size[1],
                            "Window witness is offscreen"
                        );
                        let bytes = gpu.read(&allocations.pick.texture, xy, [1, 1])?;
                        let pick = u32::from_le_bytes(bytes.try_into().expect("one R32Uint pixel"));
                        let before = state.selected;
                        ensure!(pick == before, "Window pick disagrees with catalog witness");
                        state.selected = 0;
                        ensure!(
                            state.select(&scene, pick),
                            "Window pick did not select the event"
                        );
                        state.key(KeyCode::Digit3, &scene);
                        state.key(KeyCode::KeyL, &scene);
                        state.key(KeyCode::BracketLeft, &scene);
                        ensure!(
                            scene.pick(state.selected).map(|q| q.position) == Some(event.position),
                            "Window navigation changed selected event position"
                        );
                        Ok(Some(event.id.clone()))
                    })();
                    match picked {
                        Ok(id) => println!(
                            "Native window presented a frame on {} / {:?}; GPU point pick {:?}",
                            gpu.adapter.name, gpu.adapter.backend, id
                        ),
                        Err(error) => fatal = Some(error),
                    }
                    active.exit();
                }
            }
            _ => {}
        }
    })?;
    fatal.map_or(Ok(()), Err)
}

use winit::platform::run_on_demand::EventLoopExtRunOnDemand;

struct Shot {
    ids: BTreeMap<u32, usize>,
    receipt: Value,
}

fn shot(gpu: &Gpu, scene: &Scene, view: &View, path: &Path) -> Result<Shot> {
    let size = if path
        .file_stem()
        .is_some_and(|s| s == "opening" || s == "pacific-arc")
    {
        [2560, 1600]
    } else {
        [1440, 950]
    };
    let color = gpu.target(size, gpu.color, true);
    let attachments = gpu.attachments(size);
    gpu.render(
        &color.view,
        &attachments,
        &view.frame(size),
        &view.lines(scene, size),
        view.slab,
        &gpu.hud.compose(scene, view, size),
    );
    let rgba = gpu.read(&color.texture, [0, 0], size)?;
    image::save_buffer(path, &rgba, size[0], size[1], image::ColorType::Rgba8)?;
    let pixels = gpu.read(&attachments.pick.texture, [0, 0], size)?;
    ensure!(
        pixels[(pixels.len() - 4 * size[0] as usize)..]
            .iter()
            .all(|&v| v == 0),
        "The opaque inspector must block picks through the interface"
    );
    let mut ids = BTreeMap::new();
    for rgba in pixels.chunks_exact(4) {
        let id = u32::from_le_bytes(rgba.try_into().expect("R32Uint"));
        if id != 0 {
            *ids.entry(id).or_default() += 1;
        }
    }
    ensure!(
        ids.keys().all(|&id| scene
            .pick(id)
            .is_some_and(|q| view.swath.contains(q.position))),
        "GPU exposed a pick outside the active swath"
    );
    let receipt = json!({
        "png":path.file_name().and_then(|name| name.to_str()), "png_sha256":format!("{:x}", Sha256::digest(std::fs::read(path)?)),
        "pixels":size, "eye_km":view.camera.eye().to_array(), "pivot_km":view.camera.pivot.to_array(),
        "swath":view.swath.record(), "cutaway":view.cut,"open_front":view.expose_front,"slab":view.slab,
        "visible_catalog_ids":ids.len(),"selected_pick_pixels":ids.get(&view.selected).copied().unwrap_or(0),
        "land_witness_pick_pixels":scene.id(scene.land_witness.as_deref())
            .and_then(|id| ids.get(&id)).copied().unwrap_or(0),
        "selected":view.pick_details(scene),
        "swath_catalog_ids":scene.events.iter().filter(|q| view.swath.contains(q.position)).map(|q| &q.id).collect::<Vec<_>>(),
    });
    Ok(Shot { ids, receipt })
}

fn evidence(scene: &Scene, scene_hash: String, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let instance = native_gpu::instance();
    let adapter = pollster::block_on(native_gpu::adapter(&instance, None))?;
    let gpu = scene.upload(&adapter, wgpu::TextureFormat::Rgba8UnormSrgb)?;
    let mut view = View::new(scene);
    let mut frames = Vec::new();
    let fixed = scene.pick(view.selected).map(|q| q.position);
    view.key(KeyCode::Digit5, scene);
    frames.push(shot(&gpu, scene, &view, &out.join("pacific-arc.png"))?.receipt);
    view.key(KeyCode::Digit6, scene);
    frames.push(shot(&gpu, scene, &view, &out.join("inside-arc.png"))?.receipt);
    view.key(KeyCode::Digit4, scene);
    for (number, name) in [(4, "opening"), (1, "above"), (2, "beside"), (3, "beneath")] {
        view.expose_front = number == 4;
        view.camera = Camera::preset(view.swath, number);
        let frame = shot(&gpu, scene, &view, &out.join(format!("{name}.png")))?;
        ensure!(
            !frame.ids.is_empty(),
            "No visible earthquake pixels in {name} view"
        );
        ensure!(
            scene.pick(view.selected).map(|q| q.position) == fixed,
            "Camera changed selected world point"
        );
        frames.push(frame.receipt);
    }

    view.key(KeyCode::KeyL, scene);
    view.key(KeyCode::KeyL, scene);
    view.key(KeyCode::BracketLeft, scene);
    view.key(KeyCode::ArrowDown, scene);
    let frame = shot(&gpu, scene, &view, &out.join("rotated-narrow-swath.png"))?;
    ensure!(
        scene.pick(view.selected).map(|q| q.position) == fixed,
        "Swath changed selected world point"
    );
    frames.push(frame.receipt);
    if let Some(pick) = scene.id(scene.land_witness.as_deref()) {
        let witness = scene.pick(pick).expect("known witness");
        view = View::new(scene);
        view.key(KeyCode::Digit4, scene);
        view.slab = false;
        view.camera = Camera {
            pivot: Vec3::from_array(witness.position),
            yaw: 0.0,
            pitch: 1.568,
            distance: witness.reported_depth as f32 + 140.0,
        };
        view.selected = 0;
        let open = shot(&gpu, scene, &view, &out.join("occlusion-open.png"))?;
        let inside = open.ids.contains_key(&pick);
        ensure!(inside, "Under-land witness lacks an exposed GPU pick");
        ensure!(
            view.select(scene, pick),
            "The exposed GPU pick did not resolve to its catalog event"
        );
        view.cut = false;
        let covered = shot(&gpu, scene, &view, &out.join("occlusion-land-intact.png"))?;
        ensure!(
            !covered.ids.contains_key(&pick),
            "Intact surface failed to occlude under-land witness"
        );
        view.camera.pitch = -0.94;
        let below = shot(&gpu, scene, &view, &out.join("occlusion-from-below.png"))?;
        ensure!(
            below.ids.contains_key(&pick),
            "Under-land witness did not reappear from beneath"
        );
        let original = view.swath;
        view.swath.center += view.swath.direction().perp() * view.swath.width * 2.0;
        let clipped = shot(
            &gpu,
            scene,
            &view,
            &out.join("occlusion-witness-clipped.png"),
        )?;
        ensure!(
            !clipped.ids.contains_key(&pick) && !view.swath.contains(witness.position),
            "Translated swath failed to clip the selected witness"
        );
        ensure!(view.selected == pick, "Clipping lost the selected event ID");
        view.swath = original;
        let restored = shot(
            &gpu,
            scene,
            &view,
            &out.join("occlusion-witness-restored.png"),
        )?;
        ensure!(
            restored.ids.contains_key(&pick),
            "Restored swath did not reveal the selected witness"
        );
        frames.extend([
            open.receipt,
            covered.receipt,
            below.receipt,
            clipped.receipt,
            restored.receipt,
        ]);
    }
    let report = json!({
        "command":std::env::args().collect::<Vec<_>>(), "scene_sha256":scene_hash,
        "forge3d_version":env!("CARGO_PKG_VERSION"),
        "adapter":{"name":gpu.adapter.name,"backend":format!("{:?}",gpu.adapter.backend),
                   "driver":gpu.adapter.driver,"driver_info":gpu.adapter.driver_info},
        "sources":scene.sources,"world_reference":scene.world_reference,"vertical_exaggeration":1,
        "event_count":scene.events.len(),"missing_depth_count":scene.missing_depth_count,
        "land_occlusion_witness":scene.land_witness,"frames":frames,
    });
    std::fs::write(
        out.join("native-3d-receipt.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!(
        "Rendered {} native frames on {} / {:?} in {}",
        frames.len(),
        gpu.adapter.name,
        gpu.adapter.backend,
        out.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let Some(path) = args.next() else {
        bail!("usage: japan_earthquakes_3d SCENE.json [--evidence OUTPUT]");
    };
    if path == "--help" {
        println!("usage: japan_earthquakes_3d SCENE.json [--evidence OUTPUT]\n{CONTROLS}");
        return Ok(());
    }
    let bytes =
        std::fs::read(&path).with_context(|| format!("Reading {}", Path::new(&path).display()))?;
    let mut scene: Scene = serde_json::from_slice(&bytes)?;
    if let Some(metadata) = scene.sources.get("terrain") {
        let dir = Path::new(&path)
            .parent()
            .context("Scene directory missing")?;
        scene.relief = Some(native_gpu::Relief::load(dir, metadata)?);
    }
    scene.validate()?;
    let directory = std::fs::canonicalize(&path)?
        .parent()
        .context("Scene directory")?
        .to_owned();
    match args.next().as_deref().and_then(|s| s.to_str()) {
        None => window(scene, false, &directory, None),
        Some("--selection-json") => {
            let state = args.next().context("Missing selection JSON")?;
            let selection =
                serde_json::from_str(state.to_str().context("Selection must be UTF-8")?)?;
            window(scene, false, &directory, Some(selection))
        }
        Some("--window-check") => window(scene, true, &directory, None),
        Some("--evidence") => {
            let output = PathBuf::from(
                args.next()
                    .context("--evidence requires an output directory")?,
            );
            evidence(&scene, format!("{:x}", Sha256::digest(bytes)), &output)
        }
        Some(other) => bail!("unknown option: {other}"),
    }
}
