// src/viewer/viewer_config.rs
// Configuration and utility types for the interactive viewer
// RELEVANT FILES: src/viewer/mod.rs

use std::time::{Duration, Instant};

/// Global initial commands for viewer (set by CLI parser in example)
pub static INITIAL_CMDS: once_cell::sync::OnceCell<Vec<String>> = once_cell::sync::OnceCell::new();

/// Set initial commands to be executed when viewer starts
pub fn set_initial_commands(cmds: Vec<String>) {
    let _ = INITIAL_CMDS.set(cmds);
}

/// Optional initial terrain configuration (set by open_terrain_viewer via lib.rs).
#[cfg(feature = "extension-module")]
pub static INITIAL_TERRAIN_CONFIG: once_cell::sync::OnceCell<
    crate::render::params::RendererConfig,
> = once_cell::sync::OnceCell::new();

/// Set initial terrain configuration for viewer
#[cfg(feature = "extension-module")]
pub fn set_initial_terrain_config(cfg: crate::render::params::RendererConfig) {
    let _ = INITIAL_TERRAIN_CONFIG.set(cfg);
}

settings_with_defaults! {
    /// Viewer window and rendering configuration
    #[derive(Clone)]
    pub struct ViewerConfig {
        pub width: u32 = 1024,
        pub height: u32 = 768,
        pub title: String = "forge3d Interactive Viewer".to_string(),
        pub vsync: bool = true,
        pub fov_deg: f32 = 45.0,
        pub znear: f32 = 0.1,
        pub zfar: f32 = 1000.0,
        pub snapshot_width: Option<u32> = None,
        pub snapshot_height: Option<u32> = None,
    }
}

crate::core::record_with_constructor! {
    /// FPS counter for performance monitoring
    pub struct FpsCounter {
        frames: u32 = 0,
        last_report: Instant = Instant::now(),
        current_fps: f32 = 0.0,
    }

    pub fn new();
}

impl FpsCounter {
    pub fn tick(&mut self) -> Option<f32> {
        self.frames += 1;
        let elapsed = self.last_report.elapsed();
        if elapsed >= Duration::from_secs(1) {
            self.current_fps = self.frames as f32 / elapsed.as_secs_f32();
            self.frames = 0;
            self.last_report = Instant::now();
            Some(self.current_fps)
        } else {
            None
        }
    }

    pub fn fps(&self) -> f32 {
        self.current_fps
    }
}

default_from_constructor!(FpsCounter => new());
