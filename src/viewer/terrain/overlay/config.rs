/// Blend mode for overlay compositing
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    /// Standard alpha blend: mix(base, overlay, alpha)
    #[default]
    Normal,
}

/// Source data for an overlay layer
#[derive(Debug, Clone)]
pub enum OverlayData {
    /// Raw RGBA pixels
    Raster {
        rgba: Vec<u8>,
        width: u32,
        height: u32,
    },
}

settings_with_defaults! {
    /// Single overlay layer configuration
    #[derive(Debug, Clone)]
    pub struct OverlayLayer {
        /// Unique name for this layer
        pub name: String = String::new(),
        /// Source data (raster pixels or image path)
        pub data: OverlayData = OverlayData::Raster {
            rgba: Vec::new(),
            width: 0,
            height: 0,
        },
        /// Extent in terrain UV space: [u_min, v_min, u_max, v_max]
        /// None means full terrain coverage [0, 0, 1, 1]
        pub extent: Option<[f32; 4]> = None,
        /// Opacity: 0.0 (transparent) to 1.0 (opaque)
        pub opacity: f32 = 1.0,
        /// Blend mode for compositing
        pub blend_mode: BlendMode = BlendMode::Normal,
        /// Whether this layer is visible
        pub visible: bool = true,
        /// Z-order for stacking (lower = behind, higher = in front)
        pub z_order: i32 = 0,
    }
}

/// GPU resources for a single overlay layer
pub struct OverlayLayerGpu {
    /// Layer ID
    pub id: u32,
    /// Layer configuration (CPU side)
    pub config: OverlayLayer,
}

crate::core::record_with_constructor! {
    /// Overlay configuration for IPC/API
    #[derive(Debug, Clone, Default)]
    pub struct OverlayConfig {
        /// Enable overlay system (default: false)
        pub enabled: bool = false,
        /// Global overlay opacity multiplier (0.0 - 1.0)
        pub global_opacity: f32 = 1.0,
        /// Preserve source overlay colors by compositing after terrain lighting
        pub preserve_colors: bool = false,
        /// Show solid base surface (default: true)
        /// When false, fragments with overlay alpha=0 are discarded (like rayshader solid=FALSE)
        pub solid: bool = true,
    }

    pub fn new();
}
