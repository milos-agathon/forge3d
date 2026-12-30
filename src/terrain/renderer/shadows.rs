use super::*;

mod main_bind_group;
mod render;
mod resources;
mod setup;

pub(super) enum ShadowFrame {
    Independent,
    Shared,
}

pub(in crate::terrain::renderer) use setup::ShadowSetup;
