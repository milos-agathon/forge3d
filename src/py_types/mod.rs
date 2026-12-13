/// Native read-only result fields in their Python dictionary order.
macro_rules! mapped_result {
    (
        $(#[$attr:meta])* $vis:vis struct $record:ident { $($field:ident: $ty:ty,)+ }
        unknown_key = $missing:expr;
    ) => {
        $(#[$attr])*
        $vis struct $record { $($field: $ty,)+ }

        impl $record {
            fn value_for_key(
                &self,
                py: pyo3::Python<'_>,
                key: &str,
            ) -> pyo3::PyResult<pyo3::PyObject> {
                match key {
                    $(stringify!($field) => Ok(pyo3::ToPyObject::to_object(&self.$field, py)),)+
                    _ => Err(($missing)(key)),
                }
            }

            fn as_dict_impl(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<pyo3::PyObject> {
                use pyo3::prelude::*;
                let dict = pyo3::types::PyDict::new_bound(py);
                $(dict.set_item(stringify!($field), &self.$field)?;)+
                Ok(dict.into())
            }
        }
    };
}
pub(crate) use mapped_result;

/// Keep frame dimensions, texture readback and device lifetime checks together.
macro_rules! frame_access {
    () => {
        pub(crate) fn with_gpu_generation(
            mut self,
            generation: Option<Arc<crate::core::gpu::GpuGeneration>>,
        ) -> Self {
            self.gpu_generation = generation;
            self
        }

        pub(crate) fn check_gpu_generation(&self) -> crate::core::error::RenderResult<()> {
            apply_if!(let Some(generation) = &self.gpu_generation => generation.check_handle()?);
            Ok(())
        }

        fn read_hdr(
            &self,
            texture: &wgpu::Texture,
            format: wgpu::TextureFormat,
        ) -> Result<Vec<f32>, String> {
            crate::core::hdr::read_hdr_texture(
                &self.device, &self.queue, texture, self.width, self.height, format,
            )
        }

        pub(crate) fn dimensions(&self) -> (u32, u32) {
            (self.width, self.height)
        }
    };
}

pub mod aov;
pub mod atmosphere;
pub mod frame;
pub mod hdr_frame;
pub mod offline;
pub mod picking;
pub mod pointcloud;
pub mod screen_space_gi;
pub mod styles;

pub use aov::*;
pub use atmosphere::*;
pub use frame::*;
pub use hdr_frame::*;
pub use offline::*;
pub use picking::*;
pub use pointcloud::*;
pub use screen_space_gi::*;
pub use styles::*;
