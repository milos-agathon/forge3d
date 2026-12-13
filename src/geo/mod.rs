// src/geo/mod.rs
// Geographic utilities including CRS reprojection
// RELEVANT FILES: src/geo/reproject.rs, python/forge3d/crs.py

// Each row defines a distinct public marker and implements its sealed trait.
// Constant values follow declaration order. A geoid or CRS also names a body type.
macro_rules! geographic_tags {
    ($(#[$trait_doc:meta])* pub trait $tag:ident $fields:tt
        $($(#[$doc:meta])* $marker:ident $values:tt;)+) => {
        $(#[$trait_doc])*
        pub trait $tag: sealed::Sealed + Copy + core::fmt::Debug + 'static $fields

        $(
            $(#[$doc])*
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum $marker {}
            impl sealed::Sealed for $marker {}
            impl $tag for $marker {
                geographic_tags!(@fields $fields $values);
            }
        )+
    };
    (@fields { $(type $assoc:ident: $bound:path;)? $(const $key:ident: $ty:ty;)+ }
        ($(type $body:ty;)? $($value:expr),+)) => {
        $(type $assoc = $body;)?
        $(const $key: $ty = $value;)+
    };
}

pub mod body;
pub mod geodesic;
pub mod geoid;
pub mod projections;
pub mod refraction;
pub mod reproject;
pub mod solar;
mod solar_coefficients;
pub mod units;

// Re-export main types and functions
pub use reproject::GeoError;

#[cfg(feature = "proj")]
pub use reproject::reproject_coords;

/// Check if the proj feature is available
pub fn proj_available() -> bool {
    cfg!(feature = "proj")
}
