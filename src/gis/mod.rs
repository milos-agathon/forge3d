pub mod affine;
#[cfg(feature = "cog_streaming")]
pub(crate) mod cog_range;
pub mod crs;
pub mod domain;
pub mod error;
pub mod geometry;
pub mod osm;
#[cfg(feature = "extension-module")]
mod py_api;
#[cfg(feature = "extension-module")]
pub(crate) mod py_json;
pub mod raster_info;
pub(crate) mod raster_mask;
pub(crate) mod raster_read;
pub(crate) mod raster_tags;
pub(crate) mod raster_values;
#[cfg(any(test, feature = "cog_streaming"))]
pub(crate) mod raster_window;
pub mod raster_write;
pub mod rasterize;
pub mod remote;
pub mod terrarium;
pub mod thematic;
pub mod tiles;
pub mod types;
pub mod vector;
pub mod warp;

pub use affine::{window_from_bounds, PixelWindow, RasterWindow};
pub use crs::{web_mercator_bounds, CrsInspection, CrsTransform};
pub use error::{GisError, GisResult};
pub use geometry::{
    buffer_geometry, difference_geometries, geometry_centroid, geometry_measure, interpolate_line,
    intersection_geometries, is_valid, repair_geometry, representative_point, simplify_geometry,
    symmetric_difference_geometries, union_geometries, validate_geometry,
};
pub use raster_info::{read_raster, read_raster_info};
pub use raster_write::{
    write_raster, CreationOptions, CrsSpec, RasterArray, RasterData, WriteRasterOptions,
};
pub use rasterize::{
    geometry_mask, mask_raster, rasterize_vectors, GeometryMaskOptions, GeometryMaskResult,
    MaskPolarity, MaskRasterOptions, MaskRasterResult, RasterMaskPolarity, RasterizeOptions,
    RasterizeResult,
};
pub use types::{AffineTransform, RasterBounds, RasterDType, RasterInfo, RasterWarning};
pub use vector::{
    clip_vector, dissolve_vector, intersect_vectors, load_boundary, read_vector, read_vector_info,
    reproject_vector, VectorInfo, VectorReadOptions, VectorReadResult, VectorReprojectInput,
    VectorReprojectResult,
};
pub use warp::{
    align_raster_to, assign_crs, reproject_raster, resample_array, resample_raster,
    TransformErrorPolicy,
};

#[cfg(feature = "extension-module")]
pub use self::{
    domain::{
        estimate_local_utm_py, extract_building_heights_py, load_building_footprints_py,
        load_context_vectors_py, prepare_dem_py, prepare_landcover_raster_py, prepare_osm_scene_py,
        prepare_population_raster_py, prepare_terrain_derivatives_py, read_cog_py,
        read_gridded_dataset_py, subset_grid_py,
    },
    geometry::{
        buffer_geometry_py, difference_geometries_py, geometry_centroid_py, geometry_measure_py,
        interpolate_line_py, intersection_geometries_py, is_valid_py, measure_geometries_py,
        repair_geometry_py, representative_point_py, simplify_geometry_py,
        symmetric_difference_geometries_py, union_geometries_py, union_py, validate_geometry_py,
    },
    osm::{parse_osm_features_py, query_osm_features_py},
    py_api::*,
    rasterize::{geometry_mask_py, mask_raster_py, rasterize_vectors_py},
    remote::{cache_geodata_py, fetch_remote_geodata_py, fetch_vector_py},
    terrarium::{build_terrarium_dem_py, decode_terrarium_dem_py},
    thematic::{classify_raster_py, normalize_raster_py},
    tiles::slippy_tile_index_py,
    vector::{
        clip_vector_py, dissolve_vector_py, feature_count_py, geometry_type_py,
        intersect_vectors_py, load_boundary_py, read_vector_py, reproject_vector_py,
        vector_bounds_py, vector_crs_py, vector_schema_py,
    },
};

#[cfg(feature = "extension-module")]
use py_json::warnings_to_py;
