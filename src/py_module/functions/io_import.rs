use super::*;

pub(super) fn register_io_import_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        crate::io::obj_read::io_import_obj_py,
        crate::io::obj_write::io_export_obj_py,
        crate::io::stl_write::io_export_stl_py,
        crate::io::gltf_read::io_import_gltf_py,
        crate::io::gltf_read::io_import_gltf_with_materials_py,

        crate::import::osm_buildings::import_osm_buildings_extrude_py,
        crate::import::osm_buildings::import_osm_buildings_from_geojson_py,
        crate::import::osm_buildings::infer_roof_type_py,
        crate::import::building_materials::material_from_tags_py,
        crate::import::building_materials::material_from_name_py,
        crate::import::cityjson::parse_cityjson_py,

        crate::uv::unwrap::uv_planar_unwrap_py,
        crate::uv::unwrap::uv_spherical_unwrap_py,
        crate::converters::multipolygonz_to_obj::converters_multipolygonz_to_obj_py,
    );
    Ok(())
}
