use super::*;

pub(super) fn register_rendering_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::cinema::bindings::cinema_solve, m)?)?;
    m.add_function(wrap_pyfunction!(crate::cinema::bindings::cinema_validate, m)?)?;
    crate::terrain::clipmap::py_bindings::register_clipmap_bindings(m)?;
    #[cfg(feature = "cog_streaming")]
    crate::terrain::cog::py_bindings::register_cog_bindings(m)?;

    add_functions! { m;
        frame_seed, compile_frame, render_compiled_frame, _pt_render_gpu,
        hybrid_render_terrain_reference, _terrain_checkpoint_runtime,
        #[cfg(feature = "resurgam-test-hooks")]
        _test_destroy_terrain_device,
        hybrid_render_aether_spectral_reference, render_adjudication_pair, render_brdf_tile,
        render_brdf_tile_overrides,
        crate::lighting::py_bindings::sun_position, crate::lighting::py_bindings::sun_position_utc,
    }
    #[cfg(feature = "enable-inverse-pt")]
    {
        add_functions!(m; inverse_solve, inverse_render_primal);
    }
    #[cfg(feature = "splat-fusion")]
    {
        add_functions! { m;
            load_gaussian_splats, build_splat_page_store, write_synthetic_point_field_py,
            splat_ray_gaussian, render_fused, render_fused_reference_py, render_fused_sequence,
        }
    }
    add_functions! { m;
        read_laz_points_info_py, read_laz_point_attributes_py, copc_read_node_points_py,
        copc_laz_enabled_py,
        crate::geo::reproject::proj_available_py, crate::geo::reproject::reproject_coords_py,
    }

    #[cfg(feature = "enable-tbn")]
    {
        add_functions! { m;
            crate::mesh::tbn::mesh_generate_cube_tbn, crate::mesh::tbn::mesh_generate_plane_tbn,
        }
    }

    add_functions!(m; mesh_build_bvh_cpu, mesh_upload_gpu);

    Ok(())
}
