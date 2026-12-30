//! Wavefront OBJ writer for Workstream F (F5).
//!
//! Emits a minimal OBJ with v/vt/vn/f records and optional material library support.

use std::{collections::HashMap, io::Write, path::Path};

use super::StagedOutput;

use crate::core::error::RenderError;
use crate::io::obj_read::ObjMaterial;

#[cfg(feature = "extension-module")]
use crate::geometry::mesh_from_python;

use crate::geometry::MeshBuffers;

fn stage_mtl(path: &Path, materials: &[ObjMaterial]) -> Result<StagedOutput, RenderError> {
    let (output, mut w) = StagedOutput::open(path)?;
    for m in materials {
        writeln!(w, "newmtl {}", m.name).map_err(RenderError::io)?;
        try_each!((name, [r, g, b]) in [
            ("Kd", m.diffuse_color),
            ("Ka", m.ambient_color),
            ("Ks", m.specular_color),
        ] => writeln!(w, "{name} {r} {g} {b}").map_err(RenderError::io));
        apply_if!(let Some(tex) = &m.diffuse_texture =>
            writeln!(w, "map_Kd {}", tex).map_err(RenderError::io)?);
        writeln!(w).map_err(RenderError::io)?;
    }
    w.flush()?;
    Ok(output)
}

/// Assign the first listed group to each face in the existing map iteration order.
fn groups_by_triangle<'a>(
    groups: Option<&'a HashMap<String, Vec<u32>>>,
    triangle_count: usize,
    group_type: &str,
) -> Result<Vec<Option<&'a str>>, RenderError> {
    let mut assigned = vec![None; triangle_count];
    if let Some(groups) = groups {
        for (name, triangles) in groups {
            for &triangle in triangles {
                let triangle = triangle as usize;
                let slot = assigned.get_mut(triangle).ok_or_else(|| {
                    RenderError::Render(format!(
                        "export: {group_type} group '{name}' references triangle {triangle} (out of {triangle_count})"
                    ))
                })?;
                slot.get_or_insert(name.as_str());
            }
        }
    }
    Ok(assigned)
}

pub fn export_obj_to_path<P: AsRef<Path>>(path: P, mesh: &MeshBuffers) -> Result<(), RenderError> {
    export_obj_with_metadata(path, mesh, None, None, None, None)
}

pub fn export_obj_with_metadata<P: AsRef<Path>>(
    path: P,
    mesh: &MeshBuffers,
    materials: Option<&[ObjMaterial]>,
    material_groups: Option<&HashMap<String, Vec<u32>>>,
    g_groups: Option<&HashMap<String, Vec<u32>>>,
    o_groups: Option<&HashMap<String, Vec<u32>>>,
) -> Result<(), RenderError> {
    super::validate_export_indices(mesh)?;
    let tri_count = mesh.indices.len() / 3;
    let material_names = groups_by_triangle(material_groups, tri_count, "material")?;
    let groups = groups_by_triangle(g_groups, tri_count, "g")?;
    let objects = groups_by_triangle(o_groups, tri_count, "o")?;
    let commands = [("g", groups), ("o", objects), ("usemtl", material_names)];
    let obj_path = path.as_ref();
    let (obj, mut w) = StagedOutput::open(obj_path)?;
    let mtl = if let Some(mats) = materials.filter(|m| !m.is_empty()) {
        let stem = obj_path.file_stem().and_then(|s| s.to_str()).unwrap_or("materials");
        let name = format!("{stem}.mtl");
        reject_if!(obj_path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("mtl")) =>
            RenderError::render("OBJ and material library must have distinct paths"));
        let sidecar = stage_mtl(&obj_path.with_file_name(&name), mats)?;
        reject_if!(sidecar.target == obj.target =>
            RenderError::render("OBJ and material library resolve to the same file"));
        writeln!(w, "mtllib {name}")?;
        Some(sidecar)
    } else {
        None
    };
    // Write vertices
    try_each!(p in &mesh.positions =>
        writeln!(w, "v {} {} {}", p[0], p[1], p[2]).map_err(RenderError::io));

    // Write texture coordinates (optional)
    try_each!(t in &mesh.uvs => writeln!(w, "vt {} {}", t[0], t[1]).map_err(RenderError::io));

    // Write normals (optional)
    try_each!(n in &mesh.normals =>
        writeln!(w, "vn {} {} {}", n[0], n[1], n[2]).map_err(RenderError::io));

    // Faces (assume triangle list)
    let has_uv = !mesh.uvs.is_empty();
    let has_n = !mesh.normals.is_empty();

    let mut current = [None; 3];

    for (t_idx, tri) in mesh.indices.chunks_exact(3).enumerate() {
        for ((command, names), active) in commands.iter().zip(&mut current) {
            if let Some(name) = names[t_idx] {
                if *active != Some(name) {
                    writeln!(w, "{command} {name}").map_err(RenderError::io)?;
                    *active = Some(name);
                }
            }
        }

        let to_one = |i: u32| (i + 1) as usize; // 1-based
        let v0 = to_one(tri[0]);
        let v1 = to_one(tri[1]);
        let v2 = to_one(tri[2]);

        let face = if has_uv && has_n {
            format!("f {v0}/{v0}/{v0} {v1}/{v1}/{v1} {v2}/{v2}/{v2}")
        } else if has_uv {
            format!("f {}/{} {}/{} {}/{}", v0, v0, v1, v1, v2, v2)
        } else if has_n {
            format!("f {}//{} {}//{} {}//{}", v0, v0, v1, v1, v2, v2)
        } else {
            format!("f {} {} {}", v0, v1, v2)
        };

        writeln!(w, "{}", face).map_err(RenderError::io)?;
    }

    w.flush()?;
    drop(w);
    if let Some(sidecar) = mtl {
        // A Windows reader can permit writes but block replacement of the OBJ.
        #[cfg(windows)]
        let _replace_access = if obj.staging.is_some() && obj.target.try_exists()? {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::DELETE;
            Some(std::fs::File::options().access_mode(DELETE).open(&obj.target)?)
        } else {
            None
        };
        sidecar.publish()?;
    }
    obj.publish().map_err(RenderError::from)
}

// ---------------- PyO3 bridge -----------------

cfg_items! { feature = "extension-module";
    use numpy::PyReadonlyArray1;
    use pyo3::{
        prelude::*,
        types::{PyDict, PyList},
    };

    #[pyfunction]
    pub fn io_export_obj_py(
        path: &str,
        mesh: &Bound<'_, PyDict>,
        materials: Option<&Bound<'_, PyList>>,
        material_groups: Option<&Bound<'_, PyDict>>,
        g_groups: Option<&Bound<'_, PyDict>>,
        o_groups: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mesh_buf = mesh_from_python(mesh)?;

        // Parse materials if provided
        let mats_rust: Option<Vec<ObjMaterial>> = if let Some(list) = materials {
            let mut out = Vec::with_capacity(list.len());
            for item in list.iter() {
                let d = item.downcast::<PyDict>()?;
                let name: String = if let Some(v) = d.get_item("name")? {
                    v.extract()?
                } else {
                    String::new()
                };
                let kd: (f32, f32, f32) = if let Some(v) = d.get_item("diffuse_color")? {
                    v.extract()?
                } else {
                    (0.8, 0.8, 0.8)
                };
                let ka: (f32, f32, f32) = if let Some(v) = d.get_item("ambient_color")? {
                    v.extract()?
                } else {
                    (0.0, 0.0, 0.0)
                };
                let ks: (f32, f32, f32) = if let Some(v) = d.get_item("specular_color")? {
                    v.extract()?
                } else {
                    (0.0, 0.0, 0.0)
                };
                let dt: Option<String> = if let Some(v) = d.get_item("diffuse_texture")? {
                    v.extract::<Option<String>>()?
                } else {
                    None
                };
                out.push(ObjMaterial {
                    name,
                    diffuse_color: [kd.0, kd.1, kd.2],
                    ambient_color: [ka.0, ka.1, ka.2],
                    specular_color: [ks.0, ks.1, ks.2],
                    diffuse_texture: dt,
                });
            }
            Some(out)
        } else {
            None
        };

        // Helper to parse dict[str] -> Vec<u32>
        fn parse_groups_dict<'py>(
            _py: Python<'py>,
            d: &Bound<'py, PyDict>,
        ) -> PyResult<HashMap<String, Vec<u32>>> {
            let mut map: HashMap<String, Vec<u32>> = HashMap::new();
            for (k, v) in d.iter() {
                let name: String = k.extract()?;
                let arr: PyReadonlyArray1<u32> = v.extract()?;
                map.insert(name, arr.as_slice()?.to_vec());
            }
            Ok(map)
        }

        let mg_rust = if let Some(d) = material_groups {
            Some(parse_groups_dict(d.py(), d)?)
        } else {
            None
        };
        let gg_rust = if let Some(d) = g_groups {
            Some(parse_groups_dict(d.py(), d)?)
        } else {
            None
        };
        let og_rust = if let Some(d) = o_groups {
            Some(parse_groups_dict(d.py(), d)?)
        } else {
            None
        };

        export_obj_with_metadata(
            path,
            &mesh_buf,
            mats_rust.as_deref(),
            mg_rust.as_ref(),
            gg_rust.as_ref(),
            og_rust.as_ref(),
        )
        .map_err(|e| e.to_py_err())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn invalid_groups_preserve_obj_and_materials() -> std::io::Result<()> {
        let temp = crate::io::OutputDirectory::new(&std::env::temp_dir().join("mesh.obj"))?;
        let obj = temp.path().join("mesh.obj");
        let mtl = temp.path().join("mesh.mtl");
        fs::write(&obj, b"prior geometry")?;
        fs::write(&mtl, b"prior materials")?;
        let invalid = HashMap::from([("missing".to_owned(), vec![0])]);
        let result = export_obj_with_metadata(
            &obj,
            &MeshBuffers::default(),
            Some(&[ObjMaterial::default()]),
            None,
            None,
            Some(&invalid),
        );
        assert!(result.unwrap_err().to_string().contains("references triangle 0"));
        assert_eq!(fs::read(&obj)?, b"prior geometry");
        assert_eq!(fs::read(&mtl)?, b"prior materials");
        Ok(())
    }

    #[test]
    fn invalid_indices_and_blocked_sidecars_preserve_exports() -> std::io::Result<()> {
        let temp = crate::io::OutputDirectory::new(&std::env::temp_dir().join("mesh.obj"))?;
        let obj = temp.path().join("mesh.obj");
        let mtl = temp.path().join("mesh.mtl");
        fs::write(&obj, b"prior geometry")?;
        fs::write(&mtl, b"prior materials")?;
        let mesh = MeshBuffers { positions: vec![[0.0; 3]], indices: vec![0, 0, 1], ..Default::default() };
        for result in [
            export_obj_to_path(&obj, &mesh),
            crate::io::stl_write::export_stl_binary(&obj, &mesh, false).map(|_| ()),
        ] {
            assert!(result.unwrap_err().to_string().contains("vertex index 1"));
            assert_eq!(fs::read(&obj)?, b"prior geometry");
        }
        let with_material = |path: &Path| export_obj_with_metadata(
            path, &MeshBuffers::default(), Some(&[ObjMaterial::default()]), None, None, None,
        );
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};
            let _reader = fs::File::options().read(true).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE).open(&obj)?;
            assert!(with_material(&obj).is_err());
            assert_eq!(fs::read(&obj)?, b"prior geometry");
            assert_eq!(fs::read(&mtl)?, b"prior materials");
        }
        assert!(with_material(&mtl).is_err());
        assert_eq!(fs::read(&mtl)?, b"prior materials");
        fs::remove_file(&mtl)?;
        fs::create_dir(&mtl)?;
        assert!(with_material(&obj).is_err());
        assert_eq!(fs::read(&obj)?, b"prior geometry");
        assert_eq!(fs::read_dir(temp.path())?.count(), 2);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn exports_report_final_buffered_write_errors() {
        use crate::io::stl_write::export_stl_binary;
        let full = Path::new("/dev/full");
        let mesh = MeshBuffers { positions: vec![[0.0; 3]], ..Default::default() };
        for result in [
            export_obj_to_path(full, &mesh),
            stage_mtl(full, &[ObjMaterial::default()]).map(|_| ()),
            export_stl_binary(full, &mesh, false).map(|_| ()),
        ] {
            assert!(matches!(
                result, Err(RenderError::Io(e)) if e.kind() == std::io::ErrorKind::StorageFull
            ));
        }
    }
}
