//! Wavefront OBJ writer for Workstream F (F5).
//!
//! Emits a minimal OBJ with v/vt/vn/f records and optional material library support.

use std::{collections::HashMap, fs::File, io::{BufWriter, Write}, path::{Path, PathBuf}};

use crate::core::error::RenderError;
use crate::io::obj_read::ObjMaterial;

#[cfg(feature = "extension-module")]
use crate::geometry::mesh_from_python;

#[cfg_attr(feature = "extension-module", allow(unused_imports))]
use crate::geometry::MeshBuffers;

fn export_mtl_to_path(path: &Path, materials: &[ObjMaterial]) -> Result<(), RenderError> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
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
    Ok(())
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
    let obj_path = path.as_ref();
    let file = File::create(obj_path)?;
    let mut w = BufWriter::new(file);

    // Optional MTL
    if let Some(mats) = materials {
        if !mats.is_empty() {
            let mtl_filename = obj_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| format!("{}.mtl", s))
                .unwrap_or_else(|| "materials.mtl".to_string());
            let mtl_path: PathBuf = obj_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(&mtl_filename);
            export_mtl_to_path(&mtl_path, mats)?;
            writeln!(w, "mtllib {}", mtl_filename).map_err(RenderError::io)?;
        }
    }

    // Write vertices
    try_each!(p in &mesh.positions =>
        writeln!(w, "v {} {} {}", p[0], p[1], p[2]).map_err(RenderError::io));

    // Write texture coordinates (optional)
    if !mesh.uvs.is_empty() {
        try_each!(t in &mesh.uvs => writeln!(w, "vt {} {}", t[0], t[1]).map_err(RenderError::io));
    }

    // Write normals (optional)
    if !mesh.normals.is_empty() {
        try_each!(n in &mesh.normals =>
            writeln!(w, "vn {} {} {}", n[0], n[1], n[2]).map_err(RenderError::io));
    }

    // Faces (assume triangle list)
    let has_uv = !mesh.uvs.is_empty();
    let has_n = !mesh.normals.is_empty();

    // Validate material, group and object indices in that order. Emit group
    // and object names before material use, even when no MTL file is present.
    let tri_count = mesh.indices.len() / 3;
    let materials = groups_by_triangle(material_groups, tri_count, "material")?;
    let groups = groups_by_triangle(g_groups, tri_count, "g")?;
    let objects = groups_by_triangle(o_groups, tri_count, "o")?;
    let commands = [("g", groups), ("o", objects), ("usemtl", materials)];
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

    Ok(())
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
