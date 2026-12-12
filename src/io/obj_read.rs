//! Wavefront OBJ reader for Workstream F (F4).
//!
//! Minimal streaming parser for common OBJ constructs (v, vt, vn, f, usemtl, mtllib).
//! Triangulates polygon faces with a fan.

use std::{collections::HashMap, fs::File, io::{BufRead, BufReader}, path::Path};

use crate::core::error::{RenderError, RenderResult};
use crate::geometry::MeshBuffers;

/// Material definition parsed from an accompanying MTL file.
#[derive(Debug, Clone, Default)]
pub struct ObjMaterial {
    pub name: String,
    pub diffuse_color: [f32; 3],
    pub specular_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub diffuse_texture: Option<String>,
}

/// Result of importing an OBJ file.
#[derive(Debug, Clone)]
pub struct ObjImport {
    pub mesh: MeshBuffers,
    pub materials: Vec<ObjMaterial>,
    pub groups: HashMap<String, Vec<u32>>, // material name -> triangle ordinals
    pub g_groups: HashMap<String, Vec<u32>>, // 'g' group name -> triangle ordinals
    pub o_groups: HashMap<String, Vec<u32>>, // 'o' object name -> triangle ordinals
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VertexKey {
    vi: i32,
    vti: i32,
    vni: i32,
}

fn parse_vertex_triplet(tok: &str) -> VertexKey {
    let mut parts = tok.split('/').map(|s| {
        select_value!(s.is_empty() => None; otherwise s.parse::<i32>().ok())
    });
    let vi = parts.next().flatten().unwrap_or(0);
    let vti = parts.next().flatten().unwrap_or(0);
    let vni = parts.next().flatten().unwrap_or(0);
    VertexKey { vi, vti, vni }
}

fn index_fix(idx: i32, len: usize) -> usize {
    select_value!(idx > 0 => (idx as usize) - 1; otherwise (len as i32 + idx) as usize)
}

fn components<const N: usize>(
    tokens: &mut std::str::SplitWhitespace<'_>,
    missing: f32,
) -> [f32; N] {
    std::array::from_fn(|_| {
        tokens
            .next()
            .and_then(|token| token.parse().ok())
            .unwrap_or(missing)
    })
}

fn parse_mtl_file(path: &Path) -> Result<HashMap<String, ObjMaterial>, RenderError> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Ok(HashMap::new()), // lenient: missing MTL is not fatal
    };
    let reader = BufReader::new(file);

    let mut materials: HashMap<String, ObjMaterial> = HashMap::new();
    let mut current: Option<ObjMaterial> = None;

    for line in reader.lines() {
        let line = line.map_err(RenderError::io)?;
        let s = line.trim();
        continue_if!(s.is_empty() || s.starts_with('#'));
        let mut it = s.split_whitespace();
        let tag = it.next().unwrap_or("");
        match tag {
            "newmtl" => {
                apply_if!(let Some(prev) = current.take() =>
                    materials.insert(prev.name.clone(), prev));
                let name = it.next().unwrap_or("").to_string();
                current = Some(ObjMaterial {
                    name,
                    ..Default::default()
                });
            }
            "Kd" | "Ka" | "Ks" => {
                if let Some(m) = current.as_mut() {
                    let color = match tag {
                        "Kd" => &mut m.diffuse_color,
                        "Ka" => &mut m.ambient_color,
                        _ => &mut m.specular_color,
                    };
                    *color = components(&mut it, if tag == "Kd" { 0.8 } else { 0.0 });
                }
            }
            "map_Kd" => {
                if let Some(m) = current.as_mut() {
                    apply_if!(let Some(tex) = it.next() => m.diffuse_texture = Some(tex.to_string()));
                }
            }
            _ => {}
        }
    }

    apply_if!(let Some(prev) = current.take() => materials.insert(prev.name.clone(), prev));

    Ok(materials)
}

#[derive(Default)]
struct TriangleGroup {
    active: Option<String>,
    triangles: HashMap<String, Vec<u32>>,
}

impl TriangleGroup {
    fn select(&mut self, name: Option<&str>, reset_when_missing: bool) {
        if let Some(name) = name {
            self.active = Some(name.to_string());
            self.triangles.entry(name.to_string()).or_default();
        } else if reset_when_missing {
            self.active = None;
        }
    }

    fn record_triangle(&mut self, triangle: u32) {
        apply_if!(let Some(name) = &self.active =>
            self.triangles.entry(name.clone()).or_default().push(triangle));
    }
}

fn lookup_index(index: i32, length: usize, kind: &str, line_no: usize) -> RenderResult<usize> {
    let resolved = index_fix(index, length);
    reject_if!(resolved >= length =>
        RenderError::Render(format!(
            "OBJ parse error at line {line_no}: {kind} index {index} out of bounds (1..={length})"
        )));
    Ok(resolved)
}

fn append_attribute<const N: usize>(
    output: &mut Vec<[f32; N]>,
    source: &[[f32; N]],
    index: i32,
    vertex_index: usize,
    missing: [f32; N],
    kind: &str,
    line_no: usize,
) -> Result<(), RenderError> {
    if index != 0 {
        let index = lookup_index(index, source.len(), kind, line_no)?;
        apply_if!(output.len() < vertex_index => output.resize(vertex_index, [0.0; N]));
        output.push(source[index]);
    } else if !output.is_empty() {
        output.push(missing);
    }
    Ok(())
}

/// Parse the OBJ file and emit a merged vertex stream with indices.
pub fn import_obj<P: AsRef<Path>>(path: P) -> Result<ObjImport, RenderError> {
    let file = File::open(path.as_ref())?;
    let reader = BufReader::new(file);

    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut tex: Vec<[f32; 2]> = Vec::new();
    let mut nor: Vec<[f32; 3]> = Vec::new();

    let mut mesh = MeshBuffers::new();
    let mut map: HashMap<VertexKey, u32> = HashMap::new();
    let mut next_index: u32 = 0;

    let mut material_group = TriangleGroup::default();
    let mut named_group = TriangleGroup::default();
    let mut object_group = TriangleGroup::default();
    let mut tri_count: u32 = 0;
    let mut materials: Vec<ObjMaterial> = Vec::new();
    let base_dir = path.as_ref().parent().map(|p| p.to_path_buf());

    let mut line_no: usize = 0;
    for line in reader.lines() {
        line_no += 1;
        let line = line.map_err(RenderError::io)?;
        let s = line.trim();
        continue_if!(s.is_empty() || s.starts_with('#'));
        let mut it = s.split_whitespace();
        let tag = it.next().unwrap_or("");
        match tag {
            "v" => pos.push(components(&mut it, 0.0)),
            "vt" => tex.push(components(&mut it, 0.0)),
            "vn" => nor.push(components(&mut it, 0.0)),
            "usemtl" => material_group.select(it.next(), false),
            "g" => named_group.select(it.next(), true),
            "o" => object_group.select(it.next(), true),
            // mtllib: parse material library (minimal attributes)
            "mtllib" => {
                if let Some(fname) = it.next() {
                    if let Some(ref dir) = base_dir {
                        let mtl_path = dir.join(fname);
                        if let Ok(map) = parse_mtl_file(&mtl_path) {
                            // Keep stable order by inserting into materials vec
                            push_each! { materials, for (_k, v) in map => v }
                        }
                    }
                }
            }
            "f" => {
                // OBJ relative indices are relative to the declarations at this face.
                // Canonicalize before deduplication, not just before vertex lookup.
                let resolve = |index: i32, count: usize| -> Result<i32, RenderError> {
                    return_if!(index >= 0 => Ok(index));
                    let absolute = count as i64 + i64::from(index) + 1;
                    reject_if!(absolute <= 0 || absolute > i64::from(i32::MAX) =>
                        RenderError::Render(format!(
                            "OBJ index {index} out of bounds at line {line_no}"
                        )));
                    Ok(absolute as i32)
                };
                let verts: Vec<VertexKey> =
                    crate::util::map_collect::<_, _, Result<_, RenderError>>(it, |token| {
                        let key = parse_vertex_triplet(token);
                        Ok(VertexKey {
                            vi: resolve(key.vi, pos.len())?,
                            vti: resolve(key.vti, tex.len())?,
                            vni: resolve(key.vni, nor.len())?,
                        })
                    })?;
                reject_if! {
                    via RenderError::Render;
                    verts.len() < 3 =>
                        format!("OBJ parse error at line {}: face has fewer than 3 vertices", line_no),
                    verts.iter().any(|vk| vk.vi == 0) => format!(
                        "OBJ parse error at line {line_no}: face vertex missing position index"
                    ),
                }

                // Triangulate using fan
                for t in 1..(verts.len() - 1) {
                    let tri = [verts[0], verts[t], verts[t + 1]];
                    for vk in tri.iter() {
                        let idx = if let Some(&i) = map.get(vk) {
                            i
                        } else {
                            // create new vertex
                            let vi = lookup_index(vk.vi, pos.len(), "position", line_no)?;
                            let vertex_index = mesh.positions.len();
                            mesh.positions.push(pos[vi]);
                            repeat_calls! {
                                run [function append_attribute; after (line_no) then (?)];
                                (&mut mesh.uvs, &tex, vk.vti, vertex_index, [0.0, 0.0], "texcoord"),
                                (
                                    &mut mesh.normals,
                                    &nor,
                                    vk.vni,
                                    vertex_index,
                                    [0.0, 0.0, 1.0],
                                    "normal",
                                ),
                            };

                            map.insert(*vk, next_index);
                            let ret = next_index;
                            next_index += 1;
                            ret
                        };
                        mesh.indices.push(idx);
                    }

                    // Track the 0-based triangle ordinal per active group.
                    for group in [&mut material_group, &mut named_group, &mut object_group] {
                        group.record_triangle(tri_count);
                    }
                    tri_count += 1;
                }
            }
            _ => {}
        }
    }

    Ok(ObjImport {
        mesh,
        materials,
        groups: material_group.triangles,
        g_groups: named_group.triangles,
        o_groups: object_group.triangles,
    })
}

// ---------------- PyO3 bridge -----------------

#[cfg(feature = "extension-module")]
use {crate::geometry::mesh_to_python, pyo3::prelude::*};

#[cfg(feature = "extension-module")]
#[pyfunction]
pub fn io_import_obj_py(py: Python<'_>, path: &str) -> PyResult<PyObject> {
    let result = import_obj(path).map_err(|e| e.to_py_err())?;

    let out = pyo3::types::PyDict::new_bound(py);
    let mesh_obj = mesh_to_python(py, &result.mesh)?;
    out.set_item("mesh", mesh_obj)?;

    // materials -> list[dict]
    let materials = pyo3::types::PyList::empty_bound(py);
    for m in &result.materials {
        let md = pyo3::types::PyDict::new_bound(py);
        set_dict_fields!(md; items
            "name" => m.name.as_str(),
            "diffuse_color" => (m.diffuse_color[0], m.diffuse_color[1], m.diffuse_color[2]),
            "ambient_color" => (m.ambient_color[0], m.ambient_color[1], m.ambient_color[2]),
            "specular_color" => (
                    m.specular_color[0],
                    m.specular_color[1],
                    m.specular_color[2],
                ),
        );
        apply_if!(let Some(tex) = &m.diffuse_texture =>
            md.set_item("diffuse_texture", tex.as_str())?;
            otherwise md.set_item("diffuse_texture", py.None())?);
        materials.append(md)?;
    }
    out.set_item("materials", materials)?;

    // groups -> dict[str, np.ndarray]
    let groups = pyo3::types::PyDict::new_bound(py);
    for (name, tris) in &result.groups {
        let arr = numpy::PyArray1::<u32>::from_vec_bound(py, tris.clone());
        groups.set_item(name.as_str(), arr)?;
    }
    out.set_item("groups", &groups)?; // backward-compat: material groups
    out.set_item("material_groups", &groups)?;

    // g_groups -> dict[str, np.ndarray]
    let g_groups = pyo3::types::PyDict::new_bound(py);
    for (name, tris) in &result.g_groups {
        let arr = numpy::PyArray1::<u32>::from_vec_bound(py, tris.clone());
        g_groups.set_item(name.as_str(), arr)?;
    }
    out.set_item("g_groups", g_groups)?;

    // o_groups -> dict[str, np.ndarray]
    let o_groups = pyo3::types::PyDict::new_bound(py);
    for (name, tris) in &result.o_groups {
        let arr = numpy::PyArray1::<u32>::from_vec_bound(py, tris.clone());
        o_groups.set_item(name.as_str(), arr)?;
    }
    out.set_item("o_groups", o_groups)?;

    Ok(out.into_py(py))
}

#[cfg(test)]
mod relative_index_tests {
    use super::*;

    #[test]
    fn repeated_relative_triplets_resolve_at_each_face() {
        let file =
            std::env::temp_dir().join(format!("forge3d-relative-{}.obj", std::process::id()));
        std::fs::write(
            &file,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 10 0 0\nv 11 0 0\nv 10 1 0\nf -3 -2 -1\n",
        )
        .unwrap();
        let imported = import_obj(&file).unwrap();
        std::fs::remove_file(file).unwrap();
        assert_eq!(imported.mesh.positions.len(), 6);
        assert_eq!(imported.mesh.indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(imported.mesh.positions[3], [10.0, 0.0, 0.0]);
    }
}
