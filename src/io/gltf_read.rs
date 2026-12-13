//! Minimal glTF 2.0 mesh importer.
//!
//! Loads mesh primitives as [`MeshBuffers`]. Supports both embedded
//! (data URI) and external buffer references via `gltf::import`.

use crate::core::error::RenderError;
use crate::geometry::MeshBuffers;

/// Imported glTF mesh plus per-primitive material metadata.
pub struct GltfImport {
    pub mesh: MeshBuffers,
    pub materials: Vec<GltfMaterialSummary>,
    pub primitive_materials: Vec<Option<usize>>,
}

/// Minimal PBR material fields preserved from glTF.
pub struct GltfMaterialSummary {
    pub index: usize,
    pub name: Option<String>,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub alpha_mode: &'static str,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
    pub emissive_factor: [f32; 3],
    pub has_base_color_texture: bool,
    pub has_metallic_roughness_texture: bool,
    pub has_normal_texture: bool,
    pub has_occlusion_texture: bool,
    pub has_emissive_texture: bool,
    pub unlit: bool,
    pub base_color_texture: Option<GltfTextureSlot>,
    pub metallic_roughness_texture: Option<GltfTextureSlot>,
    pub normal_texture: Option<GltfTextureSlot>,
    pub occlusion_texture: Option<GltfTextureSlot>,
    pub emissive_texture: Option<GltfTextureSlot>,
}

/// Texture slot metadata for a material map.
pub struct GltfTextureSlot {
    pub texture_index: usize,
    pub image_index: usize,
    pub tex_coord: u32,
    pub transform: Option<GltfTextureTransform>,
}

/// KHR_texture_transform fields for material texture coordinates.
pub struct GltfTextureTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
    pub tex_coord: Option<u32>,
}

/// Import a glTF file and extract mesh primitives.
///
/// # Arguments
/// - `path`: Path to a `.gltf` or `.glb` file.
///
/// # Returns
/// A [`MeshBuffers`] containing positions, normals, UVs, tangents, and indices.
///
/// # Errors
/// Returns an error if the file cannot be read or contains no mesh primitives.
pub fn import_gltf_to_mesh(path: &str) -> Result<MeshBuffers, RenderError> {
    Ok(import_gltf_with_metadata(path)?.mesh)
}

/// Import a glTF file and preserve mesh/material primitive bindings.
pub fn import_gltf_with_metadata(path: &str) -> Result<GltfImport, RenderError> {
    let (doc, buffers, _images) = gltf::import(path).map_err(|e| RenderError::io(e.to_string()))?;

    let mut out = MeshBuffers::new();
    let mut primitive_materials = Vec::new();
    let identity = identity_matrix();
    let mut read_any_scene_node = false;

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            read_any_scene_node |= read_node(
                node,
                &identity,
                &buffers,
                &mut out,
                &mut primitive_materials,
            );
        }
    }

    if !read_any_scene_node {
        for prim in doc.meshes().flat_map(|mesh| mesh.primitives()) {
            read_primitive(
                prim,
                &identity,
                &buffers,
                &mut out,
                &mut primitive_materials,
            );
        }
    }

    reject_if!(out.positions.is_empty() || out.indices.is_empty() =>
        RenderError::render("glTF contains no mesh primitives"));

    Ok(GltfImport {
        mesh: out,
        materials: collect_materials(&doc),
        primitive_materials,
    })
}

fn collect_materials(doc: &gltf::Document) -> Vec<GltfMaterialSummary> {
    crate::util::filter_map_collect(doc.materials(), |material| {
        let index = material.index()?;
        let pbr = material.pbr_metallic_roughness();
        let base_color_texture = pbr.base_color_texture().map(texture_slot_from_info);
        let metallic_roughness_texture =
            pbr.metallic_roughness_texture().map(texture_slot_from_info);
        let normal_texture = material.normal_texture().map(|info| GltfTextureSlot {
            texture_index: info.texture().index(),
            image_index: info.texture().source().index(),
            tex_coord: info.tex_coord(),
            transform: None,
        });
        let occlusion_texture = material.occlusion_texture().map(|info| GltfTextureSlot {
            texture_index: info.texture().index(),
            image_index: info.texture().source().index(),
            tex_coord: info.tex_coord(),
            transform: None,
        });
        let emissive_texture = material.emissive_texture().map(texture_slot_from_info);
        Some(GltfMaterialSummary {
            index,
            name: material.name().map(str::to_owned),
            base_color_factor: pbr.base_color_factor(),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            alpha_mode: match material.alpha_mode() {
                gltf::material::AlphaMode::Opaque => "OPAQUE",
                gltf::material::AlphaMode::Mask => "MASK",
                gltf::material::AlphaMode::Blend => "BLEND",
            },
            alpha_cutoff: material.alpha_cutoff(),
            double_sided: material.double_sided(),
            emissive_factor: material.emissive_factor(),
            has_base_color_texture: base_color_texture.is_some(),
            has_metallic_roughness_texture: metallic_roughness_texture.is_some(),
            has_normal_texture: normal_texture.is_some(),
            has_occlusion_texture: occlusion_texture.is_some(),
            has_emissive_texture: emissive_texture.is_some(),
            unlit: material.unlit(),
            base_color_texture,
            metallic_roughness_texture,
            normal_texture,
            occlusion_texture,
            emissive_texture,
        })
    })
}

fn texture_slot_from_info(info: gltf::texture::Info<'_>) -> GltfTextureSlot {
    let texture = info.texture();
    GltfTextureSlot {
        texture_index: texture.index(),
        image_index: texture.source().index(),
        tex_coord: info.tex_coord(),
        transform: info
            .texture_transform()
            .map(|transform| GltfTextureTransform {
                offset: transform.offset(),
                rotation: transform.rotation(),
                scale: transform.scale(),
                tex_coord: transform.tex_coord(),
            }),
    }
}

fn read_node(
    node: gltf::Node<'_>,
    parent: &[[f32; 4]; 4],
    buffers: &[gltf::buffer::Data],
    out: &mut MeshBuffers,
    primitive_materials: &mut Vec<Option<usize>>,
) -> bool {
    let transform = multiply_matrices(parent, &node.transform().matrix());
    let mut read_any = false;
    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            read_any |= read_primitive(prim, &transform, buffers, out, primitive_materials);
        }
    }
    for child in node.children() {
        read_any |= read_node(child, &transform, buffers, out, primitive_materials);
    }
    read_any
}

fn read_primitive(
    prim: gltf::Primitive<'_>,
    transform: &[[f32; 4]; 4],
    buffers: &[gltf::buffer::Data],
    out: &mut MeshBuffers,
    primitive_materials: &mut Vec<Option<usize>>,
) -> bool {
    return_if!(prim.mode() != gltf::mesh::Mode::Triangles => false);
    let material_index = prim.material().index();
    let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|d| d.0.as_slice()));
    let mut part = MeshBuffers::new();

    apply_if!(let Some(positions) = reader.read_positions() => part.positions.extend(positions));
    return_if!(part.positions.is_empty() => false);
    apply_if! {
        let Some(normals) = reader.read_normals() => part.normals.extend(normals),
        let Some(uvs) = reader.read_tex_coords(0) => part.uvs.extend(uvs.into_f32()),
        let Some(tangents) = reader.read_tangents() => part.tangents.extend(tangents),
    }
    if let Some(indices) = reader.read_indices() {
        part.indices.extend(indices.into_u32());
    } else if part.positions.len().is_multiple_of(3) {
        part.indices.extend(0..part.positions.len() as u32);
    }
    apply_transform(&mut part, transform);
    append_mesh(out, part);
    primitive_materials.push(material_index);
    true
}

fn identity_matrix() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn multiply_matrices(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for (col, row) in crate::util::grid_indices(0..4, 0..4) {
        out[col][row] = (0..4).map(|k| a[k][row] * b[col][k]).sum();
    }
    out
}

fn apply_transform(mesh: &mut MeshBuffers, matrix: &[[f32; 4]; 4]) {
    for position in &mut mesh.positions {
        *position = transform_point(*position, matrix);
    }
    for normal in &mut mesh.normals {
        *normal = normalize(transform_vector(*normal, matrix));
    }
    for tangent in &mut mesh.tangents {
        let xyz = normalize(transform_vector(
            [tangent[0], tangent[1], tangent[2]],
            matrix,
        ));
        tangent[0] = xyz[0];
        tangent[1] = xyz[1];
        tangent[2] = xyz[2];
    }
}

fn transform_point(p: [f32; 3], m: &[[f32; 4]; 4]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn transform_vector(v: [f32; 3], m: &[[f32; 4]; 4]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    select_value!(len > 0.0 => [v[0] / len, v[1] / len, v[2] / len]; otherwise v)
}

fn append_mesh(out: &mut MeshBuffers, part: MeshBuffers) {
    // Keep an attribute only when every contributing primitive supplies it.
    fn append_attribute<T>(out: &mut Vec<T>, part: Vec<T>, old_count: usize, part_count: usize) {
        apply_if!(out.len() == old_count && part.len() == part_count =>
            out.extend(part); otherwise out.clear());
    }
    let old_count = out.positions.len();
    let part_count = part.positions.len();
    let base = old_count as u32;
    append_attribute(&mut out.normals, part.normals, old_count, part_count);
    append_attribute(&mut out.uvs, part.uvs, old_count, part_count);
    append_attribute(&mut out.tangents, part.tangents, old_count, part_count);
    out.positions.extend(part.positions);
    out.indices
        .extend(part.indices.into_iter().map(|index| index + base));
}

cfg_items! { feature = "extension-module";
    use pyo3::prelude::*;

    #[pyfunction]
    pub fn io_import_gltf_py(py: Python<'_>, path: &str) -> PyResult<PyObject> {
        let mesh = import_gltf_to_mesh(path).map_err(|e| e.to_py_err())?;
        crate::geometry::mesh_to_python(py, &mesh)
    }

    #[pyfunction]
    pub fn io_import_gltf_with_materials_py(py: Python<'_>, path: &str) -> PyResult<PyObject> {
        let result = import_gltf_with_metadata(path).map_err(|e| e.to_py_err())?;
        let out = pyo3::types::PyDict::new_bound(py);
        out.set_item("mesh", crate::geometry::mesh_to_python(py, &result.mesh)?)?;

        let materials = pyo3::types::PyList::empty_bound(py);
        for material in &result.materials {
            materials.append(material_to_python(py, material)?)?;
        }
        out.set_item("materials", materials)?;

        let primitive_materials = pyo3::types::PyList::empty_bound(py);
        for material_index in &result.primitive_materials {
            match material_index {
                Some(index) => primitive_materials.append(*index)?,
                None => primitive_materials.append(py.None())?,
            }
        }
        out.set_item("primitive_materials", primitive_materials)?;
        Ok(out.into_py(py))
    }

    fn material_to_python<'py>(
        py: Python<'py>,
        material: &GltfMaterialSummary,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let out = pyo3::types::PyDict::new_bound(py);
        out.set_item("index", material.index)?;
        out.set_item("name", material.name.as_deref())?;
        let [r, g, b, a] = material.base_color_factor;
        out.set_item("base_color_factor", (r, g, b, a))?;
        set_dict_fields!(out, material;
            metallic_factor, roughness_factor, alpha_mode, alpha_cutoff, double_sided
        );
        let [r, g, b] = material.emissive_factor;
        out.set_item("emissive_factor", (r, g, b))?;
        set_dict_fields!(out, material;
            has_base_color_texture, has_metallic_roughness_texture, has_normal_texture,
            has_occlusion_texture, has_emissive_texture, unlit
        );
        for (name, slot) in [
            ("base_color_texture", &material.base_color_texture),
            (
                "metallic_roughness_texture",
                &material.metallic_roughness_texture,
            ),
            ("normal_texture", &material.normal_texture),
            ("occlusion_texture", &material.occlusion_texture),
            ("emissive_texture", &material.emissive_texture),
        ] {
            out.set_item(name, texture_slot_to_python(py, slot.as_ref())?)?;
        }
        Ok(out)
    }

    fn texture_slot_to_python<'py>(
        py: Python<'py>,
        slot: Option<&GltfTextureSlot>,
    ) -> PyResult<PyObject> {
        let_or!(Some(slot) = slot => return Ok(py.None()));
        let out = pyo3::types::PyDict::new_bound(py);
        set_dict_fields!(out, slot; texture_index, image_index, tex_coord);
        match &slot.transform {
            Some(transform) => {
                let td = pyo3::types::PyDict::new_bound(py);
                td.set_item("offset", (transform.offset[0], transform.offset[1]))?;
                td.set_item("rotation", transform.rotation)?;
                td.set_item("scale", (transform.scale[0], transform.scale[1]))?;
                td.set_item("tex_coord", transform.tex_coord)?;
                out.set_item("transform", td)?;
            }
            None => out.set_item("transform", py.None())?,
        }
        Ok(out.into_py(py))
    }
}
