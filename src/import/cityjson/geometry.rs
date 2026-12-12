use serde_json::Value as JsonValue;

use super::{BuildingGeom, CityJsonError, CityJsonResult};

pub(super) fn parse_geometry(
    building: &mut BuildingGeom,
    geom: &JsonValue,
    vertices: &[[f64; 3]],
) -> CityJsonResult<()> {
    let geom_type = geom.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let boundaries = geom
        .get("boundaries")
        .ok_or_else(|| CityJsonError::new("Geometry missing 'boundaries'"))?;

    match geom_type {
        "Solid" => parse_solid(building, boundaries, vertices)?,
        "MultiSurface" | "CompositeSurface" => parse_surfaces(
            building,
            boundaries,
            vertices,
            "MultiSurface boundaries not an array",
        )?,
        "MultiSolid" | "CompositeSolid" => {
            try_each!(solid in required_array(boundaries, "MultiSolid boundaries not an array")? =>
                parse_solid(building, solid, vertices));
        }
        _ => {
            return Err(CityJsonError::new(format!(
                "Unsupported geometry type: {geom_type}"
            )))
        }
    }

    Ok(())
}

pub(super) fn compute_normals(positions: &[f64], indices: &[u32]) -> Vec<f32> {
    let vertex_count = positions.len() / 3;
    let mut normals = vec![[0.0_f64; 3]; vertex_count];

    for tri in indices.chunks(3) {
        continue_if!(tri.len() < 3);

        let [i0, i1, i2] = [0, 1, 2].map(|i| tri[i] as usize * 3);
        if i0 + 2 >= positions.len() || i1 + 2 >= positions.len() || i2 + 2 >= positions.len() {
            continue;
        }

        let v0 = [positions[i0], positions[i0 + 1], positions[i0 + 2]];
        let v1 = [positions[i1], positions[i1 + 1], positions[i1 + 2]];
        let v2 = [positions[i2], positions[i2 + 1], positions[i2 + 2]];
        let n = cross(sub(v1, v0), sub(v2, v0));

        for &idx in tri {
            let idx = idx as usize;
            if idx < normals.len() {
                normals[idx][0] += n[0];
                normals[idx][1] += n[1];
                normals[idx][2] += n[2];
            }
        }
    }

    crate::util::flat_map_collect(normals.into_iter(), |normal| {
        let normal = glam::DVec3::from(normal);
        let normal = select_value!(normal.length_squared() > 1.0e-12 =>
            normal.normalize(); otherwise glam::DVec3::Z);
        crate::camera::Anchor::offset_to_render(crate::geo::units::SceneOffset::scene(normal))
            .to_array()
    })
}

fn required_array<'a>(value: &'a JsonValue, error: &str) -> CityJsonResult<&'a [JsonValue]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| CityJsonError::new(error))
}

fn parse_solid(
    building: &mut BuildingGeom,
    boundaries: &JsonValue,
    vertices: &[[f64; 3]],
) -> CityJsonResult<()> {
    try_each!(shell in required_array(boundaries, "Solid boundaries not an array")? =>
        parse_surfaces(building, shell, vertices, "Solid shell not an array"));

    Ok(())
}

fn parse_surfaces(
    building: &mut BuildingGeom,
    boundaries: &JsonValue,
    vertices: &[[f64; 3]],
    array_error: &str,
) -> CityJsonResult<()> {
    try_each!(surface in required_array(boundaries, array_error)? =>
        parse_surface(building, surface, vertices));

    Ok(())
}

fn parse_surface(
    building: &mut BuildingGeom,
    surface: &JsonValue,
    vertices: &[[f64; 3]],
) -> CityJsonResult<()> {
    let rings = required_array(surface, "Surface is not an array")?;
    return_if!(rings.is_empty() => Ok(()));

    let mut surface_rings = Vec::with_capacity(rings.len());
    for ring in rings {
        let parsed = parse_ring_vertices(ring, vertices)?;
        apply_if!(parsed.len() >= 3 => surface_rings.push(parsed))
    }
    return_if!(surface_rings.is_empty() => Ok(()));

    tessellate_surface(building, &surface_rings)
}

fn parse_ring_vertices(ring: &JsonValue, vertices: &[[f64; 3]]) -> CityJsonResult<Vec<[f64; 3]>> {
    let values = required_array(ring, "Ring is not an array")?;
    let mut ring_verts = Vec::with_capacity(values.len());
    for idx_val in values {
        let idx = idx_val
            .as_u64()
            .ok_or_else(|| CityJsonError::new("Vertex index is not a number"))?
            as usize;
        reject_if!(
            idx >= vertices.len() => CityJsonError::new(format!("Vertex index {idx} out of bounds"))
        );
        ring_verts.push(vertices[idx]);
    }
    apply_if!(ring_verts.len() > 1 && ring_verts.first() == ring_verts.last() => ring_verts.pop());
    Ok(ring_verts)
}

fn tessellate_surface(building: &mut BuildingGeom, rings: &[Vec<[f64; 3]>]) -> CityJsonResult<()> {
    use lyon_path::Path;
    use lyon_tessellation::{
        BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
    };

    let projection = SurfaceProjection::from_rings(rings)
        .ok_or_else(|| CityJsonError::new("Surface rings are degenerate"))?;
    let mut builder = Path::builder();
    for ring in rings {
        let first = projection.project(ring[0]);
        builder.begin(lyon_path::math::Point::new(first[0], first[1]));
        for vertex in ring.iter().skip(1) {
            let projected = projection.project(*vertex);
            builder.line_to(lyon_path::math::Point::new(projected[0], projected[1]));
        }
        builder.close();
    }
    let path = builder.build();
    let mut tessellator = FillTessellator::new();
    let mut buffers: VertexBuffers<[f64; 3], u32> = VertexBuffers::new();
    tessellator
        .tessellate_path(
            &path,
            &FillOptions::default().with_fill_rule(FillRule::EvenOdd),
            &mut BuffersBuilder::new(&mut buffers, |vertex: FillVertex| {
                let position = vertex.position();
                projection.unproject([position.x, position.y])
            }),
        )
        .map_err(|err| CityJsonError::new(format!("Surface tessellation failed: {err:?}")))?;

    let base_idx = building.positions.len() as u32 / 3;
    extend_slices!(building.positions, for vertex in &buffers.vertices => vertex);
    push_each! { building.indices, for index in buffers.indices => base_idx + index }

    Ok(())
}

#[derive(Clone, Copy)]
struct SurfaceProjection {
    drop_axis: usize,
    origin: [f64; 3],
    normal: [f64; 3],
}

impl SurfaceProjection {
    fn from_rings(rings: &[Vec<[f64; 3]>]) -> Option<Self> {
        let origin = *rings.iter().find_map(|ring| ring.first())?;
        let mut normal = None;
        for ring in rings {
            for i in 1..ring.len() {
                for j in (i + 1)..ring.len() {
                    let a = sub(ring[i], origin);
                    let b = sub(ring[j], origin);
                    let n = cross(a, b);
                    exit_if!(length_sq(n) > 1.0e-18 => normal = Some(n); break)
                }
                if normal.is_some() {
                    break;
                }
            }
            if normal.is_some() {
                break;
            }
        }
        let normal = normal?;
        let abs = [normal[0].abs(), normal[1].abs(), normal[2].abs()];
        let drop_axis = select_value! {
            abs[0] >= abs[1] && abs[0] >= abs[2] => 0,
            abs[1] >= abs[2] => 1;
            otherwise 2,
        };
        Some(Self {
            drop_axis,
            origin,
            normal,
        })
    }

    fn project(&self, point: [f64; 3]) -> [f32; 2] {
        let local = crate::camera::Anchor::offset_to_render(crate::geo::units::SceneOffset::scene(
            glam::DVec3::from(sub(point, self.origin)),
        ));
        let (u, v, _) = self.projection_axes();
        [local[u], local[v]]
    }

    fn unproject(&self, point: [f32; 2]) -> [f64; 3] {
        let (u, v, depth) = self.projection_axes();
        let mut offset = [0.0; 3];
        offset[u] = point[0] as f64;
        offset[v] = point[1] as f64;
        offset[depth] =
            -(self.normal[u] * offset[u] + self.normal[v] * offset[v]) / self.normal[depth];
        std::array::from_fn(|i| self.origin[i] + offset[i])
    }

    fn projection_axes(&self) -> (usize, usize, usize) {
        match self.drop_axis {
            0 => (1, 2, 0),
            1 => (0, 2, 1),
            _ => (0, 1, 2),
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length_sq(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}
