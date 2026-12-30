use super::geometry::compute_normals;
use super::*;

fn sample_cityjson() -> &'static [u8] {
    br#"{
        "type": "CityJSON",
        "version": "1.1",
        "transform": {
            "scale": [0.001, 0.001, 0.001],
            "translate": [0.0, 0.0, 0.0]
        },
        "vertices": [
            [0, 0, 0], [10000, 0, 0], [10000, 10000, 0], [0, 10000, 0],
            [0, 0, 5000], [10000, 0, 5000], [10000, 10000, 5000], [0, 10000, 5000]
        ],
        "CityObjects": {
            "building1": {
                "type": "Building",
                "attributes": { "measuredHeight": 5.0 },
                "geometry": [{
                    "type": "Solid",
                    "lod": "1",
                    "boundaries": [[
                        [[0, 1, 2, 3]], [[4, 5, 6, 7]], [[0, 1, 5, 4]],
                        [[1, 2, 6, 5]], [[2, 3, 7, 6]], [[3, 0, 4, 7]]
                    ]]
                }]
            }
        }
    }"#
}

#[test]
fn test_parse_simple_cityjson() {
    let (buildings, meta) = parse_cityjson(sample_cityjson()).unwrap();

    assert_eq!(meta.version, "1.1");
    assert_eq!(meta.scale, [0.001, 0.001, 0.001]);
    assert_eq!(buildings.len(), 1);

    let building = &buildings[0];
    assert_eq!(building.id, "building1");
    assert_eq!(building.lod, 1);
    assert_eq!(building.height, Some(5.0));
    assert!(building.vertex_count() > 0);
    assert!(building.triangle_count() > 0);
}

#[test]
fn test_invalid_cityjson() {
    assert!(parse_cityjson(b"not json").is_err());
    assert!(parse_cityjson(br#"{"type": "NotCityJSON"}"#).is_err());
}

#[test]
fn test_cityjson_surface_with_hole_preserves_void() {
    let data = br#"{
        "type": "CityJSON",
        "version": "1.1",
        "vertices": [
            [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
            [4, 4, 0], [6, 4, 0], [6, 6, 0], [4, 6, 0]
        ],
        "CityObjects": {
            "courtyard": {
                "type": "Building",
                "geometry": [{
                    "type": "MultiSurface",
                    "lod": "2",
                    "boundaries": [
                        [[0, 1, 2, 3], [4, 5, 6, 7]]
                    ]
                }]
            }
        }
    }"#;

    let (buildings, _) = parse_cityjson(data).unwrap();
    let building = &buildings[0];

    assert!(building.vertex_count() >= 8);
    assert!(building.triangle_count() >= 4);
    for tri in building.indices.chunks(3) {
        let centroid = tri.iter().fold([0.0f64; 2], |mut acc, index| {
            let base = *index as usize * 3;
            acc[0] += building.positions[base] / 3.0;
            acc[1] += building.positions[base + 1] / 3.0;
            acc
        });
        assert!(
            centroid[0] <= 4.0 || centroid[0] >= 6.0 || centroid[1] <= 4.0 || centroid[1] >= 6.0,
            "triangle centroid {:?} fell inside the CityJSON interior ring",
            centroid
        );
    }
}

#[test]
fn non_axis_aligned_normals_cover_every_vertex() {
    // Two disjoint, identically oriented triangles ensure vertices 3..5 are
    // covered. The former flat-array `idx * 3` guard silently left them at +Z.
    let positions = [
        6_378_137.0,
        500_000.0,
        -5_500_000.0,
        6_378_138.0,
        500_000.0,
        -5_499_999.0,
        6_378_137.0,
        500_001.0,
        -5_499_999.0,
        6_378_147.0,
        500_010.0,
        -5_499_990.0,
        6_378_148.0,
        500_010.0,
        -5_499_989.0,
        6_378_147.0,
        500_011.0,
        -5_499_989.0,
    ];
    let normals = compute_normals(&positions, &[0, 1, 2, 3, 4, 5]);
    let expected = -1.0_f32 / 3.0_f32.sqrt();
    for (index, normal) in normals.chunks_exact(3).enumerate() {
        assert!(
            (normal[0] - expected).abs() < 1.0e-6,
            "vertex {index}: {normal:?}"
        );
        assert!(
            (normal[1] - expected).abs() < 1.0e-6,
            "vertex {index}: {normal:?}"
        );
        assert!(
            (normal[2] + expected).abs() < 1.0e-6,
            "vertex {index}: {normal:?}"
        );
    }
}

#[test]
fn multisolid_selection_and_unsupported_diagnostic() {
    let mut source: serde_json::Value = serde_json::from_slice(sample_cityjson()).unwrap();
    let original = source["CityObjects"]["building1"]["geometry"][0].clone();
    for kind in ["MultiSolid", "CompositeSolid"] {
        let mut geom = original.clone();
        geom["type"] = kind.into();
        geom["lod"] = "2.2".into();
        geom["boundaries"] = serde_json::json!([original["boundaries"]]);
        source["CityObjects"]["building1"]["geometry"] = serde_json::json!([original, geom]);
        let (buildings, _) = parse_cityjson(&serde_json::to_vec(&source).unwrap()).unwrap();
        assert_eq!(buildings.len(), 1);
        assert_eq!(buildings[0].lod, 2);
    }
    source["CityObjects"]["building1"]["geometry"] = serde_json::json!([
        original, {"type":"Unknown","lod":"3","boundaries":[]}
    ]);
    let (fallback, _) = parse_cityjson(&serde_json::to_vec(&source).unwrap()).unwrap();
    assert_eq!(fallback.len(), 1);
    assert!(!fallback[0].positions.is_empty());
    source["CityObjects"]["building1"]["geometry"] =
        serde_json::json!([{"type":"Unknown","lod":"3","boundaries":[]}]);
    let (buildings, meta) = parse_cityjson(&serde_json::to_vec(&source).unwrap()).unwrap();
    assert!(buildings.is_empty());
    assert_eq!(meta.skipped_buildings[0]["id"], "building1");
    assert_eq!(meta.skipped_buildings[0]["reason"], "no supported geometry");
    source["CityObjects"]["valid"] = serde_json::json!({"type":"Building", "geometry":[original]});
    let (buildings, meta) = parse_cityjson(&serde_json::to_vec(&source).unwrap()).unwrap();
    assert_eq!(buildings.len(), 1);
    assert_eq!(buildings[0].id, "valid");
    assert_eq!(meta.skipped_buildings.len(), 1);
    assert_eq!(meta.skipped_buildings[0]["id"], "building1");
}

#[test]
fn crs_is_read_from_both_reference_system_forms() {
    for (name, epsg) in [
        ("urn:ogc:def:crs:EPSG::28992", Some(28992)),
        ("https://www.opengis.net/def/crs/EPSG/0/7415", Some(7415)),
        ("EPSG:4326", Some(4326)),
        ("https://www.opengis.net/def/crs/ESRI/0/102100", None),
        (
            "https://www.opengis.net/def/crs-compound?1=https://www.opengis.net/def/crs/EPSG/0/28992&2=https://www.opengis.net/def/crs/EPSG/0/5709",
            None,
        ),
        ("not a crs", None),
    ] {
        let data = format!(
            r#"{{"type":"CityJSON","metadata":{{"referenceSystem":"{name}"}},"vertices":[],"CityObjects":{{}}}}"#
        );
        let (_, meta) = parse_cityjson(data.as_bytes()).unwrap();
        assert_eq!(meta.crs_epsg, epsg, "{name}");
    }
}
