import pytest
from forge3d.alignment import transform_geometry

@pytest.mark.parametrize("kind,coordinates,part", [("MultiPoint",[[10,45],[11,46]],"Point"),("MultiLineString",[[[10,45],[11,46]]],"LineString"),("MultiPolygon",[[[[10,45],[11,45],[10,46],[10,45]]]],"Polygon")])
def test_multipart_matches_individual_parts(kind,coordinates,part):
    args=("EPSG:4326","EPSG:3857")
    result=transform_geometry({"type":kind,"coordinates":coordinates},*args)
    assert result["coordinates"] == [transform_geometry({"type":part,"coordinates":c},*args)["coordinates"] for c in coordinates]
    collection=transform_geometry({"type":"GeometryCollection","geometries":[{"type":kind,"coordinates":coordinates}]},*args)
    assert collection["geometries"] == [result]

@pytest.mark.parametrize("target", ["EPSG:4326","EPSG:3857"])
def test_unknown_geometry_rejected(target):
    with pytest.raises(ValueError,match="Unsupported geometry"):
        transform_geometry({"type":"Unknown"},"EPSG:4326",target)


def test_transform_batches_numeric_parts_and_preserves_ordinals(monkeypatch):
    from forge3d import alignment

    calls = []
    transform = alignment.transform_coords

    def observe(xy, *args):
        calls.append(len(xy))
        return transform(xy, *args)

    line = [(10., 45., 3., 1), [11., 46.], [12, 47, -1.5]]
    coords = [line, [], tuple(reversed(line)), [line[0]] * 4097]
    saved = repr(coords)
    args = ("EPSG:4326", "EPSG:3857")
    points = [transform_geometry({"type": "Point", "coordinates": p}, *args)["coordinates"]
              for p in line]
    monkeypatch.setattr(alignment, "transform_coords", observe)
    result = alignment.transform_geometry({"type": "MultiLineString", "coordinates": coords}, *args)
    assert result["coordinates"] == [points, [], points[::-1], [points[0]] * 4097]
    assert calls == [3, 3, 4096, 1]
    assert repr(coords) == saved
    assert result["coordinates"][3][0] is not result["coordinates"][3][1]


def test_transform_preserves_scalar_error_order_and_conversion_hooks():
    seen = []

    class Height:
        def __float__(self):
            seen.append("converted")
            return 120.

    def line(*positions):
        return transform_geometry({"type": "LineString", "coordinates": list(positions)},
                                  "EPSG:4326", "EPSG:3857")

    assert line((10, 45, Height()), (11, 46))["coordinates"][0][2] == 120.
    assert seen == ["converted"]
    for bad in ([1], [2**4096, 3], [3, 4, Height()]):
        with pytest.raises(ValueError, match="invalid_latitude_range"):
            line((0, 92), bad)
    assert seen == ["converted"]
    with pytest.raises(ValueError, match="Invalid geometry position"):
        line((0, 45), [1])
    with pytest.raises(OverflowError):
        line((1, 45, 2**4096), (0, 92))


def test_transform_batches_point_features_and_keeps_each_record(monkeypatch):
    from forge3d import alignment

    calls = []
    transform = alignment.transform_coords

    def observe(xy, *args):
        calls.append(len(xy))
        return transform(xy, *args)

    features = [
        {"id": i, "properties": {"name": str(i)}, "geometry": {
            "type": "Point", "coordinates": [10., 45., i], "source": "test",
        }} for i in range(4097)
    ]
    args = ("EPSG:4326", "EPSG:3857")
    target = transform_geometry(features[0]["geometry"], *args)["coordinates"][:2]
    monkeypatch.setattr(alignment, "transform_coords", observe)
    out = alignment.transform_features(features, *args)
    assert calls == [4096, 1]
    for i, record in enumerate(out):
        assert record["id"] == i and record["properties"] is features[i]["properties"]
        assert record["geometry"] == {"type": "Point", "coordinates": [*target, float(i)], "source": "test"}
        assert features[i]["geometry"]["coordinates"] == [10., 45., i]
    mixed = [features[0], {"geometry": None}, {"geometry": {"type": "LineString", "coordinates": []}}]
    assert alignment.transform_features(mixed, *args) == [out[0], *mixed[1:]]
    with pytest.raises(ValueError, match="Invalid geometry position"):
        alignment.transform_features([features[0], {"geometry": {"type": "Point", "coordinates": []}}], *args)
