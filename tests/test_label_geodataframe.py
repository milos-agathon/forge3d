"""Exercise GeoPandas ingestion against the row-wise label protocol."""

from types import SimpleNamespace

import pytest

from forge3d.map_scene import LabelLayer

gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")


def _table():
    n = 67
    return gpd.GeoDataFrame(
        {"name": [f"Label {i}" for i in range(n)], "rank": range(n),
         "value": [i / 10 for i in range(n)], "active": [i % 3 == 0 for i in range(n)]},
        index=[f"row-{i // 2}" for i in range(n - 1, -1, -1)],
        geometry=gpd.points_from_xy(range(n), [i / 5 for i in range(n)]),
        crs="EPSG:4326",
    )[["rank", "geometry", "name", "active", "value"]]


def _row_result(table, **kwargs):
    rows = SimpleNamespace(columns=table.columns, crs=table.crs, iterrows=table.iterrows)
    return LabelLayer.from_geodataframe(rows, **kwargs).to_dict()


@pytest.mark.parametrize("target", [None, "EPSG:3857"])
def test_point_table_preserves_complete_layer(monkeypatch, target):
    table = _table()
    expected = _row_result(table, target_crs=target)
    if hasattr(shapely, "get_coordinates"):
        monkeypatch.setattr(type(table), "iterrows", lambda self: pytest.fail("unexpected row conversion"))
    actual = LabelLayer.from_geodataframe(table, target_crs=target)
    assert actual.to_dict() == expected


@pytest.mark.parametrize("geometry", ["mixed", "z", "empty", "missing"])
def test_other_geometries_keep_row_diagnostics_and_coordinates(geometry):
    from shapely.geometry import LineString, Point

    table = _table()
    table.iloc[0, 1] = {
        "mixed": LineString([(0, 1), (2, 3)]),
        "z": Point(1, 2, 3),
        "empty": Point(),
        "missing": None,
    }[geometry]
    expected = _row_result(table)
    assert LabelLayer.from_geodataframe(table).to_dict() == expected
