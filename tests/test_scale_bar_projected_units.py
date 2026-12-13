import pytest
from forge3d.scale_bar import ScaleBar, ScaleBarConfig
from forge3d.map_plate import BBox

def test_projected_metres_and_geographic_degrees():
    assert ScaleBar.compute_meters_per_pixel(BBox(0,0,1000,1000,crs="EPSG:3857"),1000,geodesic=False) == 1
    assert ScaleBar.compute_meters_per_pixel(BBox(0,-1,1,1),1000,geodesic=False) == pytest.approx(111.32)


def test_projected_metres_are_never_treated_as_degrees(monkeypatch):
    import pyproj

    # One kilometre along the equator in Web Mercator. Forge3D ships a
    # geodesic solver even when the optional Python one isn't available.
    monkeypatch.delattr(pyproj, "Geod")
    bounds = BBox(0, -500, 1000, 500, crs="EPSG:3857")
    assert ScaleBar.compute_meters_per_pixel(bounds, 1000) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("mpp", [0.06, 0.3, 1.0, 10.0, 100.0])
def test_rendered_scale_label_preserves_short_distances(mpp):
    import numpy as np
    bar = ScaleBar(mpp, ScaleBarConfig())
    image, label, _ = bar.render_geometry()
    border = np.flatnonzero(np.all(image[bar.config.padding, :, :3] == 0, axis=1))
    number, unit = label.split()
    metres = float(number) * {"m": 1, "km": 1000}[unit]
    assert metres > 0
    assert abs(metres - (border[-1] - border[0] + 1) * mpp) <= mpp


@pytest.mark.parametrize("mpp, units", [(17.41716380491, "km"), (0.0004, "km"), (12500, "m")])
def test_scale_chooses_the_nearest_pixel_at_any_zoom(mpp, units):
    import numpy as np

    bar = ScaleBar(mpp, ScaleBarConfig(units=units, width_px=250, padding=12))
    image, label, _ = bar.render_geometry()
    border = np.flatnonzero(np.all(image[bar.config.padding, :, :3] == 0, axis=1))
    number, unit = label.split()
    metres = float(number) * {"m": 1, "km": 1000}[unit]
    span = border[-1] - border[0] + 1
    assert 90 <= span <= 226
    assert abs(metres - span * mpp) <= 0.5 * mpp


@pytest.mark.parametrize("mpp", [0, -1, float("inf"), float("nan")])
def test_scale_requires_a_finite_positive_resolution(mpp):
    with pytest.raises(ValueError, match="meters_per_pixel"):
        ScaleBar(mpp).render_geometry()


def test_scale_is_stable_on_both_sides_of_a_decimal_boundary():
    import math

    for limit in (math.nextafter(1000, 0), 1000, math.nextafter(1000, 2000)):
        bar = ScaleBar(limit / 128, ScaleBarConfig(width_px=144, units="m"))
        image, label, _ = bar.render_geometry()
        assert label == "1000 m"
        assert image.shape[1] == 144
