# Afghanistan Rainfall Choropleth

```bash
python examples/afghanistan_rainfall_map.py --output artifacts/afghanistan_rainfall.png
```

The example creates a PNG using the 34 province polygons from the public-domain
geoBoundaries gbOpen Afghanistan ADM1 dataset (2007). The province boundaries
are authentic; the rainfall values are illustrative and synthetic. They must
not be presented as observed annual precipitation. Replace `RAIN_FALL_MM` with
an audited climate series before publishing the map as a measured product.

The rendered map uses EPSG:32642 (WGS 84 / UTM zone 42N), equal-interval
classification with five classes, and a blue sequential palette. Province
extrusions and terrain-inspired relief shading give the choropleth a 3D
presentation while preserving the 34 province boundaries. The title and
province labels use restrained hierarchy and halos for readability. The legend
shows the resulting rainfall ranges in millimetres.

Boundary provenance:

- Source: Wikimedia / geoBoundaries gbOpen
- Boundary type: ADM1 (Wilayat)
- Boundary year represented: 2007
- License: Public Domain

For a real workflow, use the public `forge3d.rainfall.aggregate_rainfall()`
and `classify_rainfall()` helpers to aggregate multiple monthly or station
records before assigning colors to province features.
