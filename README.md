<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/logo/hot-steel-dark.gif">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/logo/hot-steel-light.gif">
    <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/logo/hot-steel-light.gif" width="720" alt="Forge3D">
  </picture>
</p>

<p align="center">
  <strong>Path-traced terrain and cartography for Python.</strong><br>
  Rust + WebGPU underneath. Real elevation data in, print-resolution maps out.
</p>

<p align="center">
  <a href="https://pypi.org/project/forge3d/"><img src="https://img.shields.io/pypi/v/forge3d?color=EFA026&style=flat-square" alt="PyPI"></a>
  <a href="https://pypi.org/project/forge3d/"><img src="https://img.shields.io/pypi/pyversions/forge3d?color=D0C8BA&style=flat-square" alt="Python 3.10+"></a>
  <a href="https://github.com/milos-agathon/forge3d/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2F%20MIT-blue?style=flat-square" alt="License"></a>
  <a href="https://milos-agathon.github.io/forge3d/"><img src="https://img.shields.io/badge/docs-online-blue?style=flat-square" alt="Docs"></a>
</p>

<p align="center">
  <a href="https://milosgis.com/forge3d/la-palma/">
    <img src="https://milosgis.com/forge3d/la-palma/poster.webp" alt="Lava flows across the western slopes of La Palma towards the Atlantic" width="860">
  </a>
</p>

<p align="center">
  <strong>La Palma · 85 days of lava</strong><br>
  Follow the 2021 eruption from the vent to the sea on pre-eruption aerial imagery.<br>
  <a href="https://milosgis.com/forge3d/la-palma/"><strong>Play the interactive map ↗</strong></a> · forge3d-web · WebGPU<br>
  <sub>Terrain and imagery from IGN and GRAFCAN · Lava outlines from Cabildo de La Palma, IGME and Copernicus EMSR546</sub>
</p>

---

<a id="install"></a>
<a id="sixty-seconds-to-a-render"></a>

## Render Mount Rainier

Install Forge3D with the downloader for the sample elevation data.

```bash
pip install "forge3d[datasets]"
```

```python
import forge3d as f3d

dem_path = f3d.fetch_dem("rainier")

with f3d.open_viewer_async(
    terrain_path=dem_path,
    width=1440, height=900,
) as viewer:
    viewer.set_z_scale(1.5)
    viewer.set_orbit_camera(
        phi_deg=28, theta_deg=55,
        radius=48000, fov_deg=42,
    )
    viewer.set_sun(
        azimuth_deg=302,
        elevation_deg=24,
    )
    viewer.snapshot(
        "rainier.png",
        width=1920, height=1080,
    )
```

The viewer opens Mount Rainier and saves a 1920 × 1080 image to `rainier.png`.
For your own GeoTIFF, install `forge3d` and set `dem_path` to your file.

## Population and thematic rasters

You can now turn a population raster into a continuous raised, shaded surface,
give each land-cover class its own colour, or show two variables together with
a **3×3 colour matrix**. For example, height can show population density while
colour shows how it has changed.

`RasterHeightSurfaceStyle`, `CategoricalRasterStyle` and `BivariateRasterStyle`
plug into `MapScene` using prepared arrays or local raster files. Missing cells
stay empty, units and class boundaries remain explicit, and the styles return
legend data with the labels and ranges needed to explain the map. You can save
and reload the styled scene through the existing scene-bundle workflow.

See the [raster styling guide](https://github.com/milos-agathon/forge3d/blob/main/docs/guides/thematic_raster_styles.md)
and the [runnable public-API example](https://github.com/milos-agathon/forge3d/blob/main/examples/mapscene_thematic_rasters.py).

---

## Made with forge3d

### Earth in motion

<p align="center">
  <a href="https://milosgis.com/work/turkiye-earthquakes-1600.mp4">
    <picture>
      <source type="image/avif" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/turkiye-earthquakes.avif">
      <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/turkiye-earthquakes.webp" width="800" alt="Earthquakes light up along fault lines in Türkiye before the map rises into spikes of seismic energy">
    </picture>
  </a>
</p>

<p align="center">
  <strong>Türkiye’s earthquakes, 1976–2026</strong><br>
  Each light marks an earthquake of magnitude 4 or above. The final spikes show where the most energy was released.<br>
  <sub>Energy is grouped into 24 km cells on a logarithmic scale · ISC, USGS, GEM, Marine Regions and AWS Terrain Tiles</sub><br>
  <a href="https://milosgis.com/work/turkiye-earthquakes-1600.mp4">Play original video · 1600 × 900 ↗</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/california-smoke.webp" width="440" alt="Wildfire smoke plumes drift across California during the summer of 2025">
</p>

<p align="center">
  <strong>California’s wildfire smoke</strong><br>
  Wind carries smoke across the terrain through the summer of 2025. HRRR forecast fields drive the movement of the plumes.
</p>

### Statistics in 3D

<p align="center">
  <a href="https://milosgis.com/work/france-ageing.mp4">
    <picture>
      <source type="image/avif" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/france-ageing.avif">
      <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/france-ageing.webp" width="560" alt="Stepped relief shows the changing share of people aged 65 and over across France">
    </picture>
  </a>
</p>

<p align="center">
  <strong>France ages, 1968–2022</strong><br>
  Each step represents 2.5 percentage points in the local share of people aged 65 or older. Blue marks lower shares and brown marks higher ones.<br>
  <sub>Values are interpolated between censuses · INSEE and IGN</sub><br>
  <a href="https://milosgis.com/work/france-ageing.mp4">Play original video · 640 × 800 ↗</a>
</p>

### Transport networks

<p align="center">
  <a href="https://milosgis.com/work/china-expressways-1600.mp4">
    <picture>
      <source type="image/avif" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/china-expressways.avif">
      <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/china-expressways.webp" width="800" alt="New expressways appear in white and turn amber as China’s road network expands">
    </picture>
  </a>
</p>

<p align="center">
  <strong>China’s expressways, 1988–2024</strong><br>
  New road sections appear in white, then turn amber as the network spreads.<br>
  <sub>Routes from Ma and Tang (2024) · The counter interpolates between year-end totals from the National Bureau of Statistics and Ministry of Transport · Terrain from NOAA ETOPO 2022</sub><br>
  <a href="https://milosgis.com/work/china-expressways-1600.mp4">Play original video · 1600 × 900 ↗</a>
</p>

<p align="center">
  <a href="https://youtu.be/oYMQehC517w?t=42">
    <picture>
      <source type="image/avif" srcset="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/swiss-railways.avif">
      <img src="https://raw.githubusercontent.com/milos-agathon/forge3d/main/docs/assets/readme/swiss-railways.webp" width="800" alt="Coloured dots follow scheduled passenger trains across Switzerland during the afternoon and evening rush">
    </picture>
  </a>
</p>

<p align="center">
  <strong>A day on the Swiss railways</strong><br>
  Watch trains converge on Zürich, Basel and Bern as the evening rush begins. The full day covers 16,004 scheduled journeys on 332 lines.<br>
  <a href="https://youtu.be/oYMQehC517w?t=42"><strong>Watch the day unfold in 48 seconds ↗</strong></a><br>
  <sub>6 October 2026 · Modelled positions between stops · <a href="https://opentransportdata.swiss/">opentransportdata.swiss</a> · Railways © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a> (ODbL) · Boundary © swisstopo</sub><br>
  <sub>Lakes from Natural Earth · <a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md">Mapzen Terrain Tiles</a> · Adapted EU-DEM, produced with Copernicus data and information funded by the European Union · GMTED2010 and SRTM from USGS</sub>
</p>

<p align="center">
  <a href="https://milosgis.com/">Explore more films and maps ↗</a>
</p>

---

## What forge3d covers

| | |
|---|---|
| **Terrain** | Interactive viewing via `open_viewer_async()` and `ViewerHandle`; snapshots from GeoTIFF or `numpy` DEMs; clipmaps for large regions |
| **Rendering** | Path tracing, PBR materials, subsurface scattering, water and reflections, cloud and contact shadows, AOV and EXR output |
| **Data** | COG streaming, CRS helpers, LAZ/COPC/EPT point clouds, 3D Tiles, GeoJSON, CityJSON, on-demand sample datasets |
| **Cartography** | Raster and vector overlays, labels with halo and occlusion, graticules, `Legend`, `ScaleBar`, `NorthArrow`, `MapPlate` |
| **Offscreen** | `Scene`, `Session`, `TerrainRenderer` and `TerrainRenderParams` for headless and batch work |
| **Output** | PNG and PNG16, SVG and PDF vector export, scene bundles, notebook widgets |

`MapPlate` composition, vector export and the building import pipelines are Pro
features; set a key with `forge3d.set_license_key(...)` to unlock them.

## Documentation

- [**Quickstart**](https://milos-agathon.github.io/forge3d/start/quickstart.html) — install, first viewer session, first overlay, first notebook widget
- [**Feature Map**](https://milos-agathon.github.io/forge3d/guides/feature_map.html) — repo-wide overview of the supported workflows
- [**Tutorials**](https://milos-agathon.github.io/forge3d/tutorials/index.html) — guided GIS and Python tracks
- [**Gallery**](https://milos-agathon.github.io/forge3d/gallery/index.html) — finished recipes at full resolution
- [**API Reference**](https://milos-agathon.github.io/forge3d/api/api_reference.html) — the full public Python surface

## License

The open-source core is released under Apache-2.0 OR MIT. Pro-gated features
require a commercial license key.
