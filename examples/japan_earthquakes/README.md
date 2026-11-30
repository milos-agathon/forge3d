# Earthquakes beneath Japan

Explore the catalog in a native, orbitable 3D scene. The linked 2D view and print plate use the same registered catalog inputs.

## Native 3D viewer

The viewer opens beneath the Pacific arc. Amber earthquake symbols turn orange and then violet with depth. Press **4** to open the 120 km section across northern Honshu or **6** to fly into the cloud beneath the Tōhoku mainshock. The north-up locator keeps the swath and selected epicentre in view as the camera turns.

The native Rust/winit application places every event at its registered WGS84 azimuthal-equidistant easting and northing and its catalog depth. All three axes use kilometres at 1× scale. Natural Earth registers the coastline at sea level. The bundled edition adds Mapzen elevation and bathymetry from 63 Terrarium tiles, projected to the same grid at 1.5 km per pixel. The GPU displaces the terrain, lights its slopes and traces offshore half-kilometre depth contours. Earthquake depths retain their catalog datum. The modeled Pacific plate descends beneath this surface with contours every 25 km and open cells where the grid lacks data. [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) · [Mapzen data credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)

```powershell
$env:CARGO_TARGET_DIR = Join-Path $PWD 'artifacts/japan-earthquakes/native-target'
$env:WGPU_BACKEND = 'vulkan'
python examples/japan_earthquakes/relief.py artifacts/japan-earthquakes
python examples/japan_earthquakes/native_data.py artifacts/japan-earthquakes/demo artifacts/japan-earthquakes/native-scene.json --relief
cargo run --offline --no-default-features --example japan_earthquakes_3d -- artifacts/japan-earthquakes/native-scene.json
```

Extract the Windows bundle and open `launch.cmd`. Press **P** to open the current 3D section in the bundled print editor. The editor accepts a map drag and exact depth limits and offers **Export PNG** and **Open in 3D**. The handoff carries both endpoints, full width, both depth limits and the selected ID. Each application checks the catalog fingerprint and the complete membership hash. Opening print from the full arc first opens the finite section. If the event is clipped, include it in the section before printing. The Windows package includes the Python runtime and uses the physical GPU offline.

Mapzen terrain credits include global SRTM and GMTED2010 data from the U.S. Geological Survey and ETOPO1 from NOAA National Centers for Environmental Information. This edition resamples the tiles to local kilometre coordinates. Independent probes near Fuji, Hokkaido, the Japan Trench and the Sea of Japan compare the registered image against the original tile samples.

| Control | Action |
| --- | --- |
| Left drag / wheel | Orbit / dolly |
| W, A, S, D / Space, Shift | Fly / rise or descend |
| 1, 2, 3 | Look from above, beside or beneath |
| 4, 5, 6 | Open the cutaway, see the whole arc, or dive beneath the mainshock |
| Left click / F | Pick the frontmost visible earthquake / focus the selection |
| Arrows / J, L | Move / rotate the vertical swath |
| [ and ] / − and = | Change width / length |
| V / C / B | Toggle swath clipping / land cutaway / slab |
| R / H / Esc | Reset view / show controls / exit |
| P | Open the section in the print editor |

The surface outline marks the swath and the ruler marks depth at its western end. In view 4 the ground in front of the section opens so the descending band is visible. Views 1–3 cut the surface within the swath. Intact land blocks picks through the surface. The selected earthquake keeps its catalog ID and world position when clipped. A segmented ring identifies it, an ivory line measures its vertical offset and a rose line follows the modeled phase to the station. The inspector shows catalog depth, slab depth, signed difference, both arrival times and observed minus predicted. The terminal gives full timestamps and coordinates. The ray uses the station and event coordinates and the modeled spherical ray depths. The receiver is at the zero-depth datum used by the velocity calculation.

### Reproduce the evidence

```powershell
cargo run --offline --no-default-features --example japan_earthquakes_3d -- artifacts/japan-earthquakes/native-scene.json --evidence artifacts/japan-earthquakes/3d-evidence
python examples/japan_earthquakes/native_verify.py artifacts/japan-earthquakes/demo artifacts/japan-earthquakes/native-scene.json artifacts/japan-earthquakes/3d-evidence artifacts/japan-earthquakes --atlas-band --atlas-catalog artifacts/japan-earthquakes/jma-atlas.csv
```

The GPU receipt records the command, adapter, input hash, camera poses, swath settings, selected world coordinates and visible pick counts. Native verification covers the three camera perspectives, a rotated and narrowed swath, a real catalog event occluded by land and a translation that clips and restores the selection. The independent check uses GeoPandas/GEOS for membership and positions, the raw KML meridian edges and SciPy for the Hirose grid (NetCDF4 for earlier Slab2 editions) and spherical Snell-law integration of the Australian National University's ak135 table for P arrival predictions. It reads observed picks separately from the USGS QuakeML products. The ak135 source file is saved as `ak135-anu.html` alongside the original Slab2 archive and ray specification. [Published ak135 velocity table](https://rses.anu.edu.au/seismology/ak135/ak135t.html)

The exploration catalog has 10,479 ComCat earthquakes and two held-out station picks. The separate atlas regression uses the original Japan film's 3,814 in-scope JMA records from 1919–2024. `atlas_reference.py` recovers them from the fingerprinted film and bulletin tables, retaining the film's IDs and restoring the original depth column before any rendering substitutions. The package includes the resulting CSV and its provenance. Applying the half-open latitude interval without any depth limits returns 231 events, with Tōhoku at 23.74 km and `jma_3598` at 489.2 km.

### GPU interfaces

| Draw | Vertex data | Bindings |
| --- | --- | --- |
| Regional relief, land and slab | 16-byte world XYZ and material ID | Group 0 binding 0 frame, binding 1 R16Float elevation, binding 2 linear sampler |
| Measured lines | Two 16-byte world vertices per instance, expanded in screen space | Same scene layout |
| Earthquakes | 32-byte instance with centre, radius, color and pick ID | Same frame uniform |
| Background | Full-screen triangle | Same frame uniform |
| Labels and locator | 32-byte position, UV and color | Separate overlay pass with R8 glyph atlas and filtering sampler |

The 144-byte uniform packs the column-major view-projection matrix and five 16-byte fields for the swath, extents and viewport, eye and relief extent, depth range, and flags. The scene pass writes sRGB color, `R32Uint` catalog IDs and `Depth32Float` depth. Land and slab write depth and ID zero. Earthquake symbols write their depth and stable ID at visible fragments. Their screen size tapers when flying close to a cluster. Guide lines read depth and precede the event draw. The overlay composites text and hides pick IDs under its visible controls. The window and evidence use the same pipelines. Labels use the bundled Noto Sans subset and a local serif face when available. The Windows renders use Georgia.


## Linked 2D view and print plate

With Forge3D 1.53, NumPy, Pillow, pyproj and Python's Tk support installed, run from the Forge3D worktree:

```powershell
$env:WGPU_BACKEND = 'vulkan'
python examples/japan_earthquakes/japan.py view --data artifacts/japan-earthquakes/demo
python examples/japan_earthquakes/japan.py render artifacts/japan-earthquakes/japan-earthquakes.png --data artifacts/japan-earthquakes/demo
```

From the extracted Windows bundle, run `JapanPrint\JapanPrint.exe view` to draw a section or press **P** in the 3D viewer to print the section already on screen. Run `python Atlas\atlas_reference.py Atlas\jma-atlas.csv` to reproduce the latitude-band check with standard Python.

Drag from A to B on the map. Enter the full corridor width and both depth limits, then press **Apply**. Use **Japan overview** to reach the southern islands and **All depths** to open the depth filter. Click a point in either panel or choose its exact **Catalog ID**. Clicking again at the same position in the same panel cycles through nearby points. The selection shows the origin time, reported depth, modeled Pacific slab depth at the event's own longitude and latitude, and the signed event-minus-slab difference. **Export PNG** uses the current corridor, filters, selection and map extent.

## Distances and depth

The map uses WGS84 azimuthal equidistant coordinates in kilometres, centred at 138°E, 38.5°N. The swath has flat ends and extends half the full width to each side. Along-section distance is the distance from A to the perpendicular foot in that projection. The section uses the same pixel scale on both axes. Both depth bounds are inclusive. Missing depths are dropped before spatial selection and counted across the input catalog.

The Hirose edition uses the Pacific plate compilation attributed to Kita et al. (2010), Nakajima and Hasegawa (2006), and Nakajima et al. (2009). The green line samples the surface along the centreline. The square marks the modeled depth at the earthquake's own epicentre. Gaps indicate unavailable coverage. [Hirose Pacific plate compilation and regional citations](https://www.mri-jma.go.jp/Dep/sei/fhirose/plate/en.PlateData.html)

Japan’s plate geometry database exports `PAC_Hirose_3D_plt.kml`. We requested a display offset of zero and a vertical scale of one. The plate faces encode absolute KML altitudes in metres. Both the KML vertical coordinate and USGS QuakeML origin depth use the WGS84 EGM96 geoid. We reverse the sign of altitude and divide by 1,000 to obtain positive-down depth in kilometres. [Japan plate geometry database](https://www.kozo.jishin.go.jp/) · [OGC KML coordinate reference, §6](https://docs.ogc.org/is/07-147r2/07-147r2.pdf) · [QuakeML origin depth](https://quake.ethz.ch/quakeml/docs/REC?action=AttachFile&do=get&target=QuakeML-BED-20130214b.pdf) · [USGS depth reference](https://www.usgs.gov/faqs/what-reference-datum-used-earthquake-depths)

The edition samples the database surface on Hirose’s original 0.2° nodes inside the existing Japan map footprint and the depth range of the source’s published subsea contours. The app bilinearly interpolates those nodes. For `usp000k0x0` at 39.181°N, 140.795°E, the app gives 29.200 km catalog depth, 98.653 km slab depth and **−69.453 km event minus slab**. The negative sign places the event above the modeled plate. Sampling the database’s 250 m mesh directly gives 98.666 km. The difference reflects interpolation resolution. The decimals allow reproduction of the calculation. Neither the hypocentre nor the physical plate boundary is located to metre accuracy. [Selected USGS origin](https://earthquake.usgs.gov/fdsnws/event/1/query?format=quakeml&eventid=usp000k0x0) · [Database sampling documentation](https://www.kozo.jishin.go.jp/readme.pdf)

Earlier Slab2 editions show a nominal difference because the source grid’s vertical datum is unspecified. Their numerical offsets belong to a different modeled surface.

## Inputs

- The demonstration uses a November 29, 2026 ComCat snapshot for 2011–2025, 28–48°N, 125–150°E and M4.5+. The raw query and hashes are in the render receipt. The two featured catalog records have held-out P observations. The viewer labels unavailable picks on other records. [USGS ComCat](https://earthquake.usgs.gov/earthquakes/search/)
- The Hirose edition retains the mapped footprint of the March 2018 Slab2 grid and gets all slab heights from the Japanese database. The map uses Natural Earth 1:50m land from v5.1.2. [Slab2 release](https://doi.org/10.5066/F7PV6JNV) · [Natural Earth source](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2/geojson)
- The ray uses the first arrival of phase P from ObsPy TauP 1.5.0 and the ak135 one-dimensional spherical velocity model. It uses the catalog origin and great-circle epicentral angle, with a receiver at model depth zero. Station elevation is recorded in the inputs and is omitted from the prediction. USGS phase-data marks both observations with `timeWeight=0` for the published origin. [ak135 model](https://rses.anu.edu.au/seismology/ak135/intro.html) · [ObsPy TauP](https://docs.obspy.org/packages/obspy.taup.html) · [Off-slab event pick](https://earthquake.usgs.gov/product/phase-data/us6000k1bu/us/1685829976040/quakeml.xml)

`prepare.py` accepts catalog CSV columns `id,longitude,latitude,time,depth,mag` with a timezone on origin time. Magnitude is optional. It accepts the released Slab2 archive and Natural Earth GeoJSON. The optional ray specification identifies a catalog event, its QuakeML origin and pick IDs, and the EarthScope station record. ObsPy is used only in this preparation step. For the demo rebuild, use the source files and `ray-spec.json` retained beside the prepared folder.

To build the Hirose edition, copy the prepared demo directory to a new data directory. Supply the original Hirose archive, the existing Slab2 grid for its coverage mask, and a directory for the database exports. The command updates the copy's slab grid and provenance. Run `native_data.py` against that same copy before bundling. Retain the exports and `plate_data.tar.gz` together under `hirose-source` for independent verification.

```powershell
python examples/japan_earthquakes/hirose.py plate_data.tar.gz artifacts/japan-earthquakes/demo/slab.npz artifacts/japan-earthquakes/hirose-source/exports artifacts/japan-earthquakes/hirose-edition/demo
```

## Verify

```powershell
python examples/japan_earthquakes/verify.py artifacts/japan-earthquakes/demo --desktop
python examples/japan_earthquakes/atlas_reference.py artifacts/japan-earthquakes/jma-atlas.csv --recover-from D:/forge3d/examples/.cache/japan_quakes
python examples/japan_earthquakes/verify.py artifacts/japan-earthquakes/demo --atlas-band --atlas-catalog artifacts/japan-earthquakes/jma-atlas.csv
```

Verification uses GeoPandas and GEOS to independently query the corridor and measure distance along it. The atlas regression queries the separate JMA CSV with SQLite. The ComCat demo has its own band of 960 events, a 29 km Tōhoku origin and a 458.55 km maximum. ComCat and JMA origin solutions remain separately identified.

The PNG receipt gives the command, catalog and model versions, input and PNG hashes, physical GPU and backend, selection and section controls. The printed vectors are drawn on the GPU. Pillow composes those layers with land, axes and text.

### Rebuild the offline Windows package

In a Windows build environment containing the print requirements above and PyInstaller, use the prepared inputs and native build directory from the preceding commands.

```powershell
python -m PyInstaller --onedir --name JapanPrint --distpath artifacts/japan-earthquakes/release-print --workpath artifacts/japan-earthquakes/portable-work --specpath artifacts/japan-earthquakes --hidden-import numpy.core.multiarray --copy-metadata forge3d --collect-data pyproj examples/japan_earthquakes/japan.py
python examples/japan_earthquakes/bundle_windows.py artifacts/japan-earthquakes artifacts/japan-earthquakes/native-target/debug/examples/japan_earthquakes_3d.exe artifacts/japan-earthquakes/release-print/JapanPrint Beneath-Japan-linked-Windows.zip
```
