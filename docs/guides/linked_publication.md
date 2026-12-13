# Linked map publications

Use `PublicationRecipe` when a reader needs to look up a value by colour.
Choose one source grid, a set of thresholds and a colour for each class.
The main map, locator, insets and legend all use that classification. For
a titled screenshot, use the [map plate tutorial](../tutorials/gis-track/03-build-a-map-plate.md).

## Make a page

Use a matching Forge3D package and native extension, MapPlate Pro access,
Pillow and pyproj. This example illustrates the API. Substitute the file,
source description and exact cell-edge extents for your data. The
[CBS example](#real-cbs-demonstration) prepares a real set.

```python
from forge3d import PublicationSource, PublicationExtent, PublicationRecipe, BBox

source = PublicationSource(
    "population-2024-utm31.tif", "CBS population grid", "2024",
    "2024 v2 / corrected archive", "https://geodata.cbs.nl/files/Vierkant_statistiek/2024/",
    "People / source 100 m cell", "No published count (absent or suppressed)",
)
recipe = PublicationRecipe(
    source=source,
    breaks=[50, 150, 300, 600],
    palette=[(255,243,204,255), (249,200,118,255), (234,139,76,255),
             (193,71,61,255), (115,31,58,255)],
    locator_bounds=BBox(580000, 5730000, 650000, 5820000, "EPSG:32631"),
)
pages = [PublicationExtent("city", "City", BBox(600000, 5750000, 616000, 5766000, "EPSG:32631"))]
receipts = recipe.render_series(pages, "publication", cache="native-publication-cache")
```

With the default `right=False`, exactly 50 goes into the second class,
labelled **50 to <150**. With `right=True`, 50 goes into **Up to 50**.
The classifier returns the intervals that supply the labels. Zero is a
value. File nodata, masked cells and non-finite samples share a separate
key, even if a particular crop has none.

### What the checks prove

A map with two colours swapped still contains both colours. Forge3D checks
each map pixel against the **cell under that pixel**, before adding text,
scale bars or locator outlines. This also applies to cached frames, insets
and the locator. `main_render.max_legend_deviation_levels` in the page JSON
is the largest remaining channel difference. An error above one 8-bit level
stops that page and reports the pixel. All keys must be opaque and differ by
more than one level in at least one channel.

The check uses the unlit colour buffer from `MapScene.render`. Lighting can
change a class colour. If the buffer is missing, the render fails. Each
pixel centre selects a source cell, including the native sampling step
for small views. At a shared edge, rounding can put the sample on either
side. On a mismatch the check tries offsets of one float32 epsilon in
normalised plan coordinates, or 1/256 of a screen pixel in a flat perspective.
This verifies how the renderer placed the classified grid. The author still
has to verify the source values, units, dates and registration.

### Input and geography

Use one band in a self-contained, north-up GeoTIFF with a projected coordinate
system in metres. Decode any non-identity band scale and offset first. External
`.aux.xml` metadata is unsupported. If present, the `observation_year` tag
must match the source declaration. To change year, supply the new file and
its provenance.

All bounds must fit the file and follow cell edges. The alignment allowance
is four float64 steps at the largest coordinate, expressed in cells. Page
and subject IDs use letters A–Z in either case, digits, underscores and hyphens, and must
be unique ignoring case.

| View | What it shows | Where scale applies |
| --- | --- | --- |
| `screen` (default) | North-up crop, grid north | WGS84 ground distance along the horizontal centre line. The native coordinate transform must support the grid. |
| `flat-perspective` | An explicit camera over a flat, square ground extent. The locator follows the four projected corners. | Distance varies with depth. No bar is drawn, so a geographic scale transform is unnecessary. |

A perspective page needs a `PublicationExtent.camera` and full terrain
coverage. If a corner misses the ground, the page fails. This route excludes
non-flat terrain, offline sampling, clipmaps and effects. Use
[statistical relief](value_faithful_raster.md) when height encodes a value.

Pages default to 1600 × 1200 pixels. The plate fits the geographic aspect
ratio and rejects resampling. The scale bar sits 20 pixels inside the actual
map rectangle, at bottom left. The label must agree with the drawn distance
within one output pixel. The receipt includes the bar rectangle, span,
label and metres per pixel. Text must fit. Use characters supported by the
bundled font, for example `people/km2`. Unsupported text raises
`TextShapingError`.

## Reuse a layout

A `PublicationLayout(config, insets)` can serve multiple recipes.
`PublicationInset(inset_id, title, bounds, rect)` adds a native view with
its own receipt and no separate scale. Reserve room in the left margin.
`rect` uses absolute pixel edges. Overlapping the main map, sidebar, title,
caption or another inset fails before rendering.

| Method | What changes across pages |
| --- | --- |
| `render_series(pages, directory)` | One source, different extents or explicit cameras. |
| `render_subjects(subjects, pages, directory)` | A `PublicationSubject` supplies each source, title, breaks and palette. Each subject gets a directory. |
| `render_bookends(first, last, directory, layout=layout)` | Two standalone pages named `title.png` and `end.png`. |
| `render_flyover(frames, directory, layout=layout, base_seed=seed)` | A sequence of cameras over one fixed extent, with copies of the actual first and last pages as bookends. |
| `render_times(track, presentation_times, pages, directory)` | Observations selected at declared times. Layout and classification stay fixed. |

### Flyovers

Pass explicit cameras and unique frame IDs in order. The recipe reads
the raster and classifies it once for the sequence. CHRONOS renders the
native frames. Each composed page records its frame, scene and camera
identities. Keep the original data and scene for
[replay](output_and_integration.md#snapshots-and-frame-sequences).

Use a new or empty directory. The completion manifest
`publication-flyover.json` is installed last. This produces PNGs. For camera
interpolation see `examples/c06_flyover_publication.py`, which takes a
rendered oblique receipt, frame count, duration, final azimuth and seed.
`examples/c06_qgis_publication.py --sequence` uses the manifest to draw the
same cameras in independent QGIS layouts.

### Time series

Each [observation](observation_time.md) supplies a
`PublicationSource(...).description()` under `source`. The declared year must
match the observation's local year. Held pages show age in days. Missing
observations get a notice page without a map or source. Each receipt records
the displayed selection. `selection-table.json` records the successful run,
including policy and directories. Use a fresh directory for a shorter series
to avoid mixing old and new pages.

Run `python examples/c06_time_publication.py PREPARED_C06_DIRECTORY OUTPUT`
with the prepared 2023 and 2024 CBS files. The example verifies their hashes
and uses the [CBS 1 January reference date](https://www.cbs.nl/nl-nl/longread/diversen/2025/statistische-gegevens-per-vierkant-en-postcode-2022-2023-2024/4-beschrijving-cijfers)
(checked 1 November 2026). Midnight Netherlands time and annual validity
are example choices. They imply neither archive release time nor freshness.

## Inspect the result

Each page pairs a PNG with a JSON receipt. Check `source` for the file hash,
grid and provenance, `classification` and `legend` for thresholds and keys,
`map_rect` and `footprint` for placement, and `scale` for the measurement
or its omission. `dependencies` explains what changed. A new crop can
change the map and locator while leaving the legend identical.

Each call rereads the source. Keep it unchanged during the run. With
`cache=`, MapScene verifies the frame hash and keys by the full scene,
including the raster and lighting. Without it, maps render fresh. A prior
page file never acts as a cache hit. Native errors propagate as
`MapSceneNativeUnavailable`. Files are staged before replacement. If a
later page fails, earlier pages can remain. Check receipts before using
a partially finished series.

### Output support by route

All three routes flatten the page, including its text. They provide no
embedded geographic registration, editable text, PDF, SVG or print colour
profile. The DPI setting alone cannot establish physical print size.

| Route | Output |
| --- | --- |
| Publication recipes | Display sRGB RGBA8 PNG at configured dimensions. Maps render at their displayed size. |
| `MapPlate.export_png` | Caller-supplied RGBA8 images can be resized to fit. |
| `MapPlate.export_jpeg` | Lossy RGB8 with alpha discarded. |

`publication_output_support()` describes these formats. Product entitlement
checks still apply.

### Simple MapScene furniture

For manual legends, give `entries` a label and RGBA8 `rgba` per entry or
use `items` with `label` and `color`. Plain strings stay text-only. Check
that your keys describe the image you supplied.

Automatic horizontal scale requires a screen view and registered bounds in
a declared coordinate system. The centre must lie within the published area
of use if defined. The check cannot detect every mislabelled grid. For
example, small degree values can also be plausible metres near the origin.
`geodesic=False` measures projected distance in the grid's linear units.
A manual `meters_per_pixel` is your measurement. Perspective views also
require a visible `qualification` saying where that value applies.

## Real CBS demonstration

With Forge3D, rasterio, pyogrio and the example dependencies installed,
pass the two archives and an output path.

```powershell
python examples/c06_population_publication.py path/to/publication `
  --cbs-2024 path/to/2026-cbs_vk100_2024_v2.zip `
  --cbs-2023 path/to/2026-cbs_vk100_2023_vol.zip
```

Without archive arguments the example downloads those exact names from the
official CBS year directories. It retains archive/member hashes, original RD
subsets, prepared UTM rasters, provenance and every page receipt. It independently
changes breaks, Amsterdam's extent, and observation year; it also repeats
unchanged inputs. It asserts which dependency IDs change and which stay equal,
that unchanged inputs hit the cache and give byte-identical pages, and that each
revision misses. Rotterdam remains unchanged in the
extent-only revision. Independently of the recipe, it checks each sampled
cell's colour against a NumPy classification of the GeoTIFF and checks the
scale bar's placement and ground distance. Its locator-coordinate assertion
reuses the recipe's affine formula and is a consistency check, not an
independent test of the drawn outline.

Sources accessed 29 October 2026:

- [CBS 2024 corrected v2 archive directory](https://geodata.cbs.nl/files/Vierkant_statistiek/2024/).
- [CBS 2023 complete archive directory](https://geodata.cbs.nl/files/Vierkant_statistiek/2023/).
- [CBS technical grid definition](https://www.cbs.nl/nl-nl/longread/diversen/2025/statistische-gegevens-per-vierkant-en-postcode-2022-2023-2024/2-technische-gegevens).

The source field is `aantal_inwoners`, placed by `crs28992res100m` cell IDs
and checked against the independent polygon bounds. CBS publishes a 100 m cell
only with at least 5 inhabitants or 5 dwellings, and codes `-99997` as
"0 t/m 4 / geheim / niet aanwezig", to be read as identical to unpublished
cells ([CBS figure description](https://www.cbs.nl/nl-nl/longread/diversen/2025/statistische-gegevens-per-vierkant-en-postcode-2022-2023-2024/4-beschrijving-cijfers)).
The example therefore keeps published rounded counts and combines absent cells
and `-99997` into one key labelled **"0-4 people or not published (CBS)"**. It
never shows them as a published count, and records the original negative codes
separately in provenance.

RD New is not supported by the native CRS helper. Preparation explicitly
transforms the data to UTM 31N (`EPSG:32631`), using 100 m destination cells and
nearest-neighbour sampling. Values still mean people per **original CBS cell**;
they are not destination-cell totals, an aggregation or a complete city total.
The two grids are rotated about 1.89° relative to each other (PROJ meridian
convergence: UTM 31N +1.50°, RD −0.39° at Amsterdam). Nearest-neighbour
sampling therefore never samples 67 (2024) / 68 (2023) valid source cells inside
the UTM envelope (4,070 / 4,060 people), and samples 59 cells twice. The UTM grid is the
envelope of RD bounds `(84000, 425000, 136000, 497000)`. To keep every grid
cell backed by loaded CBS data, preparation reads the RD window covering that
whole envelope (densified edges plus one cell): `(81500, 423100, 138600, 498900)`.
It fails if any destination cell samples outside it. File nodata therefore never
means "outside the loaded subset".

Rasterio's regular reproject path approximates transforms at 0.125 source
pixels; the independent calculation found 777 changed cell assignments in the
initial attempt. The example uses `WarpedVRT` with a tolerance derived from the
float64 coordinate spacing at the largest original RD coordinate, divided by
the 100 m source pixel: `5.820766091346741e-13` source pixels. Exact zero fails
in this installed GDAL path. Both editions must agree exactly with an independent
pyproj inverse transformation of every destination cell centre. This does not
claim sub-cell source accuracy. See [Rasterio VRT tolerance documentation](https://rasterio.readthedocs.io/en/stable/api/rasterio.vrt.html)
and the [Rasterio 1.4.3 implementation](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/_warp.pyx).

## Remaining C06 scope

The broader C06 capability remains partial. Linked insets, subject/extent/time
series, flat-terrain oblique locators and matching title/end PNGs are implemented.
Time selection remains the limited C04 dependency, not full temporal authoring.
The flyover route binds title/end PNGs to executed CHRONOS endpoints; its
qualification requires retained sequence evidence and inspection of every new
output at final size, including all page edges. A fresh assessment after the
follow-up merge remains required.
Arbitrary terrain oblique views, arbitrary scene layers, comparative human effort
and competitive superiority remain unqualified. Unreal handoff and video encoding
are outside the C06 acceptance boundary.
Local evidence is not merged-main, hosted, cross-backend or cross-machine
qualification. Production licensing and the full merged-main gates must be
observed before closing the ticket.
