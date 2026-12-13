# Build a map plate

Choose what the reader needs to see. For a titled view of the terrain, save
the current camera view. For a map that people can measure or read values
from, start with the source grid.

## Save the view

At the terminal prompt of `examples/terrain_viewer_interactive.py`, use one
of these commands. Choose an existing output directory.

```text
snap "terrain view.png" 1600x1200
map_plate "terrain page.png" title="Western slopes" width=1600 height=1200
```

`snap` saves the image. `map_plate` places the view below a title on a
1600 × 1200 page and requires [MapPlate Pro access](https://github.com/milos-agathon/forge3d#license).
In Python, pass `bbox=None` to `plate.set_map_region(image, bbox=None)` for a
snapshot with unknown ground coordinates.

A shaded slope can look darker than the valley below it. A distant kilometre
covers fewer pixels than a nearby one. The viewer omits the legend, scale
and north arrow and tells you what it left out.

## Show values and distance

Use a [linked publication](../../guides/linked_publication.md) for a classified
GeoTIFF. One set of breaks determines the map and its legend. A north-up page
can include a measured horizontal scale. A tilted page can show its footprint
on a locator. For a surface whose height represents the data, see
[value-faithful relief](../../guides/value_faithful_raster.md).

Next chapter · [3D buildings](04-3d-buildings.md)
