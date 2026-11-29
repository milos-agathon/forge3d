# CATEGORIA baseline path audit

This table reconstructs the four paths at `6d2a6f5557e3`, the fetched `origin/main`. The feature branch and `origin/main` were zero commits apart at inspection. The working tree already held an uncommitted MapScene prototype, including the original rotated-grid correction. The table was reconstructed after implementation began.

| Rendering path | Representation at the baseline | Level construction and sampling |
| --- | --- | --- |
| MapScene raster overlay | `CategoricalRasterStyle` produces RGBA for `OverlayLayer.from_raster_rgba`. | Thematic GeoTIFF preparation uses nearest-neighbour alignment. The resident RGBA source uses nearest-cell lookup at its single level. |
| Viewer overlay | The overlay stack is flattened to RGBA. | The compositor bilinearly samples each visible layer. It uploads the flattened image as a single-level texture. |
| Streamed texture store | `MemoryPageStore` builds pages from RGBA8 data. | Each level is derived from the previous level by reducing colour channels. The optional masked-colour mode excludes transparent samples. |
| Traced albedo | The hybrid heightfield receives an RGBA albedo texture. | One level is uploaded. The caller chooses nearest or bilinear lookup. |

At the time of the audit, the prototype's MapScene path added an opt-in integer ID pyramid, palette lookup, and class-ID export. The same-CRS rotated reproduction passed with zero wrong IDs among 4,096 pixels. The equivalent metre-to-kilometre fixture produced 1,024 wrong IDs among 4,096 pixels. Priority classes and the three other routes remained open at that point.

The saved Swiss unlit flyover baseline records 13,262 state changes over 405,504 consecutive pixel pairs, including transitions to and from no-class. Its named-class comparison counts 4 baseline changes over 184,065 pairs classified by both methods in both frames. The preliminary area-majority result counts 5,630 and 1,603 respectively. Coverage and named-class motion are measured separately.

The near-nadir replay records 13,719 baseline and 6,587 area-majority state changes over 405,504 pairs. Named-class changes are 598 baseline and 1,268 area-majority over 100,575 jointly valid pairs. The 192×192 replay used the Swiss 768×768 source window at column 10240, row 4928. The 12 poses held a distance of 1690 m, azimuth of −90°, and polar angle of 1° while translating the target east by two metres per frame.

The [ordered flyover record](../../tests/fixtures/categoria/ordered_flyover_evidence.json)
uses the original cameras and measures both motion checks with categorical
history enabled. It records frame-stack hashes, palette and ID agreement,
far-view class shares, and the byte-identical continuous PNG for each track.
The independent far view uses the one-shot footprint sampler.

- [Roadmap spec](../prompts/fable5-moonshots/80-categoria.md)
- [Viewer compositor](../../src/viewer/terrain/overlay/stack/composite.rs)
- [Streamed store](../../src/terrain/vt/store.rs)
- [Traced heightfield](../../src/path_tracing/hybrid_compute/terrain_heightfield.rs)
- [MapScene thematic path](../../python/forge3d/map_scene.py)
