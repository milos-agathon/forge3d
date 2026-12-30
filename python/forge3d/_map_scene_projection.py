"""Compile-time MapScene projection using the terrain renderer's native camera."""
from __future__ import annotations
import copy
from collections.abc import Mapping
from functools import cached_property
import math
import numpy as np

from ._checks import reject_if as _reject_if


def flat_ground_footprint_uv(recipe, heightmap=None, params=None):
    """Intersect viewport corner rays with the actual native flat terrain plane.

    A plane's projective transform is recovered from native camera projections,
    then inverted at pixel edges. No orbit-camera formula is duplicated here.
    Only fully covered flat mesh:zup:north views are accepted; sky, clip-plane
    crossings and any corner outside the terrain are errors, never nodata.
    """
    from . import map_scene as ms
    if ms._mapscene_effective_camera_mode(recipe) != "mesh:zup:north":
        raise ValueError("Flat perspective publication requires mesh:zup:north")
    heights = np.asarray(ms._load_native_heightmap(recipe.terrain) if heightmap is None else heightmap)
    if heights.ndim != 2 or min(heights.shape) < 2 or not np.isfinite(heights).all() or not np.all(heights == heights.flat[0]):
        raise ValueError("Flat perspective publication requires actual finite constant terrain heights")
    size = (max(64, recipe.output.width), max(64, recipe.output.height))
    if params is None:
        params = ms._build_mapscene_terrain_params(recipe, heights, size)
    _reject_if(params is None, "Native terrain camera projection is unavailable")
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    samples = params.project_terrain_points([[u, v, float(heights.flat[0]), 0] for u, v in uv])
    if any(p is None for p in samples):
        raise ValueError("Flat perspective ground projection crosses the camera horizon")
    equations, rhs = [], []
    for (u, v), (x, y, _) in zip(uv, samples):
        equations.extend(([u, v, 1, 0, 0, 0, -x*u, -x*v], [0, 0, 0, u, v, 1, -y*u, -y*v]))
        rhs.extend((x, y))
    try:
        homography = np.append(np.linalg.solve(equations, rhs), 1).reshape(3, 3)
        corners = np.array([[0, 0, 1], [size[0], 0, 1], [size[0], size[1], 1], [0, size[1], 1]])
        ground = corners @ np.linalg.inv(homography).T
        _reject_if(np.any(ground[:, 2] == 0), "Perspective corner rays miss the ground at the horizon")
        ground = ground[:, :2] / ground[:, 2:3]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Flat perspective ground intersection is singular") from exc
    if not np.isfinite(ground).all() or np.any(ground < 0) or np.any(ground > 1):
        raise ValueError("Perspective corner rays miss the available terrain; uncovered pixels are unsupported")
    projected = params.project_terrain_points([[u, v, float(heights.flat[0]), 0] for u, v in ground])
    if any(p is None or not 0 <= p[2] <= 1 for p in projected):
        raise ValueError("Perspective corner rays miss the ground within the camera clip planes")
    return ground


class TerrainPixel(tuple):
    """A projected pixel coordinate; bypass the legacy screen-coordinate heuristic."""
    terrain_projected = True


class TerrainProjector:
    projection_authority = 'deterministic'

    def __init__(self, recipe, *, layer_id='terrain', crs=None):
        from . import map_scene as ms
        from ._map_scene_common import _metadata_dict, _same_crs
        _reject_if(recipe.output is None, 'world projection requires an output viewport')
        self.recipe = recipe
        self._three_dimensional = ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe))
        self.layer_id = str(layer_id)
        target_crs = recipe.target_crs or recipe.terrain.crs
        if crs is not None and not _same_crs(crs, target_crs):
            raise ValueError('world overlay CRS must match the compiled terrain CRS')
        self.heightmap = ms._load_native_heightmap(recipe.terrain)
        _reject_if(self.heightmap is None, 'world projection requires a terrain heightmap')
        self.heightmap, self.nodata_height_below = ms._mapscene_nodata_heightmap(self.heightmap)
        self.heightmap = np.asarray(self.heightmap, dtype=np.float32)
        size = (max(64,recipe.output.width),max(64,recipe.output.height))
        # Only the interactive route uses the shared camera and building depth.
        # Preserve the legacy projection/terrain-only proxy with effects off.
        self.shared_frame = bool(ms._mapscene_native_effects(recipe)) or ms._registered_screen_grid(recipe) is not None
        self.params = ms._build_mapscene_terrain_params(recipe,self.heightmap,size)
        if self.params is None or not callable(getattr(self.params, 'project_terrain_points', None)):
            raise ValueError('native terrain camera projection is unavailable; rebuild the bindings')
        self.span = max(1.0, ms._terrain_scene_diagonal(recipe.terrain))
        self.grid = ms._terrain_alignment_grid(recipe.terrain, target_crs=target_crs,
                                              fallback_shape=self.heightmap.shape)
        self.bounds = _metadata_dict(recipe.terrain.metadata).get('bounds')
        # An explicitly registered raster projects between terrain samples.
        self._pixel_area_grid = (
            (self.grid is None or not self.grid["registered_raster"])
            and (material_style(recipe) is not None or any(
                (getattr(layer, 'metadata', None) or {}).get('material_recipe')
                for layer in recipe.layers
            ))
        )
        self._inverse = None
        if self.grid is not None:
            from .alignment import _affine_from_metadata
            self._inverse = ~_affine_from_metadata(self.grid['transform'])

    def _world_uv(self, east, north):
        if self._inverse is not None:
            col, row = self._inverse * (east, north)
            from .raster_registration import corner_to_node_uv

            if self._pixel_area_grid:
                u, v = col / self.heightmap.shape[1], row / self.heightmap.shape[0]
            else:
                u, v = corner_to_node_uv(col, row, self.heightmap.shape[1], self.heightmap.shape[0])
        elif self.bounds is not None:
            west, south, east_edge, north_edge = map(float, self.bounds)
            if not east_edge > west or not north_edge > south:
                raise ValueError('terrain bounds must have positive extent')
            u, v = (east - west) / (east_edge - west), (north_edge - north) / (north_edge - south)
        else:
            u, v = east / self.span + 0.5, 0.5 - north / self.span
        return u, v

    def uv(self, point, *, allow_outside=False):
        if isinstance(point, (str, bytes)) or not hasattr(point, '__len__') or len(point) < 2:
            raise ValueError('world overlay anchors require east and north coordinates')
        u, v = self._world_uv(float(point[0]), float(point[1]))
        if not all(math.isfinite(value) for value in (u, v)):
            raise ValueError('world overlay coordinates must be finite')
        if not allow_outside and (self._three_dimensional or not self._pixel_area_grid) and not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError('world overlay anchor is outside the terrain footprint')
        return u, v

    def _sample_xy(self, uv):
        if self._pixel_area_grid:
            x = np.clip(uv[0] * self.heightmap.shape[1] - .5, 0, self.heightmap.shape[1]-1)
            y = np.clip(uv[1] * self.heightmap.shape[0] - .5, 0, self.heightmap.shape[0]-1)
        else:
            x, y = uv[0] * (self.heightmap.shape[1] - 1), uv[1] * (self.heightmap.shape[0] - 1)
        return x, y

    def height(self, uv):
        x, y = self._sample_xy(uv)
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, self.heightmap.shape[1] - 1), min(y0 + 1, self.heightmap.shape[0] - 1)
        tx, ty = x - x0, y - y0
        if self.nodata_height_below is not None:
            taps = ((self.heightmap[y0, x0], (1-tx)*(1-ty)), (self.heightmap[y0, x1], tx*(1-ty)),
                    (self.heightmap[y1, x0], (1-tx)*ty), (self.heightmap[y1, x1], tx*ty))
            support = [(float(v), w) for v, w in taps if v >= self.nodata_height_below and w > 0]
            if sum(w for _, w in support) < 0.5:
                raise ValueError('world overlay anchor has no valid terrain height')
            return sum(v*w for v, w in support) / sum(w for _, w in support)
        top = float(self.heightmap[y0, x0]) * (1.0 - tx) + float(self.heightmap[y0, x1]) * tx
        bottom = float(self.heightmap[y1, x0]) * (1.0 - tx) + float(self.heightmap[y1, x1]) * tx
        return top * (1.0 - ty) + bottom * ty

    @cached_property
    def _outside_height(self) -> float:
        # A projector belongs to one fixed terrain frame. Only absolute XYZ
        # points outside its footprint need a reference height.
        valid = self.heightmap
        if self.nodata_height_below is not None:
            valid = valid[valid >= self.nodata_height_below]
        return float(np.min(valid))

    def project(self, point, *, viewport=None, allow_outside=False):
        uv = self.uv(point, allow_outside=allow_outside)
        if not self._three_dimensional and self._pixel_area_grid:
            return TerrainPixel((uv[0]*self.recipe.output.width,
                                 uv[1]*self.recipe.output.height, 0.0))
        inside = 0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0
        if not inside and len(point) < 3:
            raise ValueError('points outside the terrain footprint require absolute elevation')
        height = self.height(uv) if inside else self._outside_height
        offset = float(point[2]) - height if len(point) > 2 else 0.0
        _reject_if(not math.isfinite(offset), 'world overlay elevation must be finite')
        value = self.params.project_terrain_points([[uv[0], uv[1], height, offset]], shared_frame=self.shared_frame)[0]
        _reject_if(value is None, 'world overlay anchor is behind the terrain camera')
        if not 0.0 <= value[2] <= 1.0:
            raise ValueError('world overlay anchor is outside the terrain camera clip planes')
        # Native renders at least 64px; map back to the requested output viewport.
        sx = self.recipe.output.width / self.params.size_px[0]
        sy = self.recipe.output.height / self.params.size_px[1]
        return TerrainPixel((value[0] * sx, value[1] * sy, value[2]))

    def world_path(self, points):
        if not self._three_dimensional and self._pixel_area_grid:
            return [list(point) for point in points]
        result = []
        for start, end in zip(points, points[1:]):
            uv_a, uv_b = self.uv(start), self.uv(end)
            cells = max(abs(uv_b[0]-uv_a[0])*(self.heightmap.shape[1]-1),
                        abs(uv_b[1]-uv_a[1])*(self.heightmap.shape[0]-1))
            segments = max(1, math.ceil(cells))
            dims = 3 if len(start)>2 or len(end)>2 else 2
            a, b = list(start[:dims]), list(end[:dims])
            if dims == 3:
                if len(a) == 2:
                    a.append(self.height(uv_a))
                if len(b) == 2:
                    b.append(self.height(uv_b))
            for index in range(segments):
                t = index / segments
                result.append([float(a[i])*(1-t)+float(b[i])*t for i in range(dims)])
        if points:
            result.append(points[-1])
        return result

    def path(self, points):
        return [self.project(point) for point in self.world_path(points)]

    @staticmethod
    def first_point(geometry):
        coords = geometry['coordinates']
        while coords and hasattr(coords[0], '__len__'):
            coords = coords[0]
        return coords

    def stroke_width(self, start, end, width):
        if end is None:
            dx, dy = 0.0, 1.0
            center = list(start)
        else:
            dx, dy = float(end[0])-float(start[0]), float(end[1])-float(start[1])
            center = [(float(a)+float(b))*0.5 for a,b in zip(start,end)]
        length = math.hypot(dx,dy)
        if length == 0.0:
            dx,dy,length = 0.0,1.0,1.0
        normal = (-dy/length*float(width)*0.5, dx/length*float(width)*0.5)
        # Stroke width is horizontal world distance, at the centre's elevation.
        ground = float(center[2]) if len(center)>2 else self.height(self.uv(center))
        left = self.project([center[0]+normal[0],center[1]+normal[1],ground])
        right = self.project([center[0]-normal[0],center[1]-normal[1],ground])
        return math.hypot(right[0]-left[0],right[1]-left[1])

    def depth_image(self, *, include_buildings=None):
        """Deterministic DEM-grid triangle depth proxy, compiled without a GPU frame."""
        from ._native import get_native_module
        if include_buildings is None:
            include_buildings = self.shared_frame
        native = get_native_module()
        reserve = getattr(native, '_reserve_label_depth_host_allocation', None)
        rasterize = getattr(self.params, 'project_terrain_depth', None)
        if not callable(reserve) or not callable(rasterize):
            raise RuntimeError('native terrain depth projection is unavailable; rebuild the bindings')
        width, height = self.recipe.output.width, self.recipe.output.height
        # Native working memory: two rows of Option<[f64;3]> and the depth image.
        columns = 512 if self.shared_frame else self.heightmap.shape[1]
        reservation = reserve(int(width * height * 4 + columns * 2 * 32),
                              'mapscene.camera_depth_proxy')
        try:
            if include_buildings:
                from ._map_scene_native_inputs import building_world_triangles
                occluders = building_world_triangles(self)
                if occluders:
                    return rasterize(self.heightmap, (width, height), self.nodata_height_below, occluders=occluders, shared_frame=self.shared_frame)
            return rasterize(self.heightmap, (width, height), self.nodata_height_below, shared_frame=self.shared_frame)
        finally:
            reservation.close()



def _world_space_vector(layer):
    metadata = layer.metadata or {}
    return metadata.get("coordinate_space") == "world" or bool(metadata.get("preparation_grid"))


def project_vector_recipe(recipe, *, projector=None):
    from . import map_scene as ms
    def ground(coordinates):
        if coordinates and hasattr(coordinates[0], '__len__'):
            return all(ground(part) for part in coordinates)
        return len(coordinates) == 2
    screen_grid = ms._registered_screen_grid(recipe)
    three_dimensional = ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe))
    if screen_grid is None and not three_dimensional and not any(
        isinstance(layer, ms.VectorOverlay)
        and (layer.metadata or {}).get('material_presentation') == 'protected feature paint'
        for layer in recipe.layers
    ):
        return recipe
    projected = copy.copy(recipe)
    layers = []
    for layer in recipe.layers:
        from ._map_scene_materials import physical_vector
        if isinstance(layer, ms.VectorOverlay) and physical_vector(layer):
            continue
        if not isinstance(layer, ms.VectorOverlay):
            layers.append(layer)
            continue
        metadata = layer.metadata or {}
        protected = metadata.get('material_presentation') == 'protected feature paint'
        registered_world = screen_grid is not None and _world_space_vector(layer)
        if not (three_dimensional or protected or registered_world):
            layers.append(layer)
            continue
        try:
            _reject_if(not layer.features, 'world vector projection requires inline GeoJSON features')
            from ._map_scene_common import _same_crs
            if layer.crs is not None and not _same_crs(layer.crs, recipe.target_crs or recipe.terrain.crs):
                raise ValueError('world overlay CRS must match the compiled terrain CRS')
            if layer.width_world is not None and (not math.isfinite(float(layer.width_world)) or layer.width_world <= 0):
                raise ValueError('world stroke width must be finite and positive')
            projector = projector or TerrainProjector(recipe, layer_id=layer.layer_id, crs=layer.crs)
            clone = copy.copy(layer)
            # Projection rewrites geometry in place. A recipe may reuse one
            # authored geometry in multiple features with different styles.
            clone.features = tuple(copy.deepcopy(feature) for feature in layer.features)
            for feature in clone.features or ():
                if not isinstance(feature, Mapping) or not isinstance(feature.get('geometry'), Mapping):
                    raise ValueError('world vectors require GeoJSON feature geometries')
                geometry = feature['geometry']
                kind, coords = geometry.get('type', ''), geometry.get('coordinates', [])
                if ms._mapscene_native_effects(recipe):
                    feature['_terrain_draped'] = ground(coords)
                paths = ([coords] if kind == 'LineString' else coords if kind in ('MultiLineString','Polygon')
                         else [ring for polygon in coords for ring in polygon] if kind == 'MultiPolygon' else [])
                minimum = 4 if 'Polygon' in kind else 2
                if kind != 'Point' and not coords:
                    raise ValueError('world vector geometry must not be empty')
                if any(len(path)<minimum for path in paths):
                    raise ValueError('world vector geometry has too few coordinates')
                if kind == 'Polygon':
                    feature['_terrain_rings_uv'] = [[projector.uv(point) for point in ring] for ring in coords]
                elif kind == 'MultiPolygon':
                    feature['_terrain_polygons_uv'] = [
                        [[projector.uv(point) for point in ring] for ring in polygon] for polygon in coords]
                if kind == 'Point':
                    geometry['coordinates'] = projector.project(coords)
                elif kind == 'MultiPoint':
                    geometry['coordinates'] = [projector.project(point) for point in coords]
                elif kind == 'LineString':
                    geometry['coordinates'] = projector.path(coords)
                elif kind in ('MultiLineString', 'Polygon'):
                    geometry['coordinates'] = [projector.path(path) for path in coords]
                elif kind == 'MultiPolygon':
                    geometry['coordinates'] = [[projector.path(path) for path in polygon] for polygon in coords]
                else:
                    raise ValueError(f'unsupported world vector geometry {kind!r}')
            expanded = []
            for feature in clone.features or ():
                geometry = feature.get('geometry', {})
                kind, coords = geometry.get('type'), geometry.get('coordinates', [])
                if kind in ('MultiPoint', 'MultiLineString'):
                    for index, primitive in enumerate(coords):
                        item = dict(feature)
                        item['id'] = str(feature.get('id', layer.layer_id)) + ':' + str(index)
                        item['geometry'] = dict(geometry, type='Point' if kind == 'MultiPoint' else 'LineString', coordinates=primitive)
                        expanded.append(item)
                else:
                    expanded.append(feature)
            if layer.width_world is not None and layer.width_px is None:
                widened = []
                def append_stroke(feature, source, projected_path):
                    world_path = projector.world_path(source)
                    for index,(a,b) in enumerate(zip(projected_path,projected_path[1:])):
                        item = copy.copy(feature)
                        item['geometry'] = dict(type='LineString',coordinates=[a,b])
                        item['_projected_width_px'] = projector.stroke_width(
                            world_path[index],world_path[index+1],layer.width_world)
                        widened.append(item)
                for original, feature in zip(layer.features, clone.features):
                    geometry = feature['geometry']
                    kind,coords = geometry['type'],geometry['coordinates']
                    source = original['geometry']['coordinates']
                    if kind == 'LineString':
                        append_stroke(feature,source,coords)
                    elif kind == 'MultiLineString':
                        for world_path,screen_path in zip(source,coords):
                            append_stroke(feature,world_path,screen_path)
                    elif kind in ('Polygon','MultiPolygon'):
                        feature['_terrain_fill_only'] = True
                        widened.append(feature)
                        world_polygons = [source] if kind == 'Polygon' else source
                        screen_polygons = [coords] if kind == 'Polygon' else coords
                        for world_polygon,screen_polygon in zip(world_polygons,screen_polygons):
                            for world_ring,screen_ring in zip(world_polygon,screen_polygon):
                                outline = copy.copy(feature)
                                outline.pop('_terrain_fill_only',None)
                                append_stroke(outline,world_ring,screen_ring)
                    elif kind in ('Point','MultiPoint'):
                        world_points = [source] if kind == 'Point' else source
                        screen_points = [coords] if kind == 'Point' else coords
                        for world_point,screen_point in zip(world_points,screen_points):
                            item = copy.copy(feature)
                            item['geometry'] = dict(type='Point',coordinates=screen_point)
                            item['_projected_width_px'] = projector.stroke_width(world_point,None,layer.width_world)
                            widened.append(item)
                clone.features = widened
                clone.width_world = None
            else:
                clone.features = expanded
            layers.append(clone)
        except (ValueError, TypeError, RuntimeError) as exc:
            from ._map_scene_validation import diagnostic_block
            raise ms.MapSceneNativeUnavailable([diagnostic_block(
                layer=str(layer.layer_id), reason=str(exc),
                required_native='vector projection through the terrain camera')]) from exc
    projected.layers = tuple(layers)
    return projected


def material_style(recipe):
    from .terrain_materials import TerrainMaterialStyle
    from .geospatial_materials import MaterialRasterStyle
    from .map_scene import RasterOverlay
    return (recipe.terrain.style if isinstance(recipe.terrain.style, TerrainMaterialStyle) else
            next((layer.style for layer in recipe.layers if isinstance(layer, RasterOverlay)
                  and isinstance(layer.style, (TerrainMaterialStyle, MaterialRasterStyle))), None))


def needs_frame_visibility(recipe):
    from . import map_scene as ms
    style = material_style(recipe)
    return bool((style is not None and style.recipe.presentation == 'protected') or
                any(hasattr(getattr(layer, 'style', None), 'recipe') and
                    layer.style.recipe.presentation == 'protected' for layer in recipe.layers) or
                any(isinstance(layer, ms.BuildingLayer) and
                    (layer.metadata or {}).get('material_presentation') == 'protected building swatches'
                    for layer in recipe.layers) or
                any(isinstance(layer, ms.VectorOverlay) and
                    (layer.metadata or {}).get('material_presentation') == 'protected feature paint'
                    for layer in recipe.layers) or
                (not ms._mapscene_native_effects(recipe) and
                 ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe)) and
                 any(isinstance(layer, ms.VectorOverlay) for layer in recipe.layers)))


def needs_building_identity(recipe):
    from . import map_scene as ms
    buildings = [layer for layer in recipe.layers if isinstance(layer, ms.BuildingLayer)]
    return any((layer.metadata or {}).get('material_presentation') == 'protected building swatches'
               for layer in buildings) or bool(buildings and needs_frame_visibility(recipe) and
               not ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe)))


def composite_protected_buildings(base, aov_frame, metadata, *, paint_mask):
    """Integer batch IDs are co-written by the winning beauty fragments."""
    swatches = metadata.get('building_protected_swatches')
    if not swatches:
        return base
    ids = np.asarray(aov_frame._building_ids())
    if ids.dtype != np.uint32 or ids.ndim != 2 or np.any(ids > metadata['building_batch_count']):
        raise RuntimeError('native building identities violate the scatter batch contract')
    if ids.shape != base.shape[:2]:
        from .map_scene import _resize_nearest_array
        ids = _resize_nearest_array(ids, base.shape[:2])
    for identity, rgba in swatches.items():
        visible = ids == int(identity)
        base[visible] = rgba
        paint_mask[visible] = True
    return base


def frame_visibility(recipe, aov_frame):
    """Identify terrain from identical 32-bit depths in the actual beauty draw.

    The ordinary 3D path uses strict Less, so terrain wins exact depth ties.
    Shared frames use the G-buffer's winning surface. Sky clears to one.
    Unprojection recovers the native raster's pixel-centre UV.
    """
    if aov_frame is None or not callable(getattr(aov_frame, '_visibility_depth', None)):
        raise RuntimeError('same-frame native visibility is unavailable; rebuild the bindings')
    terrain_depth, scene_depth = aov_frame._visibility_depth()
    expected = (recipe.output.height, recipe.output.width)
    if terrain_depth.ndim != 2 or terrain_depth.shape != scene_depth.shape:
        raise ValueError('native terrain and scene visibility must share one 2D viewport')
    if not (np.isfinite(terrain_depth).all() and np.isfinite(scene_depth).all() and
            np.all((scene_depth >= 0) & (scene_depth <= terrain_depth) & (terrain_depth <= 1))):
        raise RuntimeError('native visibility depths violate the scene depth contract')
    terrain = (terrain_depth < 1) & (scene_depth == terrain_depth)
    surface_kind = getattr(aov_frame, '_interactive_surface_kind', lambda: None)()
    if surface_kind is not None:
        # The shared scatter pass can take ownership at equal device depth.
        if surface_kind.dtype != np.uint8 or surface_kind.shape != terrain.shape:
            raise RuntimeError('native surface ownership must share the beauty depth viewport')
        terrain &= surface_kind == 1
    from . import map_scene as ms
    if needs_building_identity(recipe):
        identities = np.asarray(aov_frame._building_ids())
        if identities.dtype != np.uint32 or identities.shape != terrain.shape:
            raise RuntimeError('native building identity must share the beauty depth viewport')
        terrain &= identities == 0
    if ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe)):
        uv = TerrainProjector(recipe).params.unproject_terrain_depth(terrain_depth)
    else:
        # Native fullscreen raster cells reconstruct row-zero-north UVs from
        # their fixed XY quad. Perspective depth unprojection is inapplicable.
        yy, xx = np.mgrid[:terrain.shape[0], :terrain.shape[1]]
        uv = np.stack(((xx+.5)/terrain.shape[1], (yy+.5)/terrain.shape[0]), axis=-1).astype(np.float32)
    # Match the terrain texture's ClampToEdge address mode at its outer edge;
    # inversion of float32 raster depth can place an edge infinitesimally outside.
    uv[terrain] = np.clip(uv[terrain], 0, 1)
    uv[~terrain] = np.nan
    if terrain_depth.shape != expected:
        # The native parameter contract requires at least 64x64. MapScene's
        # existing nearest resize also owns the retained visibility samples.
        from .map_scene import _resize_nearest_array
        scene_depth = _resize_nearest_array(scene_depth, expected)
        uv = _resize_nearest_array(uv, expected)
        terrain = _resize_nearest_array(terrain, expected)
    return scene_depth, uv, terrain


def composite_protected_material(base, recipe, visibility, *, paint_mask=None):
    """Exact categorical paint; class membership is the pixel-centre cell, never blended."""
    style = material_style(recipe)
    protected_rasters = [layer for layer in recipe.layers if
        hasattr(getattr(layer, 'style', None), 'recipe') and
        layer.style.recipe.presentation == 'protected' and hasattr(layer, 'layer_id')]
    protected_ids = {id(layer) for layer in protected_rasters}
    if (style is None or style.recipe.presentation != 'protected') and not protected_rasters:
        return base
    from . import map_scene as ms
    from .raster_style import CategoricalRasterStyle
    palettes = []
    if style is not None and style is recipe.terrain.style and style.recipe.presentation == 'protected' and style.recipe.categorical is not None:
        from .terrain_materials import _material_classes
        palettes.append(style.recipe.categorical.apply(_material_classes(np.asarray(style.classes), style.recipe.categorical)))
    palettes.extend(ms._styled_raster_result(layer) for layer in recipe.layers
                    if isinstance(layer, ms.RasterOverlay) and
                    (id(layer) in protected_ids or
                     (style is not None and style.recipe.presentation == 'protected' and
                      isinstance(layer.style, CategoricalRasterStyle))))
    uv, terrain = visibility[1:]
    # Invalid UVs are excluded before indexing; floor defines the boundary rule.
    yy, xx = np.nonzero(terrain & np.isfinite(uv).all(axis=-1) &
                        (uv[..., 0] >= 0) & (uv[..., 0] <= 1) &
                        (uv[..., 1] >= 0) & (uv[..., 1] <= 1))
    for palette in palettes:
        height, width = palette.valid_mask.shape
        thematic = ms._mapscene_thematic_surface(recipe, palette.valid_mask.shape)
        col = np.minimum((uv[yy, xx, 0] * width).astype(np.intp), width - 1)
        row = np.minimum((uv[yy, xx, 1] * height).astype(np.intp), height - 1)
        valid = palette.valid_mask[row, col] & thematic.valid_mask[row, col]
        base[yy[valid], xx[valid]] = palette.rgba[row[valid], col[valid]]
        if paint_mask is not None:
            paint_mask[yy[valid], xx[valid]] = True
    return base


def _projected_polygon_mask(feature, kind, uv):
    polygons = (feature.get('_terrain_polygons_uv') if kind == 'MultiPolygon'
                else [feature['_terrain_rings_uv']])
    if (len(uv) < 4096 or uv.dtype not in (np.float32, np.float64)
            or sum(len(ring) for rings in polygons for ring in rings) < 32):
        return _polygon_membership(polygons, uv[:, 0], uv[:, 1])

    # Sort by terrain V, not screen row. A ridge can make adjacent screen
    # pixels far apart in UV space. Bound the scratch space for large frames.
    visible = np.empty(len(uv), dtype=bool)
    batch = 262144
    for start in range(0, len(uv), batch):
        points = uv[start:start + batch]
        order = np.argsort(points[:, 1])
        visible[start + order] = _polygon_membership(
            polygons, points[order, 0], points[order, 1], sorted_y=True)
    return visible


def _polygon_membership(polygons, x, y, *, sorted_y=False):
    from ._map_scene_render import _ring_contains

    visible = np.zeros(len(x), dtype=bool)
    for rings in polygons:
        inside = _ring_contains(rings[0], x, y, sorted_y=sorted_y)
        for ring in rings[1:]:
            inside &= ~_ring_contains(ring, x, y, sorted_y=sorted_y)
        visible |= inside
    return visible


def _nearest_stroke_depth(paths, xx, yy, offsets=None):
    """Choose the first nearest segment and interpolate its device depth at each pixel."""
    distance = np.full(len(xx), np.inf)
    stroke_depth = np.ones(len(xx))
    px, py = xx + 0.5, yy + 0.5
    for path in paths:
        segments = zip(path, path[1:]) if len(path) > 1 else [(path[0], path[0])]
        for a, b in segments:
            dx, dy = b[0] - a[0], b[1] - a[1]
            length2 = dx*dx + dy*dy
            t = np.clip(((px-a[0])*dx + (py-a[1])*dy) / length2, 0, 1) if length2 else np.zeros(len(xx))
            d = (px-a[0]-t*dx)**2 + (py-a[1]-t*dy)**2
            nearest = d < distance
            distance[nearest] = d[nearest]
            if offsets is not None:
                offsets[0][nearest] = (px-a[0]-t*dx)[nearest]
                offsets[1][nearest] = (py-a[1]-t*dy)[nearest]
            stroke_depth[nearest] = a[2] + t[nearest] * (b[2] - a[2])
    return distance, stroke_depth


def composite_projected_vectors(base, projected_recipe, recipe, *, visibility, paint_mask=None):
    """Depth-test both vector compositors before any changed pixel is retained.

    Strokes interpolate their projected device depth. Polygon fills use the
    frontmost terrain UV, so a hidden footprint cannot paint an occluding ridge.
    """
    from . import map_scene as ms
    from ._native import get_native_module
    from ._rgba_composite import RgbaLayer, display_result, display_working_layer, to_linear_premultiplied
    layers = [layer for layer in projected_recipe.layers if isinstance(layer, ms.VectorOverlay)]
    if not layers:
        return base, False
    three_dimensional = ms._is_3d_camera_mode(ms._mapscene_effective_camera_mode(recipe))
    registered_screen = ms._registered_screen_grid(recipe) is not None
    height, width = base.shape[:2]
    linear_light = ms._uses_linear_compositing(recipe)
    original = base

    def finish(image):
        return display_result(image, original) if linear_light else image

    def write_swatch(rows, cols, rgba):
        if linear_light:
            swatch = to_linear_premultiplied(RgbaLayer(np.asarray(rgba, dtype=np.uint8), "srgb", "straight"))
            base.data[rows, cols] = swatch.data
        else:
            base[rows, cols] = rgba
        if paint_mask is not None:
            paint_mask[rows, cols] = True

    # Depth and UV remain covered by the ledger for the compositor's lifetime.
    float_buffers = 1 if isinstance(base, RgbaLayer) else 2
    reservation = get_native_module()._reserve_label_depth_host_allocation(
        width * height * (4 + 8 + (float_buffers * 4 * np.dtype(np.float64).itemsize if linear_light else 0)),
        'mapscene.vector_visibility')
    try:
        if linear_light:
            base = display_working_layer(base)
        registered_projector = registered_depth = registered_uv = None
        composited = False
        for layer in layers:
            exact = (layer.metadata or {}).get('material_presentation') == 'protected feature paint'
            registered_world = registered_screen and _world_space_vector(layer)
            if not (exact or three_dimensional or registered_world):
                one_recipe = copy.copy(projected_recipe)
                one_recipe.layers = (layer,)
                base, drawn = ms._composite_native_vector_layers(base, one_recipe)
                composited |= drawn
                continue
            if registered_world and not exact:
                # Registered orthographic overlays keep the terrain projection
                # depth used by ordinary vectors on this route.
                if registered_projector is None:
                    registered_projector = TerrainProjector(recipe)
                    registered_depth = registered_projector.depth_image()
                depth, surface_uv = registered_depth, registered_uv
            else:
                depth, surface_uv, terrain = visibility
            for feature in layer.features or ():
                geometry = feature['geometry']
                kind, coords = geometry['type'], geometry['coordinates']
                if exact and kind in ('Polygon', 'MultiPolygon') and (
                        feature.get('_terrain_fill_only') or
                        not (layer.metadata or {}).get('material_polygon_outline', True)):
                    # A categorical footprint owns visible terrain UV centres;
                    # it needs neither screen-space triangulation nor AA paint.
                    yy, xx = np.nonzero(terrain & np.isfinite(surface_uv).all(axis=-1))
                    uv = surface_uv[yy, xx]
                    visible = _projected_polygon_mask(feature, kind, uv)
                    write_swatch(yy[visible], xx[visible], feature['properties']['forge3d:material']['rgba'])
                    composited = True
                    continue
                one_layer = copy.copy(layer)
                one_layer.features = (feature,)
                one_recipe = copy.copy(projected_recipe)
                one_recipe.layers = (one_layer,)
                if exact and linear_light:
                    # Exact paint owns a binary coverage threshold and a
                    # declared display swatch. It does not blend colors.
                    painted, drawn = ms._composite_native_vector_layers(
                        np.zeros(original.shape, dtype=np.uint8), one_recipe, linear_light=False,
                    )
                else:
                    painted, drawn = ms._composite_native_vector_layers(np.zeros_like(base) if exact else base, one_recipe)
                if not drawn:
                    return (finish(base) if composited else original), False
                composited = True
                if exact:
                    yy, xx = np.nonzero(painted[..., 3] >= 128)
                else:
                    base_pixels = base.data if linear_light else base
                    paint_pixels = painted.data if linear_light else painted
                    yy, xx = np.nonzero(np.any(paint_pixels != base_pixels, axis=2))
                if not len(xx):
                    continue
                if kind in ('Polygon', 'MultiPolygon'):
                    if surface_uv is None:
                        registered_uv = registered_projector.params.unproject_terrain_depth(
                            depth, shared_frame=registered_projector.shared_frame,
                        )
                        surface_uv = registered_uv
                    uv = surface_uv[yy, xx]
                    visible = _projected_polygon_mask(feature, kind, uv)
                    paths = [ring for polygon in ms._render_geometry_polygon_rings(geometry) for ring in polygon]
                else:
                    paths = [[coords]] if kind == 'Point' else [coords]
                # For pixels on a stroke/cap/join choose the nearest projected
                # segment's depth. Keeping NDC depth until here closes the old
                # _pixel_to_ndc information loss for both drawing backends.
                distance, stroke_depth = _nearest_stroke_depth(paths, xx, yy)
                stroke_visible = stroke_depth <= np.nextafter(depth[yy, xx], np.float32(np.inf))
                if kind in ('Polygon', 'MultiPolygon'):
                    # Fills are grounded by frontmost UV; outlines may extend
                    # outside that footprint by their declared pixel width.
                    line_width = feature.get('_projected_width_px', ms._render_resolve_line_width_px(
                        layer, ms._render_paint(layer, 'line'), recipe, width, height))
                    if not feature.get('_terrain_fill_only'):
                        visible |= stroke_visible & (distance <= (line_width * 0.5)**2)
                else:
                    visible = stroke_visible
                if exact and not three_dimensional:
                    visible &= terrain[yy, xx]
                if exact:
                    write_swatch(yy[visible], xx[visible], feature['properties']['forge3d:material']['rgba'])
                else:
                    paint_pixels[yy[~visible], xx[~visible]] = base_pixels[yy[~visible], xx[~visible]]
                    base = painted
        return (finish(base) if composited else original), composited
    finally:
        reservation.close()
