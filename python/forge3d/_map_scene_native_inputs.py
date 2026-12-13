"""Immutable cartographic inputs for the fixed native frame.

The CPU authors coverage and projected device depth from recipe geometry, as
it authors glyph atlases. It never consumes a rendered image. Occlusion and
blending against the live shared depth/color happen in OverlayRenderer on GPU.
"""
from __future__ import annotations

import copy
import numpy as np
from ._rgba_composite import RgbaLayer


def _vector_parts(layer, fill_only):
    """Keep polygon fill and outline separate so a hidden outline reveals its fill."""
    for feature in layer.features or ():
        if feature["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
            yield feature
            continue
        if not feature.get("_terrain_stroke_only"):
            yield dict(feature, _terrain_fill_only=True)
        if not fill_only and not feature.get("_terrain_fill_only"):
            yield dict(feature, _terrain_stroke_only=True)


def vector_batches(recipe, projected):
    from . import map_scene as ms
    from ._map_scene_projection import TerrainProjector, _polygon_contains, _stroke_samples

    width, height = recipe.output.width, recipe.output.height
    layers = [layer for layer in projected.layers if isinstance(layer, ms.VectorOverlay)]
    if not layers:
        return []
    projector = TerrainProjector(recipe) if projected is not recipe else None
    terrain_depth = None
    surface_uv = None
    slope = None
    batches = []
    linear_light = ms._uses_linear_compositing(recipe)
    blank = np.zeros((height, width, 4), dtype=np.float64 if linear_light else np.uint8)
    canvas = RgbaLayer(blank, "linear", "premultiplied") if linear_light else blank
    for layer in layers:
        style_payload = copy.deepcopy(layer.to_dict())
        for value in style_payload.get('features') or ():
            value.pop('_terrain_draped', None)
        fallback_rgb = ms._render_rgb(style_payload, salt='vector')
        fill_only = linear_light and ms._vector_has_fill_only_style(layer)
        for feature in _vector_parts(layer, fill_only):
            one_layer = copy.copy(layer)
            one_layer.features = (feature,)
            one_recipe = copy.copy(projected)
            one_recipe.layers = (one_layer,)
            raster, drawn = ms._composite_python_precise_vector_layers(
                canvas, one_recipe, [one_layer],
                clip_to_geometry=True, fallback_rgb=fallback_rgb,
                linear_light=linear_light)
            if not drawn:
                raise ValueError(f'vector {layer.layer_id} has no authored coverage')
            rgba = raster.data if linear_light else raster
            if not rgba[..., 3].any():
                continue
            if projector is None:
                depth = np.ones((height, width), dtype=np.float32)
            else:
                if terrain_depth is None:
                    terrain_depth = projector.depth_image(include_buildings=False)
                depth = terrain_depth.copy()
                yy, xx = np.nonzero(rgba[..., 3])
                if feature.get("_terrain_fill_only"):
                    # On a plane the projected rings already describe the
                    # footprint exactly. Depth inversion can only lose edges.
                    if np.ptp(projector.heightmap) != 0:
                        if surface_uv is None:
                            surface_uv = projector.params.unproject_terrain_depth(
                                terrain_depth, shared_frame=projector.shared_frame)
                        inside = _polygon_contains(feature, surface_uv[yy, xx])
                        rgba[yy[~inside], xx[~inside]] = 0
                else:
                    stroke, offset_x, offset_y = _stroke_samples(feature["geometry"], xx, yy)
                    depth[yy, xx] = stroke
                    if feature.get("_terrain_draped"):
                        # Only terrain slope can enlarge the footprint bias.
                        # A nearby building must still occlude the drape.
                        if slope is None:
                            dx = np.abs(np.diff(terrain_depth, axis=1))
                            dy = np.abs(np.diff(terrain_depth, axis=0))
                            slope = (
                                np.maximum(np.pad(dx, ((0, 0), (0, 1))), np.pad(dx, ((0, 0), (1, 0)))),
                                np.maximum(np.pad(dy, ((0, 1), (0, 0))), np.pad(dy, ((1, 0), (0, 0)))),
                            )
                        terrain_dx, terrain_dy = slope
                        bias = (terrain_dx[yy, xx] * np.abs(offset_x)
                                + terrain_dy[yy, xx] * np.abs(offset_y) + 4 * np.finfo(np.float32).eps)
                        hidden = depth[yy, xx] > terrain_depth[yy, xx] + bias
                        rgba[yy[hidden], xx[hidden]] = 0
            batches.append({'rgba': np.ascontiguousarray(rgba, dtype=np.float32 if linear_light else np.uint8),
                            'depth': np.ascontiguousarray(depth), 'linear_light': linear_light,
                            'depth_test': projected is not recipe, 'layer': str(layer.layer_id),
                            'terrain_draped': bool(feature.get('_terrain_draped'))})
    return batches


def furniture_batches(recipe):
    from . import map_scene as ms
    if recipe.map_furniture is None:
        return []
    from ._map_scene_render import _compose_furniture_layers

    linear_light = ms._uses_linear_compositing(recipe)
    rgba = np.zeros((recipe.output.height, recipe.output.width, 4),
                    dtype=np.float64 if linear_light else np.uint8)
    canvas = RgbaLayer(rgba, "linear", "premultiplied") if linear_light else rgba
    _compose_furniture_layers(canvas, recipe, recipe.map_furniture)
    return [{'rgba': rgba.astype(np.float32) if linear_light else rgba,
             'depth_test': False, 'layer': 'map_furniture', 'linear_light': linear_light}]


def building_world_triangles(projector):
    """Match scatter::pack_instance_transforms, including its local axis frame."""
    from . import map_scene as ms
    batches = ms._terrain_scatter_building_batches_for_recipe(projector.recipe, projector.heightmap,
        shared_frame=True)
    if batches is None:
        return []
    width = float(max(projector.heightmap.shape))
    scale = np.float32(projector.span / width)
    span = np.float32(projector.span)
    z_scale = np.float32(projector.params.z_scale)
    valid = projector.heightmap if projector.nodata_height_below is None else projector.heightmap[projector.heightmap >= projector.nodata_height_below]
    low, high = ms._heightmap_domain(valid)
    height_range = np.float32(high-low)
    result = []
    for batch in batches[0]:
        mesh = batch['levels'][0]['mesh']
        positions = np.asarray(mesh['positions'], dtype=np.float32)
        indices = np.asarray(mesh['indices'], dtype=np.uint32).reshape(-1, 3)
        for row in batch['transforms']:
            matrix = np.asarray(row, dtype=np.float32).reshape(4, 4)
            tx, ty, tz = matrix[:3, 3]
            translation = np.array([tx*scale-span*0.5, tz*scale-span*0.5,
                                    ty-height_range*z_scale*0.5], dtype=np.float32)
            # Native packing rotates the local Y-up basis into offscreen Z-up.
            local = positions @ (matrix[:3, :3] * scale).T
            world = local[:, [0, 2, 1]] + translation
            result.extend(world[indices].astype(np.float64).tolist())
    return result


def point_batches(recipe):
    """Project authored 3-D points once through the shared camera; keep depth."""
    from . import map_scene as ms
    from ._map_scene_projection import TerrainProjector
    from ._map_scene_validation import diagnostic_block
    layers=[layer for layer in recipe.layers if isinstance(layer,ms.PointCloudLayer)]
    if not layers:
        return []
    projector=TerrainProjector(recipe)
    width,height=recipe.output.width,recipe.output.height
    batches=[]
    for layer in layers:
        metadata=ms._metadata_dict(layer.metadata)
        if metadata.get('coordinate_space')!='world' or metadata.get('positions') is None:
            raise ms.MapSceneNativeUnavailable([diagnostic_block(layer=str(layer.layer_id),
                reason='point source has no world-space XYZ command stream in the terrain CRS; independent screen projection has no shared-depth meaning',
                required_native='CONCORDIA world-space point positions')])
        if layer.crs is not None:
            from ._map_scene_common import _same_crs
            if not _same_crs(layer.crs,recipe.target_crs or recipe.terrain.crs):
                raise ms.MapSceneNativeUnavailable([diagnostic_block(layer=str(layer.layer_id),
                    reason='point positions must share the terrain CRS before native projection',
                    required_native='CONCORDIA world-space point transform')])
        positions=np.asarray(metadata['positions'],dtype=np.float64)
        if positions.ndim!=2 or positions.shape[1]!=3 or not np.isfinite(positions).all():
            raise ValueError('native point positions must be finite Nx3 world XYZ')
        base, colors, size = ms._point_style(metadata, metadata.get("colors"), len(positions))
        values=[]
        for index,point in enumerate(positions):
            try:
                pixel=projector.project(point,allow_outside=True)
            except ValueError as error:
                if 'behind' in str(error) or 'clip planes' in str(error):
                    continue
                raise
            color=base if colors is None else (*tuple(float(v)/255.0 for v in colors[index]),base[3])
            values.append([2.0*pixel[0]/width-1.0,1.0-2.0*pixel[1]/height,size,*color,pixel[2]])
        edl,strength,radius=ms._edl_settings(metadata)
        batches.append({'points':np.ascontiguousarray(values,dtype=np.float32).reshape(-1,8),
                        'edl':edl,'edl_strength':strength,'edl_radius_px':radius})
    if not batches:
        return []
    settings = {(batch['edl'], batch['edl_strength'], batch['edl_radius_px']) for batch in batches}
    if len(settings) != 1:
        raise ms.MapSceneNativeUnavailable([diagnostic_block(layer='point_clouds',
            reason='overlapping transparent sources need one shared EDL configuration for their resolved representative depth',
            required_native='CONCORDIA shared point EDL settings')])
    # One accumulator covers every participating cloud, preserving OIT across
    # source boundaries as well as within each point source.
    first=dict(batches[0])
    first['points']=np.ascontiguousarray(np.concatenate([batch['points'] for batch in batches]))
    return [first]


def is_cartographic_landmark(layer) -> bool:
    """Screen images have no world geometry, even with a default rectangle."""
    from . import map_scene as ms

    return isinstance(layer, ms.BuildingLayer) and not layer.features and bool(ms._building_gltf_path(layer))


def prepare_landmarks(recipe, width: int, height: int, draw) -> dict:
    """Sample each authored image once. The caller owns the destination and blend."""
    from pathlib import Path

    from . import io, map_scene as ms
    from ._png import load_png_rgba

    material_count = primitive_count = 0
    assets = []
    linear = ms._uses_linear_compositing(recipe)
    for layer in recipe.layers:
        if not is_cartographic_landmark(layer):
            continue
        intents = ms._building_textured_material_intents(layer)
        style = intents[0] if intents else {}
        texture_path = style.get("albedo_texture") or style.get("texture_path")
        if not texture_path:
            raise ValueError(f"landmark {layer.layer_id} has no authored texture")
        opacity = float(style.get("opacity", 1.0))
        if not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("cartographic landmark opacity must be finite in [0,1]")

        path = ms._building_gltf_path(layer)
        assert path is not None
        imported = io.import_gltf(path, with_materials=True)
        if not isinstance(imported, tuple):
            raise ValueError(f"Missing material information for landmark {layer.layer_id}")
        mesh, materials, primitives = imported
        texture = np.asarray(load_png_rgba(texture_path), dtype=np.uint8)
        if texture.ndim != 3 or texture.shape[2] != 4 or not texture.size:
            raise ValueError("cartographic landmark texture must be nonempty RGBA")

        metadata = ms._metadata_dict(layer.metadata)
        rect = metadata.get("screen_rect") or metadata.get("landmark_screen_rect")
        left, top, right, bottom = ms._screen_rect_pixels(rect, width=width, height=height)
        w, h = right - left, bottom - top
        shade = np.linspace(1.08, 0.78, h, dtype=np.float32)[:, None]
        image: RgbaLayer | np.ndarray
        if linear:
            image = ms._prepare_landmark_texture_linear(texture, (w, h), shade, opacity)
        else:
            yy = np.linspace(0, texture.shape[0] - 1, h).astype(np.int32)
            xx = np.linspace(0, texture.shape[1] - 1, w).astype(np.int32)
            image = texture[np.ix_(yy, xx)].astype(np.float32)
            image[..., :3] *= shade[..., None]
        draw(str(layer.layer_id), (slice(top, bottom), slice(left, right)), image, opacity)
        material_count += len(materials)
        primitive_count += len(primitives) if primitives else np.asarray(mesh.indices).size // 3
        assets.append(str(metadata.get("source_id") or Path(path).stem))

    return {"gltf_textured_layer_count": len(assets), "gltf_material_count": material_count,
            "gltf_primitive_count": primitive_count, "gltf_asset_ids": assets} if assets else {}


def landmark_batches(recipe):
    """Upload authored images for the GPU to blend over the live frame."""
    width, height = recipe.output.width, recipe.output.height
    batches = []

    def upload(layer, rect, image, opacity):
        linear = isinstance(image, RgbaLayer)
        rgba = np.zeros((height, width, 4), dtype=np.float32 if linear else np.uint8)
        if linear:
            rgba[rect] = image.data
        else:
            image[..., 3] *= opacity
            rgba[rect] = np.clip(image, 0, 255).astype(np.uint8)
        batches.append({"rgba": rgba, "depth_test": False, "layer": layer, "linear_light": linear})

    metadata = prepare_landmarks(recipe, width, height, upload)
    if batches:
        metadata.update(gltf_textured_backend="native_cartographic_landmark",
                        gltf_layer_stages={b["layer"]: "post_resolve_cartographic" for b in batches},
                        gltf_material_model="authored_screen_image")
    return batches, metadata
