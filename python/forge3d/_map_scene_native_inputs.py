"""Immutable cartographic inputs for the fixed native frame.

The CPU authors coverage and projected device depth from recipe geometry, as
it authors glyph atlases. It never consumes a rendered image. Occlusion and
blending against the live shared depth/color happen in OverlayRenderer on GPU.
"""
from __future__ import annotations

import copy
import numpy as np
from ._rgba_composite import RgbaLayer


def vector_batches(recipe, projected):
    from . import map_scene as ms
    from ._map_scene_drapes import DrapeCanvas
    from ._map_scene_projection import TerrainProjector, _nearest_stroke_depth, _projected_polygon_mask

    width, height = recipe.output.width, recipe.output.height
    layers = [layer for layer in projected.layers if isinstance(layer, ms.VectorOverlay)]
    if not layers:
        return []
    projector = TerrainProjector(recipe)
    terrain_depth = None
    flat_terrain = None
    surface_uv = None
    terrain_dx = terrain_dy = None
    batches = []
    linear_light = ms._uses_linear_compositing(recipe)
    blank = np.zeros((height, width, 4), dtype=np.float64 if linear_light else np.uint8)
    canvas = RgbaLayer(blank, "linear", "premultiplied") if linear_light else blank
    for layer in layers:
        style_payload = copy.deepcopy(layer.to_dict())
        for value in style_payload.get('features') or ():
            value.pop('_terrain_draped', None)
        fallback_rgb = ms._render_rgb(style_payload, salt='vector')
        parts = []
        fill_only = linear_light and ms._vector_has_fill_only_style(layer)
        for feature in layer.features or ():
            polygon = feature['geometry']['type'] in ('Polygon', 'MultiPolygon')
            if polygon and fill_only:
                if not feature.get('_terrain_stroke_only'):
                    parts.append(dict(feature, _terrain_fill_only=True))
            elif polygon and not feature.get('_terrain_fill_only') and not feature.get('_terrain_stroke_only'):
                # Fill and outline can have different visible depths. A hidden
                # outline must reveal its fill, not erase the whole pixel.
                parts.extend((dict(feature, _terrain_fill_only=True),
                              dict(feature, _terrain_stroke_only=True)))
            else:
                parts.append(feature)
        # A terrain drape is depth-tested per feature here, then against the
        # same live terrain ownership on the GPU. Keep original batches for
        # elevated geometry, unprojected layers and rescaled tiny viewports.
        scratch = None
        if (len(parts) >= 8 and projected is not recipe and min(width, height) >= 64
                and all(part.get('_terrain_draped') for part in parts)):
            scratch = DrapeCanvas(canvas)
        for feature in parts:
            one_layer = copy.copy(layer)
            one_layer.features = (feature,)
            one_recipe = copy.copy(projected)
            one_recipe.layers = (one_layer,)
            raster, drawn = ms._composite_python_precise_vector_layers(
                canvas, one_recipe, [one_layer],
                clip_to_geometry=True, fallback_rgb=fallback_rgb,
                linear_light=linear_light, drape_canvas=scratch)
            if not drawn:
                raise ValueError(f'vector {layer.layer_id} has no authored coverage')
            if scratch is not None:
                rgba = scratch.pixels
                yy, xx = scratch.coverage()
                if not len(xx):
                    scratch.clear()
                    continue
            else:
                rgba = raster.data if linear_light else raster
                if not rgba[..., 3].any():
                    continue
            if projected is not recipe and terrain_depth is None:
                terrain_depth = projector.depth_image(include_buildings=False)
            # Polygon parts were split above. Fills inherit the terrain's depth
            # at every sample, so only strokes need segment depths and a bias.
            fill = (feature['geometry']['type'] in ('Polygon', 'MultiPolygon')
                    and feature.get('_terrain_fill_only') and not feature.get('_terrain_stroke_only'))
            if (terrain_dx is None and projected is not recipe
                    and feature.get('_terrain_draped') and not fill):
                dx = np.abs(np.diff(terrain_depth, axis=1))
                dy = np.abs(np.diff(terrain_depth, axis=0))
                terrain_dx = np.maximum(np.pad(dx, ((0,0),(0,1))), np.pad(dx, ((0,0),(1,0))))
                terrain_dy = np.maximum(np.pad(dy, ((0,1),(0,0))), np.pad(dy, ((1,0),(0,0))))
            if scratch is not None:
                depth = scratch.prepare(batches, layer.layer_id, terrain_depth)
            else:
                depth = (terrain_depth.copy() if projected is not recipe
                         else np.ones((height, width), dtype=np.float32))
                yy, xx = np.nonzero(rgba[..., 3])
            if len(xx) and projected is not recipe:
                geometry = feature['geometry']
                kind, coords = geometry['type'], geometry['coordinates']
                if fill:
                    if flat_terrain is None:
                        flat_terrain = np.ptp(projector.heightmap) == 0.0
                    # On a plane the homography already preserves the fill
                    # and its holes. Inverting f32 depth can lose edge pixels.
                    if not flat_terrain:
                        if surface_uv is None:
                            surface_uv = projector.params.unproject_terrain_depth(
                                terrain_depth, shared_frame=projector.shared_frame)
                        inside = _projected_polygon_mask(feature, kind, surface_uv[yy, xx])
                        rgba[yy[~inside], xx[~inside]] = 0
                else:
                    if kind in ('Polygon', 'MultiPolygon'):
                        paths = [ring for rings in ms._render_geometry_polygon_rings(geometry)
                                 for ring in rings]
                    else:
                        paths = [[coords]] if kind == 'Point' else [coords]
                    offsets = None
                    if feature.get('_terrain_draped'):
                        offset_x, offset_y = np.zeros(len(xx)), np.zeros(len(xx))
                        offsets = (offset_x, offset_y)
                    _, stroke_depth = _nearest_stroke_depth(paths, xx, yy, offsets)
                    depth[yy, xx] = stroke_depth
                if feature.get('_terrain_draped') and not fill:
                    # The footprint bias comes only from terrain. A building
                    # silhouette cannot enlarge it and expose a drape through
                    # the building. Live GPU surface identity handles walls.
                    bias = (terrain_dx[yy, xx]*np.abs(offset_x)
                            + terrain_dy[yy, xx]*np.abs(offset_y) + 4*np.finfo(np.float32).eps)
                    hidden = depth[yy, xx] > terrain_depth[yy, xx] + bias
                    rgba[yy[hidden], xx[hidden]] = 0
            if scratch is not None:
                scratch.publish()
                continue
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


def _cloud_vertices(projector, positions, colors, base, size):
    """Project dense XYZ blocks without materializing a Python list per vertex."""
    project = getattr(projector.params, '_project_terrain_point_array', None)
    if (len(positions) < 64 or not callable(project) or projector.nodata_height_below is not None
            or (not projector._three_dimensional and projector._pixel_area_grid)):
        # Retain the scalar support-weight and registered screen rules.
        return None

    heights = projector.heightmap
    rows, cols = heights.shape
    width, height = projector.recipe.output.width, projector.recipe.output.height
    sx, sy = width / projector.params.size_px[0], height / projector.params.size_px[1]
    output = np.empty((len(positions), 8), dtype=np.float32)
    outside_height = None
    count = 0
    # Bound temporary camera, DEM and color arrays independently of cloud size.
    for start in range(0, len(positions), 8192):
        block = positions[start:start + 8192]
        with np.errstate(over='ignore', invalid='ignore'):
            u, v = projector._world_uv(block[:, 0], block[:, 1])
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise ValueError('world overlay coordinates must be finite')
        outside = (u < 0) | (u > 1) | (v < 0) | (v > 1)
        x, y = projector._sample_xy((np.clip(u, 0, 1), np.clip(v, 0, 1)))
        x0, y0 = x.astype(np.intp), y.astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
        tx, ty = x - x0, y - y0
        # Match TerrainProjector.height's operation order and f64 weights.
        top = heights[y0, x0] * (1.0 - tx) + heights[y0, x1] * tx
        bottom = heights[y1, x0] * (1.0 - tx) + heights[y1, x1] * tx
        z = top * (1.0 - ty) + bottom * ty
        if outside.any():
            if outside_height is None:
                outside_height = float(np.min(heights))
            z[outside] = outside_height
        offset = block[:, 2] - z
        if not np.isfinite(offset).all():
            raise ValueError('world overlay elevation must be finite')
        pixels = project(np.column_stack((u, v, z, offset)), shared_frame=projector.shared_frame)
        # A behind-camera row has NaN depth. Apply the same inclusive clip
        # limits as the scalar path and keep color indices aligned.
        visible = (pixels[:, 2] >= 0.0) & (pixels[:, 2] <= 1.0)
        pixels = pixels[visible]
        dst = output[count:count + len(pixels)]
        dst[:, 0] = 2.0 * (pixels[:, 0] * sx) / width - 1.0
        dst[:, 1] = 1.0 - 2.0 * (pixels[:, 1] * sy) / height
        dst[:, 2] = size
        dst[:, 3:7] = base
        if colors is not None:
            dst[:, 3:6] = colors[start:start + len(block)][visible].astype(np.float64) / 255.0
        dst[:, 7] = pixels[:, 2]
        count += len(pixels)
    return output[:count]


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
        base=ms._rgba01(ms._render_color(metadata.get('color'),(255,255,255,220)))
        colors=metadata.get('colors')
        if colors is not None:
            colors=np.asarray(colors)
            if colors.shape!=(len(positions),3):
                raise ValueError('point colors must match XYZ count with three byte channels')
            if not np.isfinite(colors).all() or np.any(colors<0) or np.any(colors>255):
                raise ValueError('point colors must contain finite byte channels')
        size=float(metadata.get('point_size',4.0))
        if not np.isfinite(size) or size<=0:
            raise ValueError('point_size must be positive and finite')
        values = _cloud_vertices(projector, positions, colors, base, size)
        if values is None:
            values = []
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
    edl={(batch['edl'],batch['edl_strength'],batch['edl_radius_px']) for batch in batches}
    if len(edl)!=1:
        raise ms.MapSceneNativeUnavailable([diagnostic_block(layer='point_clouds',
            reason='overlapping transparent sources need one shared EDL configuration for their resolved representative depth',
            required_native='CONCORDIA shared point EDL settings')])
    # One accumulator covers every participating cloud, preserving OIT across
    # source boundaries as well as within each point source.
    first=dict(batches[0])
    first['points']=np.ascontiguousarray(np.concatenate([batch['points'] for batch in batches]))
    return [first]


def is_cartographic_landmark(layer):
    """The legacy screen image, including its default rect, has no world mesh."""
    from . import map_scene as ms
    metadata=ms._metadata_dict(layer.metadata)
    rect=metadata.get("screen_rect") or metadata.get("landmark_screen_rect")
    return (isinstance(layer,ms.BuildingLayer) and bool(ms._building_gltf_path(layer))
            and not layer.features and (rect is None or (isinstance(rect,(list,tuple)) and len(rect)==4)))


def landmark_batches(recipe):
    """Author the existing screen-image style before rendering; GPU blends it.

    The input pixels come from the authored asset and recipe.
    The existing vertical color ramp is an image style, not PBR lighting.
    """
    from . import map_scene as ms
    from pathlib import Path
    from . import io
    from ._png import load_png_rgba
    batches=[];materials_count=0;primitives_count=0;assets=[];stages={}
    width,height=recipe.output.width,recipe.output.height
    linear_light = ms._uses_linear_compositing(recipe)
    for layer in recipe.layers:
        if not isinstance(layer,ms.BuildingLayer) or not is_cartographic_landmark(layer):
            continue
        intents=ms._building_textured_material_intents(layer)
        if not intents:
            raise ValueError(f"landmark {layer.layer_id} has no authored texture")
        gltf_path=ms._building_gltf_path(layer)
        mesh,materials,primitives=io.import_gltf(gltf_path,with_materials=True)
        texture_path=intents[0].get("albedo_texture") or intents[0].get("texture_path")
        texture=np.asarray(load_png_rgba(texture_path),dtype=np.uint8)
        if texture.ndim!=3 or texture.shape[2]!=4 or not texture.shape[0] or not texture.shape[1]:
            raise ValueError("cartographic landmark texture must be nonempty RGBA")
        metadata=ms._metadata_dict(layer.metadata)
        rect=metadata.get("screen_rect") or metadata.get("landmark_screen_rect")
        if rect is not None and not np.isfinite(np.asarray(rect,dtype=float)).all():
            raise ValueError("cartographic landmark rectangle must be finite")
        left,top,right,bottom=ms._screen_rect_pixels(rect,width=width,height=height)
        target_h,target_w=bottom-top,right-left
        opacity=float(intents[0].get("opacity",1.0))
        if not np.isfinite(opacity) or not 0.0<=opacity<=1.0:
            raise ValueError("cartographic landmark opacity must be finite in [0,1]")
        shade = np.linspace(1.08,0.78,target_h,dtype=np.float32)[:,None]
        if linear_light:
            working = ms._prepare_landmark_texture_linear(texture, (target_w, target_h), shade, opacity)
            rgba = np.zeros((height, width, 4), dtype=np.float32)
            rgba[top:bottom, left:right] = working.data
        else:
            yy=np.linspace(0,texture.shape[0]-1,target_h).astype(np.int32)
            xx=np.linspace(0,texture.shape[1]-1,target_w).astype(np.int32)
            sampled=texture[np.ix_(yy,xx)].astype(np.float32)
            sampled[...,:3]*=shade[...,None]
            sampled[...,3]*=opacity
            rgba = np.zeros((height, width, 4), dtype=np.uint8)
            rgba[top:bottom, left:right] = np.clip(sampled, 0, 255).astype(np.uint8)
        batches.append({"rgba": rgba, "depth_test": False, "layer": str(layer.layer_id),
                        "linear_light": linear_light})
        materials_count+=len(materials)
        primitives_count+=len(primitives) if primitives else int(np.asarray(mesh.indices).size//3)
        assets.append(str(metadata.get("source_id") or Path(gltf_path).stem))
        stages[str(layer.layer_id)]="post_resolve_cartographic"
    if not batches:return [],{}
    return batches,{"gltf_textured_backend":"native_cartographic_landmark",
        "gltf_textured_layer_count":len(batches),"gltf_material_count":materials_count,
        "gltf_primitive_count":primitives_count,"gltf_asset_ids":assets,
        "gltf_layer_stages":stages,"gltf_material_model":"authored_screen_image"}
