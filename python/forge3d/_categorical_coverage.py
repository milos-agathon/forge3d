"""Full-resolution categorical coverage and deterministic winner selection."""

from collections import defaultdict
from fractions import Fraction
from itertools import pairwise, product
from math import ceil, copysign, cos, cosh, exp, floor, fsum, lcm, pi, radians, sin, sqrt
from pathlib import Path
import re
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from pyproj import Geod


_WEB_MERCATOR_RADIUS_METRES = 6378137


def priority_rule(style):
    if not style.priority_classes:
        return (), None
    palette_indices = {class_id: index for index, class_id in enumerate(style.palette, start=1)}
    return tuple(palette_indices[class_id] for class_id in style.priority_classes), style.priority_min_coverage


def _coverage_winner(coverage, priority, minimum):
    if priority and coverage:
        valid = sum(coverage.values())
        for index in priority:
            if (area := coverage.get(index, 0)) and float(area / valid) >= minimum:
                return index
    return min(coverage, key=lambda index: (-coverage[index], index), default=0)


def categorical_crs(definition):
    from rasterio.crs import CRS

    if isinstance(definition, str):
        # PROJ can substitute EPSG:3857 for the standard Web Mercator name,
        # losing custom parameters. WKT2 supplies the projection method and
        # its arguments explicitly, so the display label can be neutralized.
        definition = re.sub(
            r'^(\s*PROJCRS\s*\[\s*)"WGS 84 / Pseudo-Mercator"(?=\s*,)',
            r'\1"unnamed"', definition, count=1, flags=re.IGNORECASE,
        )
    return CRS.from_user_input(definition)


def _projection_parameters(step):
    parameters = dict(token.partition("=")[::2] for token in step.split())
    if parameters.get("proj") == "utm" and "zone" in parameters:
        zone = int(parameters.pop("zone"))
        south = "south" in parameters
        parameters.pop("south", None)
        # Expand PROJ's UTM shorthand to its Transverse Mercator parameters.
        parameters.update(proj="tmerc", lat_0="0", lon_0=str(6 * zone - 183),
                          k="0.9996", x_0="500000", y_0="10000000" if south else "0")
    return parameters


def affine_horizontal_crs(terrain_crs, source_crs):
    """Return exact (scale, x offset, y offset) for a proven affine CRS operation."""
    from pyproj import CRS, Transformer
    from pyproj.exceptions import ProjError

    terrain, source = (CRS(crs.to_wkt(version="WKT2_2019")) for crs in (terrain_crs, source_crs))
    projected = terrain_crs.is_projected and source_crs.is_projected
    relaxed = False
    try:
        operation = Transformer.from_crs(terrain, source, always_xy=True, allow_ballpark=False)
    except ProjError:
        # Older Web Mercator definitions can describe the same projection
        # with an unnamed sphere. Inspect that operation without admitting
        # a ballpark conversion between two declared datums.
        if not projected or not any(
            getattr(crs.datum, "name", None) == "unknown" and crs.ellipsoid.inverse_flattening == 0
            for crs in (terrain, source)
        ):
            return None
        try:
            operation = Transformer.from_crs(terrain, source, always_xy=True)
        except ProjError:
            return None
        relaxed = True
    definition = " ".join(token.lstrip("+") for token in operation.definition.split())
    method, _, _ = definition.partition(" ")
    zero = Fraction(0)
    if method == "proj=noop" and not relaxed:
        return Fraction(1), zero, zero
    if not projected:
        return None
    source_unit = Fraction(str(source_crs.linear_units_factor[1]))
    scale = Fraction(str(terrain_crs.linear_units_factor[1])) / source_unit
    if method == "proj=unitconvert" and not relaxed:
        return scale, zero, zero
    header, *steps = definition.split(" step ")
    if header != "proj=pipeline":
        return None
    if steps and steps[0].startswith("proj=unitconvert "):
        steps.pop(0)
    if steps and steps[-1].startswith("proj=unitconvert "):
        steps.pop()
    if len(steps) != 2:
        return None
    inverse, forward = map(_projection_parameters, steps)
    if inverse.pop("inv", None) != "" or "inv" in forward:
        return None
    terrain_offset = [Fraction(inverse.pop(axis, "0")) for axis in ("x_0", "y_0")]
    source_offset = [Fraction(forward.pop(axis, "0")) for axis in ("x_0", "y_0")]
    if inverse.get("proj") == forward.get("proj") == "webmerc":
        if relaxed and not (("R" in inverse and forward.get("ellps") == "WGS84")
                            or ("R" in forward and inverse.get("ellps") == "WGS84")):
            return None
        for parameters, crs in ((inverse, terrain), (forward, source)):
            # Web Mercator uses only the semimajor radius of the ellipsoid.
            parameters["R"] = Fraction(parameters.get("R", str(crs.ellipsoid.semi_major_metre)))
            parameters.pop("ellps", None)
    elif relaxed:
        return None
    if inverse != forward:
        return None
    x, y = ((end - start) / source_unit for start, end in zip(terrain_offset, source_offset))
    return scale, x, y


def terrain_to_source_pixels(source, terrain, *, crs_affine=None):
    """Map terrain corners to source pixels using the stored affine coefficients."""
    source_values = tuple(source)[:6]
    terrain_values = tuple(terrain)[:6]
    if crs_affine is not None and crs_affine != (1, 0, 0):
        # Normalize the affine's authored decimal coordinates before taking
        # the exact intersection. Binary rounding during unit conversion or
        # origin shifts can otherwise move a boundary by a last-place digit.
        source_values = tuple(Fraction(str(value)) for value in source_values)
        scale, offset_x, offset_y = crs_affine
        terrain_values = [Fraction(str(value)) * scale for value in terrain_values]
        terrain_values[2] += offset_x
        terrain_values[5] += offset_y
    a, b, c, d, e, f = map(Fraction, source_values)
    determinant = a * e - b * d
    if determinant == 0:
        raise ValueError("categorical raster requires an invertible source affine")

    dst_a, dst_b, dst_c, dst_d, dst_e, dst_f = map(Fraction, terrain_values)
    if dst_a * dst_e == dst_b * dst_d:
        raise ValueError("categorical raster requires an invertible terrain affine")
    x = dst_c - c
    y = dst_f - f
    return (
        (e * dst_a - b * dst_d) / determinant, (e * dst_b - b * dst_e) / determinant,
        (e * x - b * y) / determinant,
        (a * dst_d - d * dst_a) / determinant, (a * dst_e - d * dst_b) / determinant,
        (a * y - d * x) / determinant,
    )


def _clip(polygon, axis, edge, direction):
    """Clip a convex polygon to one side of a source-pixel grid line."""
    if not polygon:
        return []
    result = []
    previous = polygon[-1]
    before = direction * (previous[axis] - edge)
    for point in polygon:
        after = direction * (point[axis] - edge)
        if (before < 0 < after) or (after < 0 < before):
            t = before / (before - after)
            crossing = [p + t * (q - p) for p, q in zip(previous, point)]
            crossing[axis] = edge
            result.append(tuple(crossing))
        if after >= 0:
            result.append(point)
        previous, before = point, after
    return result


def _twice_area(polygon):
    """Keep clipped and full-cell areas in the same units without rounding."""
    return abs(sum(x * q - y * p for (x, y), (p, q) in zip(polygon, polygon[1:] + polygon[:1])))


def _raster_strips(shape, polygon):
    height, width = shape
    first = max(0, floor(min(y for _, y in polygon)))
    stop = min(height, ceil(max(y for _, y in polygon)))
    yield from _clipped_strips(polygon, width, ((row, row, row + 1) for row in range(first, stop)))


def _clipped_strips(polygon, width, rows):
    for row, lower, upper in rows:
        strip = _clip(_clip(polygon, 1, lower, 1), 1, upper, -1)
        if strip:
            left = max(0, floor(min(x for x, _ in strip)))
            right = min(width, ceil(max(x for x, _ in strip)))
            if left < right:
                yield row, strip, left, right


def _clipped_classes(indices, row, strip, start, stop):
    for col in range(start, stop):
        index = int(indices[row, col])
        if index:
            yield col, index, _clip(_clip(strip, 0, col, 1), 0, col + 1, -1)


def _footprint_coverage(indices, footprint):
    coverage = defaultdict(int)
    for row, strip, start, stop in _raster_strips(indices.shape, footprint):
        # Convexity gives a run of whole cells from the intervals at the
        # two strip edges. Only the remaining cells need polygon clipping.
        top = [x for x, y in strip if y == row]
        bottom = [x for x, y in strip if y == row + 1]
        whole_start = whole_stop = start
        if top and bottom:
            whole_start = min(stop, max(start, ceil(max(min(top), min(bottom)))))
            whole_stop = max(whole_start, min(stop, floor(min(max(top), max(bottom)))))
            classes, counts = np.unique(indices[row, whole_start:whole_stop], return_counts=True)
            for class_index, count in zip(classes, counts):
                if class_index:
                    coverage[int(class_index)] += 2 * int(count)

        for left, right in ((start, whole_start), (whole_stop, stop)):
            for _, index, cell in _clipped_classes(indices, row, strip, left, right):
                if area := _twice_area(cell):
                    coverage[index] += area
    return coverage


def _level_grids(shape, start=0):
    height, width = shape
    for level in range(start, (max(shape) - 1).bit_length() + 1):
        block = 1 << level
        yield block, np.zeros(((height + block - 1) // block, (width + block - 1) // block), dtype=np.uint32)


def _classify_footprints(shape, classify):
    height, width = shape
    for step, result in _level_grids(shape):
        for row, col in np.ndindex(result.shape):
            left, top = col * step, row * step
            right, bottom = min(left + step, width), min(top + step, height)
            result[row, col] = classify(((left, top), (right, top), (right, bottom), (left, bottom)))
        yield result


def _count_priority_blocks(indices, block, result, bins, priority, minimum):
    """Pack each (block, class) pair into a separate histogram bin."""
    # Keep both the source IDs and the histogram at most 2**18 entries per
    # tile. Partial blocks on the right and bottom have no padded votes.
    side = int(sqrt((1 << 18) // max(bins, block * block)))
    for row in range(0, result.shape[0], side):
        for col in range(0, result.shape[1], side):
            tile = result[row:row + side, col:col + side]
            source = indices[row * block:(row + side) * block, col * block:(col + side) * block]
            rows = np.arange(source.shape[0]) // block
            cols = np.arange(source.shape[1]) // block
            offsets = (rows[:, None] * tile.shape[1] + cols) * bins
            counts = np.bincount((offsets + source).ravel(), minlength=tile.size * bins)
            counts = counts.reshape(tile.size, bins)
            counts[:, 0] = 0
            # argmax keeps the first class on ties and returns zero for an
            # empty block. Write the first declared priority last so it wins.
            winners = counts.argmax(axis=1)
            valid = np.maximum(counts.sum(axis=1), 1)
            for index in reversed(priority):
                if 0 < index < bins:
                    votes = counts[:, index]
                    winners[(votes > 0) & (votes / valid >= minimum)] = index
            tile[:] = winners.reshape(tile.shape)


def aligned_priority_levels(indices, priority, minimum):
    """Reduce blocks of original cells above the aligned base level."""
    bins = int(indices.max(initial=0)) + 1
    for block, result in _level_grids(indices.shape, start=1):
        # Dense palette indices are normally small. Retain the sparse
        # reduction for large IDs or a block larger than one tile.
        if indices.dtype == np.uint32 and bins <= 257 and block <= 512:
            _count_priority_blocks(indices, block, result, bins, priority, minimum)
            yield result
            continue
        for row, column in np.ndindex(result.shape):
            top, left = row * block, column * block
            classes, counts = np.unique(indices[top:top + block, left:left + block], return_counts=True)
            coverage = {int(index): int(count) for index, count in zip(classes, counts) if index}
            result[row, column] = _coverage_winner(coverage, priority, minimum)
        yield result


def _axis_edges(scale, offset, source_size, terrain_size, step, denominator):
    edges = [*range(0, terrain_size, step), terrain_size]
    stride = int(scale * denominator)
    origin = int(offset * denominator)
    limit = source_size * denominator
    ticks = np.fromiter(
        (min(limit, max(0, origin + edge * stride)) for edge in edges),
        dtype=np.int64, count=len(edges),
    )
    index, remainder = np.divmod(ticks, denominator)
    return index, np.minimum(index + 1, source_size), remainder


def _axis_categorical_levels(indices, shape, transform, denominators, priority=(), minimum=None):
    """Integrate axis-parallel rectangles in integer multiples of source-cell area."""
    a, _, c, _, e, f = transform
    dx, dy = denominators
    height, width = indices.shape
    classes = np.unique(indices)
    classes = classes[classes != 0]
    ranks = {index: rank for rank, index in enumerate(priority)}
    prefix = np.zeros((height + 1, width + 1), dtype=np.int64)
    for step, result in _level_grids(shape):
        x0, x1, rx = _axis_edges(a, c, width, shape[1], step, dx)
        y0, y1, ry = _axis_edges(e, f, height, shape[0], step, dy)
        best = np.zeros(result.shape, dtype=np.int64)

        # The cumulative area at an arbitrary edge is bilinear inside a
        # source cell. Integer edge residues keep that interpolation exact.
        def at_rows(rows):
            left = prefix[rows[:, None], x0]
            right = prefix[rows[:, None], x1]
            return left * dx + (right - left) * rx

        def areas(mask):
            np.cumsum(mask, axis=0, dtype=np.int64, out=prefix[1:, 1:])
            np.cumsum(prefix[1:, 1:], axis=1, out=prefix[1:, 1:])
            lower, upper = at_rows(y0), at_rows(y1)
            cumulative = lower * dy + (upper - lower) * ry[:, None]
            return np.abs(np.diff(np.diff(cumulative, axis=1), axis=0))

        if priority:
            valid = areas(indices != 0)
            valid[valid == 0] = 1  # Empty cells cannot have a positive class area.
            rank = np.full(result.shape, len(priority), dtype=np.intp)
        for index in classes:
            covered = areas(indices == index)
            better = covered > best
            if priority:
                # Ordinary ties retain the lowest ID. A qualifying priority
                # class wins in declaration order, independent of ID order.
                better &= rank == len(priority)
                if index in ranks:
                    wins = (covered > 0) & (rank > ranks[index]) & (covered / valid >= minimum)
                    rank[wins] = ranks[index]
                    better |= wins
            result[better] = index
            best[better] = covered[better]
        yield result


def affine_categorical_levels(indices, shape, transform, priority=(), minimum=None):
    """Reduce each terrain level independently against the original source."""
    a, b, c, d, e, f = transform
    if not (b or d) and all(hasattr(value, "denominator") for value in (a, c, e, f)):
        dx = lcm(a.denominator, c.denominator)
        dy = lcm(e.denominator, f.denominator)
        # The prefix can include the entire source, even for a tiny target
        # footprint. Use arbitrary-precision overlap if its bound is too large.
        bound = indices.size * dx * dy
        # A priority threshold compares a correctly rounded ratio. Both
        # integer operands must convert to binary64 without rounding first.
        eligible = bound <= np.iinfo(np.int64).max
        if priority:
            # Keep clipping for very large grids or palettes. Prefixes use
            # one source table and several destination-sized corner arrays.
            source_cells = (indices.shape[0] + 1) * (indices.shape[1] + 1)
            target_cells = (shape[0] + 1) * (shape[1] + 1)
            eligible = (bound <= 2**53 and 16 * source_cells + 96 * target_cells <= 128 * 1024**2
                        and indices.max(initial=0) <= 128)
        if eligible:
            yield from _axis_categorical_levels(indices, shape, transform, (dx, dy), priority, minimum)
            return

    def source_corner(x, y):
        return a * x + b * y + c, d * x + e * y + f

    def classify(corners):
        footprint = [source_corner(x, y) for x, y in corners]
        return _coverage_winner(_footprint_coverage(indices, footprint), priority, minimum)

    yield from _classify_footprints(shape, classify)


def _web_mercator_polygon_area(polygon, nodes, weights, max_span):
    """Integrate source-latitude area inside a convex projected polygon."""
    if len(polygon) < 3:
        return 0.0
    edges = [(p, q) for p, q in pairwise([*polygon, polygon[0]]) if p[1] != q[1]]
    areas = []
    for low, high in pairwise(sorted({y for _, y in polygon})):
        # Between consecutive vertices, both polygon sides are linear in y.
        sides = [(p, q) for p, q in edges if min(p[1], q[1]) <= low and max(p[1], q[1]) >= high]
        if len(sides) < 2:
            continue
        parts = ceil((high - low) / max_span)
        for start, end in pairwise(np.linspace(low, high, parts + 1)):
            half = (end - start) / 2
            y = start + half * (1 + nodes)
            x = [p[0] + (y - p[1]) * ((q[0] - p[0]) / (q[1] - p[1])) for p, q in sides]
            width = np.max(x, axis=0) - np.min(x, axis=0)
            # The inverse spherical Mercator latitude has derivative sech(y).
            areas.append(half * fsum(w * dx / cosh(ordinate) for w, dx, ordinate in zip(weights, width, y)))
    return fsum(areas)


def rotated_web_mercator_categorical_levels(indices, shape, source, terrain, priority, minimum):
    """Return a source-coordinate reducer for an axis-aligned WGS84 grid in EPSG:3857."""
    if source.b or source.d or not (terrain.b or terrain.d):
        return None
    height, width = indices.shape
    latitude_edges = source.f + source.e * np.arange(height + 1)
    longitude_bounds = (source.c, source.c + source.a * width)
    radius = _WEB_MERCATOR_RADIUS_METRES
    if (np.max(np.abs(latitude_edges)) >= 90 or max(map(abs, longitude_bounds)) > 180
            or any(abs((terrain * (x, y))[0]) > pi * radius for x in (0, shape[1]) for y in (0, shape[0]))):
        return None
    if source.a == 0 or source.e == 0 or terrain.a * terrain.e == terrain.b * terrain.d:
        raise ValueError("categorical raster requires invertible source and terrain affines")

    descending_latitude = source.e < 0
    y_edges = np.arcsinh(np.tan(np.deg2rad(latitude_edges)))
    if descending_latitude:
        y_edges = y_edges[::-1]
    x_unit = radius * radians(source.a)
    x_origin = radius * radians(source.c)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    disk_radius = pi / 4
    # The 8-point rule integrates a linear width times a degree-14 Taylor
    # polynomial exactly. On a complex disk of radius pi/4, |sech| is at
    # most sqrt(2)*exp(radius) times its center value. For intervals with
    # half-width h <= radius/2 the relative quadrature tail is bounded by
    # 4*sqrt(2)*exp(1.5*radius)*(h/radius)**15. Keep it below f64 epsilon.
    max_span = 2 * disk_radius * (np.finfo(float).eps / (4 * sqrt(2) * exp(1.5 * disk_radius))) ** (1 / 15)

    def classify(lattice):
        corners = [terrain * corner for corner in lattice]
        footprint = [((x - x_origin) / x_unit, y / radius) for x, y in corners]
        first = max(0, y_edges.searchsorted(min(y for _, y in footprint), side="right") - 1)
        stop = min(height, y_edges.searchsorted(max(y for _, y in footprint), side="left"))
        areas = defaultdict(list)
        latitude_strips = ((j, y_edges[j], y_edges[j + 1]) for j in range(first, stop))
        for j, strip, start, end in _clipped_strips(footprint, width, latitude_strips):
            i = height - 1 - j if descending_latitude else j
            for _, index, cell in _clipped_classes(indices, i, strip, start, end):
                if area := _web_mercator_polygon_area(cell, nodes, weights, max_span):
                    areas[index].append(area)
        coverage = {index: fsum(parts) for index, parts in areas.items()}
        return _coverage_winner(coverage, priority, minimum)

    return _classify_footprints(shape, classify)


class DiscontinuousFootprint(ValueError):
    """A source-coordinate footprint crosses the projection's domain boundary."""


def _signed_polygon_coverage(indices, polygon):
    """Clip a source outline to the original cells and retain its orientation."""
    areas = defaultdict(list)
    for row, strip, start, end in _raster_strips(indices.shape, polygon):
        for col, index, cell in _clipped_classes(indices, row, strip, start, end):
            # Translate before taking the determinant to avoid losing
            # small overlaps far from the raster origin.
            local = [(x - col, y - row) for x, y in cell]
            area = fsum(x * q - y * p for (x, y), (p, q) in zip(local, local[1:] + local[:1])) / 2
            if area:
                areas[index].append(area)
    return {index: fsum(parts) for index, parts in areas.items()}


def _resolved_vote(coverage, priority, minimum, uncertainty):
    """Return a winner only when the ordering survives the area uncertainty."""
    total = fsum(coverage.values())
    for index in priority:
        area = coverage.get(index, 0)
        margin = area - minimum * total
        allowance = (1 + minimum) * uncertainty
        if area > uncertainty and margin > allowance:
            return index
        if margin >= -allowance:
            return None
    winner = _coverage_winner(coverage, (), None)
    if winner:
        runner_up = max((area for index, area in coverage.items() if index != winner), default=0)
        if coverage[winner] - runner_up > 2 * uncertainty:
            return winner
    return None


def _rounded_vote(coverage, priority, minimum, precision):
    """Apply the inclusive priority threshold and lowest-ID rule at working precision."""
    total = fsum(coverage.values())
    for index in priority:
        area = coverage.get(index, 0)
        margin = area - minimum * total
        if area > 0 and margin >= -precision:
            return index, (index,) if abs(margin) <= precision else ()
    best = max(coverage.values(), default=0)
    tied = tuple(sorted(index for index, area in coverage.items() if best - area <= precision))
    if len(tied) > 1:
        return tied[0], tied
    return (tied[0] if tied else 0), ()


def _source_outline_copies(outline, period_step, shape, margin=0):
    """Return the longitude copies whose extent can touch the source grid."""
    if period_step is None:
        yield outline
        return
    lower = np.min(outline, axis=0) - margin
    upper = np.max(outline, axis=0) + margin
    intervals = []
    for minimum, maximum, period, size in zip(lower, upper, period_step, shape[::-1]):
        if period == 0:
            if maximum < 0 or minimum > size:
                return
            continue
        intervals.append(sorted((-maximum / period, (size - minimum) / period)))
    start = ceil(max(interval[0] for interval in intervals))
    stop = floor(min(interval[1] for interval in intervals))
    for turn in range(start, stop + 1):
        yield outline if turn == 0 else outline + turn * period_step


def _outline_boundary_classes(indices, outline, margin):
    """Find classes that could gain coverage from movement of the outline."""
    neighbor = np.roll(outline, -1, axis=0)
    lower = np.floor(np.minimum(outline, neighbor) - margin)
    upper = np.ceil(np.maximum(outline, neighbor) + margin)
    limits = indices.shape[::-1]
    possible = set()
    for (x0, y0), (x1, y1) in zip(np.clip(lower, 0, limits).astype(np.int64),
                                     np.clip(upper, 0, limits).astype(np.int64)):
        possible.update(np.unique(indices[y0:y1, x0:x1]))
    return possible


def _curved_footprint_class(indices, pieces, project, priority, minimum, *, clip_outlines=None):
    # Bisect the terrain perimeter and sum the unsigned areas swept by
    # corresponding source chords. Alternating curvature cannot cancel here.
    previous_sweep = None
    previous_tie = ()
    while True:
        all_areas = defaultdict(list)
        refined_pieces = []
        sampled_outlines = []
        sweep = precision = 0.0
        for corners, metadata in pieces:
            end = np.roll(corners, -1, axis=0)
            midpoint = corners + (end - corners) / 2
            refined_corners = np.stack((corners, midpoint), axis=1).reshape(-1, 2)
            refined_pieces.append((refined_corners, metadata))
            curve, closure, coordinate_spacing, period_step = project(refined_corners, metadata)
            boundary, middle = curve[::2], curve[1::2]
            following = np.roll(boundary, -1, axis=0)
            if closure is not None:
                following[-1] = closure[0]
            chord = following - boundary
            delta = middle - boundary
            sweep += fsum(abs(chord[:, 0] * delta[:, 1] - chord[:, 1] * delta[:, 0])) / 2
            refined = curve if closure is None else np.vstack((curve, closure))
            deviation = np.max(np.abs(delta - chord / 2))
            sampled_outlines.append((refined, period_step, deviation))
            signed_areas = defaultdict(list)
            for outline in _source_outline_copies(refined, period_step, indices.shape):
                polygon = list(map(tuple, outline))
                polygons = (polygon,) if clip_outlines is None else clip_outlines(polygon, metadata)
                for clipped in polygons:
                    for index, area in _signed_polygon_coverage(indices, clipped).items():
                        signed_areas[index].append(area)
            # A winding closure can place opposite orientations of the
            # same region in neighbouring turns. Cancel them before taking
            # the area of this piece.
            for index, areas in signed_areas.items():
                if area := abs(fsum(areas)):
                    all_areas[index].append(area)
            # Account for one representable step of displacement along the
            # entire outline, including a closure at a pole.
            length = fsum(np.abs(np.roll(refined, -1, axis=0) - refined).ravel())
            precision += coordinate_spacing * length
        coverage = {index: fsum(parts) for index, parts in all_areas.items()}

        rounded, tie = _rounded_vote(coverage, priority, minimum, precision)
        if sweep <= precision:
            return rounded

        if previous_sweep is not None and sweep <= previous_sweep / 2:
            # For a smooth boundary, bisecting each chord reduces the leading
            # area error by four. Wait for geometric convergence and use the
            # full last swept area as the residual estimate.
            candidates = priority
            if priority or not coverage:
                possible = set(coverage)
                for refined, period_step, deviation in sampled_outlines:
                    for outline in _source_outline_copies(refined, period_step, indices.shape, deviation):
                        possible.update(_outline_boundary_classes(indices, outline, deviation))
                possible.discard(0)
                if not coverage and not possible:
                    return 0
                candidates = tuple(index for index in priority if index in possible)
            winner = _resolved_vote(coverage, candidates, minimum, sweep)
            if winner is not None:
                return winner
            # A vote can stay tied while the outline's total area changes,
            # for example on the central meridian of Transverse Mercator.
            # Require the same indistinguishable comparison on both outlines.
            if tie and tie == previous_tie:
                return rounded
        pieces = refined_pieces
        previous_sweep = sweep
        previous_tie = tie


def _cylindrical_x_period(crs):
    from pyproj import Transformer

    conversion = crs.coordinate_operation
    if conversion is None or conversion.method_auth_name != "EPSG":
        return None
    # Web Mercator, Mercator variants A and B and spherical Mercator,
    # Equidistant Cylindrical, and Lambert Cylindrical Equal Area.
    if conversion.method_code not in ("1024", "9804", "9805", "9841", "1028", "1029", "9834", "9835"):
        return None
    geodetic = crs.geodetic_crs
    longitude = next((axis for axis in geodetic.axis_info if axis.direction in ("east", "west")), None)
    origin = next((parameter for parameter in conversion.params if parameter.code == "8802"), None)
    if longitude is None or origin is None:
        return None
    centre = origin.value * origin.unit_conversion_factor / longitude.unit_conversion_factor
    quarter = (pi / 2) / longitude.unit_conversion_factor
    project = Transformer.from_crs(geodetic, crs, always_xy=True)
    west, east = project.transform([centre - quarter, centre + quarter], [0, 0])[0]
    # The easting is linear in longitude, so doubling this seam-free
    # half turn gives the period in the active PROJ implementation's units.
    period = 2 * abs(east - west)
    return period if np.isfinite(period) and period > 0 else None


def _split_geographic_edges(corners, longitude_period):
    # The direction of an exact half turn is ambiguous after projection
    # wraps the returned coordinate. Sample the authored direction first.
    edges = np.roll(corners, -1, axis=0) - corners
    segments = np.floor(np.abs(edges[:, 0]) / (longitude_period / 2)).astype(np.int64) + 1
    if np.all(segments == 1):
        return corners
    return np.concatenate([
        point + (np.arange(count) / count)[:, None] * edge
        for point, edge, count in zip(corners, edges, segments)
    ])


def _cylindrical_latitude_support(operation, source, shape):
    """Find the geographic latitude interval of a finite source raster."""
    from pyproj.enums import TransformDirection

    height, width = shape
    northing = [source.d * col + source.e * row + source.f
                for col, row in ((0, 0), (width, 0), (width, height), (0, height))]
    # With a shared geodetic CRS, longitude has no effect on the northing
    # of these cylindrical projections.
    easting, _ = operation.transform(0, 0)
    _, latitudes = operation.transform([easting, easting], [min(northing), max(northing)],
                                       direction=TransformDirection.INVERSE)
    return sorted(latitudes)


class _OrthographicChart(NamedTuple):
    origin: np.ndarray
    radii: np.ndarray
    central_lon: float
    longitude_unit: float
    latitude_unit: float
    sin_centre: float
    cos_centre: float
    polar_ratio: float
    northing_ratio: float


def _projected_geodetic_parameters(terrain, source, methods):
    conversion = terrain.coordinate_operation
    if (not source.is_geographic or conversion is None or conversion.method_auth_name != "EPSG"
            or conversion.method_code not in methods
            or not terrain.geodetic_crs.equals(source, ignore_axis_order=True)):
        return None
    params = {p.code: p.value * p.unit_conversion_factor for p in conversion.params}
    if not {"8801", "8802", "8806", "8807"}.issubset(params):
        return None
    linear_units = {axis.direction: axis.unit_conversion_factor for axis in terrain.axis_info}
    angular_units = {axis.direction: axis.unit_conversion_factor for axis in source.axis_info}
    if not {"east", "north"}.issubset(angular_units):
        return None
    axes = terrain.axis_info
    if {"east", "north"}.issubset(linear_units):
        metres = np.array([linear_units["east"], linear_units["north"]])
    elif (conversion.method_code in ("1027", "1125", "9820") and abs(params["8801"]) == pi / 2
          and [axis.abbrev for axis in axes] == ["E", "N"]):
        # Both EPSG polar axes can face away from the pole. The conventional
        # projected coordinates are still easting followed by northing.
        metres = np.array([axis.unit_conversion_factor for axis in axes])
    else:
        return None
    return conversion.method_code, params, metres, angular_units["east"], angular_units["north"]


def _orthographic_chart(terrain, source):
    definition = _projected_geodetic_parameters(terrain, source, ("9840",))
    if definition is None:
        return None
    _, params, metres, longitude_unit, latitude_unit = definition
    latitude = params["8801"]
    sin_centre = sin(latitude)
    cos_centre = 0.0 if abs(latitude) == pi / 2 else cos(latitude)
    ellipsoid = terrain.ellipsoid
    polar_ratio = ellipsoid.semi_minor_metre / ellipsoid.semi_major_metre
    eccentricity_squared = 1 - polar_ratio ** 2
    northing_ratio = sqrt(1 - eccentricity_squared * cos_centre ** 2)
    # EPSG:9840's origin is on the ellipsoid. The projected geocentric
    # centre of its silhouette is displaced from that tangency point.
    centre_northing = (ellipsoid.semi_major_metre * eccentricity_squared * sin_centre * cos_centre
                       / sqrt(1 - eccentricity_squared * sin_centre ** 2))
    origin = np.array([params["8806"], params["8807"] + centre_northing]) / metres
    radii = ellipsoid.semi_major_metre * np.array([1, northing_ratio]) / metres
    return _OrthographicChart(origin, radii, params["8802"], longitude_unit, latitude_unit,
                              sin_centre, cos_centre, polar_ratio, northing_ratio)


def _unit_disk_outline(polygon):
    """Expose each intersection with the normalized visible disk to refinement."""
    polygon = _clip(_clip(polygon, 1, -1, 1), 1, 1, -1)
    if len(polygon) < 3 or not _twice_area(polygon):
        return None
    points = np.asarray(polygon)
    edges = np.roll(points, -1, axis=0) - points
    vertices = []
    intersects = False
    for start, edge in zip(points, edges):
        vertices.append(start)
        length_squared = edge @ edge
        if not length_squared:
            continue
        t = -(start @ edge) / length_squared
        closest = start + np.clip(t, 0, 1) * edge
        intersects |= closest @ closest < 1
        line_nearest = start + t * edge
        span = 1 - line_nearest @ line_nearest
        if span > 0:
            half = sqrt(span / length_squared)
            vertices.extend(start + step * edge for step in (t - half, t + half) if 0 < step < 1)
    # A footprint containing the disk has no edge inside it.
    centre_sides = edges[:, 1] * points[:, 0] - edges[:, 0] * points[:, 1]
    if not intersects and not (np.all(centre_sides >= 0) or np.all(centre_sides <= 0)):
        return None
    return np.asarray(vertices)


def _orthographic_footprint(corners, chart, pole=None):
    local = (corners - chart.origin) / chart.radii
    if np.all(np.sum(local * local, axis=1) < 1):
        return corners
    vertices = _unit_disk_outline(list(map(tuple, local)))
    if vertices is None:
        return None
    result = vertices * chart.radii + chart.origin
    if pole is not None:
        local_pole = (pole - chart.origin) / chart.radii
        result[np.all(vertices == local_pole, axis=1)] = pole
    return result


def _orthographic_source_coordinates(points, chart):
    x, y = ((points - chart.origin) / chart.radii).T
    y = np.clip(y, -1, 1)
    extent = np.sqrt((1 - y) * (1 + y))
    if chart.sin_centre == 0:
        # The signed limits at the equatorial horizon's two poles trace the
        # full visible longitude along the pole row.
        sine = np.divide(x, extent, out=np.sign(x), where=extent != 0)
        longitude = np.arcsin(np.clip(sine, -1, 1))
        latitude = np.arctan2(y, chart.polar_ratio * extent)
    else:
        x = np.clip(x, -extent, extent)
        # Intersect the viewing ray with the ellipsoid. The front root
        # consists of a northing-dependent midpoint and half its chord.
        q = chart.polar_ratio ** 2
        depth_scale = chart.northing_ratio / chart.polar_ratio
        y = y * chart.northing_ratio
        midpoint = -y * chart.sin_centre * chart.cos_centre * (1 / q - 1) / depth_scale ** 2
        half_chord = np.sqrt((extent - np.abs(x)) * (extent + np.abs(x))) / depth_scale
        depth = midpoint + half_chord
        along_meridian = depth * chart.cos_centre - y * chart.sin_centre
        north = y * chart.cos_centre + depth * chart.sin_centre
        longitude = np.arctan2(x, along_meridian)
        latitude = np.arctan2(north / q, np.hypot(x, along_meridian))
    return (chart.central_lon + longitude) / chart.longitude_unit, latitude / chart.latitude_unit


def _orthographic_pole_longitudes(directions, chart):
    x, y = (directions / chart.radii).T
    meridian = -y * chart.northing_ratio / chart.sin_centre
    return (chart.central_lon + np.arctan2(x, meridian)) / chart.longitude_unit


class _AzimuthalChart(NamedTuple):
    origin: np.ndarray
    radii: np.ndarray
    central_lon: float
    central_lat: float
    longitude_unit: float
    latitude_unit: float
    equal_area: bool
    eccentricity: float
    polar_q: float
    meridian_geodesic: "Geod | None" = None
    meridian_length: float = 0.0
    second_eccentricity_squared: float = 0.0
    reduced_latitude_cosine: float = 0.0


def _authalic_gap(sine_gap, eccentricity):
    """Evaluate q(pole) - q(latitude) without subtracting nearly equal q values."""
    s = 1 - sine_gap
    e2 = eccentricity * eccentricity
    return (sine_gap * (1 + e2 * s) / (1 - e2 * s * s)
            + ((1 - e2) / eccentricity) * np.arctanh(eccentricity * sine_gap / (1 - e2 * s)))


def _authalic_latitude(latitude, eccentricity, polar_q):
    if latitude == 0:
        return 0.0
    sine_gap = 2 * sin((pi / 2 - abs(latitude)) / 2) ** 2
    gap = _authalic_gap(sine_gap, eccentricity)
    return copysign(pi / 2 - 2 * np.arcsin(sqrt(gap / (2 * polar_q))), latitude)


def _geodetic_latitudes(authalic, eccentricity, polar_q):
    if not eccentricity:
        return authalic
    target = 2 * polar_q * np.sin((pi / 2 - np.abs(authalic)) / 2) ** 2
    lower = np.where(authalic == 0, 1.0, 0.0)
    upper = np.where(np.abs(authalic) == pi / 2, 0.0, 1.0)
    # q is monotone. Stop when the bracket cannot be subdivided in the
    # working representation rather than fixing an angular tolerance.
    while True:
        middle = (lower + upper) / 2
        active = (middle > lower) & (middle < upper)
        if not np.any(active):
            break
        estimate = _authalic_gap(middle, eccentricity)
        lower = np.where(active & (estimate <= target), middle, lower)
        upper = np.where(active & (estimate >= target), middle, upper)
    latitude = pi / 2 - 2 * np.arcsin(np.sqrt(middle / 2))
    return np.copysign(latitude, authalic)


def _azimuthal_origin(params, metres):
    return np.array([params["8806"], params["8807"]]) / metres


def _half_meridian(geodesic):
    # The routes via the two poles sum to a full meridian on a rotational
    # ellipsoid. The shorter of the routes bounds all shortest
    # geodesics between a pair of points.
    return 2 * geodesic.inv(0.0, 0.0, 0.0, 90.0)[2]


def _azimuthal_chart(terrain, source):
    definition = _projected_geodetic_parameters(terrain, source, ("1125", "1027", "9820"))
    if definition is None:
        return None
    method, params, metres, longitude_unit, latitude_unit = definition
    equal_area = method != "1125"
    origin = _azimuthal_origin(params, metres)
    major = terrain.ellipsoid.semi_major_metre
    latitude = params["8801"]
    eccentricity = polar_q = 0.0
    if not equal_area and terrain.ellipsoid.inverse_flattening:
        geodesic = terrain.get_geod()
        length = _half_meridian(geodesic)
        if abs(latitude) != pi / 2:
            second_eccentricity_squared = (geodesic.a / geodesic.b) ** 2 - 1
            # The bound on the rim's curvature used for edge intersections
            # applies to oblate ellipsoids with positive e'^2 below one.
            if not 0 < second_eccentricity_squared < 1:
                return None
            reduced_latitude = np.arctan2(geodesic.b * sin(latitude), geodesic.a * cos(latitude))
            return _AzimuthalChart(origin, length / metres, params["8802"], latitude, longitude_unit,
                                   latitude_unit, False, 0.0, 0.0, geodesic, length,
                                   second_eccentricity_squared, cos(reduced_latitude))
        return _AzimuthalChart(origin, length / metres, params["8802"], latitude, longitude_unit,
                               latitude_unit, False, 0.0, 0.0, geodesic, length)
    radii = major * (2 if equal_area else pi) / metres
    if method == "9820" and terrain.ellipsoid.inverse_flattening:
        ratio = terrain.ellipsoid.semi_minor_metre / major
        if ratio > 1:
            return None
        eccentricity = sqrt(1 - ratio * ratio)
    if eccentricity:
        polar_q = _authalic_gap(1, eccentricity)
        authalic_radius = major * sqrt(polar_q / 2)
        authalic_centre = _authalic_latitude(latitude, eccentricity, polar_q)
        stretch = 1.0
        if abs(latitude) < pi / 2:
            stretch = (major * cos(latitude) / sqrt(1 - (eccentricity * sin(latitude)) ** 2)
                       / (authalic_radius * cos(authalic_centre)))
        radii = 2 * authalic_radius * np.array([stretch, 1 / stretch]) / metres
        latitude = authalic_centre
    return _AzimuthalChart(origin, radii, params["8802"], latitude, longitude_unit, latitude_unit,
                           equal_area, eccentricity, polar_q)


def _equidistant_exterior_bound(terrain):
    geographic = terrain.geodetic_crs
    if geographic is None:
        return None
    definition = _projected_geodetic_parameters(terrain, geographic, ("1125",))
    if definition is None or not terrain.ellipsoid.inverse_flattening:
        return None
    _, params, metres, _, _ = definition
    # A direct geodesic is still defined beyond the shortest possible
    # distance. Its inverse projection has no corresponding source coverage.
    radius = _half_meridian(terrain.get_geod())
    return _azimuthal_origin(params, metres), np.nextafter(radius / metres, np.inf)


def _complete_elliptic_second_kind(parameter):
    """Evaluate the complete elliptic integral E(m) by arithmetic-geometric mean."""
    arithmetic = np.ones_like(parameter)
    geometric = np.sqrt(1 - parameter)
    correction = parameter / 2
    weight = 1
    while True:
        difference = (arithmetic - geometric) / 2
        following = arithmetic - difference
        correction += weight * difference ** 2
        if np.array_equal(arithmetic, following):
            return (pi / 2) * (1 - correction) / following
        geometric = np.minimum(following, np.sqrt(arithmetic * geometric))
        arithmetic = following
        weight *= 2


def _equidistant_domain_ratio(x, y, chart):
    """Return the distance in units of the shortest-geodesic rim along a ray."""
    distance = np.hypot(x, y)
    sine = np.divide(x, distance, out=np.zeros_like(distance), where=distance != 0)
    k2 = chart.second_eccentricity_squared * (1 - (chart.reduced_latitude_cosine * sine) ** 2)
    # Clairaut's relation determines k^2 from the initial azimuth. A
    # shortest geodesic ends on the rim at auxiliary spherical arc pi.
    # Its distance integral is 2b E(-k^2); transform to nonnegative m.
    radius = (2 * chart.meridian_geodesic.b / chart.meridian_length * np.sqrt(1 + k2)
              * _complete_elliptic_second_kind(k2 / (1 + k2)))
    return distance / radius


def _equidistant_edge_minimum(start, edge, chart):
    # In polar coordinates the rim satisfies R'' <= e'^2 R, by
    # differentiating the distance integral under the integral sign.
    # R^2 + 2(R')^2 - RR'' is therefore positive for e'^2 < 1, making
    # the domain convex. Its radial gauge is convex on each segment.
    lower, upper = 0.0, 1.0
    while True:
        delta = (upper - lower) / 3
        left, right = lower + delta, upper - delta
        if not lower < left < right < upper:
            return (lower + upper) / 2
        probes = start + np.array([left, right])[:, None] * edge
        first, second = _equidistant_domain_ratio(*probes.T, chart)
        if first <= second:
            upper = right
        if first >= second:
            lower = left


def _equidistant_rim_crossing(start, edge, inside, outside, chart):
    while True:
        middle = (inside + outside) / 2
        if middle == inside or middle == outside:
            return start + outside * edge
        if _equidistant_domain_ratio(*(start + middle * edge), chart) < 1:
            inside = middle
        else:
            outside = middle


def _equidistant_rim_outline(polygon, chart):
    """Seed edge crossings with the direction-dependent geodesic rim."""
    polygon = _clip(_clip(polygon, 1, -1, 1), 1, 1, -1)
    if len(polygon) < 3 or not _twice_area(polygon):
        return None
    points = np.asarray(polygon)
    nearest = np.maximum(np.maximum(points.min(axis=0), -points.max(axis=0)), 0)
    if np.hypot(*nearest) >= 1:
        return None
    inside = _equidistant_domain_ratio(*points.T, chart) < 1
    if inside.all():
        return points
    edges = np.roll(points, -1, axis=0) - points
    vertices, intersects = [], False
    for start, edge, first, last in zip(points, edges, inside, np.roll(inside, -1)):
        vertices.append(start)
        if first:
            middle = 0.0
        elif last:
            middle = 1.0
        else:
            if not np.any(edge):
                continue
            middle = _equidistant_edge_minimum(start, edge, chart)
            if _equidistant_domain_ratio(*(start + middle * edge), chart) >= 1:
                continue
        intersects = True
        if not first:
            vertices.append(_equidistant_rim_crossing(start, edge, middle, 0.0, chart))
        if not last:
            vertices.append(_equidistant_rim_crossing(start, edge, middle, 1.0, chart))
    # A footprint enclosing its half of the domain may have no inward edge.
    sides = edges[:, 1] * points[:, 0] - edges[:, 0] * points[:, 1]
    if not intersects and not (np.all(sides >= 0) or np.all(sides <= 0)):
        return None
    return np.asarray(vertices)


def _azimuthal_axis_poles(chart):
    poles = {}
    for sign in (-1, 1):
        if chart.second_eccentricity_squared:
            geodesic = chart.meridian_geodesic
            distance = geodesic.inv(0., chart.central_lat, 0., sign * pi / 2, radians=True)[2]
            if not distance:
                continue
            # The azimuth derivative of position at the pole is the
            # equatorial radius times the cosine of the reduced latitude.
            scale = geodesic.a * chart.reduced_latitude_cosine / distance
            poles[sign * distance / chart.meridian_length] = sign, scale
            continue
        angle = sign * pi / 2 - chart.central_lat
        if abs(angle) < pi:  # At a polar centre the opposite pole is the whole rim.
            row = sin(angle / 2) if chart.equal_area else angle / pi
            tangent_scale = 1 - row * row if chart.equal_area else np.sinc(row)
            poles[row] = sign, tangent_scale
    return poles


def _azimuthal_half_outlines(corners, chart, poles):
    polygon = list(map(tuple, (corners - chart.origin) / chart.radii))
    for sign in (-1, 1):
        half = _clip(polygon, 0, 0, sign)
        vertices = (_equidistant_rim_outline(half, chart) if chart.second_eccentricity_squared
                    else _unit_disk_outline(half))
        if vertices is None:
            continue
        outline = []
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            outline.append(start)
            if start[0] == 0 and start[1] in poles:
                outline.append(start)
            if start[0] == end[0] == 0:
                rows = (row for row in poles if min(start[1], end[1]) < row < max(start[1], end[1]))
                for row in sorted(rows, reverse=bool(end[1] < start[1])):
                    outline.extend(((0, row), (0, row)))
        # A pole's run of samples needs its neighbours on both sides.
        start = next(i for i, (x, y) in enumerate(outline) if x != 0 or y not in poles)
        yield np.asarray(outline[start:] + outline[:start]), sign


def _ellipsoidal_equidistant_coordinates(points, chart):
    x, y = np.abs(points[:, 0]), np.clip(points[:, 1], -1, 1)
    rim = _equidistant_domain_ratio(x, y, chart) >= 1
    if np.any(rim):
        # Keep each half outline continuous by clamping easting along its
        # horizontal ray. Points outside add no source area along the cut.
        lower, upper = np.zeros_like(x[rim]), x[rim].copy()
        rows = y[rim]
        while True:
            middle = (lower + upper) / 2
            active = (middle > lower) & (middle < upper)
            if not np.any(active):
                break
            inside = _equidistant_domain_ratio(middle, rows, chart) < 1
            lower = np.where(active & inside, middle, lower)
            upper = np.where(active & ~inside, middle, upper)
        x[rim] = middle
    longitude, latitude, _ = chart.meridian_geodesic.fwd(
        np.zeros_like(x), np.full_like(x, chart.central_lat), np.arctan2(x, y),
        np.hypot(x, y) * chart.meridian_length, radians=True,
    )
    latitude[rim] = -chart.central_lat
    return np.abs(longitude), latitude


def _azimuthal_source_coordinates(points, chart, poles, sign):
    if chart.second_eccentricity_squared:
        longitude, latitude = _ellipsoidal_equidistant_coordinates(points, chart)
    else:
        longitude, latitude = _circular_azimuthal_coordinates(points, chart)
    for row, (hemisphere, tangent_scale) in poles.items():
        markers = np.flatnonzero((points[:, 0] == 0) & (points[:, 1] == row))
        if markers.size:
            ends = points[[markers[0] - 1, markers[-1] + 1]] - [0, row]
            limits = np.arctan2(tangent_scale * np.abs(ends[:, 0]), -hemisphere * ends[:, 1])
            longitude[markers] = np.linspace(*limits, num=markers.size)
            latitude[markers] = hemisphere * pi / 2
    geodetic = _geodetic_latitudes(latitude, chart.eccentricity, chart.polar_q)
    return (chart.central_lon + sign * longitude) / chart.longitude_unit, geodetic / chart.latitude_unit


def _circular_azimuthal_coordinates(points, chart):
    x, y = points.T
    y = np.clip(y, -1, 1)
    extent = np.sqrt((1 - y) * (1 + y))
    # Each half maps into one geographic half of the sphere. Clamping
    # easting sends the exterior to the rim without adding source area.
    magnitude = np.abs(x)
    rim = magnitude >= extent
    x = np.minimum(magnitude, extent)
    radius = np.minimum(np.hypot(x, y), 1)
    if abs(chart.central_lat) == pi / 2:
        hemisphere = copysign(1, chart.central_lat)
        longitude = np.arctan2(x, -hemisphere * y)
        if chart.meridian_geodesic is None:
            angle = 2 * np.arcsin(radius) if chart.equal_area else pi * radius
            latitude = hemisphere * (pi / 2 - np.where(rim, pi, angle))
        else:
            _, latitude, _ = chart.meridian_geodesic.fwd(
                np.zeros_like(radius), np.full_like(radius, chart.central_lat),
                np.full_like(radius, pi if hemisphere > 0 else 0.0),
                chart.meridian_length * radius, radians=True,
            )
            latitude[rim] = -chart.central_lat
    else:
        if chart.equal_area:
            cosine = np.where(rim, -1, 1 - 2 * radius * radius)
            spread = np.where(rim, 0, 2 * np.sqrt((1 - radius) * (1 + radius)))
        else:
            cosine = np.where(rim, -1, np.cos(pi * radius))
            spread = np.where(rim, 0, pi * np.sinc(radius))
        s, c = sin(chart.central_lat), cos(chart.central_lat)
        east = x * spread
        meridian = c * cosine - s * y * spread
        north = s * cosine + c * y * spread
        longitude = np.arctan2(east, meridian)
        latitude = np.arctan2(north, np.hypot(east, meridian))
    return longitude, latitude


def _outline_touching_pole(lattice, terrain, pole_cell, pole):
    """Duplicate the pole to represent the two ends of its longitude arc."""
    corners = []
    for start, end in zip(lattice, lattice[1:] + lattice[:1]):
        if start == pole_cell:
            corners.extend((pole, pole))
        else:
            corners.append(terrain * start)
            if end != pole_cell and all(min(a, b) <= p <= max(a, b) for a, b, p in zip(start, end, pole_cell)):
                corners.extend((pole, pole))
    # Keep the run of pole points away from the start of the open array.
    if corners[0] == pole:
        corners = corners[2:] + corners[:2]
    return np.asarray(corners)


def _source_pixel_outline(x, y, inverse, projection=None):
    if projection is not None:
        x, y = projection[1](x, y)
    pixels = np.column_stack(inverse * (x, y))
    if not np.isfinite(pixels).all():
        raise DiscontinuousFootprint("categorical footprint exceeds the source coordinate range")
    # Propagate coordinate rounding through the inverse source affine.
    sx = np.max(np.spacing(np.abs(x)))
    sy = np.max(np.spacing(np.abs(y)))
    spacing = max(abs(inverse.a) * sx + abs(inverse.b) * sy + np.spacing(abs(inverse.c)),
                  abs(inverse.d) * sx + abs(inverse.e) * sy + np.spacing(abs(inverse.f)))
    return pixels, spacing + np.max(np.spacing(np.abs(pixels)))


def _regional_source_projection(crs, geographic, chart, region=None):
    from pyproj import CRS, Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.exceptions import ProjError
    from pyproj.transformer import TransformerGroup

    usage = crs.area_of_use
    if usage is None and (authority := crs.to_authority()) is not None:
        # GeoTIFF can preserve the CRS identity while omitting its usage
        # metadata. Recover the bounds only from an equivalent definition.
        published = CRS.from_authority(*authority)
        if published.equals(crs, ignore_axis_order=True):
            usage = published.area_of_use
    if usage is None:
        return None
    try:
        native = Transformer.from_crs(geographic, crs, always_xy=True, allow_ballpark=False)
        operation = native
        areas = [usage.bounds]
        if not geographic.equals(crs.geodetic_crs, ignore_axis_order=True):
            interest = AreaOfInterest(*(usage.bounds if region is None else region))
            regional = TransformerGroup(geographic, crs, always_xy=True, allow_ballpark=False,
                                        area_of_interest=interest).transformers
            if not regional or regional[0].area_of_use is None:
                return None
            operation = regional[0]
            areas.append(operation.area_of_use.bounds)
    except ProjError:
        return None

    meridian = geographic.prime_meridian
    meridian_degrees = meridian.longitude * meridian.unit_conversion_factor / radians(1)
    source_longitude_unit = None
    if crs.is_geographic:
        longitude = next((axis for axis in crs.axis_info if axis.direction == "east"), None)
        if longitude is None:
            return None
        source_longitude_unit = longitude.unit_conversion_factor

    def project(x, y):
        longitude = x * (chart.longitude_unit / radians(1)) + meridian_degrees
        latitude = y * (chart.latitude_unit / radians(1))
        for west, south, east, north in areas:
            span = east - west if east >= west else 360 + east - west
            within_lon = (longitude - west) % 360 <= span
            within_lat = (south <= latitude) & (latitude <= north)
            if not np.all(within_lon & within_lat):
                raise DiscontinuousFootprint("categorical footprint leaves the regional source projection")
        projected = operation.transform(x, y)
        # Preserve PROJ's default datum choice at every boundary sample.
        # The fixed operation also keeps the restored outline continuous.
        if operation is not native and not np.array_equal(projected, native.transform(x, y)):
            raise DiscontinuousFootprint("categorical footprint spans distinct datum operations")
        if source_longitude_unit is not None and np.ptp(projected[0]) * source_longitude_unit >= pi:
            raise DiscontinuousFootprint("categorical footprint leaves a continuous regional longitude chart")
        return projected

    # A single regional operation describes one coordinate chart.
    return None, project


def _projected_source_projection(crs, geographic, chart, source, shape):
    from pyproj import Transformer

    period = _cylindrical_x_period(crs)
    if period is None:
        conversion = crs.coordinate_operation
        if conversion is not None and conversion.method_auth_name == "EPSG" and conversion.method_code == "9807":
            return _regional_source_projection(crs, geographic, chart)
        return None
    if not geographic.equals(crs.geodetic_crs, ignore_axis_order=True):
        return None
    conversion = crs.coordinate_operation
    longitude_unit = chart.longitude_unit
    operation = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    origin = next(parameter for parameter in conversion.params if parameter.code == "8802")
    centre = origin.value * origin.unit_conversion_factor / longitude_unit
    easting, northing_origin = operation.transform(centre, 0)
    east, _ = operation.transform(centre + (pi / 2) / longitude_unit, 0)
    scale = copysign(period * longitude_unit / (2 * pi), east - easting)

    def northing(latitude):
        return operation.transform(np.full_like(latitude, centre), latitude)[1]

    if conversion.method_code == "9835":
        ellipsoid = crs.ellipsoid
        eccentricity_squared = 1 - (ellipsoid.semi_minor_metre / ellipsoid.semi_major_metre) ** 2
        if eccentricity_squared > 0:
            northing = _equal_area_northing(northing, northing_origin, eccentricity_squared, chart.latitude_unit)
    height, width = shape
    y = width * source.d, height * source.e
    bottom = source.f + sum(min(0, term) for term in y)
    top = source.f + sum(max(0, term) for term in y)
    # Flatten extreme cylindrical coordinates to lines wholly outside the
    # raster. This avoids large pole coordinates masking small areas in
    # the footprint's error estimate.
    extent = top - bottom
    northing_range = bottom - extent, top + extent

    def project(x, y):
        # Linear easting preserves unwrapped longitude. Northing is
        # independent of longitude.
        return easting + (x - centre) * scale, np.clip(northing(y), *northing_range)

    return period, project


def _equal_area_northing(project, northing_origin, eccentricity_squared, latitude_unit):
    eccentricity = sqrt(eccentricity_squared)

    def authalic(latitude):
        # Express EPSG:9835's logarithm as atanh to retain both precision
        # and sign symmetry for source cells close to the equator.
        s = np.sin(latitude * latitude_unit)
        return s / (1 - eccentricity_squared * s * s) + np.arctanh(eccentricity * s) / eccentricity

    reference_latitude = np.array([(pi / 4) / latitude_unit])
    scale = ((project(reference_latitude).item() - northing_origin)
             / authalic(reference_latitude).item())

    def northing(latitude):
        return northing_origin + scale * authalic(latitude)

    return northing


def _azimuthal_levels(shape, source, terrain, chart, reduce, source_projection=None):
    poles = _azimuthal_axis_poles(chart)
    inverse = ~source
    period = 2 * pi / chart.longitude_unit
    if source_projection is not None:
        period = source_projection[0]
    period_step = None if period is None else period * np.array([inverse.a, inverse.d])

    def project(points, sign, projection=source_projection):
        x, y = _azimuthal_source_coordinates(points, chart, poles, sign)
        pixels, spacing = _source_pixel_outline(x, y, inverse, projection)
        return pixels, None, spacing, period_step if projection is source_projection else None

    def classify(lattice):
        corners = np.array([terrain * corner for corner in lattice])
        pieces = list(_azimuthal_half_outlines(corners, chart, poles))
        return reduce(pieces, project) if pieces else 0

    yield from _classify_footprints(shape, classify)


def _geographic_source_region(source, transform, shape):
    angular = {axis.direction: axis.unit_conversion_factor for axis in source.axis_info}
    if not {"east", "north"}.issubset(angular):
        return None
    height, width = shape
    corners = np.array([transform * p for p in ((0, 0), (width, 0), (width, height), (0, height))])
    corners *= np.array([angular["east"], angular["north"]]) / radians(1)
    meridian = source.prime_meridian
    corners[:, 0] += meridian.longitude * meridian.unit_conversion_factor / radians(1)
    west, south = corners.min(axis=0)
    east, north = corners.max(axis=0)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        return None
    return west, south, east, north


def _local_horizontal_grid_bounds(operation, crs, region):
    """Read the forward support of a local, geographic PROJ GeoTIFF grid."""
    import rasterio
    from pyproj import CRS
    from pyproj.exceptions import CRSError
    from rasterio.errors import RasterioIOError

    grids = [grid for step in operation.operations for grid in step.grids]
    if len(grids) != 1 or not grids[0].available:
        return None
    grid = grids[0]
    path = Path(grid.full_name)
    if path.suffix.lower() not in {".tif", ".tiff"} or not path.is_file():
        return None
    if operation.definition.split(" step ") != [
        "proj=pipeline", "proj=unitconvert xy_in=deg xy_out=rad",
        f"proj=hgridshift grids={grid.short_name}", "proj=unitconvert xy_in=rad xy_out=deg",
    ]:
        return None

    west, south, east, north = region
    bounds = []
    try:
        with rasterio.open(path) as root:
            if root.tags().get("TYPE") != "HORIZONTAL_OFFSET":
                return None
            names = root.subdatasets or [path]
        for name in names:
            with rasterio.open(name) as image:
                transform = image.transform
                if (image.tags().get("AREA_OR_POINT") != "Point" or any((transform.b, transform.d))
                        or transform.a <= 0 or transform.e >= 0 or min(image.shape) < 2):
                    return None
                left, top = transform * (.5, .5)
                right, bottom = transform * (image.width - .5, image.height - .5)
                # PROJ hgridshift expands the node extent by this tolerance.
                # Its interpolation allows ten times the relative tolerance per axis.
                # https://github.com/OSGeo/PROJ/blob/9.5.1/src/grids.cpp
                tolerance = 1e-5 * sum(image.res)
                rectangle = (left - tolerance, bottom - tolerance, right + tolerance, top + tolerance)
                left, bottom, right, top = rectangle
                if not (left < east and right > west and bottom < north and top > south):
                    continue
                if (not (-180 <= left < right <= 180 and -90 <= bottom < top <= 90)
                        or sum(image.res) > 10 * min(image.res)
                        or not image.crs or not crs.equals(CRS.from_wkt(image.crs.to_wkt()), ignore_axis_order=True)
                        or image.count < 2 or any(nodata is not None for nodata in image.nodatavals[:2])):
                    return None
                for _, window in image.block_windows(1):
                    if not np.isfinite(image.read((1, 2), window=window)).all():
                        return None
                bounds.append(rectangle)
    except (OSError, RasterioIOError, CRSError):
        return None
    return bounds


class _BoundedHorizontalGrid:
    """Extend a continuous grid shift across the rectangle used for clipping."""

    def __init__(self, operation, rectangle):
        self.operation = operation
        lower, upper = np.array(rectangle).reshape(2, 2)
        self.lower = np.nextafter(lower, upper)
        self.upper = np.nextafter(upper, lower)

    def transform(self, x, y, direction="FORWARD"):
        # Outside the region, continue the shift at the closest boundary
        # point. The reducer clips the inverse outline to the grid region.
        # Use the target coordinates as the initial guess for this inverse.
        if direction == "INVERSE":
            return x, y
        px = np.clip(x, self.lower[0], self.upper[0])
        py = np.clip(y, self.lower[1], self.upper[1])
        xx, yy = self.operation.transform(px, py)
        return x + (xx - px), y + (yy - py)


def _source_datum_partitions(crs, geographic, region):
    """Partition source coordinates where a regional datum operation is continuous."""
    from pyproj import Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.exceptions import ProjError
    from pyproj.transformer import TransformerGroup

    # Published angular operation bounds are in this source coordinate frame.
    for frame in (crs, geographic):
        units = {axis.direction: axis.unit_conversion_factor for axis in frame.axis_info}
        if len(frame.axis_info) != 2 or units != {"east": radians(1), "north": radians(1)}:
            return ()
        if frame.prime_meridian.longitude:
            return ()

    try:
        native = Transformer.from_crs(crs, geographic, always_xy=True, allow_ballpark=False)
        if native.is_network_enabled:
            return ()
        candidates = TransformerGroup(crs, geographic, always_xy=True, allow_ballpark=False,
                                      area_of_interest=AreaOfInterest(*region)).transformers
    except ProjError:
        return ()
    grid_free_steps = {"pipeline", "unitconvert", "axisswap", "push", "pop", "cart", "helmert", "noop"}
    operation_areas = []
    grid_areas = {}
    for i, operation in enumerate(candidates):
        steps = {token[5:] for token in operation.definition.split() if token.startswith("proj=")}
        if not steps or operation.area_of_use is None:
            return ()
        operation_areas.append(operation.area_of_use.bounds)
        if not steps <= grid_free_steps:
            grid_bounds = _local_horizontal_grid_bounds(operation, crs, region)
            if grid_bounds is None:
                return ()
            grid_areas[i] = grid_bounds

    west, south, east, north = region
    areas = [area for area in operation_areas if area[0] < east and west < area[2]
             and area[1] < north and south < area[3]]
    for grid_bounds in grid_areas.values():
        areas.extend(grid_bounds)
    y_edges = {south, north}
    for _, bottom, _, top in areas:
        y_edges.update(y for y in (bottom, top) if south < y < north)

    # Coalesce consecutive rectangles with the same operation and subgrid
    # membership. Each separate grid rectangle needs its own inverse outline.
    rectangles = []
    active = {}
    fractions = np.array([.25, .5, .75])
    for bottom, top in pairwise(sorted(y_edges)):
        x_edges = {west, east}
        for left, lower, right, upper in areas:
            if lower <= bottom and top <= upper:
                x_edges.update(x for x in (left, right) if west < x < east)
        row = []
        for left, right in pairwise(sorted(x_edges)):
            # Use PROJ's actual choice inside the rectangle. Its area and
            # grid membership stay constant between these boundaries.
            x, y = np.meshgrid(left + fractions * (right - left), bottom + fractions * (top - bottom))
            expected = native.transform(x, y)
            matches = [i for i, op in enumerate(candidates) if np.array_equal(expected, op.transform(x, y))]
            if len(matches) != 1 or not np.isfinite(expected).all():
                return ()
            i = matches[0]
            subgrids = tuple(j for j, (l, b, r, t) in enumerate(grid_areas.get(i, ()))
                             if l <= left and right <= r and b <= bottom and top <= t)
            key = i, subgrids
            if row and row[-1][0] == key:
                _, left, _ = row.pop()
            row.append((key, left, right))

        continued = {}
        for key, left, right in row:
            span = key, left, right
            continued[span] = (active.pop(span, (bottom, bottom))[0], top)
        rectangles.extend(((key, (left, lower, right, upper))
                           for (key, left, right), (lower, upper) in active.items()))
        active = continued
    rectangles.extend(((key, (left, lower, right, upper))
                       for (key, left, right), (lower, upper) in active.items()))

    selected = defaultdict(list)
    bounded = []
    for (i, subgrids), rectangle in rectangles:
        if subgrids:
            bounded.append((_BoundedHorizontalGrid(candidates[i], rectangle), [rectangle]))
        elif i in grid_areas:
            return ()
        else:
            selected[i].append(rectangle)
    return tuple((candidates[i], cells) for i, cells in selected.items()) + tuple(bounded)


def _invert_fixed_datum(operation, x, y):
    """Invert the actual 2D forward map, including its height convention."""
    from pyproj.enums import TransformDirection

    expected = np.column_stack((x, y))
    source = np.column_stack(operation.transform(x, y, direction=TransformDirection.INVERSE))
    predicted = np.column_stack(operation.transform(*source.T))
    if not (np.isfinite(expected).all() and np.isfinite(source).all() and np.isfinite(predicted).all()):
        raise DiscontinuousFootprint("categorical datum inverse exceeds the coordinate range")

    def distance(result):
        precision = np.spacing(np.abs(expected)) + np.spacing(np.abs(result))
        return np.maximum(np.abs(expected - result) - precision, 0).sum(axis=1)

    def accept_improvement(trial):
        forward = np.column_stack(operation.transform(*trial.T))
        candidate_error = distance(forward)
        improved = candidate_error < error
        if np.any(improved):
            source[improved], predicted[improved], error[improved] = (
                trial[improved], forward[improved], candidate_error[improved],
            )
            return True
        return False

    error = distance(predicted)
    while True:
        if not np.any(error > 0):
            return tuple(source.T)
        if accept_improvement(source + (expected - predicted)):
            continue

        # The joint correction can skip a closer representable input.
        # Check immediate neighbours before treating a residual as unresolved.
        neighbours = (np.nextafter(source, -np.inf), source.copy(), np.nextafter(source, np.inf))
        found = False
        for lon, lat in product(neighbours, repeat=2):
            trial = np.column_stack((lon[:, 0], lat[:, 1]))
            if accept_improvement(trial):
                found = True
        if not found:
            raise DiscontinuousFootprint("categorical datum inverse did not converge at coordinate precision")


def _datum_footprint_reducer(indices, source, crs, geographic, region, priority, minimum):
    partitions = _source_datum_partitions(crs, geographic, region)
    inverse = ~source

    def partitioned(pieces, project):
        def project_partition(points, partition):
            metadata, operation, _ = partition

            def project_source(x, y):
                return _invert_fixed_datum(operation, x, y)

            return project(points, metadata, (None, project_source))

        def clip_partition(polygon, partition):
            _, _, rectangles = partition
            world = [source * point for point in polygon]
            for west, south, east, north in rectangles:
                clipped = _clip(_clip(world, 0, west, 1), 0, east, -1)
                clipped = _clip(_clip(clipped, 1, south, 1), 1, north, -1)
                if clipped:
                    yield [inverse * point for point in clipped]

        pieces_by_operation = [
            (corners, (metadata, operation, rectangles))
            for (corners, metadata), (operation, rectangles) in product(pieces, partitions)
        ]
        return _curved_footprint_class(indices, pieces_by_operation, project_partition, priority, minimum,
                                       clip_outlines=clip_partition)

    def reduce(pieces, project):
        # An operation region can sit inside the footprint without
        # intersecting its perimeter. Partition before taking any vote.
        if len(partitions) > 1:
            return partitioned(pieces, project)
        try:
            return _curved_footprint_class(indices, pieces, project, priority, minimum)
        except DiscontinuousFootprint:
            if not partitions:
                raise
            return partitioned(pieces, project)

    return reduce


def _geographic_datum_identity(base, source, region):
    from pyproj import Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.exceptions import ProjError

    west, south, east, north = region
    # Compare the actual CRS operation for the complete source extent.
    # A single non-ballpark no-op leaves every source cell in the original
    # coordinates. A regional lookup or a nonidentity transform does not.
    region = AreaOfInterest(west, south, east, north)
    try:
        operation = Transformer.from_crs(base, source, always_xy=True, allow_ballpark=False, area_of_interest=region)
    except ProjError:
        return False
    method, _, _ = operation.definition.partition(" ")
    if method == "proj=noop" and operation.area_of_use is not None:
        left, bottom, right, top = operation.area_of_use.bounds
        return left <= west and south >= bottom and east <= right and north <= top
    return False


def nonlinear_categorical_levels(indices, shape, source, terrain, source_crs, terrain_crs, priority, minimum):
    """Measure source-cell areas under smooth nonlinear CRS transformations."""
    from affine import Affine
    from pyproj import CRS, Transformer
    from pyproj.enums import TransformDirection

    source_crs = CRS(source_crs.to_wkt(version="WKT2_2019"))
    terrain_crs = CRS(terrain_crs.to_wkt(version="WKT2_2019"))
    base_crs = terrain_crs.geodetic_crs
    azimuthal = _azimuthal_chart(terrain_crs, base_crs) if base_crs is not None else None
    orthographic = _orthographic_chart(terrain_crs, base_crs) if base_crs is not None else None
    direct_source = source_crs.is_geographic and base_crs is not None and base_crs.equals(source_crs, ignore_axis_order=True)
    source_projection = None
    region = None
    chart = azimuthal if azimuthal is not None else orthographic
    if chart is not None and not direct_source:
        if source_crs.is_projected:
            source_projection = _projected_source_projection(source_crs, base_crs, chart, source, indices.shape)
        elif source_crs.is_geographic:
            region = _geographic_source_region(source_crs, source, indices.shape)
            if region is not None:
                direct_source = _geographic_datum_identity(base_crs, source_crs, region)
                if not direct_source:
                    source_projection = _regional_source_projection(source_crs, base_crs, chart, region=region)

    def reduce(pieces, project):
        return _curved_footprint_class(indices, pieces, project, priority, minimum)

    if region is not None and source_projection is not None:
        reduce = _datum_footprint_reducer(indices, source, source_crs, base_crs, region, priority, minimum)
    if azimuthal is not None:
        if direct_source or source_projection is not None:
            yield from _azimuthal_levels(shape, source, terrain, azimuthal, reduce, source_projection)
            return
    inverse = ~source
    operation = Transformer.from_crs(terrain_crs, source_crs, always_xy=True)
    if not direct_source and source_projection is None:
        orthographic = None
    orthographic_source = source_projection if orthographic is not None else None
    equidistant_bound = _equidistant_exterior_bound(terrain_crs)
    x_period = None
    pole_latitudes = None
    terrain_poles = None
    source_chart = base_crs if orthographic is not None else source_crs
    if source_chart.is_geographic:
        longitude = next((axis for axis in source_chart.axis_info if axis.direction in ("east", "west")), None)
        if longitude is None:
            raise DiscontinuousFootprint("categorical source has no horizontal longitude axis")
        x_period = 2 * pi / longitude.unit_conversion_factor
        latitude = next((axis for axis in source_chart.axis_info if axis.direction in ("north", "south")), None)
        if latitude is not None:
            pole_latitudes = np.array([-1, 1]) * (pi / 2 / latitude.unit_conversion_factor)
    elif source_crs.is_projected:
        x_period = _cylindrical_x_period(source_crs)
    source_period = orthographic_source[0] if orthographic_source is not None else x_period
    period_step = None if source_period is None else source_period * np.array([inverse.a, inverse.d])
    terrain_period = None
    latitude_support = None
    if x_period is not None and source_crs.is_projected and terrain_crs.is_geographic:
        longitude = next((axis for axis in terrain_crs.axis_info if axis.direction in ("east", "west")), None)
        if longitude is not None:
            terrain_period = 2 * pi / longitude.unit_conversion_factor
        latitude = next((axis for axis in terrain_crs.axis_info if axis.direction in ("north", "south")), None)
        if latitude is not None and source_crs.geodetic_crs.equals(terrain_crs, ignore_axis_order=True):
            latitude_limit = (pi / 2) / latitude.unit_conversion_factor
            south, north = _cylindrical_latitude_support(operation, source, indices.shape)
            if -latitude_limit < south < north < latitude_limit:
                latitude_support = south, north
    inverse_terrain = ~terrain
    boundary_poles = []
    conversion = terrain_crs.coordinate_operation
    if orthographic is not None and orthographic.sin_centre:
        sign = copysign(1.0, orthographic.sin_centre)
        height = sign * orthographic.cos_centre * orthographic.polar_ratio / orthographic.northing_ratio
        pole = tuple(orthographic.origin + orthographic.radii * [0, height])
        frame = terrain_to_source_pixels(terrain, Affine.translation(*pole))
        pole_cell = frame[2], frame[5]
        latitude = sign * (pi / 2) / orthographic.latitude_unit
        boundary_poles.append((pole_cell, pole, latitude))
        terrain_poles = np.full((2, 2), np.inf)
        terrain_poles[int(sign > 0)] = pole_cell
    elif (pole_latitudes is not None and conversion is not None and conversion.method_auth_name == "EPSG"
            and conversion.method_code in ("9810", "9829", "9830")):
        # The finite pole of polar stereographic has a single projected
        # position, independent of the longitude supplied to the inverse.
        locations = np.column_stack(operation.transform(np.zeros(2), pole_latitudes,
                                                        direction=TransformDirection.INVERSE))
        quarter_turn = np.column_stack(operation.transform(np.full(2, x_period / 4), pole_latitudes,
                                                           direction=TransformDirection.INVERSE))
        for position, alternate, latitude in zip(locations, quarter_turn, pole_latitudes):
            if np.isfinite(position).all() and np.array_equal(position, alternate):
                pole = tuple(position)
                frame = terrain_to_source_pixels(terrain, Affine.translation(*pole))
                boundary_poles.append(((frame[2], frame[5]), pole, latitude))

    def transform_coordinates(points):
        if orthographic is not None:
            return _orthographic_source_coordinates(points, orthographic)
        x, y = operation.transform(*points.T)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise DiscontinuousFootprint("categorical footprint leaves the projection domain")
        return x, y

    def project(points, boundary_pole, projection=orthographic_source):
        nonlocal terrain_poles
        x, y = transform_coordinates(points)
        if boundary_pole is not None:
            pole, latitude, interior_longitude = boundary_pole
            at_pole = np.flatnonzero(np.all(points == pole, axis=1))
            # Unwrap both one-sided limits around the interior ray. The
            # interior determines the correct half turn for a straight edge.
            neighbours = [at_pole[0] - 1, at_pole[-1] + 1]
            if orthographic is not None:
                ends = _orthographic_pole_longitudes(points[neighbours] - pole, orthographic)
            else:
                ends = x[neighbours]
            half = x_period / 2
            around_interior = interior_longitude + (ends - interior_longitude + half) % x_period - half
            x[at_pole] = np.linspace(*around_interior, num=at_pole.size)
            y[at_pole] = latitude
        closure = None
        closure_spacing = 0.0
        if x_period is not None and (orthographic is None or orthographic.sin_centre):
            closed = np.unwrap(np.r_[x, x[0]], period=x_period)
            x = closed[:-1]
            winding = round((closed[-1] - closed[0]) / x_period)
            if winding:
                if abs(winding) != 1 or pole_latitudes is None:
                    raise DiscontinuousFootprint("categorical footprint has ambiguous polar winding")
                if terrain_poles is None:
                    px, py = operation.transform(np.zeros(2), pole_latitudes, direction=TransformDirection.INVERSE)
                    terrain_poles = np.full((2, 2), np.inf)
                    finite = np.isfinite(px) & np.isfinite(py)
                    terrain_poles[finite] = np.column_stack(inverse_terrain * (px[finite], py[finite]))
                lattice = np.column_stack(inverse_terrain * tuple(points.T))
                lower, upper = np.min(lattice, axis=0), np.max(lattice, axis=0)
                inside = np.all((terrain_poles > lower) & (terrain_poles < upper), axis=1)
                if np.count_nonzero(inside) != 1:
                    raise DiscontinuousFootprint("categorical footprint has no unique enclosed pole")
                pole = pole_latitudes[inside].item()
                x_end = x[0] + winding * x_period
                # Close along the enclosed latitude pole. Each shifted copy
                # then contributes only the piece inside the source raster.
                end_x, end_y = np.array([x_end, x_end, x[0]]), np.array([y[0], pole, pole])
                closure, closure_spacing = _source_pixel_outline(end_x, end_y, inverse, projection)
        pixels, spacing = _source_pixel_outline(x, y, inverse, projection)
        step = period_step if projection is orthographic_source else None
        return pixels, closure, max(spacing, closure_spacing), step

    def classify(lattice):
        (left, top), _, (right, bottom), _ = lattice
        boundary_pole = None
        for (px, py), pole, latitude in boundary_poles:
            if (left <= px <= right and top <= py <= bottom
                    and (px in (left, right) or py in (top, bottom))):
                corners = _outline_touching_pole(lattice, terrain, (px, py), pole)
                centre = terrain * ((left + right) / 2, (top + bottom) / 2)
                if orthographic is not None:
                    interior_longitude = _orthographic_pole_longitudes(np.asarray(centre) - pole, orthographic)
                else:
                    interior_longitude, _ = operation.transform(*centre)
                boundary_pole = pole, latitude, interior_longitude
                break
        if boundary_pole is None:
            corners = np.array([terrain * corner for corner in lattice])
        if equidistant_bound is not None:
            origin, radii = equidistant_bound
            lower, upper = (corners.min(axis=0) - origin) / radii, (corners.max(axis=0) - origin) / radii
            nearest = np.maximum(np.maximum(lower, -upper), 0)
            if np.hypot(*nearest) > 1:
                return 0
        if orthographic is not None:
            pole = boundary_pole[0] if boundary_pole is not None else None
            corners = _orthographic_footprint(corners, orthographic, pole)
            if corners is None:
                return 0
        if latitude_support is not None and np.max(np.abs(corners[:, 1])) > latitude_limit:
            # Clip the valid part in the authored geographic chart
            # before transforming vertices outside the projection domain.
            south, north = latitude_support
            polygon = _clip(_clip(list(map(tuple, corners)), 1, south, 1), 1, north, -1)
            if len(polygon) < 3:
                return 0
            corners = np.asarray(polygon)
            corners[:, 1] = np.clip(corners[:, 1], south, north)
        if terrain_period is not None and np.ptp(corners[:, 0]) >= terrain_period / 2:
            transform_coordinates(corners)
            corners = _split_geographic_edges(corners, terrain_period)
        return reduce([(corners, boundary_pole)], project)

    yield from _classify_footprints(shape, classify)
