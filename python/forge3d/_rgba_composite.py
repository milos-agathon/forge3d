"""Tagged RGBA at the boundaries of NumPy source-over."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


CompositingMode = Literal["legacy", "linear_light"]


def validate_compositing_mode(mode: str) -> None:
    if mode not in ("legacy", "linear_light"):
        raise ValueError("compositing_mode must be 'legacy' or 'linear_light'")


@dataclass(frozen=True)
class RgbaLayer:
    """RGBA bytes or normalized floats with declared RGB and alpha conventions.

    Alpha is always linear. Premultiplication is in the declared RGB space.
    Regions are views so drawing in a clipped region still updates its layer.
    """

    data: np.ndarray
    color_space: Literal["srgb", "linear"]
    alpha_mode: Literal["straight", "premultiplied"]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def region(self, y: slice, x: slice) -> RgbaLayer:
        return RgbaLayer(self.data[y, x], self.color_space, self.alpha_mode)


def convert_rgb(rgb: np.ndarray, source: str, target: str) -> np.ndarray:
    """Convert normalized straight RGB between sRGB and linear light."""
    if source == target:
        return rgb
    if target == "linear":
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)


def to_linear_premultiplied(
    layer: RgbaLayer, *, coverage: np.ndarray | float | None = None,
) -> RgbaLayer:
    """Convert tagged RGBA to working values, optionally scaling linear opacity."""
    if layer.color_space not in ("srgb", "linear") or layer.alpha_mode not in ("straight", "premultiplied"):
        raise ValueError("invalid RGBA conventions")
    rgba = np.asarray(layer.data, dtype=np.float64)
    if layer.data.dtype == np.uint8:
        rgba = rgba / 255.0
    if layer.color_space == "linear" and layer.alpha_mode == "premultiplied":
        if coverage is not None:
            rgba = rgba * np.asarray(coverage)[..., None]
        return RgbaLayer(rgba, "linear", "premultiplied")

    alpha = rgba[..., 3:4]
    rgb = rgba[..., :3]
    if layer.alpha_mode == "premultiplied":
        rgb = _unpremultiply(rgb, alpha)
    if coverage is not None:
        alpha = alpha * np.asarray(coverage)[..., None]
    rgb = convert_rgb(rgb, layer.color_space, "linear") * alpha
    return RgbaLayer(np.concatenate((rgb, alpha), axis=-1), "linear", "premultiplied")


def _working_data(layer: RgbaLayer) -> np.ndarray:
    if (layer.color_space, layer.alpha_mode) != ("linear", "premultiplied"):
        raise ValueError("operation requires linear premultiplied RGBA; convert the layer first")
    if layer.data.dtype != np.float64:
        raise ValueError("linear premultiplied working data must be float64")
    return layer.data


def display_working_layer(image: RgbaLayer | np.ndarray) -> RgbaLayer:
    """Accept a retained display accumulator or a straight sRGB8 input."""
    if isinstance(image, RgbaLayer):
        _working_data(image)
        return image
    return to_linear_premultiplied(RgbaLayer(image, "srgb", "straight"))


def display_result(layer: RgbaLayer, original: RgbaLayer | np.ndarray) -> RgbaLayer | np.ndarray:
    """Keep float inputs in working space; byte callers own an encode boundary."""
    return layer if isinstance(original, RgbaLayer) else to_srgb8(layer).data


def over(source: RgbaLayer, destination: RgbaLayer) -> RgbaLayer:
    """Source-over of linear premultiplied samples, without quantization."""
    src = _working_data(source)
    dst = _working_data(destination)
    return RgbaLayer(src + dst * (1.0 - src[..., 3:4]), "linear", "premultiplied")


def over_srgb8(source: np.ndarray, destination: np.ndarray, *, opacity: float = 1.0) -> np.ndarray:
    """Composite straight sRGB8 inputs at an existing byte-in, byte-out boundary."""
    src = to_linear_premultiplied(RgbaLayer(source, "srgb", "straight"), coverage=opacity)
    dst = to_linear_premultiplied(RgbaLayer(destination, "srgb", "straight"))
    return to_srgb8(over(src, dst)).data


def legacy_blend_byte_coverage(
    image: np.ndarray, coverage: np.ndarray, color: tuple[int, int, int, float], *, text_mask: bool = False,
) -> None:
    """Composite coverage into straight sRGB8 with the legacy byte quantization."""
    # Text masks retain their coverage and round the output bytes.
    minimum_alpha, rounding = (0.0, 0.5) if text_mask else (1.0e-6, 0.0)
    source_alpha = coverage[..., None] * (float(color[3]) / 255.0)
    destination = np.asarray(image, dtype=np.float32) / 255.0
    destination_alpha = destination[..., 3:4]
    output_alpha = source_alpha + destination_alpha * (1.0 - source_alpha)
    source_rgb = np.asarray(color[:3], dtype=np.float32).reshape(1, 1, 3) / 255.0
    numerator = source_rgb * source_alpha + destination[..., :3] * destination_alpha * (1.0 - source_alpha)
    output_rgb = np.divide(numerator, output_alpha, out=np.zeros_like(numerator), where=output_alpha > minimum_alpha)
    image[..., :3] = np.clip(output_rgb * 255.0 + rounding, 0.0, 255.0).astype(np.uint8)
    image[..., 3] = np.clip(output_alpha[..., 0] * 255.0 + rounding, 0.0, 255.0).astype(np.uint8)


def fade_composited_srgb8(before: np.ndarray, after: np.ndarray, opacity: float) -> np.ndarray:
    """Fade a completed source-over result by interpolating premultiplied snapshots."""
    below = to_linear_premultiplied(RgbaLayer(before, "srgb", "straight"))
    above = to_linear_premultiplied(RgbaLayer(after, "srgb", "straight"))
    # Scaling the source layer in over(L, B) is equivalent to scaling the
    # difference between that composite and the unchanged backdrop B.
    rgba = below.data + opacity * (above.data - below.data)
    return to_srgb8(RgbaLayer(rgba, "linear", "premultiplied")).data


def _unpremultiply(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)


def _blend_rgb(source: np.ndarray, destination: np.ndarray, operation: str) -> np.ndarray:
    if operation == "multiply":
        return destination * source
    return destination + source - destination * source if operation == "screen" else source


def over_with_blend(source: RgbaLayer, destination: RgbaLayer, operation: str, color_space: str) -> RgbaLayer:
    """Apply an ordered-pass color operation in the overlap, then source-over."""
    if operation != "alpha_over":
        src, dst = _working_data(source), _working_data(destination)
        src_alpha, dst_alpha = src[..., 3:4], dst[..., 3:4]
        cs = convert_rgb(_unpremultiply(src[..., :3], src_alpha), "linear", color_space)
        cb = convert_rgb(_unpremultiply(dst[..., :3], dst_alpha), "linear", color_space)
        blend = convert_rgb(_blend_rgb(cs, cb, operation), color_space, "linear")
        rgb = src[..., :3] * (1.0 - dst_alpha) + blend * src_alpha * dst_alpha
        source = RgbaLayer(np.concatenate((rgb, src_alpha), axis=-1), "linear", "premultiplied")
    return over(source, destination)


def legacy_ordered_pass(
    source: np.ndarray, destination: np.ndarray, operation: str, color_space: str, opacity: float,
) -> np.ndarray:
    """Preserve the original ordered-pass precision and explicit sRGB operations."""
    cb = convert_rgb(destination[..., :3], "linear", color_space)
    cs = convert_rgb(source[..., :3], "linear", color_space)
    ab = destination[..., 3:4]
    a = source[..., 3:4] * opacity
    blended = _blend_rgb(cs, cb, operation)
    alpha = a + ab * (1 - a)
    premultiplied = a * (1 - ab) * cs + a * ab * blended + (1 - a) * ab * cb
    rgb = _unpremultiply(premultiplied, alpha)
    return np.concatenate((convert_rgb(rgb, color_space, "linear"), alpha), axis=-1)


def resize(layer: RgbaLayer, size: tuple[int, int]) -> RgbaLayer:
    """Bilinear resize to (width, height) using the same weights for all channels."""
    from PIL import Image

    rgba = _working_data(layer)
    if (rgba.shape[1], rgba.shape[0]) == size:
        return layer
    # Pillow's F mode filters float32 without an intermediate 8-bit image.
    channels = [
        np.asarray(Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))
        for channel in np.moveaxis(rgba, -1, 0)
    ]
    return RgbaLayer(np.stack(channels, axis=-1).astype(np.float64), "linear", "premultiplied")


def to_straight_srgb(layer: RgbaLayer) -> RgbaLayer:
    """Unpremultiply and encode straight sRGB with linear alpha."""
    rgba = _working_data(layer)
    alpha = rgba[..., 3:4]
    rgb = _unpremultiply(rgba[..., :3], alpha)
    encoded = np.concatenate((convert_rgb(rgb, "linear", "srgb"), alpha), axis=-1)
    return RgbaLayer(np.clip(encoded, 0.0, 1.0), "srgb", "straight")


def to_srgb8(layer: RgbaLayer) -> RgbaLayer:
    encoded = to_straight_srgb(layer).data
    return RgbaLayer(np.rint(encoded * 255.0).astype(np.uint8), "srgb", "straight")
