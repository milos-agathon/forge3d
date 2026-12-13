"""Report unsupported cache requests without changing render return types."""
import warnings


def scene_output_bypass_reason(recipe) -> str | None:
    """Only independent 8-bit PNG frames can be replayed as complete outputs."""
    from .map_scene import _mapscene_screen_space_settings

    output = recipe.output
    if output is None:
        return "scene_output_missing"
    if str(output.format).lower() != "png":
        return "scene_output_format"
    if int(output.bit_depth) != 8:
        return "scene_output_bit_depth"
    if output.aovs:
        return "scene_aov"
    if output.hdr:
        return "scene_hdr"
    if getattr(_mapscene_screen_space_settings(recipe), "taa_enabled", False):
        return "scene_temporal_history"
    return None


def report_cache_bypass(cache, entrypoint, reason="render_cache_unsupported"):
    if cache is not None:
        warnings.warn(
            f"{entrypoint}: cache bypassed ({reason}); rendering fresh",
            RuntimeWarning,
            stacklevel=3,
        )
