from __future__ import annotations
from typing import Callable
import importlib
import numpy as np
from .._rgba_composite import convert_rgb as _convert_rgb
from .core import Colormap

def _mpl_to_colormap(mpl_cmap, name: str, n: int = 256) -> Colormap:
    xs = np.linspace(0, 1, n, dtype=np.float32)
    rgba_srgb = np.array(mpl_cmap(xs), dtype=np.float32)  # (n,4) in sRGB
    # convert to linear sRGB:
    rgb_lin = _convert_rgb(rgba_srgb[:, :3], "srgb", "linear")
    rgba_lin = np.concatenate([rgb_lin, rgba_srgb[:, 3:4]], axis=1).astype(np.float32)
    return Colormap(name, rgba_lin)

def load_provider(provider: str) -> Callable[[str], Colormap]:
    p = provider.lower()
    for family in ("cmcrameri", "cmocean", "colorcet"):
        if p == family:
            def f(name: str) -> Colormap:
                if family == "colorcet":
                    mpl_cmap = importlib.import_module(family).cm[name]
                else:
                    mpl_cmap = getattr(importlib.import_module(f"{family}.cm"), name)
                return _mpl_to_colormap(mpl_cmap, f"{family}:{name}")
            return f
    if p == "palettable":
        def f(name: str) -> Colormap:
            # name like "colorbrewer.sequential.YlGn_9"
            mod = importlib.import_module("palettable." + ".".join(name.split(".")[:-1]))
            obj = getattr(mod, name.split(".")[-1])
            return _mpl_to_colormap(obj.mpl_colormap, f"palettable:{name}")
        return f
    if p == "pycpt":
        def f(path_or_name: str) -> Colormap:
            m = importlib.import_module("pycpt")
            if hasattr(m, "load"):
                cmap = m.load(path_or_name)
            elif hasattr(m, "read"):
                palette = m.read(path_or_name)
                cmap = getattr(palette, "cmap", palette)
            else:
                raise AttributeError("pycpt exposes neither load() nor read()")
            return _mpl_to_colormap(cmap, f"pycpt:{path_or_name}")
        return f
    raise KeyError(f"Unknown provider: {provider}")
