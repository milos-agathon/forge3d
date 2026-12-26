# python/forge3d/helpers/__init__.py
# Helper entry points for visualization backends (Matplotlib).
# This exists to expose optional display utilities with clear fallbacks.
# RELEVANT FILES:python/forge3d/helpers/mpl_display.py,tests/test_mpl_display.py,examples/mpl_imshow_demo.py
"""
Display and visualization helpers for forge3d.

This module provides convenience functions for displaying forge3d output
in various contexts, including matplotlib integration for visualization
and analysis workflows.
"""

__all__ = [
    'imshow_rgba',
    'setup_matplotlib_backend', 
    'validate_rgba_array',
    'is_matplotlib_display_available'
]


def __dir__():
    return sorted(set(globals()).union(__all__, {"mpl_display"}))


def __getattr__(name: str):
    # Keep PNG, frame dumping and notebook use independent of pyplot. The
    # display module itself provides the missing-Matplotlib diagnostics.
    if name not in __all__ and name != "mpl_display":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(".mpl_display", __name__)
    value = module if name == "mpl_display" else getattr(module, name)
    globals()[name] = value
    return value


def check_display_support(backend: str = 'matplotlib') -> bool:
    """
    Check if a display backend is available.
    
    Args:
        backend: Display backend ('matplotlib', etc.)
        
    Returns:
        True if backend is available, False otherwise
    """
    if backend == 'matplotlib':
        try:
            from . import mpl_display
        except ImportError:
            return False
        return mpl_display is not None
    else:
        raise ValueError(f"Unknown backend: {backend}")


def get_display_info() -> dict:
    """
    Get information about available display backends.
    
    Returns:
        Dictionary with backend availability and versions
    """
    available = check_display_support()
    info = {
        'matplotlib': {
            'available': available,
            'version': None,
            'backends': []
        }
    }
    
    if available:
        try:
            import matplotlib
            import matplotlib.pyplot as plt
            info['matplotlib']['version'] = matplotlib.__version__
            info['matplotlib']['backends'] = [plt.get_backend()]
        except (AttributeError, ImportError):
            info['matplotlib']['version'] = 'unknown'
            info['matplotlib']['backends'] = []
    
    return info
