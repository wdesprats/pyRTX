"""
pyRTX - Non-gravitational forces modelling using raytracing
"""

# Import version
__version__ = "0.1.0"

# Try to import Embree3 Python bindings
try:
    import embree
    EMBREE3_AVAILABLE = True
except ImportError as e:
    EMBREE3_AVAILABLE = False
    _embree3_import_error = e
else:
    _embree3_import_error = None

try:
    from pyRTX.core.embree4 import require_embree4_backend

    require_embree4_backend()
    EMBREE4_AVAILABLE = True
except ImportError:
    EMBREE4_AVAILABLE = False

EMBREE_AVAILABLE = EMBREE3_AVAILABLE or EMBREE4_AVAILABLE

if not EMBREE_AVAILABLE and _embree3_import_error is not None:
    import warnings

    warnings.warn(
        f"Embree3 Python bindings are not available: {_embree3_import_error}\n"
        "Some features may be disabled.\n"
        "To install Embree support, build the optional Embree4 extension or install Embree3 bindings.",
        ImportWarning
    )

# Export key components
from pyRTX.defaults import dFloat, dInt

__all__ = [
    'classes', 
    'core', 
    'defaults',
    'visual', 
    'helpers',
    'constants',

]
