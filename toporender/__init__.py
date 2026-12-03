"""TopoRender 4.0 — High-speed orthographic relief rendering engine.

Photorealistic Blender Cycles-grade shaded relief maps with exact O(N)
convex-hull soft shadows, analytic GTAO sky visibility, occluder-guided
multi-bounce GI, Oren-Nayar rough diffuse BRDF, AgX filmic tone mapping,
and volumetric 2.5D clouds.
"""

from __future__ import annotations

import os
import pathlib
import sys

VERSION = "4.0.0"

_home = pathlib.Path(os.environ.get("TOPORENDER_HOME", pathlib.Path.home() / ".toporender"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_home / "numba"))
if os.name == "nt":
    os.environ.setdefault("NUMBA_COLOR_SCHEME", "no_color")

for _stream in ("stdout", "stderr"):
    try:
        getattr(sys, _stream).reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

__version__ = VERSION
__all__ = ["VERSION", "__version__"]
