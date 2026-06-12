"""Python wrapper for pyRTX's optional Embree4 backend."""

from __future__ import annotations

import importlib

import numpy as np

try:
    _embree4_backend = importlib.import_module("pyRTX._embree4_backend")
except ImportError as exc:
    _embree4_backend = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def require_embree4_backend():
    if _embree4_backend is None:
        raise ImportError(
            "pyRTX Embree4 extension is unavailable. "
            "Reinstall after configuring Embree4 with PYRTX_EMBREE4_ROOT or "
            "PYRTX_EMBREE4_INCLUDE_DIR/PYRTX_EMBREE4_LIBRARY_DIR."
        ) from _IMPORT_ERROR
    return _embree4_backend


class Embree4Scene:
    """Owned Embree4 triangle scene with first-hit and any-hit queries."""

    def __init__(self, vertices, faces):
        backend = require_embree4_backend()
        v = np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3)
        f = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
        self._scene = backend.Scene(v.ravel(), v.shape[0], f.ravel(), f.shape[0])

    def intersect1_2d_with_coords(self, origins, directions, ray_tnear=1e-3):
        origins = np.ascontiguousarray(origins, dtype=np.float64).reshape(-1, 3)
        directions = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
        if origins.shape != directions.shape:
            raise ValueError("origins and directions must have matching shape")

        raw_hits, raw_points = self._scene.intersect_pairs(
            origins.ravel(),
            origins.shape[0],
            directions.ravel(),
            directions.shape[0],
            float(ray_tnear),
        )
        hits = np.frombuffer(raw_hits, dtype=np.int64).copy()
        points = np.frombuffer(raw_points, dtype=np.float64).reshape(origins.shape[0], 3).copy()
        return hits, points

    def intersect1_2d(self, origins, directions, ray_tnear=1e-3):
        hits, _ = self.intersect1_2d_with_coords(origins, directions, ray_tnear=ray_tnear)
        return hits

    def occluded_directional(self, origins, directions, ignore_faces=None, ray_tnear=0.0):
        origins = np.ascontiguousarray(origins, dtype=np.float64).reshape(-1, 3)
        directions = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
        if ignore_faces is None:
            ignore = None
        else:
            ignore = np.ascontiguousarray(ignore_faces, dtype=np.int64).reshape(-1)

        raw = self._scene.occluded_directional(
            origins.ravel(),
            origins.shape[0],
            directions.ravel(),
            directions.shape[0],
            ignore,
            float(ray_tnear),
        )
        return np.frombuffer(raw, dtype=np.uint8).astype(bool, copy=False).reshape(origins.shape[0], directions.shape[0])
