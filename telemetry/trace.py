"""
telemetry/trace.py
==================
Export real per-distance telemetry traces from cleaned laps so the dashboard
plots measured data instead of reconstructing it in the browser.

Each trace is the lap's own speed / throttle / brake channels, linearly
resampled onto a uniform distance grid (display downsampling only — no
smoothing, noise, or synthetic values are added).
"""
from __future__ import annotations
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_POINTS = 500
CHANNELS = ("speed", "throttle", "brake")


def _clean_axis(df):
    """Return distance (relative to lap start) with duplicates/reversals dropped."""
    d = df["distance"].to_numpy(dtype=float)
    keep = np.concatenate(([True], np.diff(d) > 0))
    return d, keep


def build_trace(lap, corners=None, grid=None, n_points=DEFAULT_POINTS) -> dict:
    """
    Build a JSON-serialisable trace from a cleaned TelemetryLap.

    Parameters
    ----------
    lap      : TelemetryLap (cleaned)
    corners  : list of segmentation Corner objects (optional, for apex markers)
    grid     : optional 1-D array of relative distances (m) to resample onto,
               so two laps can share an x-axis. Defaults to a uniform grid
               over this lap's own length.
    """
    df = lap.data
    d, keep = _clean_axis(df)
    d0 = float(d[0])
    rel = d[keep] - d0
    if grid is None:
        grid = np.linspace(0.0, float(rel[-1]), n_points)
    # Round the grid first so every exported (distance, value) pair is exact.
    grid = np.round(np.asarray(grid, dtype=float), 1)

    out = {
        "driver": lap.driver,
        "lap_number": int(lap.lap_number),
        "lap_length_m": round(float(rel[-1]), 1),
        "distance_m": [round(float(x), 1) for x in grid],
    }
    for ch in CHANNELS:
        if ch in df.columns:
            vals = df[ch].to_numpy(dtype=float)[keep]
            out[ch] = [round(float(x), 4) for x in np.interp(grid, rel, vals)]

    markers = []
    for c in corners or []:
        apex = float(c.apex_dist) - d0
        if 0.0 <= apex <= float(grid[-1]) and "speed" in out:
            markers.append({
                "corner_id": int(c.corner_id),
                "entry_m": round(float(c.entry_dist) - d0, 1),
                "apex_m": round(apex, 1),
                "exit_m": round(float(c.exit_dist) - d0, 1),
                "apex_speed_kmh": round(float(np.interp(apex, rel, df["speed"].to_numpy(dtype=float)[keep])), 2),
            })
    out["corners"] = markers
    return out


def build_comparison_traces(lap_a, lap_b, corners_a=None, n_points=DEFAULT_POINTS) -> dict:
    """Both drivers resampled onto one shared distance grid (overlap only)."""
    la = float(lap_a.data["distance"].max() - lap_a.data["distance"].min())
    lb = float(lap_b.data["distance"].max() - lap_b.data["distance"].min())
    grid = np.linspace(0.0, min(la, lb), n_points)
    return {
        "a": build_trace(lap_a, corners_a, grid=grid),
        "b": build_trace(lap_b, None, grid=grid),
    }


def save_trace(path, a: dict, b: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"a": a, "b": b}), encoding="utf-8")
    log.info("Trace -> %s", path)
    return path
