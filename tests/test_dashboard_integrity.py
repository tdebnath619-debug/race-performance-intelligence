"""
tests/test_dashboard_integrity.py
=================================
The dashboard must plot measured pipeline data only — never values
synthesised in the browser (Math.random, hard-coded baselines, etc.).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "telemetry"))
sys.path.insert(0, str(ROOT / "data" / "raw"))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    from generate_telemetry import generate
    from loader import load_csv
    from cleaner import clean
    from segmentation import segment
    from trace import build_comparison_traces, save_trace

    tmp = tmp_path_factory.mktemp("dash")
    csv = generate(out_path=str(tmp / "t.csv"), n_laps=2)
    laps = load_csv(csv, driver="VER", session="TEST")
    lap_a, _ = clean(laps[0])
    lap_b, _ = clean(laps[1])
    seg_a = segment(lap_a)
    tr = build_comparison_traces(lap_a, lap_b, seg_a.corners)
    trace_path = save_trace(tmp / "trace.json", tr["a"], tr["b"])
    return dict(tmp=tmp, lap_a=lap_a, lap_b=lap_b, seg_a=seg_a, tr=tr, trace_path=trace_path)


def _render(pipeline, trace_path, name="index.html"):
    from dashboard import generate
    out = generate(
        analysis_path=str(pipeline["tmp"] / "missing_analysis.json"),
        delta_path=str(pipeline["tmp"] / "missing_delta.json"),
        out_path=str(pipeline["tmp"] / name),
        trace_path=str(trace_path),
    )
    return out.read_text(encoding="utf-8")


def _embedded(html):
    return json.loads(re.search(r"id='pd'>(.*?)</script>", html, re.S).group(1))


def test_no_synthetic_data_generation_in_dashboard_source():
    src = (ROOT / "telemetry" / "dashboard.py").read_text()
    assert "random" not in src.lower()
    assert "5412" not in src, "lap length must come from data, not a constant"


def test_rendered_dashboard_has_no_random(pipeline):
    html = _render(pipeline, pipeline["trace_path"])
    assert "random" not in html.lower()


def test_embedded_trace_equals_exported_trace(pipeline):
    html = _render(pipeline, pipeline["trace_path"])
    exported = json.loads(Path(pipeline["trace_path"]).read_text())
    assert _embedded(html)["trace"] == exported


def test_trace_speed_matches_source_lap(pipeline):
    """Plotted speed must equal the lap's own samples at each grid distance."""
    tr = pipeline["tr"]["a"]
    df = pipeline["lap_a"].data
    d = df["distance"].to_numpy(float)
    rel = d - d[0]
    expected = np.interp(tr["distance_m"], rel, df["speed"].to_numpy(float))
    assert np.allclose(tr["speed"], expected, atol=1e-3)
    assert max(tr["speed"]) <= df["speed"].max() + 1e-3
    assert min(tr["speed"]) >= df["speed"].min() - 1e-3


def test_trace_axis_is_valid(pipeline):
    tr = pipeline["tr"]["a"]
    dist = np.array(tr["distance_m"])
    assert dist[0] == 0.0
    assert np.all(np.diff(dist) > 0)
    assert len(tr["speed"]) == len(tr["throttle"]) == len(tr["brake"]) == len(dist)
    assert tr["lap_length_m"] == pytest.approx(pipeline["lap_a"].distance_m, abs=0.1)


def test_comparison_traces_share_grid(pipeline):
    a, b = pipeline["tr"]["a"], pipeline["tr"]["b"]
    assert a["distance_m"] == b["distance_m"]
    assert a["driver"] and b["driver"]
    assert len(b["speed"]) == len(a["speed"])


def test_corner_markers_come_from_segmentation(pipeline):
    markers = pipeline["tr"]["a"]["corners"]
    det = sorted(round(c.apex_dist - pipeline["lap_a"].data["distance"].iloc[0], 1)
                 for c in pipeline["seg_a"].corners)
    got = sorted(m["apex_m"] for m in markers)
    assert got == det


def test_missing_trace_is_not_fabricated(pipeline):
    html = _render(pipeline, pipeline["tmp"] / "does_not_exist.json", "no_trace.html")
    assert "No telemetry trace available" in html
    assert "id='sc'" not in html and "id='tc'" not in html
    assert _embedded(html)["trace"] is None
