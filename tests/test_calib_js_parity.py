"""The JS calibration maps must agree with the Python ones, to the ULP.

``web/js/calib.js`` deliberately re-implements ``plot_digitizer/calibration.py``
so that dragging a point does not need a worker round trip per mouse-move. That
duplication is only safe if the two cannot drift, so this test drives the real
JS file through Node and compares against Python on randomized calibrations,
including both log-axis variants.

Skipped when Node is not installed: it is a development-time check, not a runtime
dependency of either the library or the web app.
"""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from plot_digitizer.calibration import calibration_maps

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_JS = os.path.join(os.path.dirname(HERE), "web", "js", "calib.js")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not installed (JS parity check)"
)

_DRIVER = """
import {{ calibrationMaps }} from {calib_url};
const cases = {cases};
const out = cases.map((c) => {{
  const m = calibrationMaps(c.calibration);
  return {{
    x: c.px_x.map(m.mapX),
    y: c.px_y.map(m.mapY),
    ix: c.data_x.map(m.invX),
    iy: c.data_y.map(m.invY),
  }};
}});
process.stdout.write(JSON.stringify(out));
"""


def _run_node(cases):
    url = json.dumps("file:///" + CALIB_JS.replace("\\", "/"))
    src = _DRIVER.format(calib_url=url, cases=json.dumps(cases))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(
            ["node", path], capture_output=True, text=True, timeout=60
        )
    if proc.returncode != 0:
        raise AssertionError(f"node failed: {proc.stderr}")
    return json.loads(proc.stdout)


def _cases():
    rng = np.random.default_rng(20260813)
    out = []
    for log_x, log_y in [(False, False), (True, False), (False, True), (True, True)]:
        for _ in range(6):
            px = rng.uniform(10, 900, size=(2, 2))
            # keep the two reference points well apart in both axes
            px[1] = px[0] + np.sign(rng.standard_normal(2)) * rng.uniform(80, 600, 2)
            if log_x:
                dx = np.sort(10 ** rng.uniform(-2, 4, 2))
            else:
                dx = rng.uniform(-5e4, 5e4, 2)
            if log_y:
                dy = np.sort(10 ** rng.uniform(-2, 4, 2))
            else:
                dy = rng.uniform(-80, 80, 2)
            if abs(dx[1] - dx[0]) < 1e-6 or abs(dy[1] - dy[0]) < 1e-6:
                continue
            probes = {
                "px_x": rng.uniform(1, 1000, 12).tolist(),
                "px_y": rng.uniform(1, 800, 12).tolist(),
                "data_x": (10 ** rng.uniform(-1, 3, 12) if log_x
                           else rng.uniform(-4e4, 4e4, 12)).tolist(),
                "data_y": (10 ** rng.uniform(-1, 3, 12) if log_y
                           else rng.uniform(-70, 70, 12)).tolist(),
            }
            out.append({
                "calibration": {
                    "px": px.tolist(),
                    "data": [[dx[0], dy[0]], [dx[1], dy[1]]],
                    "log_x": log_x,
                    "log_y": log_y,
                },
                **probes,
            })
            # The same axes said in four points, each fixing one of them. The
            # coordinate an axis does not read is deliberately somewhere else
            # entirely, and null rather than a number, which is what JSON makes
            # of the NaN the Python side carries there.
            out.append({
                "calibration": {
                    "px": [[px[0, 0], px[0, 1] + 90], [px[1, 0], px[1, 1] - 30],
                           [px[0, 0] - 45, px[0, 1]], [px[1, 0] + 15, px[1, 1]]],
                    "data": [[dx[0], None], [dx[1], None],
                             [None, dy[0]], [None, dy[1]]],
                    "log_x": log_x,
                    "log_y": log_y,
                },
                **probes,
            })
    return out


def test_js_calibration_matches_python():
    cases = _cases()
    assert cases, "no random cases generated"
    js = _run_node(cases)
    assert len(js) == len(cases)

    for c, got in zip(cases, js):
        map_x, map_y, inv_x, inv_y = calibration_maps(c["calibration"])
        for name, want, have in (
            ("mapX", map_x(np.array(c["px_x"])), got["x"]),
            ("mapY", map_y(np.array(c["px_y"])), got["y"]),
            ("invX", inv_x(np.array(c["data_x"])), got["ix"]),
            ("invY", inv_y(np.array(c["data_y"])), got["iy"]),
        ):
            want = np.asarray(want, dtype=float)
            have = np.asarray(have, dtype=float)
            scale = np.maximum(np.abs(want), 1e-12)
            rel = np.max(np.abs(have - want) / scale)
            assert rel < 1e-12, f"{name} rel err {rel:.3e} (log_x={c['calibration']['log_x']})"


@pytest.mark.parametrize(
    "px, data",
    [
        # Two points sharing a pixel column.
        ([[100, 200], [100, 400]], [[0, 0], [1, 1]]),
        # Four points whose X pair shares a column, so nothing fixes X.
        ([[100, 200], [100, 400], [100, 200], [300, 400]],
         [[0, None], [1, None], [None, 0], [None, 1]]),
        # Four points whose two Y references carry the same value.
        ([[100, 200], [300, 400], [100, 200], [300, 400]],
         [[0, None], [1, None], [None, 5], [None, 5]]),
    ],
)
def test_js_rejects_degenerate_calibration(px, data):
    """The JS guard rails must fire on the same inputs Python rejects."""
    bad = {
        "calibration": {"px": px, "data": data, "log_x": False, "log_y": False},
        "px_x": [1.0], "px_y": [1.0], "data_x": [1.0], "data_y": [1.0],
    }
    with pytest.raises(AssertionError, match="node failed"):
        _run_node([bad])

    with pytest.raises(ValueError):
        calibration_maps(bad["calibration"])
