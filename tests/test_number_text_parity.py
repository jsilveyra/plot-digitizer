"""The two editions must write the same text for the same number.

A digitized point is a double, and both apps turn it into characters twice: in
the points table and in the exported file. If they disagree, the same project
exported from the web app and from MATLAB gives two files that differ, which is
the kind of thing nobody notices until two people compare results.

Agreeing takes more than rounding to the same digit count. Where the notation
turns exponential, how the exponent is padded, whether trailing zeros are kept,
and which way an exact tie goes are all decisions, and C's ``%g`` makes several
of them differently from JavaScript. ``digitizer_number_text.m`` follows
JavaScript's rules deliberately; this drives the real ``web/js/project.js``
through Node over the values MATLAB was captured on and compares the strings.

The fixture comes from ``parity/matlab/number_text_dump.m``.
"""

import json
import os
import shutil
import subprocess
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECT_JS = os.path.join(ROOT, "web", "js", "project.js")
FIXTURE = os.path.join(ROOT, "parity", "fixtures", "support", "number_text.mat")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not installed (JS parity check)"
)

_DRIVER = """
import {{ formatNumber }} from {project_url};
const cases = {cases};
const out = cases.map(([value, digits]) => formatNumber(Number(value), digits));
process.stdout.write(JSON.stringify(out));
"""


def _js_text(cases):
    """What web/js/project.js writes for each (value, digits) pair."""
    url = json.dumps("file:///" + PROJECT_JS.replace("\\", "/"))
    src = _DRIVER.format(project_url=url, cases=json.dumps(cases))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(["node", path], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(f"node failed: {proc.stderr}")
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def dump():
    if not os.path.isfile(FIXTURE):
        pytest.skip("no number_text.mat; regenerate with parity/matlab/number_text_dump.m")
    import scipy.io as sio

    fx = sio.loadmat(FIXTURE, squeeze_me=True)
    values = [float(v) for v in fx["values"].ravel()]
    # split, not splitlines: a value that cannot be written is an empty line,
    # and splitlines drops one of those at the very end.
    labels = str(fx["labels"]).split("\n")
    # One newline-separated block, precision by precision.
    written = str(fx["text"]).split("\n")
    assert len(written) == len(labels) * len(values), "the fixture does not line up"
    text = [written[i * len(values):(i + 1) * len(values)] for i in range(len(labels))]
    return values, labels, text


def test_the_two_editions_write_the_same_text(dump):
    values, labels, text = dump
    assert values and labels, "the fixture carries nothing to compare"

    cases = []
    for label in labels:
        digits = label if label == "full" else int(float(label))
        cases += [[repr(v), digits] for v in values]

    js = _js_text(cases)
    matlab = [cell for row in text for cell in row]
    assert len(js) == len(matlab)

    wrong = [(values[i % len(values)], labels[i // len(values)], a, b)
             for i, (a, b) in enumerate(zip(matlab, js)) if a != b]
    assert not wrong, "\n".join(
        f"{v!r} at {d} digits: MATLAB {a!r}, JS {b!r}" for v, d, a, b in wrong[:10]
    )


def test_the_fixture_covers_the_cases_that_could_drift(dump):
    """A fixture of ordinary numbers would pass while the hard cases broke."""
    values, labels, text = dump
    written = {cell for row in text for cell in row}

    assert any(t.endswith("e+21") for t in written), "nothing reaches exponential form"
    assert any("0.000001" == t for t in written), "nothing sits just inside plain form"
    assert any(t.endswith("e-7") for t in written), "nothing sits just outside it"
    assert "" in written, "nothing that cannot be written is covered"
    assert any(len(t.replace("-", "")) > 20 and "e" not in t for t in written), \
        "no long plain integer, where a double's own digits are not the rounded value"
    # An exact tie: 2.5 at one figure is 3 in JavaScript and 2 under C's rules.
    assert 2.5 in values or -2.5 in values, "no exact tie in the value list"
