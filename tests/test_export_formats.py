"""What the export panel's settings actually write.

The digits, the column separator, the decimal mark and the choice of a text
file or a workbook are all settings the app carries, and each of them changes
the bytes on disk. These drive the real ``web/js/project.js`` and
``web/js/xlsx.js`` through Node and read the result back with the standard
library, so the workbook is checked by something that did not write it.

Skipped when Node is not installed: it is a development-time check, not a
runtime dependency of either the library or the web app.
"""

import io
import json
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
JS_DIR = os.path.join(os.path.dirname(HERE), "web", "js")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not installed (JS export check)"
)

SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# One value the digits setting visibly rounds, one that a decimal comma has to
# reach, one whole number, and a coordinate the Python side could not compute,
# which crosses as JSON null.
POINTS = [[1.2345678901234, -0.000123456789], [3.0, 4.0], [1e6, None]]

_DRIVER = """
import {{ toCSV, formatNumber }} from {project_url};
import {{ pointsToXLSX }} from {xlsx_url};
import {{ writeFileSync }} from "node:fs";

const points = {points};
const out = {{
  plain: toCSV(points, "H [A/m]", "B [T]"),
  digits3: toCSV(points, "H", "B", {{ sigFigs: 3 }}),
  full: toCSV(points, "H", "B", {{ sigFigs: "full" }}),
  spanish: toCSV(points, "H; total", "B [T]", {{ colSep: ";", decSep: "," }}),
  tabbed: toCSV(points, "H", "B", {{ colSep: "\\t" }}),
  quoted: toCSV(points, "H, total", "B [T]"),
  roundTrip: formatNumber(0.1 + 0.2, "full"),
  rounded: formatNumber(0.1 + 0.2, 6),
  missing: formatNumber(null, 6),
}};
writeFileSync({xlsx_path}, pointsToXLSX(points, "H [A/m]", 'B "T"',
  (v) => (Number.isFinite(v) ? parseFloat(v.toPrecision(6)) : NaN)));
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def exported():
    """Everything the JS writers produce for one set of points."""

    def url(name):
        return json.dumps("file:///" + os.path.join(JS_DIR, name).replace("\\", "/"))

    with tempfile.TemporaryDirectory() as tmp:
        book = os.path.join(tmp, "points.xlsx")
        src = _DRIVER.format(
            project_url=url("project.js"), xlsx_url=url("xlsx.js"),
            points=json.dumps(POINTS), xlsx_path=json.dumps(book),
        )
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(["node", path], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise AssertionError(f"node failed: {proc.stderr}")
        text = json.loads(proc.stdout)
        with open(book, "rb") as fh:
            text["xlsx"] = fh.read()
        yield text


def _rows(csv):
    return csv.rstrip("\r\n").split("\r\n")


def test_the_default_export_is_a_comma_and_six_figures(exported):
    assert _rows(exported["plain"]) == [
        "H [A/m],B [T]", "1.23457,-0.000123457", "3,4", "1000000,",
    ]


def test_the_digits_setting_reaches_every_value(exported):
    assert _rows(exported["digits3"])[1] == "1.23,-0.000123"


def test_full_precision_writes_a_value_that_reads_back_unchanged(exported):
    assert _rows(exported["full"])[1] == "1.2345678901234,-0.000123456789"
    # The classic case: 0.1 + 0.2 is not 0.3, and full precision has to say so.
    assert exported["roundTrip"] == "0.30000000000000004"
    assert exported["rounded"] == "0.3"


def test_a_coordinate_that_could_not_be_computed_leaves_an_empty_field(exported):
    """`web_api._jsonable` turns a non-finite coordinate into JSON null."""
    assert exported["missing"] == ""
    assert _rows(exported["plain"])[3] == "1000000,"


def test_a_decimal_comma_comes_with_a_separator_that_can_be_read_back(exported):
    rows = _rows(exported["spanish"])
    # The label holds the separator, so it is quoted; the numbers carry commas.
    assert rows[0] == '"H; total";B [T]'
    assert rows[1] == "1,23457;-0,000123457"


def test_a_tab_separated_export_needs_no_quoting(exported):
    assert _rows(exported["tabbed"])[0] == "H\tB"
    assert _rows(exported["tabbed"])[1] == "1.23457\t-0.000123457"


def test_a_label_holding_the_separator_is_quoted(exported):
    assert _rows(exported["quoted"])[0] == '"H, total",B [T]'


# ---- the workbook ---------------------------------------------------------

def test_the_workbook_is_a_readable_zip_with_the_parts_excel_expects(exported):
    with zipfile.ZipFile(io.BytesIO(exported["xlsx"])) as book:
        assert book.testzip() is None            # every CRC checks out
        assert set(book.namelist()) == {
            "[Content_Types].xml", "_rels/.rels", "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels", "xl/worksheets/sheet1.xml",
        }
        for name in book.namelist():
            ET.fromstring(book.read(name))       # every part is well-formed XML


def test_the_workbook_holds_the_labels_and_the_rounded_values(exported):
    with zipfile.ZipFile(io.BytesIO(exported["xlsx"])) as book:
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))

    rows = [[("".join(c.itertext()) or None) for c in row]
            for row in sheet.iter(SHEET_NS + "row")]
    assert rows[0] == ["H [A/m]", 'B "T"']
    # The same digits the CSV would carry, so the two files agree.
    assert rows[1] == ["1.23457", "-0.000123457"]
    assert rows[2] == ["3", "4"]
    # A value that could not be computed is an empty cell, not a zero.
    assert rows[3] == ["1000000", None]
