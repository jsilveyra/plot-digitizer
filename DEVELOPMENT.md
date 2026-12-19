# Development notes

Working notes for the Plot Digitizer web app: how it is built, how it
is tested, and what it was checked against.

**This file is not distributed.** `tools/make_dist.py` copies only the launchers,
`web/`, `LICENSE.txt` and the two server scripts into `dist/PlotDigitizer/`, so
nothing here (and no test, fixture or Python source) reaches anyone who is handed
the tool. What they get is the app itself, the `README.md` generated inside
`make_dist.py`, and the user guide on the app's Help menu.

The user-facing documentation lives in two places, and neither is this file:
[`README.md`](README.md) for what the tool is and how to launch it, and
[`web/help.html`](web/help.html) for the guide the Help menu opens.

---

## Building and shipping

### Sending it to someone else

```bash
python tools/make_dist.py     # -> dist/PlotDigitizer/ and dist/PlotDigitizer-<version>.zip
```

Send the zip. It holds one folder, `PlotDigitizer/`, which the recipient unzips
anywhere and opens with `PlotDigitizer.exe` or `PlotDigitizer.cmd` (Windows) or
`python3 tools/serve.py` (macOS, Linux). About 10 MB, most of it the Python
runtime: nothing is fetched on their machine either, and the tool works with the
network off.

`web/py/plot_digitizer.zip` is a build artifact but is **committed on purpose**: a
handed-over copy has to run for someone with no Python to rebuild it.
`web/vendor/pyodide/` is not committed (16 MB of binaries); `make_dist.py`
fetches it the first time it is needed, so building a bundle needs a network
connection once even though using one never does.

### Where the runtime comes from

```bash
python tools/vendor_pyodide.py            # runtime + numpy (~16 MB)
python tools/vendor_pyodide.py --revert   # load it from a CDN instead
```

This downloads the runtime into `web/vendor/pyodide/` and flips `USE_VENDORED`
in [`web/js/config.js`](web/js/config.js). It is already vendored here, which is
what makes the app work air-gapped and keeps anything about who is using it from
reaching a CDN. It also pins the runtime version, which matters for a tool cited
by a paper, since a local copy cannot be moved, renamed or retired out from
under it.

numpy is the only wheel fetched, which is what keeps the bundle small. That is
worth keeping: vendoring is all-or-nothing, since Pyodide resolves packages
against `indexURL` only, so any wheel added here has to be carried by every copy
of the app forever after.

Any web server can host the `web/` folder instead: it holds static files only.

---

## The launcher and its server

### How it knows when to stop

A server with no window cannot be closed by hand, so the page tells it. While
the tab is open it pings `/__alive` every few seconds; as the tab goes away it
beacons `/__bye`, and the server stops a few seconds later unless something asks
for a file in the meantime, which is what a *reload* does, and a reload sends
the same goodbye. Two more rules cover the cases where nothing says anything: no
request at all for fifteen minutes ends it, and so does a browser that never
arrived within two minutes of launch. Double-clicking again while it is running
reopens the tab against the same server instead of starting a second one.

Anything fatal (an incomplete folder, no free port) is reported in a message box,
since there is no console to print it to. `tools/serve.py` behaves the same way
on macOS and Linux; pass `--managed` to either to keep it running regardless,
which is what the test harness does.

If a Python interpreter *is* present, the launcher uses it only to rebuild the
Python payload when the sources under `plot_digitizer/` are newer. It never
assumes one: candidates (the project venv, `py -3`, `python`, `python3`) are
each **executed** before use, because a copied `.venv` points at a base
interpreter that is absent on another machine, and bare `python` on Windows is
usually Microsoft's App Execution Alias stub. Both look fine and fail on use.

A plain `file://` open will **not** work: the app uses ES modules and a Web
Worker, and browsers refuse to load either from the filesystem. Any static
server will do; `python tools/serve.py` is the cross-platform equivalent.

### Saving to a real file

Chrome and Edge have the File System Access API: a save dialog, and a handle
that can be written again, so *Save* overwrites the file the project came from.
Firefox and Safari have neither, and a page has no other way to reach the disk,
so every save there is a fresh download into whatever folder the browser uses.

The launcher closes that gap. It opens the desktop's own file dialog and writes
what the page sends to the path chosen there, over three endpoints:

| | |
|---|---|
| `GET /__local` | `{"dialogs": true}` when this server can put a dialog on screen. The page asks once, at startup. |
| `POST /__pick` | opens an open/save dialog. Answers `{token, name, path}`, plus the file's bytes for an open, or `{"canceled": true}`. |
| `POST /__write` | writes base64 bytes to the path a token names. |

**The page never names a path.** It asks for a dialog, gets a token, and writes
through the token, so the only files it can reach are the ones somebody chose in
a dialog on that machine during that run. A token nobody issued names nothing.
The bytes go to a neighboring `.part` file and replace the target once they are
all on disk, since a project is often the only copy of an afternoon's work.

The dialog runs in its own process in both servers: Tk wants the main thread,
and a Windows common dialog wants a single-threaded apartment, while both
servers answer requests on several threads. `tools/file_dialog.ps1` is the
Windows half; `tools/serve.py` carries the Tk half inline.

Dialogs are off under `--managed` / `-Managed`, and can be turned off with
`--no-dialogs` / `-NoDialogs`. That is what keeps the browser test honest: it
drives Save and Export for real, and a modal window opening there would wait for
a person who is not watching. `tests/test_serve_save.py` covers the endpoints
with the dialogs stubbed, and asserts that a managed server offers none.

---

## Command line

The same extraction runs headlessly, for batch work or scripting. It needs a
local Python with `pip install -e .[io]` (numpy, plus Pillow to read the image
from disk); the browser app needs neither.

```bash
python -m plot_digitizer.cli fig.png \
    --px 100,500 900,100 --data -20000,-60 0,60 \
    --mode line --curve closed -n 100 -o out.csv

python -m plot_digitizer.cli --project fig.pdig.json -o out.csv   # a saved project
```

`--px` are pixel coordinates (x = column, y = row, 1-based, as clicked in the
app) and `--data` their values. `python -m plot_digitizer.cli -h` lists the rest.

`--project` takes either format the app can save or open, `.pdig.json` or a
MATLAB `.pdig`, and reproduces that project's own Extract: same color,
tolerance, mode, method and exclusion rectangles, so a run here matches what the
app shows. Pass `--method`, `--dash-gap` or `--no-split-merged` to override one
of them.

---

## How the pieces fit

```
PlotDigitizer.exe        double-click launcher, no window; tools/launcher.cs builds it
PlotDigitizer.cmd        the same launcher as a script, if the .exe is blocked

web/                     the browser app (no build step, no framework)
  index.html
  help.html              the user guide, opened from the Help menu
  css/app.css
  js/
    main.js              panel + keyboard wiring, project menu, points table,
                         the keep-alive the launcher's server listens for
    viewport.js          canvas: image, overlays, pan/zoom, hit-testing, inset
    calib.js             pixel<->data maps (mirrors calibration.py, see below)
    project.js           .pdig.json read/write, delimited text, save dialogs
    xlsx.js              a minimal .xlsx writer: one sheet, two columns
    localfs.js           talks to the launcher's file dialog (see above)
    state.js             session state, undo stack, point insert/reorder
    bridge.js            promise-based RPC to the worker
    worker.js            Pyodide host (Web Worker)
    config.js            Pyodide version and URLs
  py/plot_digitizer.zip    built by tools/build_web.py
  vendor/pyodide/        the Python-in-the-browser runtime, vendored

plot_digitizer/            the image-processing core (Python, numpy only)
  web_api.py             the single JSON-in/JSON-out entry point the UI calls
  matfile.py             reads a legacy MATLAB .pdig, which is a MAT-file
  cli.py, io_utils.py    the command-line entry point (not used by the browser)
  ...                    one module per processing stage

tests/, parity/          offline parity suite against MATLAB oracle dumps
tools/                   build_web.py, build_exe.py, make_dist.py, serve.py,
                         serve.ps1, file_dialog.ps1, vendor_pyodide.py,
                         launcher.cs
```

**All heavy work runs in a Web Worker**, so a multi-second extraction never
freezes the page: you can keep panning and zooming while the tracer runs.

### Why the calibration math exists twice

`web/js/calib.js` re-implements `plot_digitizer/calibration.py`. Dragging a point,
moving the cursor, and drawing the verification grid all convert pixel to data
and back continuously, and a worker round trip per mouse-move would make those
interactions laggy. The duplication is pinned by
`tests/test_calib_js_parity.py`, which drives the real JS file through Node and
compares it against Python on randomized calibrations (both log-axis variants
included), so the two cannot silently drift.

### Two shapes of a calibration

`calibration.px` is two reference points or four, and the count is the whole
declaration: nothing else records which shape a project uses.

Two points each carry a value on both axes, which is the ordinary figure. Four
covers one that prints no such point: rows 1-2 fix X, rows 3-4 fix Y, and each
pair is read from its own axis only, so the unused coordinate of every row is
free (`NaN` in Python and MATLAB, `null` once it has been through JSON). The
maps are the same maps either way, bit for bit, which
`tests/test_calibration_four_point.py` asserts on identical geometry and
`digitizer_calibration_maps`'s own case in the MATLAB self-test repeats.

Two things elsewhere read `px` rather than the maps, and neither assumes a
pair: the arc-length metric in `trace_curve` (`_scales`, and
`local_axis_scales` in MATLAB), which takes each axis's span across all the
points, and `plot_roi`, which uses `min`/`max`. The four-point clicks
also snap along one axis only, since a reference that fixes X carries no meaning
in y and a horizontal line crossing it would drag the marker for nothing.

### Runtime dependencies

**numpy only**, and that is a deliberate constraint rather than a happy
accident: in Pyodide every wheel is weight the user carries, and the app is
handed around as a folder.

`scipy.ndimage.label` and `scipy.signal.convolve2d` are replaced by pure-numpy
equivalents (a vectorized Shiloach-Vishkin labeler and an explicit 3x3 box
blur). Pillow is not needed either: the browser decodes the image and hands
Python the raw RGBA. Opening a legacy MATLAB `.pdig`, which is a MAT-file, used
to pull in scipy on demand for `scipy.io.loadmat` alone (14 MB, more than the
rest of the bundle together), so `plot_digitizer/matfile.py` reads the format
directly instead. `tests/test_matfile.py` checks it variable by variable against
scipy on every MATLAB fixture in the repository.

### One project format, three readers

`.pdig.json` is what both editions save and open, so a project moves between
them. It is plain JSON with the figure inlined as a data URL, which is what
makes it self-contained: delete the original image and the project still opens,
anywhere, and the file is still readable in a text editor in ten years.

Three readers share nothing but the format. `web/js/project.js` and
`plot_digitizer/io_utils.py` on this side; `digitizer_write_project.m` and
`digitizer_read_project.m` on the MATLAB one. A key renamed in one is silent in
the others, so each direction has a test: `tests/test_matlab_project.py` reads
a MATLAB-written fixture with the JS and Python readers,
`tests/test_project_roundtrip.py` pins the JS writer against the Python reader,
and the MATLAB self-test's `case_project_file` reads a project the web edition
wrote, field by field.

Both editions hold points in **data units**, which is what the file, the
table and the exported CSV all carry, so a project opened and saved anywhere
comes back byte for byte. The MATLAB app draws on axes that are linear in
log10(data) on a log axis, a MATLAB `image` object being unable to warp onto a
log-scaled one, so it converts at the drawing and the hit tests
(`points_display`) and back at the gestures that place a point
(`display_to_data`). Holding display coordinates instead costs a log-calibrated
project its last bit on every open-and-save.

The older `.pdig`, a MAT-file under a custom extension, still opens in both
editions. It is recognized by its first bytes rather than its name, so a
project renamed in transit still opens, and saving one produces a `.pdig.json`
rather than writing JSON over a MAT-file.

### Writing the points out

The points are kept exactly as measured, and every digit question is a display
one. *Significant figures* governs the points table and the exported file
together, so what is on screen is what lands in the file; `full` means the
shortest text that reads back as the same double, which is `String(v)` in JS and
a `%.15g`/`%.16g`/`%.17g` ladder in MATLAB.

`.xlsx` is written by hand rather than by a library: the app ships as a folder
that has to work offline with nothing installed, and a two-column sheet is five
small XML parts in a ZIP. Entries are stored uncompressed, which keeps
`web/js/xlsx.js` to a CRC and two headers. `tests/test_export_formats.py` reads
the result back with `zipfile`, so the file is checked by something that did not
write it. MATLAB has `writecell` and uses it.

Both editions write the same text for the same number, character for
character. That takes more than agreeing on a digit count: where the notation
turns exponential (at 1e21 and below 1e-6), how the exponent is padded, whether
trailing zeros survive, and which way an exact tie goes are all decisions, and
C's `%g` makes three of them differently from JavaScript. So neither edition
uses `%g` for this. `digitizer_number_text.m` rounds by reading the value's own
decimal expansion, ties away from zero, and then writes the shortest text that
names the rounded value; `formatNumber` in `web/js/project.js` is the same two
steps, which is what JavaScript's `toPrecision` and `Number→String` already do.

`tests/test_number_text_parity.py` compares the two over a fixture from
`parity/matlab/number_text_dump.m`, weighted toward the cases that could drift:
exact binary ties, either side of both notation thresholds, denormals, and
values near the top of the range, where rounding upward runs off the end and
both editions have to write an empty field rather than the word Inf.

A decimal comma cannot share a file with a comma separator, so choosing one
moves the other; both editions do this, in the same direction.

---

## Parity with the MATLAB tool

The image-processing modules mirror the MATLAB `digitizer_*.m` functions and are
checked against **oracle dumps** taken from the real MATLAB pipeline:

```bash
python -m pytest tests/ -q
```

The tests are offline: the dumps live in `parity/fixtures/*.mat`, so no MATLAB
is needed to run them. To regenerate them (needs MATLAB and the source `.pdig`
projects), run `parity/matlab/dump_all.m`. It finds the MATLAB tool and the
projects via `PDIG_TOOL_DIR` / `PDIG_PROJ_DIR`, defaulting to a sibling
`mag-analyst` checkout, so it is not tied to one machine.
`parity/fixtures/support/` holds auxiliary captures used by individual tests.
`parity/matlab/trace_dump.m` refreshes only the end-to-end traces, from the images
the fixtures already hold, and needs nothing outside the two checkouts.

Current status: **917 passed, 72 skipped, 0 failures**, in about twenty-five
minutes.

The skips are mode-specific: marker assertions on line fixtures and vice versa,
plus image-decode checks needing source PNGs kept outside the repository (point
`PDIG_FIG_DIR` at them to run those). Most of that count is the figure-shape
matrix described below, which is also the largest share of the runtime once the
degenerate figure above is set aside.

Not all of it is parity against MATLAB. The oracle dumps hold no dashed figure,
so `tests/test_dash_bridge.py` measures dash bridging against a synthetic dashed
loop whose coordinates are known exactly. It checks *path length* as well as
per-point accuracy, because those two can disagree in the direction that
matters: a loop the tracer never closed comes back as barely half a loop whose
every point is still on the curve, so accuracy alone calls it excellent.

Two rules decide whether a dashed curve survives at all on a small image, and
both look odd out of context. The size floor in `trace_curve` (twenty pixels,
or 2% of the largest component) removes specks, and on a small image it removes
every dash too. A mask of thirty or more pieces, none holding 30% of the ink, a
median of at least six pixels and the middle half of the sizes within a factor
of two, is read as dashes, and the
floor drops to half their median. The fragments of an anti-aliased hairline
(a few pixels each, sizes spread wide) and the arcs left between covering lines
(fewer than thirty) keep the floor as it is. The second rule is in the aligned
pass of `_bridge_dashes_pass`: among the ends that line up, the one paired is
the lowest distance divided by the square of both alignments, so the next dash
straight ahead beats a nearer one on a neighboring branch. Both are in the two
editions. `MST paper/benchmark/check_inversions.py` holds the property they
exist for: a curve recovered from a smaller image is recovered from every
larger image of it.

`tests/test_trace_topology.py` covers the stages that keep the skeleton's graph the
shape of the curve. Each removes something thinning or anti-aliasing leaves
behind: staircase corners, which read as junctions (`drop_corners`, put back for
the geometry by `restore_corners`); background specks in merging ink
(`fill_pinholes`); bridges of ink between neighboring strokes (`_is_bridge`); and
the bends where two branches join one centerline (`junction_bends`). A crossing
whose strokes run together keeps its shared stretch, walked twice, and
`through_pairing` says which branch takes which pass. `_ordering.path_error`, a
discrete Frechet distance, is the measure for order: it does not depend on how the
points are spaced along the path. `MST paper/benchmark/` runs the same measure over
420 drawn figures. A skeleton whose every segment is a spur pruned away has no
path at all: `_tree_longest_path` returns an empty one, which the tracer refuses
as too few points (`test_everything_pruned_returns_empty_path`, and the
MATLAB self-test's `skeleton path: all spurs pruned`).

`tests/test_split_branches.py` does both. Merged-branch splitting *is* in the
dumps, so half of it is ordinary parity; the other half has to be measured
against known truth, because parity only proves the two implementations agree,
not that the answer is any good. So it draws a loop whose branch separation near
saturation is known exactly and in the awkward range, from about one line width
down to under one, and asks how much of that separation each version recovers.
The raw centerline finds under 15% of it; the split finds essentially all of it.

`tests/test_tip_reach.py` is built the same way, for the stage that pushes the
trace out to the real end of the ink at each tip. Its parity half checks the
tips found and the shift applied against the dumps; its accuracy half draws a
loop whose two branches *meet* at each tip, a real cusp, which is what a measured
loop has and what `synthetic_merged_loop` deliberately does not have. It then
asks how far short of that known tip the export stops, with the stage on and
off. It also checks that a sample lands *on* the tip rather than near it,
because equal arc-length spacing cuts a 180-degree corner off between the two
samples that straddle it, and that a figure with no ink beyond its tips is left
alone.

One divergence is easy to miss: the occlusion
bridger rasterizes its bridges with one sample per step along the dominant axis,
while the dash bridger steps by Euclidean length. Sharing a single rasterizer
between the two draws the occlusion bridges a pixel fatter, which is enough to
keep the two implementations from agreeing bit for bit on a figure with curves
crossing each other. Nothing in the fixtures catches it: none of them has an
occluded stroke whose bridge runs diagonally.

The same goes for `hypot`. MATLAB's is correctly rounded, and so is Python's
`math.hypot`; numpy's, on Windows, can be one ulp off. The arc length that
tapers a tip in `tip_reach._taper` is carried into the path, so there the Python
side uses `math.hypot`: with `np.hypot` the two editions' paths differ in the
last bit on a dashed figure the fixtures do not cover.

Several more sit on the edges rather than in the cores, where the parity
fixtures cannot reach. `tests/test_web_api.py` runs the JSON bridge the browser
talks through and `tests/test_cli.py` runs the command line the way a person
does; both check what a *failure* looks like as well as a success, because both
of those surfaces show their errors to someone, one in the status bar, one in a
terminal, and neither should ever answer with a line of traceback.
`tests/test_markers_synthetic.py` covers marker detection on a figure whose
marker positions are known exactly, which is what the single marker fixture
cannot do: how many markers there are, and whether anything that is *not* a
marker got picked up.

`tests/test_snap.py` covers the one measurement everything else is quoted
against. A reference point a few pixels out tilts every extracted value by the
same few pixels, and nothing downstream can see that it happened, so the snap
that refines a calibration click is asked for three things: never leave the
point further from what was aimed at than the click already was, land clicks
around one gridline on the same spot, and do nothing at all where there is
nothing straight in range. A centroid of everything dark in the window fails all
three. A line spanning the window has its centroid in the middle of the window,
which is where the click already was, so such a snap only goes halfway; and
darkness measured against a fixed gray scores nothing for a pale gridline while
the black data curve pulls the point onto itself. Clicking near a corner of the
axes box moved the point away from the corner 232 times in 400. Reading the ink
one axis at a time instead brings that to 0.17 px at a crossing and 0.58 px at a
corner, with repeatability on the published fixtures going from 2 px of scatter
to under a third of one.

`tests/test_marker_ordering.py` asks the other half of that question, the one
detection cannot answer: not where the markers are but *which comes next*, on
the one shape nothing else here covers. Every fixture is a closed loop and the
synthetic scatter is monovalued, so both are ordered by rules that cannot get it
wrong: a branch split, a sort by x. An open multivalued curve is ordered by a
tour instead. A tour walked in one direction from a seed at the corner of the
points' bounding box fails on anything that doubles back: the corner of a box is
not a point of the curve, so the seed lands mid-curve, and the walk runs to one
end and jumps across the figure to pick up the rest backward. On an impedance
sweep that gives two arcs in the wrong order with one point stranded at the
back, every point of it sitting exactly on the printed curve. So the figure here
is a 300-degree arc and what is measured is the sequence, not the positions. `tests/test_launcher.py` starts the bundle's own
`PlotDigitizer.exe` and `.cmd` and asks them for the app, since those are what a
recipient double-clicks and everything else here starts the server itself; it
also checks that they *stop*, which matters because they run with no
window, and `tests/test_serve_lifetime.py` drives the same rules against a clock
that can be moved by fifteen minutes in a test that takes no time at all.

`tests/test_invariance.py` is the one that needs no expected answer. Digitizing
is a measurement of a drawing, so some changes to the input cannot legitimately
change the output: padding the image with white margins and moving the reference
points with it, clicking the two reference points in the other order, printing
the figure back to front, or simply running it twice. Each of those is a
different way to catch code that reads an absolute pixel position where it
should read a relative one: a region of interest, a mask crop, an edge margin,
and unlike everything above it covers inputs nobody has thought of yet. The
mirroring case is held to 1 % of the axis range rather than to the machine
epsilon the others get, because the MATLAB tie-breaking rules reproduced here
(first maximum wins, column-major) prefer one side of a tie, and mirroring puts
the other side there.

Two of them sweep a property of the input rather than test one case.

`tests/test_markers_figure_matrix.py` answers a pattern: what a marker detector
gets wrong is set by a figure property rather than by the markers alone. Inward
ticks offer a false marker at every tick, and a hollow ring answers each rule
about how solid a marker component has to be the wrong way. So it crosses the
four properties a real figure varies
independently, marker shape (filled disc, hollow ring, square, triangle), frame
(full box, two spines, none), ticks (inward, outward, none) and gridlines, and
runs all four detection methods over each of the 72 combinations, asserting both
that every marker is found and that nothing lands on the frame, the ticks or the
grid. Two cases of that kind come from components the mask's padding collects
from *outside* the plot: an outward tick's fragment,
and the pair of inward ticks meeting at the corner of an unframed plot, which
together are marker-sized and compact.

`tests/test_plot_roi_axes.py` asks the same of the region every search runs
inside. It comes from a closed frame, else from two axis lines, else from the
reference points, and each axis style (box, two spines, axes through the origin,
none) with inward or outward ticks has to give a region within a few pixels of
the plot box. Outward ticks on all four sides continue each spine past its far
end, and a region that followed them would reach the corner, where two ticks
meet as something marker-sized. So `plot_roi` trims that end when at least two
ticks stand clear of the frame there, each as long as the overshoot at the
other end.
`tests/test_plot_roi_parity.py` holds both editions to the same region, bit for
bit, on the figures in `parity/fixtures/support/roi_axes_*.png`
(`parity/matlab/roi_axes_dump.m` writes the MATLAB side).

`tests/test_web_api_degenerate.py` does the same for the shape of the *image*:
one pixel, one column, one row, three megapixels, all white, all black, and a
curve fused to all four sides of its own axes box. What it looks for is not a
crash but the wording of the refusal, since that text goes straight into the
status bar. Left alone, an image with a zero dimension reports "zero-size array
to reduction operation minimum which has no identity", and a project holding an
empty figure raises an IndexError about a tuple. Both are turned into
ValueErrors, the class this bridge trusts to be carrying a sentence written for
the reader.

Some of those tests drive the real JavaScript through Node rather than Python,
because three things cross that boundary and would otherwise drift unnoticed:
the calibration math, duplicated for responsiveness; the list of fields a
project file saves; and the project format itself, which the JS writes and the
command line reads. A fourth pins `plot_digitizer/matfile.py` against
`scipy.io.loadmat`, the library it exists to replace.

`tests/test_point_editing.py` uses the same Node harness for something with no
Python counterpart at all: refining an extraction by hand. The parity suite
stops at the numbers the tracer returns and the browser suite drags one point
and undoes it once, which leaves the rules themselves untested. Inserting into
the right place in a *closed* loop (whose last segment is the one no list of
points spells out), renumbering past the end of the table, undoing a reorder
rather than the edit before it. All of it is index arithmetic that is wrong at
one end only and looks right until a loop comes back with a chord across it.

### The one place bit-exactness is impossible

`detect_circles` smooths its Hough accumulator with
`conv2(acc, ones(3)/9, 'same')` and then picks peaks with a column-major
`argmax`, so a **1-ULP** difference between two tied cells moves a marker center
by a whole pixel. MATLAB's `conv2` has no fixed accumulation order to reproduce:
measured against R2025b dumps, *reverse* column-major is bit-exact on every
synthetic probe (including one at full image size) while plain column-major is
bit-exact on the real accumulator. Two datasets demanding opposite orders means
the order comes from threading and SIMD blocking, not from the algorithm.

This code therefore computes the mathematically exact value (sum the nine exact
integers, divide once; MATLAB's per-product rounding is the one that is 1 ULP
off), and `tests/test_markers_parity.py` asserts **1-pixel** agreement on circle
centers rather than bit-equality. On the bundled fixture 4 of 65 centers are
affected, about 0.1 % of the axis range and well inside the printed marker's own
size. Everything upstream (the raw vote accumulator, the detected count, the
radius and the ordering) is still exact, and the tests check that separately so
the relaxed bound cannot hide a real regression.

### Browser smoke test

Unit tests cannot reach the parts that actually break in a browser: that Pyodide
boots in a Web Worker, that the package zip unpacks, that the RGBA handoff
survives the JS-to-Python boundary, and that a click on the canvas lands on the
right image pixel. So there is an end-to-end test that drives the real UI in
Chromium through real gestures (file picker, canvas clicks, dialog, keyboard):

```bash
npm i -D playwright && npx playwright install chromium firefox webkit   # once
python tests/browser/run.py                 # headless, Chromium
python tests/browser/run.py --headed        # watch it happen
python tests/browser/run.py --ps1           # over the double-click launcher's server
python tests/browser/run.py --dist          # against the built dist/PlotDigitizer/
python tests/browser/run.py --all-browsers  # Chromium, Firefox and WebKit
```

`--ps1` swaps `tools/serve.py` for the PowerShell server the `.cmd` launcher
uses, and is worth a run before shipping a build. The two are not
interchangeable from the app's point of view. Pyodide asks for its 10 MB wasm
and its loader module at the same time and reads neither until both have
arrived, so a server that answers one request at a time blocks inside the wasm
write while the loader it is waiting for sits in the queue behind it: the
runtime never boots and the app hangs on whatever the user did first. The
PowerShell server therefore serves on several threads, as `serve.py` always
has, and this is the run that proves it still does.

`--dist` runs the same checks against the folder `make_dist.py` builds, which
is assembled by a different code path from the repo it came from: a file left
out of its include lists is missing only there. That copy also carries no
`plot_digitizer/` sources, so passing proves the prebuilt payload suffices on a
machine with no Python to rebuild it. `--dist --ps1` together is the exact
configuration a Windows recipient double-clicks into, and is the last thing to
run before sending a build.

It digitizes three figures from
[`tests/synthetic_figure.py`](tests/synthetic_figure.py) whose data coordinates
are known exactly, so accuracy is *measured*, not eyeballed: a hysteresis loop,
a scatter of markers (the other extraction mode), and a curve on logarithmic
axes (driven right through the Scale dropdown, because a log axis read as linear
puts every point somewhere plausible and wrong). Then it digitizes a **real
published figure**, rebuilt from a parity fixture, and compares the result
against the numbers MATLAB got from the same figure, the only check that the
numpy inside WebAssembly agrees with the numpy the rest of the suite runs on.

It then opens a saved project, and a MATLAB-era `.pdig`: those two are the flows
whose failure mode is invisible to a unit test, because the settings come back
and only the figure is missing. It also covers Save As on the branch taken by
browsers with no save dialog; asserts that the page requests nothing from
outside the local server, which is what keeps the offline guarantee from quietly
lapsing; that <kbd>Esc</kbd> really abandons a second calibration rather than
applying the values left in the dialog; and that the canvas shortcuts stay out
of the way of an open dialog and of the column splitters, either of which can
otherwise move or delete a point behind the user's back.

One more check exists because its failure would be silent for a quarter of an
hour: that the page keeps telling the launcher it is still open. Nothing breaks
when it stops, since the ping is not load-bearing for anything the user can see, so
the only symptom is the app going dead fifteen minutes into a session, long
after whatever broke it.

Latest run: **52/52 checks**, against the sources on Chromium. The full sweep is
all three engines (Chromium, Firefox and WebKit), against the sources, against
the built folder, and against that folder served by the PowerShell launcher; run
it before shipping. In that last run the loop came back to **0.34 % of the axis
range at worst, 0.05 % on average**, marker centers to **0.025 %**, the log-log
curve to **0.007 decades**, and the paper figure to **4.2×10⁻¹⁶ of its own data
range**, which is MATLAB's answer to the last bit.

The harness also refuses to test a server it did not start. Both servers take a
port given on the command line literally and exit if it is busy, and that exit
has to be visible here: an app left running from an earlier session answers
instead, every check passes, and the run proves nothing about the code in front
of it. That is what the keep-alive check above is for.

Running the other two engines is worth the download. They have no File System
Access API, so Save and Open take a different path there, and WebKit has no
`OffscreenCanvas`, which the app therefore cannot use in the one place every
session passes through: with it, loading an image fails outright in Safari.

---

## Performance

Times below are for one Extract, measured on a desktop CPython. The marker rows
use the bundled parity fixture (about 1 Mpx); the loop rows use the synthetic
figure from `tests/synthetic_figure.py`, which is the only dashed case in the
repository. In the browser, WebAssembly costs roughly a further factor of two to
three, and the work happens in a Web Worker so the page stays responsive
throughout.

| operation | time |
|---|---|
| trace a solid closed loop | 1.1 s (1.0 to 2.7 s on the paper fixtures) |
| trace the same loop dashed (112 bridged gaps) | 4.0 s |
| markers, `centroid` | 0.45 s |
| markers, `template` (default) | 1.7 s |

The MATLAB edition, warm, is within a factor of two of these either way: 0.7 to
1.6 s for a line on the three paper fixtures, 1.2 s for the markers.

The dominant costs, and what keeps them down:

- **Thinning** evaluates its conditions only at pixels that are still
  foreground, through an index list, rather than across the whole image, in
  both editions. The tracer skeletonizes once per tolerance-ladder rung and
  dash bridging skeletonizes again, so the whole-image form takes about 80% of
  a trace.
- **Connected components** works inside the mask's own bounding box, which is a
  small part of a typical figure.
- **Dash bridging** collects every component's pixels in one pass over the
  labeled image, and walks each component inside its own bounding box. Asking
  for one component at a time would re-scan the whole figure once per dash, and
  tracing a dashed curve is the slowest thing the tool does, the one case where
  it is slow enough to notice.
- **The color mask** is computed once per extraction and thresholded per
  tolerance rung, rather than recomputed for each of the six rungs.
- **The Hough accumulator** votes straight into linear indices, so its cost
  follows the number of outline pixels rather than the image area, and its peak
  search runs over the cells above the vote threshold alone, kept in
  column-major order so the first maximum is MATLAB's. It votes without
  deduplicating them, which is safe for a reason worth stating: for one offset
  the vote is a translation of the outline pixels, and those are distinct, so
  the targets are too.
- **The NCC correlation** uses an FFT rather than 625 whole-array passes,
  agreeing with the direct form to ~1e-12, far below the 0.30 acceptance
  threshold. Both paths are kept and their equivalence is a test.
- **Tip extension** marches a whole ray at once. It samples along a ray a
  quarter-pixel at a time and stops at the first sample off the ink, and asking
  that one sample at a time (in Python, wrapping each float in an array to
  round it) would be by a wide margin the most expensive thing the tracer does
  on a figure with any width to it. The vectorized form computes the same doubles:
  the step is a power of two, so `k * step` and the running `t += step` are both
  exact and equal, and the offsets are built in the same order and rounded by
  the same rule. Both editions still reproduce their own oracle dumps bit for
  bit, which is what makes it a rewrite of the loop rather than of the answer.

There is also a **floor under how bad an input may be**, which is not an
optimization but a refusal. Every stage below the mask sizes its searches off
the stroke width, and a page of one color measures as a stroke a hundred pixels
wide: tip extension would then search a reach and a cone scaled from that, and
an all-black 400x300 image would take **eight minutes** to arrive at fifty points
describing nothing. A mask covering more than half the plot area is therefore refused
before anything measures it, in words the reader can act on, in hundredths of a
second. Half is sixteen times the widest mask any figure in this repository
produces (3.1% of the ROI, at the loosest rung) and half of what a flat page
gives, so the two cannot be confused. See `_FLOOD_FRAC` in `trace_curve.py`.
