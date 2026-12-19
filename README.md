# Plot Digitizer

Extract numerical `(x, y)` data from raster images of plots, including figures
from scientific papers, magnetization curves, hysteresis loops, and other 2-D
line or scatter plots.

The entire application, including image processing, runs in your browser.
There is nothing to install or configure. **Nothing is uploaded**: your figures
never leave your computer. When run locally, the app makes no external requests
and works without a network connection.

Unlike most general-purpose digitizers, Plot Digitizer handles **multivalued
curves**. Conventional digitizers generally assume one `y` value per `x`, so
points can be ordered from left to right. A magnetic hysteresis loop violates
this assumption: it has ascending and descending branches that meet at the
tips, with two values of `y` for most values of `x`. Plot Digitizer treats the
curve as a connected geometric shape rather than a function, recovering the
entire loop as one ordered sequence without manually digitizing and joining
its branches.

It can also separate a hysteresis loop from the **initial magnetization
curve**, when both appear on the same axes, and combine them into a single
sequence following the measurement history.

---

## Running it

**Online:** Open https://jsilveyra.github.io/plot-digitizer/. The application
is served through GitHub Pages, but all image processing takes place in your
browser, and figures are never uploaded. A network connection is needed only
to load the app. The online version counts page visits with
[GoatCounter](https://www.goatcounter.com/), without cookies or stored personal
data; the downloaded version does not. In Firefox and Safari, where a web page
cannot open a save dialog, each save or export may download a new file.

**On your computer:** Download `PlotDigitizer-1.2.0.zip` from the
[latest release](https://github.com/jsilveyra/plot-digitizer/releases/latest)
or [Zenodo](https://doi.org/10.5281/zenodo.24984685), extract it, and launch the
application as described below.
The archive includes everything needed to run offline.

If you instead download a copy of the source code, either by cloning the
repository or downloading its source archive, you must first obtain the
browser's Python runtime. Run this command once to download it (about 16 MB):

```bash
python tools/vendor_pyodide.py
```

**On Windows, double-click `PlotDigitizer.exe`.** The application opens in
your browser, with no separate window to keep open or close afterward. Close
the browser tab when finished. On the first load, the runtime indicator
shows *starting…* for a few seconds while the Python runtime unpacks. You can
select your image right away; it is processed once the runtime is ready.

`PlotDigitizer.cmd` provides the same launcher as a plain script. Use it if
Windows blocks the unsigned `.exe`, as can happen with executables received
by email. Both launchers resolve paths relative to their own location, so the
application also works from folders on synced drives whose paths differ
between computers.

**On macOS or Linux**, run the following command from the application folder:

```bash
python3 tools/serve.py
```

The folder can be placed anywhere: Desktop, Documents, a network share, or a
USB drive. Keep its contents together, however. The application is the entire
folder, not a single executable.

Opening the app directly through `file://` **will not work**, because browsers
restrict the loading of ES modules and Web Workers from the filesystem. Any
static web server can serve the application.

## Using it

**The Help menu contains the complete user guide.** It covers loading
figures, calibrating axes, selecting curve colors, extracting and manually
refining points, exporting CSV or Excel files, saving projects, keyboard and
mouse controls, and the tool's limitations.

Three things are worth knowing before your first extraction:

- Set **Mode** before extracting. For a hysteresis loop, select *Closed loop*
  instead of the default *Monovalued*, which orders points from left to right.
  If the figure also contains the initial magnetization curve, select
  *Closed loop + initial curve* to recover both in measurement order.
- Set **Scale** (Linear, Semi-log X, Semi-log Y, or Log-log) *before*
  calibrating the axes.
- Calibration normally uses **two reference points**, each with known X and Y
  values. If the figure has no suitable points, set *Reference points* to
  **4**, then select two points with known X values and two with known Y
  values, each pair along its corresponding axis.

**Projects** (Project menu) preserve the entire session, including the image,
in a `.pdig.json` file. This is plain JSON, with the image embedded as a data
URL. The format is deliberately self-describing: projects remain readable
with a text editor and can be reopened even if the original image has been
deleted.

Pixel coordinates stored in a project (reference points, excluded regions,
and the marker example) are indexed from 1, as in MATLAB. Code using zero-based
indexing, such as NumPy, must subtract 1.

When running locally through the supplied launcher, *Save* writes back to
the original project file in every supported browser. In Firefox and Safari,
where a web page cannot open a save dialog, the launcher provides the
desktop's.

**Exports** are available as delimited text files or Excel workbooks. The
number of significant figures, column separator, and decimal mark are
configured in the final panel, where the points table previews exactly what
will be exported. The underlying point values retain their full precision,
so export settings can be changed and files regenerated without losing data.

## Command line

The same extraction engine can run without a browser, allowing scripting and
batch processing. It requires Python 3, NumPy, and Pillow:

```bash
pip install numpy pillow
```

Run the following commands from the source code folder (a clone or the source
archive).

To re-extract a saved project using its stored settings:

```bash
python -m plot_digitizer.cli --project figure.pdig.json -o points.csv
```

Alternatively, provide an image, calibration points (pixel coordinates followed
by data values), and the curve color:

```bash
python -m plot_digitizer.cli figure.png --px 100,500 900,100 --data 0,0 10,5 --mode line --curve closed --color 0,0,0 -n 100 -o points.csv
```

For all available options, run:

```bash
python -m plot_digitizer.cli --help
```

The application consists of static files, so any web server can also host
the `web/` folder once the runtime has been downloaded into it.

---

## See also

[MagAnalyst](https://github.com/jsilveyra/mag-analyst), for fitting magnetic
models to measured `M(H)` curves.

Plot Digitizer is independent of MagAnalyst and requires no other application
to be installed.

---

## Contact

Josefina María Silveyra, <jsilveyra@fi.uba.ar>  
Juan Manuel Conde Garrido, <jmcondegarrido@fi.uba.ar>

University of Buenos Aires · CONICET, Argentina

Bug reports and suggestions are welcome, especially figures that the tool
fails to digitize correctly. An example of a failed extraction is particularly
helpful for diagnosing and improving the method.

---

## License

MIT. See [`LICENSE.txt`](LICENSE.txt).

`resample.py`, derived from `interparc` (arc-length interpolation by John
D'Errico), is licensed under BSD 2-Clause.

The runtime in `web/vendor/pyodide/` is redistributed unmodified under its
own licenses (Pyodide: MPL-2.0; NumPy: BSD 3-Clause), with the full license
texts in `web/vendor/pyodide/THIRD-PARTY-LICENSES.txt`.

References for the implemented algorithms (the thinning methods of Zhang and
Suen and of Lü and Wang, the circular Hough transform of Duda and Hart, and
Lewis's normalized cross-correlation) are also given in `LICENSE.txt`.

Copyright © 2026 Josefina María Silveyra and Juan Manuel Conde Garrido.