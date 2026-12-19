// Build-wide constants, shared by the page and the worker (both ES modules).
//
// PYODIDE_BASE points at a CDN by default. To run fully offline, or to pin the
// runtime so the tool still works years from now independently of any CDN,
// vendor it with `python tools/vendor_pyodide.py`, which writes
// web/vendor/pyodide/ and flips USE_VENDORED below. Nothing else changes.
export const PYODIDE_VERSION = "314.0.4";

// Set to true by tools/vendor_pyodide.py once the local copy exists.
const USE_VENDORED = true;

// Absolute site root, derived from this file's own URL (it lives in /js/).
// Page-relative paths like "./py/..." cannot be used: the worker resolves
// relative URLs against its own script location, so they would silently become
// "/js/py/...". Anchoring here makes every path correct from both contexts.
const ROOT = new URL("../", import.meta.url).href;

export const CONFIG = {
  PYODIDE_VERSION,
  PYODIDE_BASE: USE_VENDORED
    ? ROOT + "vendor/pyodide/"
    : `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`,
  // The plot_digitizer package, zipped by tools/build_web.py.
  PACKAGE_URL: ROOT + "py/plot_digitizer.zip",
  APP_VERSION: "1.2.0",
};
