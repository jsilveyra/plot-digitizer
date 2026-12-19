// Project save/open and CSV export.
//
// The native format is **plain JSON with the image inlined as a data URL**
// (`.pdig.json`). The MATLAB tool used `.pdig`, a MAT-file under a custom
// extension, which takes a MAT-file reader to open; a paper-linked tool should
// still be openable in ten years with nothing but a text editor, so the web
// format is deliberately self-describing. Legacy `.pdig` files are still
// readable (see `openLegacyPdig`), so no existing project is stranded.
//
// Every pixel position in the file (`calibration.px`, `excludeRegions`,
// `markerTemplate`) is 1-based [column, row], as in MATLAB: the center of the
// top-left pixel is [1, 1]. A 0-based reader (numpy, PIL, OpenCV, a canvas)
// subtracts 1. Points are in data units and need no conversion.

// 1 = MATLAB .pdig, 2 = this JSON format, 3 = the same with a calibration that
// may hold four reference points instead of two.
export const PROJECT_VERSION = 3;

// What a project is identified by. Two strings name this one format and both
// open; the first is what a save writes.
export const PROJECT_FORMAT = "plot-digitizer";
export const PROJECT_FORMATS = [PROJECT_FORMAT, "maganalyst-plot-digitizer"];

const SAVED_KEYS = [
  "calibration", "calibPoints", "logX", "logY",
  "targetColor", "colorPicked", "tolerance", "toleranceUserEdited",
  "mode", "curveMode", "method", "nPoints", "dashGapFactor", "splitMerged", "firstPoint", "bridgeOccluded",
  "excludeRegions", "markerTemplate", "points", "userEdited",
  "xlabel", "ylabel", "imageName",
  "sigFigs", "exportFormat", "colSep", "decSep",
];

export function serializeProject(state) {
  const out = { format: PROJECT_FORMAT, version: PROJECT_VERSION };
  for (const k of SAVED_KEYS) out[k] = state[k];
  out.image = state.imageDataURL;
  out.width = state.width;
  out.height = state.height;
  return JSON.stringify(out, null, 1);
}

export function parseProject(text) {
  const p = JSON.parse(text);
  if (!PROJECT_FORMATS.includes(p.format)) {
    throw new Error("Not a Plot Digitizer project file.");
  }
  if (!p.image) throw new Error("Project file has no image.");
  return p;
}

// What an export looks like when the caller says nothing: the same defaults the
// panel opens on.
export const EXPORT_DEFAULTS = { sigFigs: 6, colSep: ",", decSep: "." };

/**
 * One value as text, at a given number of significant figures.
 *
 * `sigFigs` is a count, or "full" for every digit the number holds, which is
 * what a round trip through the file preserves exactly. Points are stored as
 * measured, so this only ever decides how they are written and shown.
 *
 * `Number.isFinite` rather than the global one, which coerces: a coordinate the
 * Python side could not compute arrives as JSON `null` (JSON has no NaN), and
 * the global form would call it finite and throw on `null.toPrecision`, failing
 * a whole export instead of leaving one field empty.
 */
export function formatNumber(v, sigFigs = EXPORT_DEFAULTS.sigFigs, decSep = ".") {
  const rounded = roundTo(v, sigFigs);
  // Not only the incoming value: rounding one near the top of the range upward
  // runs off the end of it, and "Infinity" in a data file says nothing to any
  // reader of it, where an empty field says "no number" to all of them.
  if (!Number.isFinite(rounded)) return "";
  const text = String(rounded);
  return decSep === "." ? text : text.replace(".", decSep);
}

/**
 * The same rounding as a number, for a spreadsheet cell, which holds a value
 * rather than the text of one. A workbook and a CSV written from the same
 * points then carry the same digits.
 */
export function roundTo(v, sigFigs = EXPORT_DEFAULTS.sigFigs) {
  if (!Number.isFinite(v)) return NaN;
  const digits = Number(sigFigs);
  if (!Number.isFinite(digits)) return v;
  return parseFloat(v.toPrecision(Math.min(17, Math.max(1, Math.round(digits)))));
}

/**
 * Delimited text with the axis labels as the header row.
 *
 * `opts` carries the panel's export settings: `sigFigs`, `colSep` and `decSep`.
 * A decimal comma needs a column separator that is not a comma, which the panel
 * enforces; here the two are simply used as given.
 */
export function toCSV(points, xlabel, ylabel, opts = {}) {
  const { sigFigs, colSep, decSep } = { ...EXPORT_DEFAULTS, ...opts };
  const field = (text) => csvField(text, colSep);
  const lines = [`${field(xlabel)}${colSep}${field(ylabel)}`];
  for (const [x, y] of points) {
    lines.push(`${formatNumber(x, sigFigs, decSep)}${colSep}${formatNumber(y, sigFigs, decSep)}`);
  }
  return lines.join("\r\n") + "\r\n";
}

/** Quote a header field if it holds the separator, a quote or a newline. */
function csvField(text, colSep = ",") {
  const s = String(text ?? "");
  const special = new RegExp(`["\r\n${colSep.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}]`);
  return special.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function downloadText(filename, text, mime = "application/json") {
  downloadBlob(filename, new Blob([text], { type: mime }));
}

/** The same, for a file that is bytes rather than text (an .xlsx workbook). */
export function downloadBytes(filename, bytes, mime = "application/octet-stream") {
  downloadBlob(filename, new Blob([bytes], { type: mime }));
}

function downloadBlob(filename, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoking immediately can cancel the download in some browsers.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** Open a file picker and resolve with the chosen File (or null if canceled). */
export function pickFile(accept) {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.onchange = () => resolve(input.files[0] || null);
    // Older browsers report a dismissed picker with no event at all, which
    // would leave the caller awaiting forever; window focus returning with no
    // file chosen is the fallback signal for those.
    input.oncancel = () => resolve(null);
    window.addEventListener("focus", function once() {
      window.removeEventListener("focus", once);
      // Focus comes back before `change` fires, so this cannot answer straight
      // away: on a slow machine, or with a large file, resolving null here
      // would discard a file the user did pick and make the menu item look
      // dead. Poll briefly instead, and only give up once nothing has arrived.
      let waited = 0;
      const poll = setInterval(() => {
        waited += 100;
        if (input.files.length || waited >= 1500) {
          clearInterval(poll);
          resolve(input.files[0] || null);
        }
      }, 100);
    });
    input.click();
  });
}

export function suggestName(state, ext) {
  const base = baseName(state.projectName || state.imageName || "digitized");
  return `${base}${ext}`;
}

/** Strip a directory, and the .pdig.json / .csv / image extension. */
export function baseName(name) {
  const leaf = String(name).split(/[/\\]/).pop();  // Windows or POSIX
  return leaf.replace(/\.pdig\.json$/i, "").replace(/\.[^.]+$/, "");
}

/** True when this browser can offer a real Save-As dialog. */
export function canPickSaveFile() {
  return typeof window !== "undefined" && typeof window.showSaveFilePicker === "function";
}

export const PROJECT_FILE_TYPE = {
  description: "Plot Digitizer project",
  accept: { "application/json": [".pdig.json", ".json"] },
};

/** What each kind of file is called in a save dialog. */
export const FILE_TYPES = {
  project: PROJECT_FILE_TYPE,
  csv: { description: "Delimited text", accept: { "text/csv": [".csv"] } },
  xlsx: {
    description: "Excel workbook",
    accept: {
      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [".xlsx"],
    },
  },
};

/**
 * Ask the user where to save, and return a writable file handle.
 *
 * Uses the File System Access API when the browser has it (Chrome/Edge): that
 * gives a real save dialog, lets the name be chosen, and returns a handle
 * that can be written to again later, so "Save" overwrites in place rather than
 * dropping a new "project (1).pdig.json" in Downloads every time.
 * Returns null if the user cancels, or undefined when unsupported.
 */
export async function pickSaveHandle(suggestedName, type = PROJECT_FILE_TYPE) {
  if (!canPickSaveFile()) return undefined;
  try {
    return await window.showSaveFilePicker({
      suggestedName,
      types: [type],
    });
  } catch (err) {
    if (err && err.name === "AbortError") return null;   // user canceled
    throw err;
  }
}

/**
 * Open a project through the file picker, returning {file, handle}.
 *
 * When the File System Access API is available the handle comes back too, so a
 * later "Save" can write straight back to the file that was opened instead of
 * asking again. `handle` is null on the fallback path.
 */
export async function pickProjectFile() {
  if (typeof window !== "undefined" && typeof window.showOpenFilePicker === "function") {
    try {
      const [handle] = await window.showOpenFilePicker({
        types: [PROJECT_FILE_TYPE, {
          description: "MATLAB Plot Digitizer project",
          accept: { "application/octet-stream": [".pdig"] },
        }],
        multiple: false,
      });
      return { file: await handle.getFile(), handle };
    } catch (err) {
      if (err && err.name === "AbortError") return { file: null, handle: null };
      // Fall through to the input-element path on anything else (some
      // embedded/webview contexts expose the API but refuse to use it).
    }
  }
  return { file: await pickFile(".pdig.json,.json,.pdig"), handle: null };
}

/** Write text through a file handle obtained from pickSaveHandle/open. */
export async function writeHandle(handle, text) {
  const w = await handle.createWritable();
  await w.write(text);
  await w.close();
}
