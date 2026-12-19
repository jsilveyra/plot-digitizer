// Application wiring: panels, canvas, table, keyboard, and the worker bridge.

import { CONFIG } from "./config.js";
import { Bridge } from "./bridge.js";
import { Session } from "./state.js";
import { Viewport } from "./viewport.js";
import { calibrationMaps } from "./calib.js";
import {
  serializeProject, parseProject, toCSV, formatNumber, roundTo,
  downloadText, downloadBytes, pickProjectFile, suggestName, baseName,
  canPickSaveFile, pickSaveHandle, writeHandle, FILE_TYPES,
} from "./project.js";
import { pointsToXLSX } from "./xlsx.js";
import * as localFiles from "./localfs.js";

const $ = (id) => document.getElementById(id);

const el = {
  runtime: $("runtimeBadge"), status: $("status"), cursorReadout: $("cursorReadout"),
  loadImageBtn: $("loadImageBtn"), imageInput: $("imageInput"), imageName: $("imageName"),
  scaleSelect: $("scaleSelect"), calibrateBtn: $("calibrateBtn"), calibHint: $("calibHint"),
  calibPointsSelect: $("calibPointsSelect"),
  colorSwatch: $("colorSwatch"), pickColorBtn: $("pickColorBtn"),
  toleranceInput: $("toleranceInput"), colorHint: $("colorHint"),
  typeSelect: $("typeSelect"), typeHint: $("typeHint"),
  curveModeSelect: $("curveModeSelect"),
  firstPointRow: $("firstPointRow"), firstPointSelect: $("firstPointSelect"),
  nPointsRow: $("nPointsRow"), nPointsInput: $("nPointsInput"),
  dashGapRow: $("dashGapRow"), dashGapInput: $("dashGapInput"),
  splitMergedRow: $("splitMergedRow"), splitMergedInput: $("splitMergedInput"),
  bridgeOccludedRow: $("bridgeOccludedRow"), bridgeOccludedInput: $("bridgeOccludedInput"),
  methodRow: $("methodRow"), methodSelect: $("methodSelect"),
  splitLeft: $("splitLeft"), splitRight: $("splitRight"), layout: document.querySelector(".layout"),
  projectNameEl: $("projectName"), aboutDialog: $("aboutDialog"),
  aboutVersion: $("aboutVersion"), aboutRuntime: $("aboutRuntime"),
  refPointDialog: $("refPointDialog"), refPointTitle: $("refPointTitle"),
  refX: $("refX"), refY: $("refY"), refPointPx: $("refPointPx"),
  refXField: $("refXField"), refYField: $("refYField"),
  extractBtn: $("extractBtn"), extractHint: $("extractHint"),
  excludeBtn: $("excludeBtn"), clearExcludeBtn: $("clearExcludeBtn"),
  markerTemplateBtn: $("markerTemplateBtn"), clearTemplateBtn: $("clearTemplateBtn"),
  addPointBtn: $("addPointBtn"), removePointBtn: $("removePointBtn"),
  reverseOrderBtn: $("reverseOrderBtn"),
  undoBtn: $("undoBtn"), fitBtn: $("fitBtn"), insetToggle: $("insetToggle"),
  xlabelInput: $("xlabelInput"), ylabelInput: $("ylabelInput"), exportBtn: $("exportBtn"),
  sigFigsSelect: $("sigFigsSelect"), exportFormatSelect: $("exportFormatSelect"),
  colSepRow: $("colSepRow"), colSepSelect: $("colSepSelect"),
  decSepRow: $("decSepRow"), decSepSelect: $("decSepSelect"),
  canvas: $("canvas"), emptyHint: $("emptyHint"),
  loadImageCenterBtn: $("loadImageCenterBtn"),
  advancedOptions: $("advancedExtractOptions"),
  modeBar: $("modeBar"), modeText: $("modeText"), modeCancel: $("modeCancel"),
  table: $("pointsTable"), pointCount: $("pointCount"), thX: $("thX"), thY: $("thY"),
  projectMenuBtn: $("projectMenuBtn"), projectMenu: $("projectMenu"),
  helpMenuBtn: $("helpMenuBtn"), helpMenu: $("helpMenu"),
  calibDialog: $("calibDialog"), calibError: $("calibError"),
  calibDialogHint: $("calibDialogHint"),
  calibFields2: $("calibFields2"), calibFields4: $("calibFields4"),
  colorDialog: $("colorDialog"), colorList: $("colorList"),
};

// What the Method dropdown offers for each Type. For markers this is
// deliberately not every method the core supports: across the validation
// figures, Template matched or beat Circle and Auto in every case, including
// the round overlapping markers Circle exists for, so only Template and
// Centroid earn a place. The core still accepts "auto" and "circle", so
// re-adding them here would work as is.
const METHOD_ITEMS = {
  line: [["skeleton", "Skeleton trace (Zhang-Suen)"]],
  markers: [["template", "Template match (Lewis NCC)"],
            ["centroid", "Centroid (connected components)"]],
};

// Hover text for the Method row. Which of the two to reach for is the one
// thing about marker mode that is not obvious from the names.
const METHOD_HELP =
  "Template match correlates a marker-shaped patch across the plot, so touching " +
  "and overlapping markers each keep their own peak. The right default, and the " +
  "only method that can use a marker example.\n\n" +
  "Centroid averages the pixels of each blob of marker color. It needs no example, " +
  "but it merges touching markers and places each center less precisely. Reach " +
  "for it when template match misreads the figure.";

const session = new Session(() => refreshAll());
const bridge = new Bridge(runtimeProgress);
const viewport = new Viewport(el.canvas, session, {
  onPick: handleColorPick,
  onCalibClick: handleCalibClick,
  onExclude: handleExcludeDrawn,
  onMarkerTemplate: handleMarkerTemplateDrawn,
  onTemplateChanged: () => refreshAll(),
  onTemplateCommitted: describeTemplate,
  onAddPoint: handleAddPoint,
  onSelect: () => renderTable(),
  onPointsChanged: () => renderTable(),
  onPointsCommitted: () => refreshAll(),
  onCalibMoved: () => {},
  onCalibCommitted: () => refreshAll(),
  onCalibMarkerDblClick: editReferencePoint,
  onCursor: showCursorPosition,
});

let busy = false;
// The label of the task currently running, and the worker's latest progress
// line. Both feed the status bar; see runtimeProgress.
let busyLabel = "";
let runtimeStep = "";

// ---------------------------------------------------------------- status

function setStatus(text, kind = "") {
  el.status.textContent = text;
  el.status.parentElement.className = "statusbar" + (kind ? " " + kind : "");
}

/** A number for the cursor readout: enough digits to be useful, not a wall. */
function readoutNumber(v) {
  if (!Number.isFinite(v)) return "?";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(3);
  return v.toPrecision(5).replace(/\.?0+$/, "");
}

/**
 * Live cursor position in the footer, in DATA units.
 *
 * Where the pointer is on the figure is the one thing a digitizer knows that a
 * reader of the printed plot has to estimate, and it answers "is this really
 * the value I think it is" without placing a point to find out. It also makes
 * the calibration checkable at a glance: hover a printed tick and the reading
 * should be that tick's own number.
 *
 * Blank before the axes are calibrated, where the only coordinates available
 * are image pixels and mean nothing to anyone.
 */
function showCursorPosition(imgPt) {
  // viewport.maps() rather than calibrationMaps(): this runs on every pointer
  // move, and that one is memoized against the calibration.
  const maps = imgPt && session.state.bitmap ? viewport.maps() : null;
  el.cursorReadout.textContent = maps
    ? `(X, Y) = (${readoutNumber(maps.mapX(imgPt[0]))}, ${readoutNumber(maps.mapY(imgPt[1]))})`
    : "";
}

/**
 * A progress line from the worker ("Loading numpy…", "Loading digitizer…").
 *
 * These arrive while the Python runtime boots, which can overlap a task the
 * user has already started: the first thing anyone does is load an image, and
 * that waits on the runtime. Showing the progress line on its own would replace
 * "Decoding image…" with something unrelated and make the app look stuck, so
 * when a task is running the two are shown together.
 */
function runtimeProgress(message) {
  runtimeStep = message;
  setStatus(busy ? `${busyLabel} (${message})` : message, "busy");
}

function fail(err) {
  console.error(err);
  setStatus(String(err.message || err), "error");
}

async function withBusy(label, fn) {
  if (busy) return;
  busy = true;
  busyLabel = label;
  // The panel buttons gray out, but the canvas is not a button: without this
  // the user could still drag a point or a reference marker while the tracer
  // runs. The point would be overwritten by the result; the marker would be
  // worse, leaving the returned data mapped through the calibration that was
  // sent rather than the one now drawn. Panning and zooming stay live.
  viewport.locked = true;
  // A task started before the runtime finished booting is waiting on it, and
  // that is worth saying: it is the difference between "slow" and "broken".
  setStatus(bridge.isReady() ? label : `${label} (${runtimeStep || "starting Python…"})`, "busy");
  refreshAll();
  try {
    return await fn();
  } catch (err) {
    fail(err);
  } finally {
    busy = false;
    busyLabel = "";
    viewport.locked = false;
    refreshAll();
  }
}

/**
 * Show a modal dialog, resolving with the value it was closed by.
 *
 * The three dialogs here all need the same open-and-await, so it lives in one
 * place rather than three copies of the add-then-remove listener dance.
 *
 * `returnValue` is cleared first as a guard rather than a fix: a <dialog> keeps
 * the last value it was given, and only the paths that supply one (a submit
 * button's `value`, an explicit `close(v)`) or a native Escape (which resets it
 * to "") ever change it. A bare `close()` would leave the previous answer in
 * place, so a dialog once closed with "ok" would report "ok" on the next
 * dismissal too, which on the calibration dialog would mean applying the
 * numbers still in the fields. Nothing calls `close()` bare today; clearing up
 * front means nothing has to keep remembering not to.
 */
function showDialog(dialog) {
  dialog.returnValue = "";
  return new Promise((resolve) => {
    dialog.addEventListener("close", function once() {
      dialog.removeEventListener("close", once);
      resolve(dialog.returnValue);
    });
    dialog.showModal();
  });
}

// ------------------------------------------------------------- bootstrap

(async function boot() {
  viewport.resize();
  try {
    await bridge.init();
    el.runtime.textContent = "Python ready";
    el.runtime.className = "runtime ready";
    // Not if something is already running: the runtime usually finishes booting
    // while the first image load is queued behind it, and overwriting that
    // task's status with an invitation to start one would read as if the load
    // had been forgotten.
    if (!busy) setStatus("Load a plot image (or open a project) to begin.");
  } catch (err) {
    el.runtime.textContent = "Python failed";
    el.runtime.className = "runtime error";
    fail(err);
  }
  refreshAll();
})();

// ----------------------------------------------------------- image load

/** The point count a project asks for, held inside what the panel offers.
 *
 * A project file can name a count from outside that range, and extraction
 * refuses one, which would strand the project behind a message naming a
 * number the reader never typed.
 */
function clampPoints(n) {
  const v = Math.round(Number(n));
  if (!Number.isFinite(v)) return 100;
  return Math.min(5000, Math.max(4, v));
}

/** Unfold Advanced options when a setting inside it is away from its default.
 *
 * Folded away, a project's own dash gap or a cleared checkbox would extract
 * differently from what the panel appears to say, with nothing on screen to
 * show why.
 */
function revealAdvancedOptions() {
  const s = session.state;
  const off = s.firstPoint !== "auto" || s.dashGapFactor !== 3 ||
    !s.splitMerged || !s.bridgeOccluded ||
    (s.excludeRegions && s.excludeRegions.length > 0) || !!s.markerTemplate;
  if (off) el.advancedOptions.open = true;
}

el.loadImageBtn.addEventListener("click", () => el.imageInput.click());
el.loadImageCenterBtn.addEventListener("click", () => el.imageInput.click());
el.imageInput.addEventListener("change", async () => {
  const file = el.imageInput.files[0];
  if (file) await loadImageFile(file);
  el.imageInput.value = "";
});

async function loadImageFile(file) {
  const dataURL = await fileToDataURL(file);
  await adoptImage(dataURL, file.name);
}

/**
 * Decode an image in the browser and hand the raw RGBA to Python.
 * Using the browser's own decoder is what keeps Pillow out of the Pyodide
 * build: the base payload stays Pyodide plus numpy.
 */
async function adoptImage(dataURL, name) {
  await withBusy("Decoding image…", () => loadImageInto(dataURL, name));
}

/**
 * The body of adoptImage, without the busy guard.
 *
 * Opening a project has to call this directly. `withBusy` refuses to run while
 * another busy operation is in flight, so nesting it inside the project-open
 * task would silently skip the whole image load and leave a project open with
 * no pixels behind it.
 */
async function loadImageInto(dataURL, name) {
  const bitmap = await decodeImage(dataURL, name);
  const off = pixelCanvas(bitmap.width, bitmap.height);
  const octx = off.getContext("2d", { willReadFrequently: true });
  octx.drawImage(bitmap, 0, 0);
  const rgba = octx.getImageData(0, 0, bitmap.width, bitmap.height).data;

  // A Uint8Array copy, because the buffer is transferred to the worker and
  // the original ImageData would be detached.
  await bridge.call("set_image", { width: bitmap.width, height: bitmap.height },
    new Uint8Array(rgba));
  const { frame } = await bridge.call("detect_frame");

  // Commit every image-derived field together, only once Python actually
  // holds the pixels. Assigning width/height before the awaits would leave a
  // window where the UI believes an image is loaded that the worker has never
  // seen, and anything keying off `state.width` would act on it.
  const s = session.state;
  const resized = !!s.width && (s.width !== bitmap.width || s.height !== bitmap.height);
  s.bitmap?.close();     // the outgoing bitmap holds decoded pixels; release them
  s.bitmap = bitmap;
  s.imageDataURL = dataURL;
  s.imageName = name;
  s.width = bitmap.width;
  s.height = bitmap.height;
  s.frame = frame;

  // A calibration is a mapping from THIS image's pixels, so a differently sized
  // image invalidates it, and with it the extracted points and the exclusion
  // rectangles. Left in place they would look fine and quietly produce data
  // values off by whatever the two figures' scales differ by. Same-size means a
  // re-exported or retouched copy of the same figure, where keeping the
  // calibration is the whole point.
  if (resized) {
    s.calibration = null;
    s.points = [];
    s.excludeRegions = [];
    s.markerTemplate = null;   // also image-pixel coordinates
    s.selectedIdx = -1;
    s.userEdited = false;
    s.colorPicked = false;
    viewport.reset();
  }

  session.clearUndo();
  session.markDirty();
  viewport.fit();
  el.imageName.textContent = `${name} · ${bitmap.width}×${bitmap.height} px`;
  setStatus(
    resized
      ? "Image loaded. It is a different size, so the old calibration and points were cleared. Calibrate the axes."
      : frame
        ? "Image loaded. The green box is the plot frame it found, as a guide. Now calibrate the axes."
        : "Image loaded. Now calibrate the axes."
  );
}

/**
 * A surface to read an image's pixels off.
 *
 * `OffscreenCanvas` where it exists, a detached `<canvas>` where it does not.
 * Safari only gained `OffscreenCanvas` in 16.4, and this is used in the one
 * place every session passes through, so without the fallback the very first
 * thing anyone does on an older Safari or iPad fails with "Can't find variable:
 * OffscreenCanvas" in the status bar and the app never gets off the ground.
 * Nothing here wants what an OffscreenCanvas adds: it is never handed to a
 * worker and never displayed, only drawn on once and read back.
 */
function pixelCanvas(width, height) {
  if (typeof OffscreenCanvas === "function") return new OffscreenCanvas(width, height);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/**
 * Decode an image file with the browser's own decoder.
 *
 * The browser's formats are the app's formats, and that list is shorter than
 * the one a figure arrives in: TIFF in particular is common in journal
 * submissions and no mainstream browser reads it. The native failure is a bare
 * "The source image could not be decoded", which does not tell anyone what to
 * do about it, so it is replaced with something that does.
 */
async function decodeImage(dataURL, name) {
  try {
    return await createImageBitmap(await (await fetch(dataURL)).blob());
  } catch {
    const ext = /\.([a-z0-9]+)$/i.exec(name || "")?.[1]?.toUpperCase();
    const isTiff = ext === "TIF" || ext === "TIFF";
    throw new Error(
      isTiff
        ? `${name} is a TIFF, which browsers cannot display. Save it as PNG ` +
          "(lossless, best for a figure) or JPEG and load that."
        : `${name} could not be decoded. Try saving it as PNG or JPEG.`
    );
  }
}

function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error(`Could not read ${file.name}`));
    r.readAsDataURL(file);
  });
}

// ------------------------------------------------------------ calibration

el.scaleSelect.addEventListener("change", () => {
  const s = session.state;
  const v = el.scaleSelect.value;
  const logX = v === "logx" || v === "loglog";
  const logY = v === "logy" || v === "loglog";

  // Switching an already-calibrated axis to log is only meaningful if that
  // axis's two reference values are positive. Without this check the maps
  // silently fail to build and the axes, grid and points all vanish with no
  // explanation; the scale is refused instead, leaving the calibration intact.
  if (s.calibration) {
    const candidate = structuredClone(s.calibration);
    candidate.log_x = logX;
    candidate.log_y = logY;
    try {
      calibrationMaps(candidate);
    } catch (err) {
      el.scaleSelect.value =
        s.logX && s.logY ? "loglog" : s.logX ? "logx" : s.logY ? "logy" : "linear";
      fail(err);
      return;
    }
    s.calibration = candidate;
  }

  s.logX = logX;
  s.logY = logY;
  session.markDirty();
  refreshAll();
});

el.calibPointsSelect.addEventListener("change", () => {
  const s = session.state;
  const wanted = Number(el.calibPointsSelect.value) === 4 ? 4 : 2;
  if (wanted === s.calibPoints) return;
  // Only the shape of the NEXT calibration changes; the one in force is left
  // alone until its points are clicked, so switching the dropdown to read the
  // labels cannot throw away a figure that is already calibrated.
  s.calibPoints = wanted;
  session.markDirty();
  refreshAll();
});

/**
 * What to say before each click of a calibration.
 *
 * A two-point calibration takes one point of known X and Y, then another that
 * differs from it in both. A four-point one takes a pair that fixes X, where
 * only the horizontal position is read, and then a pair that fixes Y.
 */
function calibPrompt(index, total) {
  if (total === 2) {
    return index === 0
      ? "Click near the FIRST reference point. It lands on the gridline, tick or axis nearest it."
      : "Click near the SECOND reference point. It must differ from the first in BOTH axes.";
  }
  return [
    "Click near the FIRST point of known X. Only its horizontal position is read.",
    "Click near the SECOND point of known X, at a different horizontal position.",
    "Click near the FIRST point of known Y. Only its vertical position is read.",
    "Click near the SECOND point of known Y, at a different vertical position.",
  ][index];
}

// How many points the calibration now being clicked is made of. Read once,
// when it starts, so the run cannot end up half of one shape and half of the
// other; the dropdown is disabled for the duration as well.
let calibTotal = 2;

el.calibrateBtn.addEventListener("click", () => {
  viewport.pendingCalib = [];
  calibTotal = session.state.calibPoints;
  enterMode("calibrate", calibPrompt(0, calibTotal));
});

async function handleCalibClick(imgPx) {
  // Guard against one click too many: snap_to_gridline is awaited, so a fast
  // double or triple click can re-enter this before the dialog opens. Without
  // it the instruction bar would be left showing the last prompt forever,
  // because the branch that hides it only runs on exactly the final point.
  const total = calibTotal;
  if (viewport.mode !== "calibrate" || viewport.pendingCalib.length >= total) return;

  // A four-point reference fixes one axis, so the other coordinate carries no
  // meaning and a line crossing it would drag the marker for nothing.
  const axis = total === 2 ? "both" : viewport.pendingCalib.length < 2 ? "x" : "y";

  let res;
  try {
    res = await bridge.call("snap_to_gridline", { x: imgPx[0], y: imgPx[1], axis });
  } catch (err) {
    exitMode();
    fail(err);
    return;
  }
  if (viewport.mode !== "calibrate") return;   // canceled while awaiting the snap
  viewport.pendingCalib.push(res.px);
  viewport.render();

  if (viewport.pendingCalib.length < total) {
    setModeMessage(calibPrompt(viewport.pendingCalib.length, total));
    return;
  }

  const pending = viewport.pendingCalib.slice(0, total);
  exitMode();                       // hide the bar before the modal opens
  await askCalibValues(pending);
}

/**
 * Blank the four reference-value fields.
 *
 * A <dialog>'s inputs keep whatever was last typed into them for the lifetime
 * of the page, and nothing about starting a new project touches the DOM. Left
 * alone, Project ▸ New, then Calibrate, then two clicks would reopen this
 * dialog filled in with the previous figure's numbers, and Apply would carry
 * the old calibration into the new project with nothing on screen to say so.
 * Cleared whenever the session is replaced, never mid-project, where
 * re-calibrating the same figure genuinely wants the numbers back.
 */
function clearCalibFields() {
  for (const id of CALIB_FIELDS_2.concat(CALIB_FIELDS_4)) $(id).value = "";
  el.calibError.hidden = true;
}

const CALIB_FIELDS_2 = ["c1x", "c1y", "c2x", "c2y"];
const CALIB_FIELDS_4 = ["c4x1", "c4x2", "c4y1", "c4y2"];

/**
 * Show the fields the current shape of calibration needs, and hide the others.
 *
 * `required` follows the same switch: a hidden field that is still required
 * blocks the form from submitting at all, with a browser complaint pointing at
 * a control nobody can see.
 */
function showCalibFields(total) {
  const four = total === 4;
  el.calibFields2.hidden = four;
  el.calibFields4.hidden = !four;
  for (const id of CALIB_FIELDS_2) $(id).required = !four;
  for (const id of CALIB_FIELDS_4) $(id).required = four;
  el.calibDialogHint.innerHTML = four
    ? "Enter the X of the first two points and the Y of the last two. The two X " +
      "values must differ, and so must the two Y values."
    : "Enter the data coordinates of the two points you clicked. They must differ in " +
      "<strong>both</strong> axes.";
}

/** The `data` rows for a calibration, from whichever fields are in use. */
function calibDataFields(total) {
  if (total === 4) {
    return [
      [Number($("c4x1").value), null],
      [Number($("c4x2").value), null],
      [null, Number($("c4y1").value)],
      [null, Number($("c4y2").value)],
    ];
  }
  return [
    [Number($("c1x").value), Number($("c1y").value)],
    [Number($("c2x").value), Number($("c2y").value)],
  ];
}

async function askCalibValues(pxPoints) {
  el.calibError.hidden = true;
  showCalibFields(pxPoints.length);

  // Ask again on invalid values instead of giving up. Both clicked positions
  // are still good; only a typed number was wrong, and throwing the whole
  // calibration away would mean re-clicking two points to fix a typo.
  let calibration = null;
  while (calibration === null) {
    const done = await showDialog(el.calibDialog);
    if (done !== "ok") {
      setStatus("Calibration canceled.");
      el.calibError.hidden = true;
      viewport.pendingCalib = [];
      viewport.render();
      return;
    }

    const candidate = {
      px: pxPoints,
      data: calibDataFields(pxPoints.length),
      log_x: session.state.logX,
      log_y: session.state.logY,
    };

    try {
      calibrationMaps(candidate); // validates, and throws a readable message
      calibration = candidate;
    } catch (err) {
      el.calibError.textContent = String(err.message || err);
      el.calibError.hidden = false;
    }
  }

  el.calibError.hidden = true;
  session.pushUndo();
  session.state.calibration = calibration;
  viewport.pendingCalib = [];
  viewport.calibSelected = -1;
  session.markDirty();
  setStatus(
    "Calibrated. Check the dashed grid against the figure's own gridlines. To adjust " +
    "a reference point, click its pink marker and use the arrow keys (Shift for 5 px)."
  );
  await autoDetectType();
  await autoDetectColor();
  refreshAll();
}

/**
 * Double-click on a pink reference marker: edit what that point *means*.
 * Dragging or nudging a marker fixes where a reference point sits; this fixes
 * the data value attached to it, which is the other half of correcting a
 * calibration (and the only way to fix a typo without recalibrating).
 */
async function editReferencePoint(i) {
  const s = session.state;
  if (!s.calibration) return;

  const px = s.calibration.px[i];
  const data = s.calibration.data[i];
  // A four-point reference fixes one axis only, so the other field would be
  // asking for a number that goes nowhere.
  const axis = s.calibration.px.length === 4 ? (i < 2 ? "x" : "y") : "both";
  el.refPointTitle.textContent = `Reference point ${i + 1}`;
  el.refX.value = data[0];
  el.refY.value = data[1];
  el.refXField.hidden = axis === "y";
  el.refYField.hidden = axis === "x";
  el.refX.required = axis !== "y";
  el.refY.required = axis !== "x";
  el.refPointPx.textContent =
    `Currently at pixel (${px[0].toFixed(1)}, ${px[1].toFixed(1)}).`;

  if (await showDialog(el.refPointDialog) !== "ok") return;

  const x = axis === "y" ? data[0] : Number(el.refX.value);
  const y = axis === "x" ? data[1] : Number(el.refY.value);
  const typed = axis === "y" ? [y] : axis === "x" ? [x] : [x, y];
  if (!typed.every(Number.isFinite)) {
    setStatus("Reference values must be numbers.", "error");
    return;
  }

  const candidate = structuredClone(s.calibration);
  candidate.data[i] = [x, y];
  try {
    calibrationMaps(candidate);     // rejects degenerate/negative-log values
  } catch (err) {
    fail(err);
    return;
  }

  session.pushUndo();
  s.calibration = candidate;
  session.markDirty();
  const set = axis === "y" ? `Y = ${y}` : axis === "x" ? `X = ${x}` : `(${x}, ${y})`;
  setStatus(`Reference point ${i + 1} set to ${set}.`);
  refreshAll();
}

// ------------------------------------------------------------ curve type

function setTypeHint(text) {
  el.typeHint.textContent = text;
  el.typeHint.hidden = !text;
}

/** Read Line vs Markers off the figure, unless the user has already said. */
async function autoDetectType() {
  const s = session.state;
  if (!s.calibration || s.modeUserEdited) return;
  try {
    const res = await bridge.call("detect_curve_type", { calibration: s.calibration });
    if (res.mode !== s.mode) {
      applyMode(res.mode);
      setTypeHint(res.mode === "markers"
        ? `Set to Markers: at least ${res.markers} separate marker shapes. Change it if that is wrong.`
        : "Set to Line: the ink is one continuous stroke. Change it if that is wrong.");
    }
  } catch (err) {
    // Not fatal: the Type stays as it is, and the user can set it.
    console.warn("curve type auto-detect failed", err);
  }
}

// ---------------------------------------------------------------- color

async function autoDetectColor() {
  const s = session.state;
  if (!s.calibration || s.colorPicked) return;
  try {
    const res = await bridge.call("suggest_colors", {
      calibration: s.calibration,
      mode: s.mode === "line" ? "line" : "markers",
    });
    if (res.colors.length) {
      s.targetColor = res.colors[0].rgb;
      if (!s.toleranceUserEdited) s.tolerance = res.colors[0].tolerance;
      el.colorHint.textContent = "Color found automatically. Use Pick… to change it.";
    }
  } catch (err) {
    // Not fatal: extraction falls back to the current swatch.
    console.warn("color auto-detect failed", err);
  }
}

el.pickColorBtn.addEventListener("click", async () => {
  const s = session.state;
  if (!s.calibration) return;
  // The dialog is opened outside withBusy: waiting on a person is not work, and
  // holding the busy state would gray the panel out behind the modal and keep
  // the canvas locked for as long as they took to choose.
  const res = await withBusy("Detecting colors…", () =>
    bridge.call("suggest_colors", {
      calibration: s.calibration,
      mode: s.mode === "line" ? "line" : "markers",
    })
  );
  if (res) await showColorDialog(res.colors);
});

async function showColorDialog(colors) {
  el.colorList.innerHTML = "";
  colors.forEach((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "color-item";
    b.innerHTML =
      `<span class="chip" style="background:${c.hex}"></span>` +
      `<span>${c.hex}</span>` +
      `<span class="meta">${c.count.toLocaleString()} px · tol ${c.tolerance.toFixed(2)}</span>`;
    b.addEventListener("click", () => {
      session.pushUndo();
      session.state.targetColor = c.rgb;
      session.state.colorPicked = true;
      if (!session.state.toleranceUserEdited) session.state.tolerance = c.tolerance;
      session.markDirty();
      el.colorHint.textContent = "Color chosen from the detected list.";
      el.colorDialog.close("chosen");
      refreshAll();
    });
    el.colorList.appendChild(b);
  });

  if (!colors.length) {
    el.colorList.innerHTML = '<p class="hint">No candidate colors found. Pick from the image instead.</p>';
  }

  if (await showDialog(el.colorDialog) === "image") {
    enterMode("pick-color", "Click the curve in the image to sample its color.");
  }
}

async function handleColorPick(imgPx) {
  exitMode();
  try {
    const res = await bridge.call("color_at", { x: imgPx[0], y: imgPx[1] });
    session.pushUndo();
    session.state.targetColor = res.rgb;
    session.state.colorPicked = true;
    session.markDirty();
    el.colorHint.textContent = `Color picked from the image (${res.hex}).`;
    setStatus(`Target color set to ${res.hex}.`);
    refreshAll();
  } catch (err) {
    fail(err);
  }
}

/**
 * Read a number field, held to the range its own min/max advertise.
 *
 * A number input only enforces its limits when the form is submitted, and these
 * fields are never submitted: typed straight into, they hand back whatever was
 * entered. A tolerance of 5 (rather than 0.9) matches every pixel in the figure,
 * which looks like the tool is broken rather than like a typo.
 */
function clampedField(input, fallback) {
  // An absent min/max reads as "", and Number("") is 0, so testing the number
  // would silently impose a floor of zero on any field that declares no
  // minimum. The attribute's presence is what decides whether a bound exists.
  const bound = (attr) => (attr === "" ? null : Number(attr));
  const min = bound(input.min);
  const max = bound(input.max);
  let v = Number(input.value);
  if (!Number.isFinite(v)) v = fallback;
  if (Number.isFinite(min)) v = Math.max(min, v);
  if (Number.isFinite(max)) v = Math.min(max, v);
  return v;
}

el.toleranceInput.addEventListener("change", () => {
  session.state.tolerance = clampedField(el.toleranceInput, 0.25);
  session.state.toleranceUserEdited = true;
  session.markDirty();
  refreshAll();
});

// --------------------------------------------------------------- extract

/** Switch between line and marker mode, from the dropdown or from the figure. */
function applyMode(mode) {
  const s = session.state;
  s.mode = mode;
  s.colorPicked = false;  // marker vs line rank colors differently
  // The method list differs per Type, so fall back to the new list's default
  // when the current choice is not in it.
  const items = METHOD_ITEMS[s.mode] || METHOD_ITEMS.line;
  if (!items.some(([v]) => v === s.method)) s.method = items[0][0];
  session.markDirty();
}

el.typeSelect.addEventListener("change", () => {
  applyMode(el.typeSelect.value);
  session.state.modeUserEdited = true;
  setTypeHint("");
  refreshAll();
});
el.curveModeSelect.addEventListener("change", () => {
  session.state.curveMode = el.curveModeSelect.value;
  session.markDirty();
  refreshAll();
});
el.firstPointSelect.addEventListener("change", () => {
  session.state.firstPoint = el.firstPointSelect.value;
  session.markDirty();
  refreshAll();
});
el.methodSelect.addEventListener("change", () => {
  session.state.method = el.methodSelect.value;
  session.markDirty();
  updateTitle();
});
el.nPointsInput.addEventListener("change", () => {
  session.state.nPoints = Math.round(clampedField(el.nPointsInput, 100));
  session.markDirty();
  refreshAll();
});
el.dashGapInput.addEventListener("change", () => {
  session.state.dashGapFactor = clampedField(el.dashGapInput, 3);
  session.markDirty();
  refreshAll();
});
el.bridgeOccludedInput.addEventListener("change", () => {
  session.state.bridgeOccluded = el.bridgeOccludedInput.checked;
  session.markDirty();
  refreshAll();
});
el.splitMergedInput.addEventListener("change", () => {
  session.state.splitMerged = el.splitMergedInput.checked;
  session.markDirty();
  refreshAll();
});

el.extractBtn.addEventListener("click", async () => {
  const s = session.state;
  if (s.userEdited && s.points.length) {
    if (!confirm("Re-extracting will discard your manual point edits. Continue?")) return;
  }
  await withBusy("Extracting points, this can take a few seconds…", async () => {
    if (!s.colorPicked) await autoDetectColor();

    // Line mode with no explicitly chosen tolerance uses the connectivity
    // ladder inside the tracer (tolerance: null), which is what bridges a whole
    // curve into a single stroke. A user-set tolerance is honored verbatim.
    const honorTol = s.toleranceUserEdited || s.colorPicked;
    const opts = {
      mode: s.mode,
      target_color: s.targetColor,
      curve_mode: s.curveMode,
      exclude_px: s.excludeRegions,
      tolerance: s.mode === "line" && !honorTol ? null : s.tolerance,
      number_points: s.nPoints,
      method: s.method,
      dash_gap_factor: s.dashGapFactor,
      first_point: s.firstPoint,
      bridge_occluded: s.bridgeOccluded,
      split_merged: s.splitMerged,
      // Line mode has no template to match, so a rectangle left over from a
      // marker pass must not travel with it.
      template_px: s.mode === "markers" ? s.markerTemplate : null,
    };

    const res = await bridge.call("extract", { calibration: s.calibration, opts });
    session.pushUndo();
    s.points = res.xy;
    s.lastInfo = res.info;
    s.userEdited = false;
    s.selectedIdx = -1;
    session.markDirty();

    // One hint carrying everything worth saying about the run. As alternatives
    // they would hide each other: a dashed curve that also moved down the
    // tolerance ladder would report the tolerance and drop the bridge count.
    const info = res.info || {};
    const bits = [];
    if (info.tolerance_used != null && Math.abs(info.tolerance_used - s.tolerance) > 1e-9) {
      s.tolerance = info.tolerance_used;
      bits.push(`Tracer settled on tolerance ${info.tolerance_used.toFixed(2)}`);
    }
    if (info.method) bits.push(`Method: ${info.method}`);
    if (info.template_user) bits.push("matched your marker example");
    if (info.dash_bridges > 0) bits.push(`bridged ${info.dash_bridges} dash gaps`);
    if (info.branch_split_px > 0) {
      bits.push(`separated ${info.branch_split_px} merged-branch points`);
    }
    if (info.tips_extended > 0) {
      bits.push(`pushed ${info.tips_extended} ${info.tips_extended === 1 ? "tip" : "tips"} ` +
                `out to the end of the ink (${info.tip_extend_px.toFixed(1)} px)`);
    }
    el.extractHint.textContent = bits.length ? bits.join(" · ") + "." : "";

    // Asked for a loop and did not get one. The tracer reports this, and saying
    // nothing about it is the worst outcome available: the points it did find
    // all sit exactly on the curve, so the result looks right on the canvas and
    // in the table while covering only the part of the loop it managed to walk.
    // A dashed loop whose gaps outrun the Dash gap setting is the usual cause.
    if (s.curveMode === "closed" && info.closed === false) {
      setStatus(
        `Extracted ${res.xy.length} points, but the trace never closed, so they ` +
        "cover only part of the loop. Raise Dash gap (or the tolerance) and extract again.",
        "error"
      );
    } else {
      setStatus(`Extracted ${res.xy.length} points.`);
    }
  });
});

// ------------------------------------------------------- exclude regions

// A latch, not a one-shot: a figure that needs one exclusion usually needs
// several (a legend, a panel label, an inset), and re-arming the mode by hand
// after every rectangle would be the whole cost of drawing them. The button shows
// the state it is in, and a second click (or Esc) leaves.
el.excludeBtn.addEventListener("click", () => {
  if (viewport.mode === "exclude") {
    exitMode();
    setStatus(`${session.state.excludeRegions.length} exclusion(s) set. Re-extract to apply.`);
    return;
  }
  enterMode("exclude",
    "Drag a rectangle over anything that must never be extracted. Keep dragging for " +
    "more, then press Esc when done.");
});
el.clearExcludeBtn.addEventListener("click", () => {
  session.pushUndo();
  session.state.excludeRegions = [];
  session.markDirty();
  setStatus("Exclusions cleared. Re-extract to apply.");
  refreshAll();
});

function handleExcludeDrawn(rect) {
  session.pushUndo();
  session.state.excludeRegions.push(rect);
  session.markDirty();
  setStatus(`Exclusion added (${session.state.excludeRegions.length} total). ` +
            "Drag another, or click Exclude region… again to finish.");
  refreshAll();
}

// ------------------------------------------------------- marker example

// Not a latch: one template is all the matcher can use, so drawing a second
// rectangle would only replace the first. The mode ends with the rectangle.
el.markerTemplateBtn.addEventListener("click", () => {
  if (viewport.mode === "marker-template") {
    exitMode();
    setStatus("Canceled.");
    return;
  }
  enterMode("marker-template",
    "Drag a rectangle around one marker, as the example to look for. Pick one that " +
    "nothing overlaps; a legend key is usually the cleanest. Roughly centered is enough, " +
    "since the box is snapped onto the marker itself.");
});
el.clearTemplateBtn.addEventListener("click", () => {
  session.pushUndo();
  session.state.markerTemplate = null;
  viewport.templateSelected = false;
  session.markDirty();
  setStatus("Marker example cleared. Extraction will crop its own again.");
  refreshAll();
});

/** Say what the example is now, after a drag or a key press changed it. */
function describeTemplate() {
  const r = session.state.markerTemplate;
  if (!r) return;
  setStatus(
    `Marker example ${Math.round(r[1] - r[0])} x ${Math.round(r[3] - r[2])} px. ` +
    "Drag a handle to resize, or use the arrow keys (Ctrl to resize, Shift for 5 px)."
  );
  refreshAll();
}

async function handleMarkerTemplateDrawn(rect) {
  session.pushUndo();
  session.state.markerTemplate = rect;
  // Only the template matcher reads an example, so drawing one selects it.
  session.state.method = "template";
  // Leave it selected, so its handles are on screen and it can be adjusted
  // straight away. Getting the box right in one drag is not realistic, and the
  // size of it decides how much of the marker the match actually sees.
  viewport.templateSelected = true;
  session.markDirty();
  exitMode();
  const size = `${Math.round(rect[1] - rect[0])} x ${Math.round(rect[3] - rect[2])} px`;
  const tail = "Adjust it with its handles or the arrow keys (Ctrl to resize, " +
               "Shift for 5 px), then Extract.";
  // The example says which marker to look for, so it also says which color to
  // look for it in. On a figure whose series differ only by color the two have
  // to agree, or the mask keeps a different series from the one pointed at.
  let colorNote = "";
  try {
    const c = await bridge.call("template_color", { box_px: rect });
    session.state.targetColor = c.rgb;
    session.state.colorPicked = true;
    if (!session.state.toleranceUserEdited) session.state.tolerance = c.tolerance;
    el.colorHint.textContent = "Color read from the marker example.";
    colorNote = `Color is now ${c.hex}. `;
  } catch (err) {
    colorNote = `Color left as it is: ${err.message || err} `;
  }
  setStatus(
    `Marker example set, ${size}, and Method is now Template match. ${colorNote}${tail}`
  );
  refreshAll();
}

// ---------------------------------------------------------------- refine

el.addPointBtn.addEventListener("click", () =>
  enterMode("add-point", "Click where the point belongs. It goes into the sequence at the nearest segment.")
);

function handleAddPoint(imgPx) {
  const m = viewport.maps();
  if (!m) return;
  exitMode();
  session.pushUndo();
  session.insertPointNearestSegment(
    [m.mapX(imgPx[0]), m.mapY(imgPx[1])],
    (xy) => [m.invX(xy[0]), m.invY(xy[1])]
  );
  setStatus("Point added.");
}

el.removePointBtn.addEventListener("click", removeSelected);

function removeSelected() {
  const i = session.state.selectedIdx;
  if (i < 0) return;
  session.pushUndo();
  session.removePoint(i);
  setStatus("Point removed.");
}

el.reverseOrderBtn.addEventListener("click", () => {
  session.pushUndo();
  if (!session.reverseOrder()) {
    session.dropUndo();   // nothing happened; Ctrl+Z must not spend a press on it
    return;
  }
  setStatus(`Point order reversed (${session.state.points.length} points).`);
});

el.undoBtn.addEventListener("click", () => {
  if (session.undo()) setStatus("Undone.");
});
el.fitBtn.addEventListener("click", () => viewport.fit());
el.insetToggle.addEventListener("change", () => {
  viewport.showInset = el.insetToggle.checked;
  viewport.render();
});

// A Cancel button marked data-close is a plain button, not a submit: that
// leaves Apply as the only submit button in its <form method="dialog">, so
// Enter in a value field applies instead of canceling. Closing still has to
// be done by hand, which is what this does.
for (const btn of document.querySelectorAll("dialog [data-close]")) {
  btn.addEventListener("click", () => btn.closest("dialog").close(btn.dataset.close));
}

el.helpMenu.addEventListener("click", (ev) => {
  const action = ev.target.dataset?.action;
  if (!action) return;
  closeMenus();
  if (action === "guide") window.open("./help.html", "_blank", "noopener");
  else if (action === "license") window.open("./LICENSE.txt", "_blank", "noopener");
  else if (action === "about") showAbout();
});

/** About box: the launch artwork, plus the usual facts. */
function showAbout() {
  el.aboutVersion.textContent = CONFIG.APP_VERSION;
  el.aboutRuntime.textContent = pythonRuntimeSummary();
  el.aboutDialog.showModal();
}

function pythonRuntimeSummary() {
  const base = `Pyodide ${CONFIG.PYODIDE_VERSION} (CPython on WebAssembly) + NumPy`;
  const vendored = !/^https?:/i.test(CONFIG.PYODIDE_BASE);
  return base + (vendored ? " · bundled locally" : " · loaded from CDN");
}

// ------------------------------------------------------ resizable columns

const SPLIT_DEFAULTS = { left: 264, right: 260 };
const SPLIT_MIN = 180;
const SPLIT_MAX = 620;

function applyColumnWidths(w) {
  document.documentElement.style.setProperty("--left-w", `${w.left}px`);
  document.documentElement.style.setProperty("--right-w", `${w.right}px`);
  // The canvas is sized from its parent, so it has to be re-measured.
  viewport.resize();
}

function loadColumnWidths() {
  try {
    const saved = JSON.parse(localStorage.getItem("pdig.columns") || "null");
    if (saved && Number.isFinite(saved.left) && Number.isFinite(saved.right)) return saved;
  } catch {
    // corrupt or unavailable storage is not worth failing the app over
  }
  return { ...SPLIT_DEFAULTS };
}

let columnWidths = loadColumnWidths();

function saveColumnWidths() {
  try {
    localStorage.setItem("pdig.columns", JSON.stringify(columnWidths));
  } catch {
    // private-mode storage refusal: the split still works for this session
  }
}

function clampWidth(px) {
  return Math.max(SPLIT_MIN, Math.min(SPLIT_MAX, Math.round(px)));
}

function bindSplitter(handle, side) {
  let dragging = false;

  const onMove = (ev) => {
    if (!dragging) return;
    const rect = el.layout.getBoundingClientRect();
    columnWidths[side] = clampWidth(
      side === "left" ? ev.clientX - rect.left : rect.right - ev.clientX
    );
    applyColumnWidths(columnWidths);
  };

  const stop = () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    document.body.classList.remove("resizing");
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", stop);
    saveColumnWidths();
  };

  handle.addEventListener("pointerdown", (ev) => {
    dragging = true;
    ev.preventDefault();
    handle.classList.add("dragging");
    document.body.classList.add("resizing");
    // Listen on window, not the handle: the pointer routinely outruns a 6px
    // target during a drag, and capture would block clicks elsewhere.
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
  });

  handle.addEventListener("dblclick", () => {
    columnWidths[side] = SPLIT_DEFAULTS[side];
    applyColumnWidths(columnWidths);
    saveColumnWidths();
  });

  // Keyboard resizing, so the split is reachable without a pointer.
  handle.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 32 : 8;
    let delta = 0;
    if (ev.key === "ArrowLeft") delta = side === "left" ? -step : step;
    else if (ev.key === "ArrowRight") delta = side === "left" ? step : -step;
    else return;
    ev.preventDefault();
    // preventDefault does not stop the event bubbling to the window handler,
    // which reads the same arrow keys as the point shortcuts. Without this,
    // resizing a column from the keyboard also moved the selected point (and,
    // once bare arrows became the walk, jumped the selection along the curve).
    ev.stopPropagation();
    columnWidths[side] = clampWidth(columnWidths[side] + delta);
    applyColumnWidths(columnWidths);
    saveColumnWidths();
  });
}

bindSplitter(el.splitLeft, "left");
bindSplitter(el.splitRight, "right");
applyColumnWidths(columnWidths);

// -------------------------------------------------------------- keyboard

window.addEventListener("keydown", (ev) => {
  // A modal dialog owns the keyboard for as long as it is open. Only form
  // fields are filtered out below, and a dialog's buttons and links are
  // neither: the About box opens with a link focused, so without this, reading
  // it and pressing Del deleted a point behind it and an arrow key moved one.
  // Escape is covered too, the dialog closing itself on it.
  if (document.querySelector("dialog[open]")) return;

  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target.tagName);

  if (ev.key === "Escape" && viewport.mode !== "idle") {
    exitMode();
    ev.preventDefault();
    return;
  }
  // Everything below is a canvas shortcut. While a field has focus the field
  // owns the key, including Ctrl+Z, which must undo the typing rather than the
  // last point edit.
  if (typing) return;

  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
    ev.preventDefault();
    if (session.undo()) setStatus("Undone.");
    return;
  }

  if (ev.key === "Delete" || ev.key === "Backspace") {
    if (session.state.selectedIdx >= 0) {
      ev.preventDefault();
      removeSelected();
    }
    return;
  }

  // A bare arrow walks the selection along the digitized sequence; Ctrl and an
  // arrow moves the point itself. One rule for all four keys, rather than the
  // sequence owning one axis and the nudge the other: Left and Up both go back
  // along the curve, Right and Down both go forward, whichever pair the hand
  // reaches for. Only a data point walks: the marker example and a selected
  // calibration marker are not sequences and keep all four bare arrows for
  // moving (see viewport.pointsOwnArrows).
  const walk = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 }[ev.key];
  if (walk !== undefined && !ev.ctrlKey && !ev.metaKey && viewport.pointsOwnArrows()) {
    stepSelection(walk * (ev.shiftKey ? WALK_JUMP : 1));
    ev.preventDefault();
    return;
  }

  const nudges = {
    ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
  };
  const d = nudges[ev.key];
  // Ctrl turns a nudge into a resize, which only the marker example uses; on a
  // data point it is what separates moving the point from walking past it.
  if (d && viewport.nudge(d[0], d[1], ev.shiftKey, ev.ctrlKey || ev.metaKey)) {
    ev.preventDefault();
  }
});

/** How far Shift+Up/Down jump along the sequence. */
const WALK_JUMP = 10;

/**
 * Move the selection `step` points along the sequence and show where it landed.
 *
 * Back along the curve is negative, forward positive; Left and Up both send the
 * first, Right and Down the second.
 *
 * With nothing selected yet the walk enters the sequence from the end the key
 * points at, rather than doing nothing and looking broken. A closed loop wraps,
 * having no ends to stop at; an open curve clamps, because reappearing at the
 * far end would read as the curve joining up when it does not.
 *
 * The cursor position is dropped so the zoom inset follows the walk instead of
 * staying wherever the mouse was left: inspecting a curve point by point is the
 * whole point of walking it, and at fit-to-window zoom the inset is the only
 * place the point is big enough to judge. The next mouse move takes it back.
 */
function stepSelection(step) {
  const s = session.state;
  const n = s.points.length;
  if (!n) return;
  let i = s.selectedIdx;
  if (i < 0) {
    i = step > 0 ? 0 : n - 1;
  } else {
    i += step;
    i = s.curveMode === "closed"
      ? ((i % n) + n) % n
      : Math.max(0, Math.min(n - 1, i));
  }
  viewport.cursorImg = null;
  selectRow(i);
  setStatus(`Point ${i + 1} of ${n}.`);
}

// ----------------------------------------------------------------- modes

function enterMode(mode, message) {
  viewport.setMode(mode);
  setModeMessage(message);
  refreshAll();   // the latching buttons show which mode is active
}

/** Update the instruction bar's text without changing which mode is active. */
function setModeMessage(message) {
  el.modeText.textContent = message;
  refreshAll();
}

function exitMode() {
  viewport.setMode("idle");
  viewport.pendingCalib = [];
  el.modeText.textContent = "";
  viewport.render();
  refreshAll();
}

el.modeCancel.addEventListener("click", () => {
  exitMode();
  setStatus("Canceled.");
});

// ----------------------------------------------------------- project menu

// One toggler for both menus, so opening one closes the other.
const MENUS = [
  [el.projectMenuBtn, el.projectMenu],
  [el.helpMenuBtn, el.helpMenu],
];

function closeMenus(except = null) {
  for (const [btn, drop] of MENUS) {
    if (drop === except) continue;
    drop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
  }
}

for (const [btn, drop] of MENUS) {
  btn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const open = drop.hidden;
    closeMenus(drop);
    drop.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
  });
}
document.addEventListener("click", () => closeMenus());

el.projectMenu.addEventListener("click", async (ev) => {
  const action = ev.target.dataset?.action;
  if (!action) return;
  closeMenus();
  if (action === "project-new") projectNew();
  else if (action === "project-open") await projectOpen();
  else if (action === "project-save") await projectSave();
  else if (action === "project-saveas") await projectSaveAs();
  else if (action === "export-csv") await exportPoints();
});

function projectNew() {
  if (session.state.dirty && !confirm("Discard the current project?")) return;
  session.reset();
  forgetProjectFile();
  updateTitle();
  viewport.reset();
  clearCalibFields();
  el.imageName.textContent = "No image loaded.";
  el.extractHint.textContent = "";
  el.colorHint.textContent = "Auto-detected on extract if not picked.";
  setTypeHint("");
  setStatus("New project. Load a plot image to begin.");
  refreshAll();   // viewport.reset() dropped the canvas mode; clear its bar too
}

/**
 * Choose a project file, through whichever dialog this machine has.
 *
 * The browser's own picker hands back a handle, and the launcher's a token;
 * either lets a later Save write to the file that was opened rather than
 * dropping a new copy in the downloads folder.
 */
async function chooseProjectFile() {
  if (typeof window.showOpenFilePicker !== "function" && localFiles.isAvailable()) {
    const picked = await localFiles.pickOpen("project");
    return picked
      ? { file: picked.file, handle: null, target: picked }
      : { file: null, handle: null, target: null };
  }
  const { file, handle } = await pickProjectFile();
  return { file, handle, target: null };
}

async function projectOpen() {
  let chosen;
  try {
    chosen = await chooseProjectFile();
  } catch (err) {
    fail(err);
    return;
  }
  const { file, handle, target } = chosen;
  if (!file) return;

  if (file.name.toLowerCase().endsWith(".pdig")) {
    await openLegacyPdig(file);
    return;
  }

  await withBusy("Opening project…", async () => {
    const p = parseProject(await file.text());
    session.reset();
    viewport.reset();
    clearCalibFields();
    Object.assign(session.state, {
      calibration: p.calibration, logX: !!p.logX, logY: !!p.logY,
      // A project written before four-point calibration existed has two, and
      // the calibration it carries says so itself.
      calibPoints: p.calibration?.px?.length === 4 ? 4 : (p.calibPoints || 2),
      targetColor: p.targetColor || [0, 0, 0], colorPicked: !!p.colorPicked,
      tolerance: p.tolerance ?? 0.25, toleranceUserEdited: !!p.toleranceUserEdited,
      mode: p.mode || "line",
      // The legacy default, not today's: every project the app saves
      // records curveMode, so falling back here means a file written
      // before the setting existed, when closed was what it meant.
      curveMode: p.curveMode || "closed",
      // The project records a Type, so it is not for this session to re-read.
      modeUserEdited: true,
      firstPoint: p.firstPoint || "auto",
      bridgeOccluded: p.bridgeOccluded !== false,
      method: p.method || "skeleton", nPoints: clampPoints(p.nPoints || 100),
      dashGapFactor: p.dashGapFactor ?? 3,
      // Projects written before the setting existed have no key for it; on is
      // the shipping default and is a no-op unless something is actually fused.
      splitMerged: p.splitMerged ?? true,
      excludeRegions: p.excludeRegions || [],
      markerTemplate: p.markerTemplate || null,
      points: p.points || [],
      userEdited: !!p.userEdited,
      xlabel: p.xlabel || "X [units]", ylabel: p.ylabel || "Y [units]",
      // Export settings: a project written before they existed exports the way
      // the app always did, which is what these defaults are.
      sigFigs: p.sigFigs ?? 6,
      exportFormat: p.exportFormat || "csv",
      colSep: p.colSep || ",",
      decSep: p.decSep || ".",
      projectName: file.name,
    });
    // Keep whichever way back to the file there is, so Save writes to it.
    projectFileHandle = handle || null;
    projectFileTarget = target || null;
    await loadImageInto(p.image, p.imageName || file.name);
    session.state.dirty = false;
    revealAdvancedOptions();
    updateTitle();
    setStatus(`Opened ${file.name}, ${session.state.points.length} points.`);
  });
}

/** Read a MATLAB-era `.pdig`, which is a MAT-file under a custom extension. */
async function openLegacyPdig(file) {
  await withBusy("Opening MATLAB project…", async () => {
    const buf = new Uint8Array(await file.arrayBuffer());
    const p = await bridge.call("read_pdig", {}, buf);

    session.reset();
    viewport.reset();
    clearCalibFields();
    const curveMode = { "Closed loop": "closed", "Closed loop + initial curve": "closed_initial",
      "Monovalued curve": "monovalued" }[p.curve_mode]
      || "multivalued";
    Object.assign(session.state, {
      calibration: p.calibration,
      calibPoints: p.calibration.px.length === 4 ? 4 : 2,
      logX: !!p.calibration.log_x, logY: !!p.calibration.log_y,
      targetColor: p.target_color, colorPicked: !!p.color_picked,
      tolerance: p.tolerance,
      // Always honored, matching the MATLAB app opening one of its own
      // projects. The format carries no flag of its own, and deriving one from
      // whether the color was picked would send a project whose color was
      // auto-detected through the connectivity ladder rather than the tolerance
      // it was saved with.
      toleranceUserEdited: true,
      mode: String(p.mode).startsWith("Line") ? "line" : "markers",
      modeUserEdited: true,
      curveMode, nPoints: clampPoints(p.n_points),
      excludeRegions: p.exclude_px || [], points: p.points || [],
      userEdited: !!p.user_edited,
      // The MATLAB app saves these too, and leaving them at this session's
      // defaults would make the same project extract differently in the two
      // tools, invisibly, since none of them shows on the figure. read_pdig
      // supplies the value a file predating each setting means.
      markerTemplate: p.marker_template || null,
      firstPoint: p.first_point || "auto",
      dashGapFactor: p.dash_gap_factor ?? 3,
      splitMerged: p.split_merged !== false,
      bridgeOccluded: p.bridge_occluded !== false,
      xlabel: p.xlabel, ylabel: p.ylabel,
      sigFigs: p.sig_figs ?? 6,
      exportFormat: p.export_format || "csv",
      colSep: p.col_sep || ",",
      decSep: p.dec_sep || ".",
      projectName: file.name,
    });
    // A legacy MATLAB .pdig is read-only here: saving must produce a
    // .pdig.json rather than overwrite a MAT-file with JSON.
    forgetProjectFile();
    // read_pdig already pushed the image into the Python session; sending it
    // again is redundant, but it keeps one code path for painting the canvas.
    await loadImageInto("data:image/png;base64," + p.img_png_base64, file.name);
    session.state.dirty = false;
    revealAdvancedOptions();
    updateTitle();
    setStatus(`Opened MATLAB project ${file.name}, ${session.state.points.length} points.`);
  });
}

// Where this project was last written, when something can point back at a real
// file: `projectFileHandle` is a File System Access handle (Chrome, Edge),
// `projectFileTarget` a path the launcher's own file dialog chose, addressed by
// token. At most one of the two is ever set. Deliberately NOT part of session
// state: they are live handles on this machine, not something to serialize into
// a project file or push onto the undo stack.
let projectFileHandle = null;
let projectFileTarget = null;

/** Forget which file the session came from: a new project has none. */
function forgetProjectFile() {
  projectFileHandle = null;
  projectFileTarget = null;
}

/**
 * Ask where to put a file and write it there.
 *
 * Two dialogs are tried, in the order of what the machine offers: the browser's
 * own (Chrome, Edge), then the desktop one the launcher lends the page, which
 * is what gives Firefox and Safari a real file to write to instead of a
 * download. Returns what was written to, so a later Save can go back to it;
 * `null` when the dialog was canceled, and `undefined` when there is no dialog
 * anywhere, which leaves the caller to download.
 */
async function saveFileAs(kind, suggested, data) {
  if (canPickSaveFile()) {
    const handle = await pickSaveHandle(suggested, FILE_TYPES[kind]);
    if (handle === null) return null;
    // Written only now, not before the picker: whatever the session holds when
    // the file is actually written is what "saved" has to mean, or an edit made
    // while the dialog was open would be marked clean and lost.
    await writeHandle(handle, data);
    return { handle, name: handle.name };
  }
  if (localFiles.isAvailable()) {
    const target = await localFiles.pickSave(kind, suggested);
    if (target === null) return null;
    await localFiles.write(target.token, data);
    return { target, name: target.name };
  }
  return undefined;
}

/** Save: overwrite the file this project came from, else fall back to Save As. */
async function projectSave() {
  const s = session.state;
  if (!s.imageDataURL) {
    setStatus("Nothing to save. Load an image first.", "error");
    return;
  }
  if (!projectFileHandle && !projectFileTarget) return projectSaveAs();

  const name = (projectFileHandle || projectFileTarget).name;
  try {
    if (projectFileHandle) await writeHandle(projectFileHandle, serializeProject(s));
    else await localFiles.write(projectFileTarget.token, serializeProject(s));
    s.dirty = false;
    setStatus(`Saved ${name}.`);
    updateTitle();
  } catch (err) {
    // The file can go out of reach (moved, permission revoked, the launcher
    // restarted); ask again rather than failing outright.
    forgetProjectFile();
    fail(err);
  }
}

/** Save As: always ask for a name/location, and remember it for later saves. */
async function projectSaveAs() {
  const s = session.state;
  if (!s.imageDataURL) {
    setStatus("Nothing to save. Load an image first.", "error");
    return;
  }

  const suggested = suggestName(s, ".pdig.json");

  let where;
  try {
    where = await saveFileAs("project", suggested, serializeProject(s));
  } catch (err) {
    fail(err);
    return;
  }
  if (where === null) {
    setStatus("Save canceled.");
    return;
  }
  if (where) {
    projectFileHandle = where.handle || null;
    projectFileTarget = where.target || null;
    s.projectName = where.name;
    s.dirty = false;
    setStatus(`Saved ${where.name}.`);
    updateTitle();
    return;
  }

  // No save dialog anywhere: a hosted copy in Firefox or Safari. Ask for the
  // name ourselves, so the project can at least be named rather than always
  // inheriting the image's name and collecting "(1)", "(2)" suffixes in the
  // downloads folder.
  const entered = window.prompt("Save project as:", suggested);
  if (entered === null) {
    setStatus("Save canceled.");
    return;
  }
  const name = /\.(pdig\.json|json)$/i.test(entered.trim())
    ? entered.trim()
    : `${baseName(entered.trim() || suggested)}.pdig.json`;

  downloadText(name, serializeProject(s));
  s.projectName = name;
  s.dirty = false;
  setStatus(`Saved ${name} to your downloads folder.`);
  updateTitle();
}

/**
 * Show which project is open and whether it has unsaved changes.
 *
 * The name is "Untitled" until the project has been saved or opened, and a
 * trailing "*" marks unsaved changes. Both go in the window title too, so the
 * state is visible from the taskbar without switching to the tab.
 */
function updateTitle() {
  const s = session.state;
  const named = !!s.projectName;
  const name = named ? baseName(s.projectName) : "Untitled";
  const mark = s.dirty ? " *" : "";

  el.projectNameEl.textContent = name + mark;
  el.projectNameEl.classList.toggle("untitled", !named);
  el.projectNameEl.classList.toggle("dirty", !!s.dirty);
  el.projectNameEl.title = s.dirty
    ? `${name} (unsaved changes)`
    : (named ? name : "Not saved yet");

  document.title = `${name}${mark} | Plot Digitizer`;
}

const XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

/** The file an export would write: its name, its contents and what it is. */
function buildExport(s) {
  if (s.exportFormat === "xlsx") {
    return {
      kind: "xlsx",
      name: suggestName(s, ".xlsx"),
      data: pointsToXLSX(s.points, s.xlabel, s.ylabel, (v) => roundTo(v, s.sigFigs)),
      mime: XLSX_MIME,
    };
  }
  return {
    kind: "csv",
    name: suggestName(s, ".csv"),
    data: toCSV(s.points, s.xlabel, s.ylabel,
                { sigFigs: s.sigFigs, colSep: s.colSep, decSep: s.decSep }),
    mime: "text/csv",
  };
}

async function exportPoints() {
  const s = session.state;
  if (!s.points.length) {
    setStatus("Nothing to export. Extract some points first.", "error");
    return;
  }

  const file = buildExport(s);
  let where;
  try {
    where = await saveFileAs(file.kind, file.name, file.data);
  } catch (err) {
    fail(err);
    return;
  }
  if (where === null) {
    setStatus("Export canceled.");
    return;
  }
  if (where === undefined) {
    if (typeof file.data === "string") downloadText(file.name, file.data, file.mime);
    else downloadBytes(file.name, file.data, file.mime);
  }
  setStatus(`Exported ${s.points.length} points to ${where ? where.name : file.name}.`);
}

el.exportBtn.addEventListener("click", exportPoints);
el.xlabelInput.addEventListener("input", () => {
  session.state.xlabel = el.xlabelInput.value;
  el.thX.textContent = el.xlabelInput.value;
  session.markDirty();
  updateTitle();
  viewport.render();   // the axis title is drawn on the canvas
});
el.ylabelInput.addEventListener("input", () => {
  session.state.ylabel = el.ylabelInput.value;
  el.thY.textContent = el.ylabelInput.value;
  session.markDirty();
  updateTitle();
  viewport.render();
});

/**
 * Fill the Significant figures dropdown.
 *
 * Built here rather than written into the page because it is seventeen numbered
 * options and one word. Seventeen is where a double runs out: nothing beyond it
 * is a digit of the value rather than of its binary representation.
 */
function fillSigFigsItems() {
  const options = [];
  for (let n = 1; n <= 17; n++) options.push(`<option value="${n}">${n}</option>`);
  options.push('<option value="full">Full precision</option>');
  el.sigFigsSelect.innerHTML = options.join("");
}
fillSigFigsItems();

el.sigFigsSelect.addEventListener("change", () => {
  const v = el.sigFigsSelect.value;
  session.state.sigFigs = v === "full" ? "full" : Number(v);
  session.markDirty();
  refreshAll();
});

el.exportFormatSelect.addEventListener("change", () => {
  session.state.exportFormat = el.exportFormatSelect.value === "xlsx" ? "xlsx" : "csv";
  session.markDirty();
  refreshAll();
});

el.colSepSelect.addEventListener("change", () => {
  const s = session.state;
  s.colSep = el.colSepSelect.value;
  // A decimal comma inside a comma-separated line is unreadable: "1,5,2,3" is
  // four fields to every reader of the file. The pair that would produce it is
  // refused here rather than written out and discovered in the spreadsheet.
  if (s.colSep === "," && s.decSep === ",") {
    s.decSep = ".";
    setStatus("Decimal mark set back to a point: a comma cannot be both.");
  }
  session.markDirty();
  refreshAll();
});

el.decSepSelect.addEventListener("change", () => {
  const s = session.state;
  s.decSep = el.decSepSelect.value;
  if (s.decSep === "," && s.colSep === ",") {
    s.colSep = ";";
    setStatus("Column separator set to a semicolon, so the decimal comma can be read back.");
  }
  session.markDirty();
  refreshAll();
});

// ----------------------------------------------------------------- table

/**
 * Refresh the points table.
 *
 * Three things this must not do, all of which cost either an edit or a frame:
 *  - rebuild while a cell is focused. Every state change calls refreshAll ->
 *    renderTable, so typing into a cell would replace the very input being
 *    typed into and silently discard the edit.
 *  - rebuild merely because the selection changed. Selecting is just a class
 *    swap; see updateTableSelection.
 *  - rebuild when only the values changed. Dragging a point calls this on every
 *    pointer move, and discarding and recreating three inputs per point made
 *    that cost grow with the size of the table rather than staying flat.
 */
function renderTable() {
  const s = session.state;
  const body = el.table.tBodies[0];
  el.pointCount.textContent = String(s.points.length);

  if (body.rows.length === s.points.length) {
    if (!isEditingCell()) updateCellValues(s.points);
    updateTableSelection();
    return;
  }

  body.innerHTML = "";
  s.points.forEach((p, i) => {
    const tr = document.createElement("tr");
    if (i === s.selectedIdx) tr.className = "selected";

    // "#" reorders: setting point 40's number to 20 moves it to position 20
    // and shifts the ones in between down.
    tr.appendChild(cellInput(String(i + 1), "idx", (v) => {
      const to = parseInt(v, 10);
      if (!Number.isFinite(to)) return renderTable();
      session.pushUndo();
      if (!session.reorderPoint(i, to - 1)) session.dropUndo();
    }));
    tr.appendChild(cellInput(sig(p[0]), "", (v) => commitCell(i, 0, v)));
    tr.appendChild(cellInput(sig(p[1]), "", (v) => commitCell(i, 1, v)));

    // Selecting on pointerdown, not click: a click on a cell also focuses its
    // input, and doing this on click would fight that.
    tr.addEventListener("pointerdown", () => selectRow(i));
    body.appendChild(tr);
  });

  updateTableSelection();
}

/**
 * Write the current values into the existing rows.
 *
 * Only called when the row count already matches, so row `i` is point `i` and
 * the click handlers bound to each row stay correct. Values are compared before
 * assignment: writing an identical string still resets the caret and marks the
 * field dirty in some browsers.
 */
function updateCellValues(points) {
  const body = el.table.tBodies[0];
  for (let i = 0; i < points.length; i++) {
    const cells = body.rows[i].cells;
    setInputValue(cells[0].firstChild, String(i + 1));
    setInputValue(cells[1].firstChild, sig(points[i][0]));
    setInputValue(cells[2].firstChild, sig(points[i][1]));
  }
}

function setInputValue(input, value) {
  if (input && input.value !== value) input.value = value;
}

function isEditingCell() {
  const a = document.activeElement;
  return !!a && a.tagName === "INPUT" && el.table.contains(a);
}

function selectRow(i) {
  session.state.selectedIdx = i;
  viewport.calibSelected = -1;
  updateTableSelection();
  viewport.render();
}

/** Move the highlight without touching the inputs. */
function updateTableSelection() {
  const s = session.state;
  const body = el.table.tBodies[0];
  for (let i = 0; i < body.rows.length; i++) {
    body.rows[i].className = i === s.selectedIdx ? "selected" : "";
  }
  if (s.selectedIdx >= 0 && !isEditingCell()) {
    body.rows[s.selectedIdx]?.scrollIntoView({ block: "nearest" });
  }
}

function commitCell(i, axis, value) {
  // An emptied cell is a mistake, not a request to move the point to zero,
  // which is what Number("") would make of it.
  if (String(value).trim() === "") return renderTable();
  const v = Number(value);
  if (!Number.isFinite(v)) return renderTable();
  session.pushUndo();
  const p = [...session.state.points[i]];
  p[axis] = v;
  session.movePoint(i, p);
}

function cellInput(value, cls, onCommit) {
  const td = document.createElement("td");
  if (cls) td.className = cls;
  const input = document.createElement("input");
  input.value = value;
  // Commit on change (blur or Enter), then repaint now that focus has gone.
  input.addEventListener("change", () => {
    onCommit(input.value);
    renderTable();
  });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") input.blur();
    // Up/Down walk the sequence even from inside a cell. Clicking a table row
    // is one of the two ways to select a point, and it lands in a cell's input,
    // so without this the walk would work after clicking a point on the plot
    // and do nothing after clicking its row, for the sake of a caret moving
    // inside a one-line field. Blur first: it commits an edit in flight through
    // the change handler, and lets the new row scroll into view.
    //
    // Left/Right are deliberately NOT taken here, though they walk everywhere
    // else: inside a field being edited they move the caret through the number,
    // and typing a value is what the field is for.
    if ((ev.key === "ArrowUp" || ev.key === "ArrowDown") &&
        !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      ev.preventDefault();
      input.blur();
      stepSelection((ev.key === "ArrowUp" ? -1 : 1) * (ev.shiftKey ? WALK_JUMP : 1));
      return;   // the window handler ignores it anyway: the target is a field
    }
    ev.stopPropagation(); // arrow keys edit the field, they must not nudge points
  });
  input.addEventListener("focus", () => input.select());
  td.appendChild(input);
  return td;
}

/**
 * A cell's text: the Significant figures setting, so the table shows what an
 * export would write. The stored value keeps every digit it was measured with,
 * whatever this says, and a cell is edited and read back with a decimal point
 * whatever the export's decimal mark is.
 */
function sig(v) {
  return formatNumber(v, session.state.sigFigs);
}

// -------------------------------------------------------------- refresh

function refreshAll() {
  const s = session.state;
  const hasImage = !!s.bitmap;
  const hasCalib = !!s.calibration;
  const hasPoints = s.points.length > 0;

  el.emptyHint.hidden = hasImage;
  // Load image and the Project menu could start a second task on top of a
  // running one. withBusy refuses to run while one is in flight, so the second
  // attempt would do nothing at all and look like a dead button; New would
  // reset the session out from under a result still on its way back from the
  // worker.
  el.loadImageBtn.disabled = busy;
  el.loadImageCenterBtn.disabled = busy;
  for (const item of el.projectMenu.querySelectorAll("button")) item.disabled = busy;
  el.calibrateBtn.disabled = !hasImage || busy;
  el.pickColorBtn.disabled = !hasCalib || busy;
  el.extractBtn.disabled = !hasCalib || busy;
  el.excludeBtn.disabled = !hasImage || busy;
  el.clearExcludeBtn.disabled = !s.excludeRegions.length || busy;
  // Marker example: only the template matcher reads it, so offering it in line
  // mode would promise something extraction then ignores.
  const wantsTemplate = s.mode === "markers";
  el.markerTemplateBtn.disabled = !hasImage || !wantsTemplate || busy;
  el.clearTemplateBtn.disabled = !s.markerTemplate || !wantsTemplate || busy;
  // The instruction bar belongs to the canvas mode, so it is derived from the
  // mode rather than hidden by hand wherever a mode ends. viewport.reset()
  // drops the mode without going through exitMode(), so hiding it by hand
  // would leave the gray box on screen, giving instructions for a mode that
  // has stopped, whenever a project is opened while a mode is armed.
  el.modeBar.hidden = viewport.mode === "idle";

  setPressed(el.excludeBtn, viewport.mode === "exclude");
  setPressed(el.markerTemplateBtn, viewport.mode === "marker-template");
  el.addPointBtn.disabled = !hasCalib || busy;
  el.removePointBtn.disabled = s.selectedIdx < 0 || busy;
  el.reverseOrderBtn.disabled = s.points.length < 2 || busy;
  el.undoBtn.disabled = !session.canUndo() || busy;
  el.fitBtn.disabled = !hasImage;
  el.exportBtn.disabled = !hasPoints || busy;

  el.calibHint.textContent = !hasImage
    ? "Load an image first."
    : hasCalib
      ? "Calibrated. To adjust a reference point, click its pink marker and use the arrow keys."
      : s.calibPoints === 4
        ? "Click near two points of known X, then two of known Y."
        : "Click near two points whose data values you know.";
  el.calibPointsSelect.value = String(s.calibPoints);
  // Not while the clicks are being collected: switching mid-run would leave
  // the prompts describing one shape and the points making another.
  el.calibPointsSelect.disabled = viewport.mode === "calibrate" || busy;

  // The separators describe a text file; a workbook holds numbers, not the
  // text of them, so neither reaches it.
  const asText = s.exportFormat !== "xlsx";
  setRowEnabled(el.colSepRow, el.colSepSelect, asText);
  setRowEnabled(el.decSepRow, el.decSepSelect, asText);
  el.sigFigsSelect.value = String(s.sigFigs);
  el.exportFormatSelect.value = s.exportFormat;
  el.colSepSelect.value = s.colSep;
  el.decSepSelect.value = s.decSep;
  el.exportBtn.textContent = asText ? "Export CSV…" : "Export XLSX…";

  // Grayed out rather than hidden, so the panel does not reflow when Type
  // changes and the setting stays visible.
  const isLine = s.mode === "line";
  setRowEnabled(el.nPointsRow, el.nPointsInput, isLine);
  setRowEnabled(el.dashGapRow, el.dashGapInput, isLine);
  setRowEnabled(el.splitMergedRow, el.splitMergedInput, isLine);
  setRowEnabled(el.bridgeOccludedRow, el.bridgeOccludedInput, isLine);
  syncMethodItems(s);

  el.colorSwatch.style.background = rgbToHex(s.targetColor);
  el.toleranceInput.value = round2(s.tolerance);
  el.typeSelect.value = s.mode;
  el.curveModeSelect.value = s.curveMode;
  el.firstPointSelect.value = s.firstPoint;
  el.nPointsInput.value = s.nPoints;
  el.dashGapInput.value = s.dashGapFactor;
  el.splitMergedInput.checked = s.splitMerged;
  el.bridgeOccludedInput.checked = s.bridgeOccluded;
  el.xlabelInput.value = s.xlabel;
  el.ylabelInput.value = s.ylabel;
  el.thX.textContent = s.xlabel;
  el.thY.textContent = s.ylabel;
  el.scaleSelect.value =
    s.logX && s.logY ? "loglog" : s.logX ? "logx" : s.logY ? "logy" : "linear";

  updateTitle();
  renderTable();
  viewport.render();
}

/** Show a latching button as held down, for sighted and assistive users alike. */
function setPressed(btn, on) {
  btn.classList.toggle("active", on);
  btn.setAttribute("aria-pressed", String(on));
}

/** Enable or disable a control, graying its label with it. */
function setRowEnabled(row, control, enabled) {
  control.disabled = !enabled;
  row.classList.toggle("disabled", !enabled);
}

/**
 * Repopulate the Method dropdown for the current Type.
 * Line mode has a single tracer, so Method is informational there: shown, but
 * disabled, so the panel keeps its shape when Type changes.
 */
function syncMethodItems(s) {
  const items = METHOD_ITEMS[s.mode] || METHOD_ITEMS.line;
  const wanted = items.map(([v]) => v);
  const current = Array.from(el.methodSelect.options).map((o) => o.value);
  if (current.join("|") !== wanted.join("|")) {
    el.methodSelect.innerHTML = "";
    for (const [value, label] of items) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      el.methodSelect.appendChild(opt);
    }
  }
  if (!wanted.includes(s.method)) s.method = wanted[0];
  // A marker example is a template, and only the template matcher reads one.
  // Leaving Centroid selectable next to a drawn example would offer a
  // combination that silently ignores half of it.
  const pinned = s.mode === "markers" && !!s.markerTemplate;
  if (pinned) s.method = "template";
  el.methodSelect.value = s.method;
  setRowEnabled(el.methodRow, el.methodSelect, s.mode === "markers" && !pinned);
  el.methodRow.title = pinned
    ? "Fixed to Template match while a marker example is set. Clear the example to choose again."
    : METHOD_HELP;
}

function rgbToHex(rgb) {
  const c = (v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0");
  return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`;
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

window.addEventListener("beforeunload", (ev) => {
  if (session.state.dirty) {
    ev.preventDefault();
    ev.returnValue = "";
  }
});

// ------------------------------------------------- reporting to the launcher

// The local server the double-click launcher starts has no window of its own,
// so it cannot be closed by hand and has to decide for itself when it is done.
// This is how it knows: a ping while this page is open, and a goodbye as it
// closes.
//
// Whether anyone is listening is established once, rather than assumed. Served
// from an ordinary web host these paths are simply not there, and a 404 every
// few seconds would fill that visitor's console with errors about a mechanism
// their copy has no use for.
const ALIVE_MS = 5000;

(async function reportToLauncher() {
  const reachable = await fetch("./__alive", { cache: "no-store" })
    .then((r) => r.status === 204)
    .catch(() => false);
  if (!reachable) return;

  // Asked once, here, so Save and Export already know whether this machine can
  // put a file dialog on screen by the time anyone presses them.
  localFiles.probe();

  setInterval(() => {
    fetch("./__alive", { cache: "no-store" }).catch(() => {});
  }, ALIVE_MS);

  // `pagehide` rather than `unload`, which Safari and mobile browsers may never
  // fire, and `sendBeacon` rather than `fetch`, which is canceled as the page
  // goes away. A reload sends this too; the server reads it as "stop shortly
  // unless someone asks for something", and the reload's own request is what
  // then calls it off.
  window.addEventListener("pagehide", () => {
    navigator.sendBeacon?.("./__bye");
  });
})();

// Automation handle. The browser smoke test (tests/browser/smoke.mjs) needs it
// to turn image pixels into click coordinates and to read back what a gesture
// did, which is what lets that test drive the UI the way a person does instead
// of calling internals. The app itself never reads this back.
window.__pd = { session, viewport, bridge };
