// End-to-end browser smoke test: drives the real UI in Chromium.
//
// This is the only test that exercises the parts unit tests cannot reach: that
// Pyodide boots in a Web Worker, that the package zip unpacks, that the RGBA
// handoff survives the JS->Python boundary, and that a click on the canvas ends
// up as the right image pixel. Everything is done through real user gestures
// (file picker, canvas clicks, dialog, keyboard), not by calling internals.
//
// Run:  python tests/browser/run.py            (starts the server and this)
// or, by hand: python tools/serve.py 8123 in one shell with PD_NO_OPEN=1, then
// node tests/browser/smoke.mjs in another.

import * as playwright from "playwright";
import { readFileSync } from "node:fs";

const URL = process.env.PD_URL || "http://localhost:8123/";
const IMAGE = process.env.PD_IMAGE;
const PROJECT = process.env.PD_PROJECT;
const LEGACY = process.env.PD_LEGACY;
const MARKERS = process.env.PD_MARKERS;
const LOGLOG = process.env.PD_LOGLOG;
const PAPER = process.env.PD_PAPER;
const META = JSON.parse(readFileSync(process.env.PD_META, "utf8"));
const HEADLESS = process.env.PD_HEADED !== "1";
const ENGINE = process.env.PD_BROWSER || "chromium";

const results = [];
function check(name, ok, detail = "") {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  | " + detail : ""}`);
}

/** Convert 1-based image pixels to viewport click coordinates. */
async function imgPointToClient(page, x, y) {
  return page.evaluate(([ix, iy]) => {
    const vp = window.__pd.viewport;
    const [cx, cy] = vp.imageToCanvas(ix, iy);
    const r = vp.canvas.getBoundingClientRect();
    return [r.left + cx, r.top + cy];
  }, [x, y]);
}

const browser = await playwright[ENGINE].launch({ headless: HEADLESS });
const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });

// The app asks before discarding a project and asks for a filename when the
// browser has no save dialog. Left unanswered these block the run: Playwright
// dismisses dialogs by default, which is "cancel", exactly the answer that
// makes the action under test not happen.
let lastPrompt = null;
page.on("dialog", (d) => {
  if (d.type() === "prompt") {
    lastPrompt = d.message();
    d.accept("smoke-test.pdig.json");
  } else {
    d.accept();
  }
});

/** Start a fresh project and load an image into it, through the real UI. */
async function loadFigure(path) {
  await page.click("#projectMenuBtn");
  await page.click('[data-action="project-new"]');
  await page.setInputFiles("#imageInput", path);
  await page.waitForFunction(() => window.__pd.session.state.width > 0, null,
    { timeout: 60_000 });
}

/**
 * Calibrate without clicking, for the figures whose reference points are known
 * exactly. Clicking is covered on the loop figure; repeating it here would only
 * re-test the snap, and for the paper figure it would move the calibration off
 * the one MATLAB used and make the comparison meaningless.
 */
async function setCalibration(calibration, extra = {}) {
  await page.evaluate(([calib, more]) => {
    const s = window.__pd.session.state;
    s.calibration = calib;
    s.logX = !!calib.log_x;
    s.logY = !!calib.log_y;
    Object.assign(s, more);
    window.__pd.session.changed();
  }, [calibration, extra]);
}

/** Calibrate through the dialog, the only path that reads the Type off the
 *  figure. Returns once the post-calibration detection has finished. */
async function calibrateThroughDialog(calibration) {
  await page.click("#calibrateBtn");
  for (const p of calibration.px) {
    const [cx, cy] = await imgPointToClient(page, p[0], p[1]);
    await page.mouse.click(cx, cy);
    await page.waitForTimeout(250);
  }
  await page.waitForSelector("#calibDialog[open]", { timeout: 30_000 });
  const d = calibration.data;
  await page.fill("#c1x", String(d[0][0]));
  await page.fill("#c1y", String(d[0][1]));
  await page.fill("#c2x", String(d[1][0]));
  await page.fill("#c2y", String(d[1][1]));
  await page.click("#calibOk");
  // The color hint is written last of all, so it says the whole of it is done.
  await page.waitForFunction(
    () => /automatically/.test(document.getElementById("colorHint").textContent),
    null, { timeout: 60_000 });
}

/** Reveal the Advanced options panel; its controls are not clickable folded. */
async function openAdvancedOptions() {
  await page.evaluate(() => {
    document.getElementById("advancedExtractOptions").open = true;
  });
}

async function extractPoints(timeout = 180_000) {
  const before = await page.evaluate(() => window.__pd.session.state.points.length);
  await page.click("#extractBtn");
  await page.waitForFunction(
    (n) => {
      const s = window.__pd.session.state;
      return s.points.length !== n || /error/i.test(document.getElementById("status").textContent);
    },
    before, { timeout });
  return page.evaluate(() => window.__pd.session.state.points);
}

const consoleErrors = [];
page.on("console", (m) => {
  if (m.type() === "error") consoleErrors.push(m.text());
});
page.on("pageerror", (e) => consoleErrors.push(String(e)));

// The app is meant to run on a machine with no network, so anything it asks for
// has to come from the server it was opened from. A CDN request would work here
// and fail silently on an air-gapped machine, which is the worst place to find
// out; this catches it on every run instead.
// URL here is the page address, not the global constructor, which it shadows;
// a prefix test needs neither, since every legitimate request is served from
// under that address.
const externalRequests = [];
// The keep-alive the page owes its launcher. On a real machine the server has
// no window of its own and stops once nothing is asking it for anything, so a
// page that quietly stopped pinging would leave the app dead a quarter of an
// hour in, with nothing in any log, because nothing failed.
let keepAlivePings = 0;
page.on("request", (req) => {
  if (!req.url().startsWith(URL)) externalRequests.push(req.url());
  else if (req.url().endsWith("/__alive")) keepAlivePings++;
});

try {
  await page.goto(URL, { waitUntil: "domcontentloaded" });

  // ---- 1. Pyodide boots in the worker -------------------------------------
  try {
    await page.waitForFunction(
      () => document.getElementById("runtimeBadge").textContent.includes("ready"),
      null,
      { timeout: 240_000 }
    );
    check("Pyodide runtime boots in the Web Worker", true);
  } catch {
    // A bare timeout here says nothing useful; the status bar and the console
    // hold the actual reason (missing bundle, blocked CDN, bad wheel...).
    const badge = await page.textContent("#runtimeBadge").catch(() => "?");
    const status = await page.textContent("#status").catch(() => "?");
    throw new Error(
      `runtime never became ready. badge="${badge}" status="${status}" ` +
      `console=${JSON.stringify(consoleErrors.slice(0, 5))}`
    );
  }

  // ---- 2. image load + frame detection ------------------------------------
  await page.setInputFiles("#imageInput", IMAGE);
  await page.waitForFunction(() => window.__pd.session.state.width > 0, null, { timeout: 60_000 });

  const frame = await page.evaluate(() => window.__pd.session.state.frame);
  const frameOK =
    frame && Math.abs(frame[0] - META.box[0]) <= 2 && Math.abs(frame[1] - META.box[1]) <= 2 &&
    Math.abs(frame[2] - META.box[2]) <= 2 && Math.abs(frame[3] - META.box[3]) <= 2;
  check("Axes frame detected at the right pixels", !!frameOK, JSON.stringify(frame));

  // ---- 3. calibration by clicking on the canvas ---------------------------
  await page.click("#calibrateBtn");
  for (const p of META.calibration.px) {
    const [cx, cy] = await imgPointToClient(page, p[0], p[1]);
    await page.mouse.click(cx, cy);
    await page.waitForTimeout(250); // snap_to_gridline round trip
  }
  await page.waitForSelector("#calibDialog[open]", { timeout: 30_000 });

  const d = META.calibration.data;
  await page.fill("#c1x", String(d[0][0]));
  await page.fill("#c1y", String(d[0][1]));
  await page.fill("#c2x", String(d[1][0]));
  await page.fill("#c2y", String(d[1][1]));
  await page.click("#calibOk");
  await page.waitForFunction(() => !!window.__pd.session.state.calibration, null, { timeout: 30_000 });

  // The click snaps to the nearest dark pixel, so it should land within a few
  // px of the intended reference point rather than exactly on it.
  const calibPx = await page.evaluate(() => window.__pd.session.state.calibration.px);
  const snapErr = Math.max(
    ...calibPx.map((p, i) =>
      Math.hypot(p[0] - META.calibration.px[i][0], p[1] - META.calibration.px[i][1])
    )
  );
  check("Calibration clicks snap near the reference points", snapErr < 12,
    `max snap offset ${snapErr.toFixed(1)} px`);

  // ---- 3b. Esc really cancels a re-calibration -----------------------------
  // The guide tells people Esc backs out of a guided action, and this is the
  // one place where getting that wrong is expensive: the dialog has just been
  // closed with "ok", so anything that let the stale answer through would
  // apply the numbers still in the fields to the two points just clicked,
  // giving a wrong calibration that looks like a real one and takes every
  // extracted point with it. Cheap to assert, silent if it ever breaks.
  await page.click("#calibrateBtn");
  for (const p of META.calibration.px) {
    const [cx, cy] = await imgPointToClient(page, p[0] + 25, p[1] + 25);
    await page.mouse.click(cx, cy);
    await page.waitForTimeout(250);
  }
  await page.waitForSelector("#calibDialog[open]", { timeout: 30_000 });
  await page.keyboard.press("Escape");
  await page.waitForSelector("#calibDialog[open]", { state: "detached", timeout: 10_000 });
  const afterEsc = await page.evaluate(() => window.__pd.session.state.calibration.px);
  check("Escape cancels a re-calibration instead of applying it",
    JSON.stringify(afterEsc) === JSON.stringify(calibPx),
    await page.textContent("#status"));

  // ---- 4. extraction ------------------------------------------------------
  // The fixture is a hysteresis loop, so the mode is chosen rather than left at
  // whatever the default happens to be. Selecting it also exercises the
  // dropdown, and keeps this check honest if the default changes again.
  await page.selectOption("#curveModeSelect", "closed");
  await page.fill("#nPointsInput", "200");
  await page.dispatchEvent("#nPointsInput", "change");
  await page.click("#extractBtn");
  await page.waitForFunction(() => window.__pd.session.state.points.length > 0, null,
    { timeout: 180_000 });

  const points = await page.evaluate(() => window.__pd.session.state.points);
  check("Extract returns the requested number of points", points.length === 200,
    `${points.length} points`);

  // accuracy against ground truth, normalized by the axis ranges
  const truth = META.truth;
  const [sx, sy] = META.scale;
  let maxErr = 0;
  let sumErr = 0;
  for (const [x, y] of points) {
    let best = Infinity;
    for (const [tx, ty] of truth) {
      const e = Math.hypot((x - tx) / sx, (y - ty) / sy);
      if (e < best) best = e;
    }
    maxErr = Math.max(maxErr, best);
    sumErr += best;
  }
  const meanErr = sumErr / points.length;
  check("Extracted curve matches ground truth within 1% of axis range",
    maxErr < 0.01,
    `max ${(100 * maxErr).toFixed(3)}%, mean ${(100 * meanErr).toFixed(3)}%`);

  // ---- 5. table reflects the points ---------------------------------------
  const rows = await page.locator("#pointsTable tbody tr").count();
  check("Points table is populated", rows === points.length, `${rows} rows`);

  // ---- 6. select + arrow-key nudge + undo ---------------------------------
  await page.locator("#pointsTable tbody tr").nth(5).click();
  const before = await page.evaluate(() => window.__pd.session.state.points[5].slice());
  await page.locator("#canvas").click({ position: { x: 5, y: 5 }, force: true }).catch(() => {});
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  await page.keyboard.down("Control");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.up("Control");
  const after = await page.evaluate(() => window.__pd.session.state.points[5].slice());
  check("Ctrl and an arrow key nudge the selected point", after[0] !== before[0],
    `${before[0].toFixed(2)} -> ${after[0].toFixed(2)}`);

  await page.keyboard.press("Control+z");
  const undone = await page.evaluate(() => window.__pd.session.state.points[5].slice());
  check("Ctrl+Z restores the nudged point", Math.abs(undone[0] - before[0]) < 1e-9);

  // ---- 6b. Up/Down walk the sequence, Ctrl+Up/Down nudge ------------------
  // Bare Up/Down changed meaning: they step the selection along the curve
  // rather than moving the point, which is the only way to read a curve point
  // by point without hunting for each one with the mouse. The vertical nudge
  // moved onto Ctrl, so this also checks the two did not merge back into one.
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  await page.keyboard.press("ArrowDown");
  const walked = await page.evaluate(() => window.__pd.session.state.selectedIdx);
  await page.keyboard.press("ArrowUp");
  const walkedBack = await page.evaluate(() => window.__pd.session.state.selectedIdx);
  check("Up/Down walk the selection along the curve",
    walked === 6 && walkedBack === 5, `5 -> ${walked} -> ${walkedBack}`);

  // Left and Right are the same walk, not a second meaning for the same keys.
  await page.keyboard.press("ArrowRight");
  const walkedRight = await page.evaluate(() => window.__pd.session.state.selectedIdx);
  await page.keyboard.press("ArrowLeft");
  const walkedLeft = await page.evaluate(() => window.__pd.session.state.selectedIdx);
  check("Left/Right walk the same way as Up/Down",
    walkedRight === 6 && walkedLeft === 5, `5 -> ${walkedRight} -> ${walkedLeft}`);

  // Clicking a row is the other way to select a point, and it lands in a cell's
  // input, which owns the arrow keys unless the walk is let through by hand.
  await page.locator("#pointsTable tbody tr").nth(20).click();
  await page.keyboard.press("ArrowDown");
  const fromTable = await page.evaluate(() => window.__pd.session.state.selectedIdx);
  check("Up/Down walk from inside the points table too", fromTable === 21,
    `20 -> ${fromTable}`);

  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  await page.locator("#canvas").click({ position: { x: 5, y: 5 }, force: true }).catch(() => {});
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  await page.keyboard.down("Shift");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.up("Shift");
  const jumped = await page.evaluate(() => {
    const s = window.__pd.session.state;
    const want = s.curveMode === "closed"
      ? (5 + 10) % s.points.length
      : Math.min(5 + 10, s.points.length - 1);
    return { at: s.selectedIdx, want };
  });
  check("Shift+Down jumps ten at a time", jumped.at === jumped.want,
    `-> ${jumped.at}, expected ${jumped.want}`);

  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  const beforeY = await page.evaluate(() => window.__pd.session.state.points[5].slice());
  await page.keyboard.down("Control");
  await page.keyboard.press("ArrowUp");
  await page.keyboard.up("Control");
  const afterY = await page.evaluate(() => ({
    p: window.__pd.session.state.points[5].slice(),
    sel: window.__pd.session.state.selectedIdx,
  }));
  check("Ctrl+Up moves the point instead of walking",
    afterY.p[1] !== beforeY[1] && afterY.p[0] === beforeY[0] && afterY.sel === 5,
    `y ${beforeY[1].toFixed(2)} -> ${afterY.p[1].toFixed(2)}, still at ${afterY.sel}`);
  await page.keyboard.press("Control+z");

  // ---- 6c. reverse the order ----------------------------------------------
  const beforeRev = await page.evaluate(() => {
    const s = window.__pd.session.state;
    s.selectedIdx = 0;
    return { first: s.points[0].slice(), last: s.points[s.points.length - 1].slice(),
             n: s.points.length };
  });
  await page.click("#reverseOrderBtn");
  const afterRev = await page.evaluate(() => {
    const s = window.__pd.session.state;
    return { first: s.points[0].slice(), last: s.points[s.points.length - 1].slice(),
             n: s.points.length, sel: s.selectedIdx };
  });
  check("Reverse order flips the sequence end to end",
    afterRev.n === beforeRev.n &&
    afterRev.first[0] === beforeRev.last[0] && afterRev.first[1] === beforeRev.last[1] &&
    afterRev.last[0] === beforeRev.first[0] && afterRev.sel === beforeRev.n - 1,
    `${beforeRev.n} points, selection 0 -> ${afterRev.sel}`);

  await page.keyboard.press("Control+z");
  const unreversed = await page.evaluate(() => window.__pd.session.state.points[0].slice());
  check("Ctrl+Z takes a reverse back",
    unreversed[0] === beforeRev.first[0] && unreversed[1] === beforeRev.first[1]);

  // ---- 7. delete ----------------------------------------------------------
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 5; });
  await page.keyboard.press("Delete");
  const afterDel = await page.evaluate(() => window.__pd.session.state.points.length);
  check("Delete removes the selected point", afterDel === points.length - 1, `${afterDel} points`);

  // ---- 8. export ----------------------------------------------------------
  // Export asks where to put the file wherever anything can ask: the browser's
  // own save dialog, or the launcher's. Neither can be answered by a headless
  // run, so this drives the third path, the one Firefox and Safari take on a
  // hosted copy, where the file simply downloads. Step 14 does the same for
  // Save As, and for the same reason.
  await page.evaluate(() => { delete window.showSaveFilePicker; });

  const exportFile = async () => {
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 30_000 }),
      page.click("#exportBtn"),
    ]);
    return { name: download.suggestedFilename(), path: await download.path() };
  };

  const downloaded = await exportFile();
  const csv = readFileSync(downloaded.path, "utf8").trim().split(/\r?\n/);
  check("CSV export has a header plus one row per point",
    csv.length === afterDel + 1, `${csv.length} lines`);

  // How many digits a written number actually carries. Trailing zeros are
  // placeholders, not figures: three significant digits of 11886.4 is 11900.
  const sigDigits = (text) =>
    text.replace(/^-/, "").replace(/e[-+]?\d+$/i, "").replace(/[.,]/, "")
      .replace(/^0+/, "").replace(/0+$/, "").length || 1;
  const firstX = await page.evaluate(() => window.__pd.session.state.points[0][0]);
  const written = (line, sep = ",") => Number(line.split(sep)[0].replace(",", "."));

  check("...with six significant figures by default",
    sigDigits(csv[1].split(",")[0]) <= 6 &&
      Math.abs(written(csv[1]) - firstX) / Math.abs(firstX) < 1e-5,
    `${csv[1].split(",")[0]} for ${firstX}`);

  // ---- 8a. the export settings reach the file, and the table ---------------
  await page.selectOption("#sigFigsSelect", "3");
  await page.selectOption("#colSepSelect", ";");
  await page.selectOption("#decSepSelect", ",");
  const shown = await page.evaluate(
    () => document.querySelector("#pointsTable tbody tr").cells[1].firstChild.value);
  check("The Digits setting reaches the points table",
    sigDigits(shown) <= 3 && Math.abs(Number(shown) - firstX) / Math.abs(firstX) < 1e-2,
    `${shown} for ${firstX}`);

  const spanish = readFileSync((await exportFile()).path, "utf8").trim().split(/\r?\n/);
  const spanishX = spanish[1].split(";")[0];
  check("A semicolon export carries a decimal comma and three figures",
    spanish[1].split(";").length === 2 && sigDigits(spanishX) <= 3 &&
      !spanishX.includes(".") &&
      Math.abs(written(spanish[1], ";") - firstX) / Math.abs(firstX) < 1e-2,
    spanish[1]);

  // A decimal comma cannot share a file with a comma separator, so asking for
  // one moves the other.
  await page.selectOption("#colSepSelect", ",");
  const separators = await page.evaluate(() => {
    const s = window.__pd.session.state;
    return [s.colSep, s.decSep];
  });
  check("A comma cannot be both separator and decimal mark",
    separators[0] === "," && separators[1] === ".", separators.join(" "));

  // ---- 8b. the same points as a workbook ----------------------------------
  await page.selectOption("#exportFormatSelect", "xlsx");
  const book = await exportFile();
  const bytes = readFileSync(book.path);
  const asText = bytes.toString("latin1");
  const xlabel = await page.inputValue("#xlabelInput");
  check("XLSX export writes a workbook holding the axis labels",
    book.name.endsWith(".xlsx") && asText.startsWith("PK\u0003\u0004") &&
      asText.includes("xl/worksheets/sheet1.xml") && asText.includes(xlabel),
    `${book.name}, ${bytes.length} bytes, "${xlabel}"`);

  await page.selectOption("#exportFormatSelect", "csv");
  await page.selectOption("#sigFigsSelect", "6");

  // ---- 8b. a modal dialog owns the keyboard -------------------------------
  // The canvas shortcuts are bound on window, so anything that does not look
  // like a form field lets them through. A dialog's own buttons and links are
  // exactly that, and the About box opens with one of them focused: without a
  // guard, reading the About box and pressing Del silently deletes a point
  // behind it, and an arrow key silently moves one.
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 3; });
  const beforeDialog = await page.evaluate(() => ({
    point: window.__pd.session.state.points[3].slice(),
    count: window.__pd.session.state.points.length,
    selected: window.__pd.session.state.selectedIdx,
  }));
  await page.click("#helpMenuBtn");
  await page.click('[data-action="about"]');
  await page.waitForSelector("#aboutDialog[open]", { timeout: 10_000 });
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Delete");
  await page.keyboard.press("Control+z");
  await page.keyboard.press("Escape");
  await page.waitForSelector("#aboutDialog[open]", { state: "detached", timeout: 10_000 });
  const afterDialog = await page.evaluate(() => ({
    point: window.__pd.session.state.points[3].slice(),
    count: window.__pd.session.state.points.length,
    selected: window.__pd.session.state.selectedIdx,
  }));
  check("Keys pressed inside a modal dialog do not reach the canvas",
    afterDialog.count === beforeDialog.count &&
    afterDialog.point[0] === beforeDialog.point[0] &&
    afterDialog.point[1] === beforeDialog.point[1] &&
    afterDialog.selected === beforeDialog.selected,
    `${beforeDialog.count} -> ${afterDialog.count} points`);

  // ---- 8c. the column splitter owns its arrow keys ------------------------
  // Its keydown handler resizes and calls preventDefault, which does not stop
  // the event bubbling on to the window handler, so resizing a column with the
  // keyboard must not also nudge whichever point happens to be selected.
  await page.evaluate(() => { window.__pd.session.state.selectedIdx = 3; });
  const beforeSplit = await page.evaluate(() => ({
    point: window.__pd.session.state.points[3].slice(),
    width: getComputedStyle(document.documentElement).getPropertyValue("--left-w"),
  }));
  await page.focus("#splitLeft");
  await page.keyboard.press("ArrowRight");
  const afterSplit = await page.evaluate(() => ({
    point: window.__pd.session.state.points[3].slice(),
    selected: window.__pd.session.state.selectedIdx,
    width: getComputedStyle(document.documentElement).getPropertyValue("--left-w"),
  }));
  check("Resizing a column with the keyboard does not move or walk the selection",
    afterSplit.width !== beforeSplit.width &&
    afterSplit.point[0] === beforeSplit.point[0] &&
    afterSplit.point[1] === beforeSplit.point[1] &&
    afterSplit.selected === 3,
    `${beforeSplit.width.trim()} -> ${afterSplit.width.trim()}, still at ${afterSplit.selected}`);

  // ---- 9. open a saved project -------------------------------------------
  // Opening has to repaint the figure, not just restore the numbers: the image
  // load is the step that gets skipped if it is nested inside another
  // long-running task, and the symptom is a project that opens onto a blank
  // canvas with the worker holding no pixels.
  await page.evaluate(() => {
    // Force the <input type=file> path. The File System Access API opens a
    // native dialog no browser automation can drive, and this is the same
    // fallback Firefox and Safari take.
    delete window.showOpenFilePicker;
    const s = window.__pd.session.state;
    s.dirty = false;
    s.bitmap = null;
    s.width = 0;
  });
  const chooser = page.waitForEvent("filechooser", { timeout: 30_000 });
  await page.click("#projectMenuBtn");
  await page.click('[data-action="project-open"]');
  (await chooser).setFiles(PROJECT);

  // Wait on the image, not on the points: the points are restored before the
  // image load is awaited, so waiting on them alone would pass even when the
  // figure never arrives.
  await page.waitForFunction(
    () => {
      const s = window.__pd.session.state;
      return s.points.length === 3 && s.width > 0;
    },
    null,
    { timeout: 60_000 }
  ).catch(() => {});
  const opened = await page.evaluate(() => {
    const s = window.__pd.session.state;
    return { width: s.width, dash: s.dashGapFactor, n: s.nPoints,
             split: s.splitMerged, splitBox: document.getElementById("splitMergedInput").checked,
             dirty: s.dirty, xlabel: s.xlabel,
             advancedOpen: document.getElementById("advancedExtractOptions").open };
  });
  check("Opening a project repaints the image", opened.width > 0, `width ${opened.width}`);
  check("Opening a project restores its settings",
    opened.dash === 4.5 && opened.n === 111 && opened.xlabel === "H [A/m]" &&
    opened.split === false && opened.splitBox === false,
    `dashGap ${opened.dash}, nPoints ${opened.n}, splitMerged ${opened.split}/${opened.splitBox}`);
  check("A freshly opened project is not marked unsaved", opened.dirty === false);
  // This project's dash gap and cleared checkbox live behind the disclosure,
  // which folded would show defaults the extraction is not going to use.
  check("Opening a project unfolds Advanced options when a setting is not the default",
    opened.advancedOpen === true, `open ${opened.advancedOpen}`);

  // ---- 10. open a MATLAB-era .pdig ---------------------------------------
  // A MAT-file, read by plot_digitizer/matfile.py rather than by scipy. Doing it
  // here is what proves the app needs no scipy wheel: a missing package
  // would surface as a failed load, and only in this one flow.
  const legacyChooser = page.waitForEvent("filechooser", { timeout: 30_000 });
  await page.click("#projectMenuBtn");
  await page.click('[data-action="project-open"]');
  (await legacyChooser).setFiles(LEGACY);

  // Wait on the image as well as the points, for the reason given at step 9:
  // the settings are restored before the image load is awaited.
  await page.waitForFunction(
    () => {
      const s = window.__pd.session.state;
      return s.points.length === 2 && s.width > 0;
    },
    null,
    { timeout: 60_000 }
  ).catch(() => {});
  const legacy = await page.evaluate(() => {
    const s = window.__pd.session.state;
    return { width: s.width, n: s.nPoints, xlabel: s.xlabel,
             tol: s.tolerance, points: s.points, curveMode: s.curveMode,
             firstPoint: s.firstPoint, dash: s.dashGapFactor,
             split: s.splitMerged, bridge: s.bridgeOccluded };
  });
  check("A MATLAB .pdig opens without scipy", legacy.width > 0 && legacy.points.length === 2,
    `width ${legacy.width}, ${legacy.points.length} points`);
  check("A MATLAB .pdig restores its settings and points",
    legacy.n === 77 && legacy.xlabel === "H [A/m]" && legacy.curveMode === "closed" &&
    Math.abs(legacy.tol - 0.29) < 1e-9 &&
    Math.abs(legacy.points[0][0] - 1500) < 1e-6,
    `nPoints ${legacy.n}, tol ${legacy.tol}`);
  // The settings with no visible trace, which is why they get a check of
  // their own: the figure and the points come back looking right without them,
  // and only the next Extract disagrees with the tool the project came from.
  check("A MATLAB .pdig restores the settings that do not show",
    legacy.firstPoint === "min_x" && legacy.dash === 4.5 &&
    legacy.split === false && legacy.bridge === false,
    `firstPoint ${legacy.firstPoint}, dashGap ${legacy.dash}, ` +
    `splitMerged ${legacy.split}, bridgeOccluded ${legacy.bridge}`);

  // ---- 11. marker mode ----------------------------------------------------
  // The other extraction mode, which nothing above touches: a different core,
  // a different Method dropdown, and no N-of-points. The parity fixture covers
  // the detector itself; what is tested here is that the mode works when driven
  // from the panel, on a figure where every marker center is known exactly.
  await loadFigure(MARKERS);
  // Calibrated through the dialog rather than by assignment: reading the Type
  // off the figure is part of finishing a calibration, and only this path runs
  // it. Nothing below selects markers by hand, so the extraction that follows
  // is driven by what the figure was read as.
  await calibrateThroughDialog(META.markers.calibration);
  const autoType = await page.evaluate(() => ({
    type: document.getElementById("typeSelect").value,
    hint: document.getElementById("typeHint").textContent,
    shown: !document.getElementById("typeHint").hidden,
  }));
  check("Calibrating a figure of markers sets the Type to markers",
    autoType.type === "markers" && autoType.shown,
    `${autoType.type}: "${autoType.hint}"`);

  // A marker example says which marker to look for, so it also says which
  // color: a figure whose series differ only by color needs the two to agree.
  const example = await page.evaluate((truth) => {
    const s = window.__pd.session.state;
    const c = s.calibration;
    const toPx = (v, i) => c.px[0][i] + (v - c.data[0][i]) *
      (c.px[1][i] - c.px[0][i]) / (c.data[1][i] - c.data[0][i]);
    const m = truth[Math.floor(truth.length / 2)];
    s.targetColor = [1, 0, 0];   // not the markers' color, so adopting theirs shows
    s.colorPicked = true;
    return { x: toPx(m[0], 0), y: toPx(m[1], 1) };
  }, META.markers.truth);
  await openAdvancedOptions();
  await page.click("#markerTemplateBtn");
  {
    const [x0, y0] = await imgPointToClient(page, example.x - 12, example.y - 12);
    const [x1, y1] = await imgPointToClient(page, example.x + 12, example.y + 12);
    await page.mouse.move(x0, y0);
    await page.mouse.down();
    await page.mouse.move(x1, y1, { steps: 6 });
    await page.mouse.up();
  }
  await page.waitForFunction(
    () => window.__pd.session.state.targetColor[0] < 0.5, null, { timeout: 60_000 });
  const adopted = await page.evaluate(() => ({
    color: window.__pd.session.state.targetColor,
    picked: window.__pd.session.state.colorPicked,
    hint: document.getElementById("colorHint").textContent,
  }));
  check("A marker example takes the curve color from the marker",
    adopted.color.every((v) => v < 0.25) && adopted.picked,
    `[${adopted.color.map((v) => v.toFixed(2))}], "${adopted.hint}"`);
  await page.click("#clearTemplateBtn");

  await page.selectOption("#typeSelect", "markers");
  await page.selectOption("#curveModeSelect", "monovalued");
  await page.selectOption("#methodSelect", "template");
  const markers = await extractPoints();
  const mTruth = META.markers.truth;
  let markerErr = 0;
  for (let i = 0; i < Math.min(markers.length, mTruth.length); i++) {
    markerErr = Math.max(markerErr,
      Math.hypot((markers[i][0] - mTruth[i][0]) / 24000, (markers[i][1] - mTruth[i][1]) / 2.8));
  }
  check("Marker mode finds every marker and nothing else",
    markers.length === mTruth.length, `${markers.length} of ${mTruth.length}`);
  check("Marker centers land within 0.5% of the axis range",
    markers.length === mTruth.length && markerErr < 0.005,
    `worst ${(100 * markerErr).toFixed(3)}%`);

  // ---- 12. logarithmic axes ----------------------------------------------
  // Driven entirely through the UI, including the Scale dropdown and the two
  // calibration clicks, because the order matters: the scale has to be set
  // before the reference values are entered, and the maps are rebuilt from
  // both. A log axis read as linear puts every point somewhere plausible and
  // wrong, which is a failure no amount of looking at the canvas would catch.
  await loadFigure(LOGLOG);
  await page.selectOption("#scaleSelect", "loglog");
  await page.click("#calibrateBtn");
  for (const p of META.loglog.calibration.px) {
    const [cx, cy] = await imgPointToClient(page, p[0], p[1]);
    await page.mouse.click(cx, cy);
    await page.waitForTimeout(250);
  }
  await page.waitForSelector("#calibDialog[open]", { timeout: 30_000 });
  const ld = META.loglog.calibration.data;
  await page.fill("#c1x", String(ld[0][0]));
  await page.fill("#c1y", String(ld[0][1]));
  await page.fill("#c2x", String(ld[1][0]));
  await page.fill("#c2y", String(ld[1][1]));
  await page.click("#calibOk");
  await page.waitForFunction(() => !!window.__pd.session.state.calibration, null,
    { timeout: 30_000 });

  await page.selectOption("#typeSelect", "line");
  await page.selectOption("#curveModeSelect", "monovalued");
  await page.fill("#nPointsInput", "60");
  await page.dispatchEvent("#nPointsInput", "change");
  const logPts = await extractPoints();

  // Measured in decades, which is what a log axis actually preserves: a
  // fraction of the linear range would be dominated by the top decade alone.
  let logErr = 0;
  let positive = true;
  for (const [x, y] of logPts) {
    if (!(x > 0 && y > 0)) { positive = false; continue; }
    let best = Infinity;
    for (const [tx, ty] of META.loglog.truth) {
      best = Math.min(best, Math.hypot(Math.log10(x / tx), Math.log10(y / ty)));
    }
    logErr = Math.max(logErr, best);
  }
  check("Log-log extraction returns positive data values", positive && logPts.length === 60,
    `${logPts.length} points`);
  check("Log-log points land within 0.02 decades of the true curve", logErr < 0.02,
    `worst ${logErr.toFixed(4)} decades`);

  // ---- 13. a real published figure ---------------------------------------
  // Everything above is drawn by the test itself. This one is a figure from a
  // paper, rebuilt from the parity fixture, extracted through the UI, and
  // compared against what MATLAB got from the same figure with the same
  // settings. It is the only check that the numpy inside WebAssembly agrees
  // with the numpy the parity suite runs on.
  if (PAPER && META.paper) {
    await loadFigure(PAPER);
    await setCalibration(META.paper.calibration, {
      targetColor: META.paper.targetColor,
      colorPicked: true,
      tolerance: META.paper.tolerance,
      toleranceUserEdited: true,
    });
    await page.selectOption("#typeSelect", "line");
    await page.selectOption("#curveModeSelect", META.paper.curveMode);
    await page.fill("#nPointsInput", String(META.paper.nPoints));
    await page.dispatchEvent("#nPointsInput", "change");
    const got = await extractPoints(240_000);
    const want = META.paper.expected;

    let worst = 0;
    if (got.length === want.length) {
      const range = [0, 1].map((k) => {
        const v = want.map((p) => p[k]);
        return Math.max(...v) - Math.min(...v);
      });
      for (let i = 0; i < got.length; i++) {
        worst = Math.max(worst,
          Math.hypot((got[i][0] - want[i][0]) / range[0], (got[i][1] - want[i][1]) / range[1]));
      }
    }
    check(`A real paper figure (${META.paper.name}) extracts to the same count`,
      got.length === want.length, `${got.length} of ${want.length}`);
    check("...and to the same numbers MATLAB got, point for point",
      got.length === want.length && worst < 1e-6,
      `worst ${worst.toExponential(2)} of the data range`);
  }

  // ---- 13b. Resizing the marker example -----------------------------------
  // Pure canvas geometry, so nothing but a real browser can check it. It
  // matters because the size of the example decides how much of a marker the
  // match sees, and nobody drags the right box in one go: an example a few
  // pixels off center biases every reported marker the same way.
  {
    const geom = await page.evaluate(() => {
      const { session, viewport } = window.__pd;
      // Middle of the figure, deliberately: the floating zoom inset sits over
      // the top-left corner and takes drag priority, so a rectangle placed
      // there is grabbed by the inset instead of by its own handle.
      const cx = session.state.width / 2;
      const cy = session.state.height / 2;
      session.state.markerTemplate = [cx - 20, cx + 20, cy - 20, cy + 20];
      viewport.templateSelected = true;
      viewport.render();
      const r = viewport.canvas.getBoundingClientRect();
      const right = viewport.templateHandles().find((h) => h.edges === "r");
      return {
        handles: viewport.templateHandles().length,
        right,
        clearOfInset: !viewport.insetHit(right.x, right.y),
        origin: { x: r.x, y: r.y },
        before: session.state.markerTemplate.slice(),
      };
    });
    check("The marker example offers eight resize handles",
      geom.handles === 8 && geom.clearOfInset,
      `${geom.handles} handles${geom.clearOfInset ? "" : ", but under the zoom inset"}`);

    await page.mouse.move(geom.origin.x + geom.right.x, geom.origin.y + geom.right.y);
    await page.mouse.down();
    await page.mouse.move(geom.origin.x + geom.right.x + 30, geom.origin.y + geom.right.y,
      { steps: 6 });
    await page.mouse.up();
    const dragged = await page.evaluate(() => window.__pd.session.state.markerTemplate.slice());
    check("Dragging a side handle resizes that side only",
      dragged[1] > geom.before[1] + 5 && dragged[0] === geom.before[0]
        && dragged[2] === geom.before[2] && dragged[3] === geom.before[3],
      `[${dragged.map((v) => Math.round(v))}]`);

    await page.evaluate(() => document.getElementById("canvas").focus());
    await page.keyboard.press("ArrowRight");
    const moved = await page.evaluate(() => window.__pd.session.state.markerTemplate.slice());
    check("An arrow key moves the example without resizing it",
      moved[0] === dragged[0] + 1 && moved[1] === dragged[1] + 1
        && moved[3] - moved[2] === dragged[3] - dragged[2],
      `[${moved.map((v) => Math.round(v))}]`);

    await page.keyboard.down("Control");
    await page.keyboard.press("ArrowDown");
    await page.keyboard.up("Control");
    const grown = await page.evaluate(() => window.__pd.session.state.markerTemplate.slice());
    check("Ctrl and an arrow key resize it about its own center",
      grown[3] - grown[2] === moved[3] - moved[2] + 2
        && (grown[2] + grown[3]) === (moved[2] + moved[3]),
      `height ${moved[3] - moved[2]} -> ${grown[3] - grown[2]}, center held`);

    // ---- 13c. The example rectangle in the magnified view ------------------
    // The inset is where a rectangle edge gets placed against a feature of the
    // figure, so it has to show the rectangle: without it the one thing being
    // adjusted vanishes at the moment of adjusting it. Compare the inset
    // square painted with and without the example, so this fails when the
    // rectangle stops being drawn there rather than when the palette changes.
    const insetDiff = await page.evaluate(() => {
      const { session, viewport } = window.__pd;
      const cx = session.state.width / 2;
      const cy = session.state.height / 2;
      viewport.cursorImg = [cx, cy];
      const dpr = viewport.canvas.width / viewport.cssWidth;
      const square = () => {
        viewport.paint();
        const { x, y } = viewport.inset;
        return viewport.ctx.getImageData(x * dpr, y * dpr, 64 * dpr, 64 * dpr).data;
      };
      session.state.markerTemplate = null;
      const without = square();
      session.state.markerTemplate = [cx - 20, cx + 20, cy - 20, cy + 20];
      const withIt = square();
      let differing = 0;
      for (let i = 0; i < without.length; i += 4) {
        if (without[i] !== withIt[i] || without[i + 1] !== withIt[i + 1]
            || without[i + 2] !== withIt[i + 2]) differing++;
      }
      return differing;
    });
    check("The zoom inset shows the marker example", insetDiff > 200,
      `${insetDiff} pixels differ inside the inset`);

    await page.evaluate(() => {
      window.__pd.session.state.markerTemplate = null;
      window.__pd.viewport.templateSelected = false;
      window.__pd.viewport.cursorImg = null;
    });
  }

  // ---- 13d. The live cursor readout ---------------------------------------
  // Hovering a printed tick and reading its own number back is how a
  // calibration gets checked without placing a point to find out, so the
  // readout has to follow the pointer and has to agree with the calibration.
  {
    const probe = await page.evaluate(() => {
      const { viewport } = window.__pd;
      const m = viewport.maps();
      const r = viewport.canvas.getBoundingClientRect();
      const at = (ix, iy) => {
        const [cx, cy] = viewport.imageToCanvas(ix, iy);
        return { client: { x: r.x + cx, y: r.y + cy }, data: [m.mapX(ix), m.mapY(iy)] };
      };
      return { a: at(300, 250), b: at(600, 400) };
    });
    const readAt = async (p) => {
      await page.mouse.move(p.client.x, p.client.y);
      return page.textContent("#cursorReadout");
    };
    const first = await readAt(probe.a);
    const second = await readAt(probe.b);
    const agrees = (t, want) => {
      const got = (t.match(/-?\d[\d.eE+-]*/g) || []).map(Number);
      return got.length === 2
        && want.every((v, i) => Math.abs(got[i] - v) <= 1e-3 * Math.max(Math.abs(v), 1e-9));
    };
    check("The footer reports the cursor position in data units",
      agrees(first, probe.a.data), `"${first}" vs (${probe.a.data})`);
    check("...and follows the pointer as it moves",
      second !== first && agrees(second, probe.b.data), `"${second}"`);
  }

  // ---- 14. Save As where there is no save dialog --------------------------
  // Firefox and Safari have no File System Access API, and on a hosted copy
  // there is no launcher to lend them one either, so Save As asks for a name
  // and downloads the file. Step 8 puts Chromium on that branch, and it is
  // worth exercising: it is the path most people's browsers take.
  const [saved] = await Promise.all([
    page.waitForEvent("download", { timeout: 30_000 }),
    (async () => {
      await page.click("#projectMenuBtn");
      await page.click('[data-action="project-saveas"]');
    })(),
  ]);
  const savedText = readFileSync(await saved.path(), "utf8");
  let savedOK = false;
  try {
    const parsed = JSON.parse(savedText);
    savedOK = parsed.format === "plot-digitizer" && !!parsed.image
      && Array.isArray(parsed.points);
  } catch { /* savedOK stays false */ }
  check("Save As without a save dialog asks for a name and downloads the project",
    savedOK && lastPrompt !== null && saved.suggestedFilename().endsWith(".pdig.json"),
    `${saved.suggestedFilename()}, ${savedText.length} bytes`);
  check("Saving clears the unsaved-changes marker",
    (await page.evaluate(() => window.__pd.session.state.dirty)) === false);

  // ---- 14b. four reference points ----------------------------------------
  // Two of known X and two of known Y, on the figure whose axes are known
  // exactly. The maps that come out have to be the maps the two-point
  // calibration gives, since it is the same figure.
  await loadFigure(IMAGE);
  await page.selectOption("#calibPointsSelect", "4");
  await page.click("#calibrateBtn");
  const refs = META.calibration.px;
  for (const p of [refs[0], refs[1], refs[0], refs[1]]) {
    const [cx, cy] = await imgPointToClient(page, p[0], p[1]);
    await page.mouse.click(cx, cy);
    await page.waitForTimeout(250);   // snap_to_gridline round trip
  }
  await page.waitForSelector("#calibDialog[open]", { timeout: 30_000 });
  const four = META.calibration.data;
  await page.fill("#c4x1", String(four[0][0]));
  await page.fill("#c4x2", String(four[1][0]));
  await page.fill("#c4y1", String(four[0][1]));
  await page.fill("#c4y2", String(four[1][1]));
  await page.click("#calibOk");
  await page.waitForFunction(() => !!window.__pd.session.state.calibration, null,
    { timeout: 30_000 });

  const mapped = await page.evaluate(([px, data]) => {
    const s = window.__pd.session.state;
    const maps = window.__pd.viewport.maps();
    return {
      count: s.calibration.px.length,
      // The reference pixels must read back as the values they were given.
      x: [maps.mapX(s.calibration.px[0][0]), maps.mapX(s.calibration.px[1][0])],
      y: [maps.mapY(s.calibration.px[2][1]), maps.mapY(s.calibration.px[3][1])],
      want: [data[0][0], data[1][0], data[0][1], data[1][1]],
    };
  }, [refs, four]);
  const spanX = Math.abs(mapped.want[1] - mapped.want[0]);
  const spanY = Math.abs(mapped.want[3] - mapped.want[2]);
  const calibErr = Math.max(
    Math.abs(mapped.x[0] - mapped.want[0]) / spanX,
    Math.abs(mapped.x[1] - mapped.want[1]) / spanX,
    Math.abs(mapped.y[0] - mapped.want[2]) / spanY,
    Math.abs(mapped.y[1] - mapped.want[3]) / spanY);
  check("Four reference points calibrate both axes",
    mapped.count === 4 && calibErr < 1e-9, `worst error ${calibErr.toExponential(1)}`);

  // ---- 15. no console errors, nothing fetched from outside, still pinging
  check("No uncaught console errors", consoleErrors.length === 0,
    consoleErrors.slice(0, 3).join(" | "));
  check("Nothing is requested from outside the local server",
    externalRequests.length === 0, externalRequests.slice(0, 3).join(" | "));
  // More than the one probe the page makes at startup to find out whether a
  // launcher is listening: what has to keep working is the repeat.
  check("The page keeps telling the launcher it is still open",
    keepAlivePings > 1, `${keepAlivePings} pings`);
} catch (err) {
  check("Test run completed without throwing", false, String(err && err.stack || err));
} finally {
  await browser.close();
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
