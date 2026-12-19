// JS mirror of plot_digitizer/calibration.py (itself a port of
// digitizer_calibration_maps.m).
//
// Duplicated in JS on purpose: dragging a point, moving the cursor, and drawing
// the verification grid all convert pixel<->data continuously, and a worker
// round trip per mouse-move would make those interactions laggy. The formulas
// are four lines; tests/test_calib_js_parity.py pins this file's numbers
// against the Python implementation so the two cannot drift.
//
// Convention: pixel coordinates are 1-based [x=column, y=row], matching MATLAB.

const EPS = Number.EPSILON;

/**
 * Pixel<->data maps for a calibration of two reference points or four.
 *
 * Two points each carry a known X and Y. Four points come in pairs: the first
 * two fix X (their pixel column and X value are read, their Y ignored) and the
 * last two fix Y, which is what a figure printing no point of two known
 * coordinates needs.
 */
export function calibrationMaps(calibration) {
  const px = calibration.px;
  const dat = calibration.data;
  const logX = !!calibration.log_x;
  const logY = !!calibration.log_y;

  if (!Array.isArray(px) || !Array.isArray(dat) || px.length !== dat.length ||
      (px.length !== 2 && px.length !== 4)) {
    throw new Error("A calibration needs either two reference points or four.");
  }

  let ax, bx, ay, by;
  if (px.length === 4) {
    [ax, bx] = axisFit(
      [px[0][0], px[1][0]], [dat[0][0], dat[1][0]], logX, "X",
      "The two X reference points must differ in horizontal pixel position.",
      "The two X reference points must have different X values."
    );
    [ay, by] = axisFit(
      [px[2][1], px[3][1]], [dat[2][1], dat[3][1]], logY, "Y",
      "The two Y reference points must differ in vertical pixel position.",
      "The two Y reference points must have different Y values."
    );
  } else {
    if (
      Math.abs(px[1][0] - px[0][0]) < EPS ||
      Math.abs(px[1][1] - px[0][1]) < EPS
    ) {
      throw new Error(
        "The two calibration points must differ in both horizontal and vertical pixel position."
      );
    }

    const dx = logValues([dat[0][0], dat[1][0]], logX, "X");
    const dy = logValues([dat[0][1], dat[1][1]], logY, "Y");
    if (Math.abs(dx[1] - dx[0]) < EPS || Math.abs(dy[1] - dy[0]) < EPS) {
      throw new Error(
        "The two calibration points must have different X values and different Y values."
      );
    }

    ax = (dx[1] - dx[0]) / (px[1][0] - px[0][0]);
    bx = dx[0] - ax * px[0][0];
    ay = (dy[1] - dy[0]) / (px[1][1] - px[0][1]);
    by = dy[0] - ay * px[0][1];
  }

  return {
    mapX: logX ? (p) => 10 ** (ax * p + bx) : (p) => ax * p + bx,
    mapY: logY ? (p) => 10 ** (ay * p + by) : (p) => ay * p + by,
    invX: logX ? (v) => (Math.log10(v) - bx) / ax : (v) => (v - bx) / ax,
    invY: logY ? (v) => (Math.log10(v) - by) / ay : (v) => (v - by) / ay,
  };
}

/** One axis's reference values, in the space its map is linear in. */
function logValues(values, useLog, axis) {
  if (!useLog) return values;
  if (values.some((v) => v <= 0)) {
    throw new Error(`Log-scale ${axis} requires both ${axis} reference values to be positive.`);
  }
  return values.map(Math.log10);
}

/**
 * Slope and intercept of one axis from its own pair of reference points.
 *
 * Each shape of calibration has its own wording: a two-point one fails as a
 * pair, since neither point alone fixes an axis, while a four-point one fails
 * on the axis whose pair is degenerate.
 */
function axisFit(pixels, values, useLog, axis, pixelComplaint, valueComplaint) {
  if (Math.abs(pixels[1] - pixels[0]) < EPS) throw new Error(pixelComplaint);
  const v = logValues(values, useLog, axis);
  if (Math.abs(v[1] - v[0]) < EPS) throw new Error(valueComplaint);
  const a = (v[1] - v[0]) / (pixels[1] - pixels[0]);
  return [a, v[0] - a * pixels[0]];
}

/**
 * "Nice" gridline values spanning [lo, hi], for the dashed verification grid.
 * On a log axis the ticks are decades (with 1-2-5 subdivisions when the span is
 * short), so the grid lands on the values a figure actually prints.
 */
export function niceTicks(lo, hi, isLog, target = 8) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo === hi) return [];
  if (hi < lo) [lo, hi] = [hi, lo];

  if (isLog) {
    if (lo <= 0) return [];
    const e0 = Math.floor(Math.log10(lo));
    const e1 = Math.ceil(Math.log10(hi));
    const mantissas = e1 - e0 <= 2 ? [1, 2, 5] : [1];
    const out = [];
    for (let e = e0; e <= e1; e++) {
      for (const m of mantissas) {
        const v = m * 10 ** e;
        if (v >= lo && v <= hi) out.push(v);
      }
    }
    return out;
  }

  const raw = (hi - lo) / Math.max(2, target);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return out;
}
