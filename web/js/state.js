// Session state + undo stack.
//
// The single source of truth for point positions is `points`, in **data
// units** (not pixels, not display coords). The MATLAB app stores display
// coords instead, log10(data) on a log axis, because a MATLAB `image` object
// cannot warp onto a log-scaled axis. A canvas has no such constraint, so the
// values in the table, in the CSV, and in `points` are always the real data
// values, and the log/linear choice only affects the pixel<->data maps.

const UNDO_LIMIT = 100;

export function defaultState() {
  return {
    // image
    bitmap: null,
    imageDataURL: null,
    imageName: null,
    width: 0,
    height: 0,

    // calibration
    calibration: null, // {px:[[x,y], ...], data:[[x,y], ...], log_x, log_y}
    // How many points a calibration is made of. Two, each of known X and Y, is
    // the ordinary figure; four is two that fix X and two that fix Y, for a
    // figure printing no point whose both coordinates are known.
    calibPoints: 2,
    logX: false,
    logY: false,
    frame: null, // detected axes box [l, r, t, b], visual aid only

    // color
    targetColor: [0, 0, 0],
    colorPicked: false,
    tolerance: 0.25,
    toleranceUserEdited: false,

    // extraction settings
    mode: "line", // "line" | "markers"
    // Whether the Type above was chosen by hand. Until it is, calibrating
    // reads it off the figure (see detect_curve_type); after it, it is the
    // user's and nothing else sets it.
    modeUserEdited: false,
    // "closed" | "monovalued" | "multivalued". Monovalued by default: it is
    // the ordinary case, one y per x, and it is also the safe one to be wrong
    // about, since a loop traced as monovalued is visibly wrong at the tips
    // whereas an ordinary curve traced as a loop looks plausible.
    curveMode: "monovalued",
    // Marker method. "template" (Lewis NCC) is the default because it is the
    // only one that keeps touching or overlapping markers apart.
    method: "template",
    nPoints: 100,
    // Multiplier on the auto-estimated dash gap; only affects a dashed curve.
    dashGapFactor: 3,
    // Where two branches fuse into one stroke (a loop near saturation), put
    // each of them back on its own side of the fused ink instead of leaving
    // both on the shared centerline. A no-op where nothing is fused.
    splitMerged: true,
    // Rejoin the stroke where another curve is drawn over it. On by
    // default: it only acts where it can see ink covering the gap.
    bridgeOccluded: true,
    // Where the exported sequence starts. "auto" keeps each curve mode's own
    // convention, and is what a project that carries no such setting
    // means.
    firstPoint: "auto",
    excludeRegions: [], // [[xmin,xmax,ymin,ymax], ...] in pixels
    // [xmin,xmax,ymin,ymax] around one marker the user pointed at, used as the
    // template-match pattern. Null = let the detector crop its own example.
    markerTemplate: null,

    // results
    points: [], // [[x,y], ...] in data units
    userEdited: false,
    selectedIdx: -1,
    lastInfo: null,

    // labels / project
    xlabel: "X [units]",
    ylabel: "Y [units]",

    // export
    // Digits shown in the table and written to the file; "full" writes every
    // digit a value holds. Only ever a display choice: `points` keeps what was
    // measured, so raising this after an export loses nothing.
    sigFigs: 6,
    exportFormat: "csv", // "csv" | "xlsx"
    colSep: ",",
    decSep: ".",

    projectName: null,
    dirty: false,
  };
}

/** Fields captured by an undo snapshot: everything a user action can change. */
const SNAPSHOT_KEYS = [
  "calibration",
  "calibPoints",
  "logX",
  "logY",
  "targetColor",
  "colorPicked",
  "tolerance",
  "toleranceUserEdited",
  "mode",
  "modeUserEdited",
  "curveMode",
  "method",
  "nPoints",
  "dashGapFactor",
  "splitMerged",
  "bridgeOccluded",
  "firstPoint",
  "excludeRegions",
  "markerTemplate",
  "points",
  "userEdited",
  "selectedIdx",
  "xlabel",
  "ylabel",
];

export class Session {
  constructor(onChange) {
    this.s = defaultState();
    this.undoStack = [];
    this.onChange = onChange || (() => {});
  }

  get state() {
    return this.s;
  }

  /** Deep-copy the undoable slice of state. */
  _snapshot() {
    const snap = {};
    for (const k of SNAPSHOT_KEYS) snap[k] = structuredClone(this.s[k]);
    return snap;
  }

  /** Call BEFORE mutating: the snapshot is the state to come back to. */
  pushUndo() {
    this.undoStack.push(this._snapshot());
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
  }

  /** Discard the newest snapshot: the action it was taken for did not happen. */
  dropUndo() {
    this.undoStack.pop();
  }

  canUndo() {
    return this.undoStack.length > 0;
  }

  undo() {
    const snap = this.undoStack.pop();
    if (!snap) return false;
    Object.assign(this.s, snap);
    this.markDirty();
    this.changed();
    return true;
  }

  clearUndo() {
    this.undoStack = [];
  }

  markDirty() {
    this.s.dirty = true;
  }

  changed() {
    this.onChange(this.s);
  }

  /** Back to a blank session: Project ▸ New keeps nothing, image included. */
  reset() {
    this.s.bitmap?.close();   // decoded pixels; dropping the reference is not enough
    this.s = defaultState();
    this.clearUndo();
    this.changed();
  }

  // ---- point editing -----------------------------------------------------

  movePoint(i, xy) {
    if (i < 0 || i >= this.s.points.length) return;
    this.s.points[i] = xy;
    this.s.userEdited = true;
    this.markDirty();
    this.changed();
  }

  removePoint(i) {
    if (i < 0 || i >= this.s.points.length) return;
    this.s.points.splice(i, 1);
    this.s.selectedIdx = Math.min(i, this.s.points.length - 1);
    this.s.userEdited = true;
    this.markDirty();
    this.changed();
  }

  /**
   * Insert a point into the sequence at the nearest polyline segment, so it
   * joins the curve where it belongs in the ordering rather than at the end.
   *
   * Distances are measured in **pixel** space via `toPx`, because the ordering
   * is a property of the printed curve; measuring in data units would weight
   * the axes by their arbitrary units (H ~ 1e4 vs M ~ 1).
   */
  insertPointNearestSegment(xy, toPx) {
    const pts = this.s.points;
    let at = pts.length;
    if (pts.length < 2) {
      pts.push(xy);
    } else {
      const p = toPx(xy);
      let best = Infinity;
      let bestAt = pts.length;
      const closed = this.s.curveMode === "closed";
      const last = closed ? pts.length : pts.length - 1;
      for (let i = 0; i < last; i++) {
        const a = toPx(pts[i]);
        const b = toPx(pts[(i + 1) % pts.length]);
        const d = pointSegmentDistance(p, a, b);
        if (d < best) {
          best = d;
          bestAt = i + 1;
        }
      }
      pts.splice(bestAt, 0, xy);
      at = bestAt;
    }
    this.s.selectedIdx = at;
    this.s.userEdited = true;
    this.markDirty();
    this.changed();
  }

  /**
   * Renumber point `from` to position `to` (1-based, as shown in the table),
   * shifting the points in between. This is the "#" column edit in the table.
   *
   * Returns whether anything actually moved, so a caller that took an undo
   * snapshot first can drop it again. `to` is clamped to the table, and typing
   * a point's own number (or one past either end of the list) is a normal
   * thing to do while tabbing through the column: without this each of those
   * leaves a snapshot identical to the state it was taken from, and Ctrl+Z then
   * appears to do nothing for as many presses as there have been such edits.
   */
  reorderPoint(from, to) {
    const pts = this.s.points;
    const n = pts.length;
    if (from < 0 || from >= n) return false;
    const dest = Math.max(0, Math.min(n - 1, to));
    if (dest === from) return false;
    const [moved] = pts.splice(from, 1);
    pts.splice(dest, 0, moved);
    this.s.selectedIdx = dest;
    this.s.userEdited = true;
    this.markDirty();
    this.changed();
    return true;
  }

  /**
   * Flip the whole sequence end to end: the last point becomes the first.
   *
   * Extraction fixes the path AND the direction it runs in, and the `firstPoint`
   * setting only chooses where each curve mode's convention cuts that direction.
   * A curve that comes out running the wrong way for the file it has to match
   * has nothing else to fix it with, short of renumbering every point through
   * the "#" column. Only the order changes; no coordinate is touched.
   *
   * The selection follows its own point rather than staying on an index, so the
   * point highlighted on the plot before the flip is still the one highlighted
   * after it.
   */
  reverseOrder() {
    const pts = this.s.points;
    if (pts.length < 2) return false;
    pts.reverse();
    if (this.s.selectedIdx >= 0) {
      this.s.selectedIdx = pts.length - 1 - this.s.selectedIdx;
    }
    this.s.userEdited = true;
    this.markDirty();
    this.changed();
    return true;
  }
}

/** Perpendicular distance from p to segment a-b (all [x,y]). */
function pointSegmentDistance(p, a, b) {
  const vx = b[0] - a[0];
  const vy = b[1] - a[1];
  const wx = p[0] - a[0];
  const wy = p[1] - a[1];
  const len2 = vx * vx + vy * vy;
  const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, (wx * vx + wy * vy) / len2));
  const dx = wx - t * vx;
  const dy = wy - t * vy;
  return Math.hypot(dx, dy);
}
