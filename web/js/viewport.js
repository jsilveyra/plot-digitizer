// Canvas viewport: image + overlays, pan/zoom, hit-testing, floating zoom inset.
//
// Coordinate spaces, kept strictly separate:
//   * image px  : 1-based [x=column, y=row], the space `calibration.px` uses.
//                 Everything the Python side sees is in these units.
//   * canvas px : 0-based CSS pixels inside the <canvas>. Only this file and
//                 the pointer handlers ever touch them.
//   * data      : the user's real units. Points are stored in these.

import { calibrationMaps, niceTicks } from "./calib.js";

const PALETTE = {
  // Shared with the MATLAB edition, so the two look like one product.
  accent: "#f15a29",
  mark: "#d91a1a",
  markFace: "#ff9999",
  select: "#1a59d9",
  calib: "#d91a99",
  frame: "#22a06b",
  grid: "rgba(80, 80, 90, 0.55)",
  exclude: "rgba(217, 26, 26, 0.16)",
  excludeEdge: "rgba(217, 26, 26, 0.75)",
  template: "rgba(34, 160, 107, 0.16)",
  templateEdge: "rgba(34, 160, 107, 0.9)",
  insetBg: "rgba(255,255,255,0.97)",
  insetEdge: "#d9d6d0",
  axis: "#8a8681",
  axisText: "#55524e",
  axisTitle: "#262739",
};

const INSET_SIZE = 168;
// Gutter reserved around the image for the calibrated axes (left = Y labels,
// bottom = X labels). Once calibrated the figure sits under real data axes, so
// values can be read straight off the plot.
const AXIS_LEFT = 74;
const AXIS_BOTTOM = 46;
const AXIS_TOP = 12;
const AXIS_RIGHT = 16;
const INSET_ZOOM = 7;
const HIT_RADIUS_PX = 9; // screen-space click tolerance for selecting a point
// Marker-example handles: how big they are drawn and how close a click has to
// be, both in screen pixels so they stay grabbable at any zoom.
const HANDLE_PX = 4;
const HANDLE_HIT_PX = 7;
// Smallest the example may be dragged down to, in image pixels. Below about
// this a template has no shape left to match.
const MIN_TEMPLATE_PX = 5;
// Ticks per axis. The axes and the verification grid share it deliberately, so
// every drawn gridline carries a label you can read against the figure's own.
const TICK_TARGET = 7;

export class Viewport {
  constructor(canvas, session, hooks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.session = session;
    this.hooks = hooks; // {onPick, onCalibClick, onExclude, onCursor, onSelect, ...}

    this.scale = 1;
    this.tx = 0;
    this.ty = 0;

    this.mode = "idle"; // idle | calibrate | pick-color | exclude | marker-template | add-point
    // Set while a worker call is in flight. Panning and zooming stay live (the
    // whole reason the tracer runs in a worker), but editing does not: a point
    // dragged mid-extraction is overwritten by the result the moment it lands,
    // and a reference marker moved mid-extraction leaves the returned points
    // mapped through the calibration that was sent rather than the one now on
    // screen: a silent, plausible-looking offset in the exported data.
    this.locked = false;
    this.cursorImg = null; // last cursor position in image px
    this.dragging = null; // {kind, ...}
    this.pendingCalib = []; // snapped px points collected in calibrate mode
    this.calibSelected = -1; // which calibration marker is being nudged
    // The marker example is selected for editing: its handles are drawn, it
    // can be dragged and resized, and the arrow keys act on it.
    this.templateSelected = false;
    this.showInset = true;
    this.inset = { x: 16, y: 16 }; // canvas-px position of the zoom inset

    this._bindEvents();
    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement);
  }

  // ---- transforms --------------------------------------------------------

  // `tx`/`ty` are the canvas position of the image's top-left CORNER, since that
  // is what drawImage() is handed below. Image pixel `k` therefore covers
  // [tx + (k-1)*scale, tx + k*scale), and its CENTER sits half a pixel in, at
  // tx + (k-0.5)*scale. That half pixel is not cosmetic: an integer image
  // coordinate means the center of that pixel everywhere else in the project
  // (plot_digitizer works in 1-based pixel centers, matching MATLAB's `find`), so
  // dropping it put every clicked calibration point half a pixel off in x and
  // y, and that offset then rode through the calibration into every extracted
  // curve.
  imageToCanvas(x, y) {
    return [(x - 0.5) * this.scale + this.tx, (y - 0.5) * this.scale + this.ty];
  }

  canvasToImage(cx, cy) {
    return [(cx - this.tx) / this.scale + 0.5, (cy - this.ty) / this.scale + 0.5];
  }

  eventToCanvas(ev) {
    const r = this.canvas.getBoundingClientRect();
    return [ev.clientX - r.left, ev.clientY - r.top];
  }

  /**
   * The pixel/data maps for the current calibration, memoized.
   *
   * Rebuilt only when one of the seven numbers it depends on changes. A single
   * repaint asks for these several times and a hit test asks once per pointer
   * move, so recomputing them every call would be pure overhead. The calibration is
   * mutated in place while a reference marker is dragged, which is why the key
   * is its values rather than its identity.
   */
  maps() {
    const c = this.session.state.calibration;
    if (!c) return null;
    const key = [c.px.length, ...c.px.flat(), ...c.data.flat(), !!c.log_x, !!c.log_y];
    const prev = this._mapsKey;
    if (!prev || key.some((v, i) => v !== prev[i])) {
      this._mapsKey = key;
      try {
        this._maps = calibrationMaps(c);
      } catch {
        this._maps = null;
      }
    }
    return this._maps;
  }

  // ---- view management ---------------------------------------------------

  resize() {
    const parent = this.canvas.parentElement;
    const dpr = window.devicePixelRatio || 1;
    const w = parent.clientWidth;
    const h = parent.clientHeight;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.canvas.style.width = w + "px";
    this.canvas.style.height = h + "px";
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.cssWidth = w;
    this.cssHeight = h;
    this.clampInset();
    this.render();
  }

  /** Drawing area left for the image once the axis gutter is taken out. */
  plotBox() {
    const axes = this.hasAxes();
    const l = axes ? AXIS_LEFT : 12;
    const r = axes ? AXIS_RIGHT : 12;
    const t = axes ? AXIS_TOP : 12;
    const b = axes ? AXIS_BOTTOM : 12;
    return { l, t, w: Math.max(1, (this.cssWidth || 0) - l - r),
             h: Math.max(1, (this.cssHeight || 0) - t - b) };
  }

  hasAxes() {
    return !!this.session.state.calibration && !!this.maps();
  }

  fit() {
    const s = this.session.state;
    if (!s.width || !s.height) return;
    const box = this.plotBox();
    this.scale = Math.min(box.w / s.width, box.h / s.height);
    this.tx = box.l + (box.w - s.width * this.scale) / 2;
    this.ty = box.t + (box.h - s.height * this.scale) / 2;
    this.render();
  }

  zoomAt(cx, cy, factor) {
    const [ix, iy] = this.canvasToImage(cx, cy);
    this.scale = Math.max(0.05, Math.min(60, this.scale * factor));
    this.tx = cx - (ix - 0.5) * this.scale;   // inverse of imageToCanvas
    this.ty = cy - (iy - 0.5) * this.scale;
    this.render();
  }

  setMode(mode) {
    this.mode = mode;
    if (mode !== "calibrate") this.pendingCalib = [];
    this.canvas.style.cursor = mode === "idle" ? "default" : "crosshair";
    this.render();
  }

  /**
   * Drop everything this view holds that belongs to the session being left.
   *
   * Called when a project is replaced (New, Open). `calibSelected` is the one
   * that matters: it survives a `session.reset()` because it lives here rather
   * than in the state, and a stale 0 or 1 means the arrow keys silently nudge
   * the *new* project's first reference marker instead of doing nothing.
   */
  reset() {
    this.setMode("idle");
    this.calibSelected = -1;
    this.templateSelected = false;
    this.dragging = null;
    this.cursorImg = null;
    this.scale = 1;
    this.tx = 0;
    this.ty = 0;
    this.render();
  }

  clampInset() {
    const max = 8;
    this.inset.x = Math.max(max, Math.min((this.cssWidth || 0) - INSET_SIZE - max, this.inset.x));
    this.inset.y = Math.max(max, Math.min((this.cssHeight || 0) - INSET_SIZE - max, this.inset.y));
  }

  // ---- hit testing -------------------------------------------------------

  /** Index of the extracted point under a canvas position, or -1. */
  pointAt(cx, cy) {
    const pts = this.session.state.points;
    const m = this.maps();
    if (!m || !pts.length) return -1;
    let best = HIT_RADIUS_PX;
    let bestI = -1;
    for (let i = 0; i < pts.length; i++) {
      const [px, py] = this.imageToCanvas(m.invX(pts[i][0]), m.invY(pts[i][1]));
      const d = Math.hypot(px - cx, py - cy);
      if (d <= best) {
        best = d;
        bestI = i;
      }
    }
    return bestI;
  }

  /** Index of the calibration marker under a canvas position, or -1. */
  calibMarkerAt(cx, cy) {
    const c = this.session.state.calibration;
    if (!c) return -1;
    for (let i = 0; i < c.px.length; i++) {
      const [px, py] = this.imageToCanvas(c.px[i][0], c.px[i][1]);
      if (Math.hypot(px - cx, py - cy) <= HIT_RADIUS_PX + 2) return i;
    }
    return -1;
  }

  /**
   * The eight handles of the marker example, in canvas coordinates.
   *
   * Corners and edge midpoints, named by which edges each one moves, so the
   * drag code can stay geometric rather than carrying a lookup table.
   */
  templateHandles() {
    const r = this.session.state.markerTemplate;
    if (!r) return [];
    const [x0, y0] = this.imageToCanvas(r[0], r[2]);
    const [x1, y1] = this.imageToCanvas(r[1], r[3]);
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    return [
      { x: x0, y: y0, edges: "lt", cursor: "nwse-resize" },
      { x: mx, y: y0, edges: "t", cursor: "ns-resize" },
      { x: x1, y: y0, edges: "rt", cursor: "nesw-resize" },
      { x: x1, y: my, edges: "r", cursor: "ew-resize" },
      { x: x1, y: y1, edges: "rb", cursor: "nwse-resize" },
      { x: mx, y: y1, edges: "b", cursor: "ns-resize" },
      { x: x0, y: y1, edges: "lb", cursor: "nesw-resize" },
      { x: x0, y: my, edges: "l", cursor: "ew-resize" },
    ];
  }

  /** The handle under a canvas position, or null. */
  templateHandleAt(cx, cy) {
    if (!this.templateSelected) return null;
    for (const h of this.templateHandles()) {
      if (Math.abs(h.x - cx) <= HANDLE_HIT_PX && Math.abs(h.y - cy) <= HANDLE_HIT_PX) return h;
    }
    return null;
  }

  /** True when a canvas position is inside the marker example. */
  templateBodyAt(cx, cy) {
    const r = this.session.state.markerTemplate;
    if (!r) return false;
    const [x0, y0] = this.imageToCanvas(r[0], r[2]);
    const [x1, y1] = this.imageToCanvas(r[1], r[3]);
    return cx >= Math.min(x0, x1) && cx <= Math.max(x0, x1)
        && cy >= Math.min(y0, y1) && cy <= Math.max(y0, y1);
  }

  /**
   * Move or resize the marker example, in image pixels.
   *
   * ``edges`` names the sides the caller is dragging (any of "l", "r", "t",
   * "b"); an empty string moves the whole rectangle. The rectangle is kept
   * normalized and never allowed below a usable size, so dragging a side past
   * its opposite one stops rather than turning the box inside out.
   */
  editTemplate(edges, dx, dy) {
    const s = this.session.state;
    if (!s.markerTemplate) return false;
    const r = s.markerTemplate.slice();
    if (!edges) {
      r[0] += dx; r[1] += dx; r[2] += dy; r[3] += dy;
    } else {
      if (edges.includes("l")) r[0] = Math.min(r[0] + dx, r[1] - MIN_TEMPLATE_PX);
      if (edges.includes("r")) r[1] = Math.max(r[1] + dx, r[0] + MIN_TEMPLATE_PX);
      if (edges.includes("t")) r[2] = Math.min(r[2] + dy, r[3] - MIN_TEMPLATE_PX);
      if (edges.includes("b")) r[3] = Math.max(r[3] + dy, r[2] + MIN_TEMPLATE_PX);
    }
    s.markerTemplate = r;
    return true;
  }

  insetHit(cx, cy) {
    return (
      this.showInset &&
      cx >= this.inset.x &&
      cx <= this.inset.x + INSET_SIZE &&
      cy >= this.inset.y &&
      cy <= this.inset.y + INSET_SIZE
    );
  }

  // ---- events ------------------------------------------------------------

  _bindEvents() {
    const cv = this.canvas;

    cv.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const [cx, cy] = this.eventToCanvas(ev);
      this.zoomAt(cx, cy, ev.deltaY < 0 ? 1.15 : 1 / 1.15);
    }, { passive: false });

    cv.addEventListener("pointerdown", (ev) => this._onDown(ev));
    cv.addEventListener("pointermove", (ev) => this._onMove(ev));
    cv.addEventListener("pointerup", (ev) => this._onUp(ev));
    cv.addEventListener("pointerleave", () => {
      this.cursorImg = null;
      this.hooks.onCursor?.(null);
      this.render();
    });
    cv.addEventListener("contextmenu", (ev) => ev.preventDefault());

    // Double-clicking a pink reference marker opens its data coordinates for
    // editing. Dragging/nudging fixes WHERE a reference point sits; this fixes
    // WHAT it means, which is the other half of correcting a calibration.
    cv.addEventListener("dblclick", (ev) => {
      const [cx, cy] = this.eventToCanvas(ev);
      const i = this.calibMarkerAt(cx, cy);
      if (i >= 0) {
        ev.preventDefault();
        this.hooks.onCalibMarkerDblClick?.(i);
      }
    });
  }

  _onDown(ev) {
    this.canvas.setPointerCapture(ev.pointerId);
    const [cx, cy] = this.eventToCanvas(ev);
    const img = this.canvasToImage(cx, cy);

    // Dragging the zoom inset out of the way takes priority over everything:
    // it floats above the plot and would otherwise swallow clicks on whatever
    // it is covering, which is exactly when the user wants to move it.
    if (this.insetHit(cx, cy)) {
      this.dragging = { kind: "inset", ox: cx - this.inset.x, oy: cy - this.inset.y };
      return;
    }

    // Navigation only while the worker is busy: anything that would edit the
    // session becomes a pan instead of being silently discarded later.
    if (this.locked) {
      this.dragging = { kind: "pan", cx, cy, tx: this.tx, ty: this.ty };
      return;
    }

    if (this.mode === "pick-color") {
      this.hooks.onPick?.(img);
      return;
    }

    if (this.mode === "calibrate") {
      this.hooks.onCalibClick?.(img);
      return;
    }

    if (this.mode === "exclude" || this.mode === "marker-template") {
      this.dragging = { kind: this.mode, start: img, current: img };
      return;
    }

    if (this.mode === "add-point") {
      this.hooks.onAddPoint?.(img);
      return;
    }

    // idle: middle button or empty space pans; a point or calib marker drags
    if (ev.button === 1) {
      this.dragging = { kind: "pan", cx, cy, tx: this.tx, ty: this.ty };
      return;
    }

    // The marker example, when it is selected: a handle resizes, the body
    // moves. Ahead of points and reference markers because the handles are
    // small and deliberately grabbable, and the user has just asked for them
    // by selecting the rectangle.
    const handle = this.templateHandleAt(cx, cy);
    if (handle) {
      this.session.pushUndo();
      this.dragging = { kind: "template", edges: handle.edges, last: img, moved: false };
      return;
    }
    if (this.templateBodyAt(cx, cy)) {
      if (!this.templateSelected) {
        this.templateSelected = true;
        this.session.state.selectedIdx = -1;
        this.calibSelected = -1;
        this.hooks.onSelect?.(-1);
        this.render();
        return;
      }
      this.session.pushUndo();
      this.dragging = { kind: "template", edges: "", last: img, moved: false };
      return;
    }

    const ci = this.calibMarkerAt(cx, cy);
    if (ci >= 0) {
      this.calibSelected = ci;
      this.session.state.selectedIdx = -1;
      this.session.pushUndo(); // one snapshot per drag, taken before it starts
      this.dragging = { kind: "calib", index: ci, moved: false };
      this.hooks.onSelect?.(-1);
      this.render();
      return;
    }

    const pi = this.pointAt(cx, cy);
    if (pi >= 0) {
      this.calibSelected = -1;
      this.session.state.selectedIdx = pi;
      this.session.pushUndo(); // one snapshot per drag, taken before it starts
      this.dragging = { kind: "point", index: pi, moved: false };
      this.hooks.onSelect?.(pi);
      this.render();
      return;
    }

    this.templateSelected = false;
    this.dragging = { kind: "pan", cx, cy, tx: this.tx, ty: this.ty };
  }

  _onMove(ev) {
    const [cx, cy] = this.eventToCanvas(ev);
    this.cursorImg = this.canvasToImage(cx, cy);
    this.hooks.onCursor?.(this.cursorImg);

    const d = this.dragging;
    if (!d) {
      // cursor feedback: a draggable point gets the move cursor
      if (this.mode === "idle") {
        const handle = this.locked ? null : this.templateHandleAt(cx, cy);
        const over =
          !this.locked && (this.pointAt(cx, cy) >= 0 || this.calibMarkerAt(cx, cy) >= 0
                           || (this.templateSelected && this.templateBodyAt(cx, cy)));
        this.canvas.style.cursor = this.insetHit(cx, cy) ? "grab"
          : handle ? handle.cursor : over ? "move" : "default";
      }
      // The zoom inset follows the cursor; with it hidden, plain hovering
      // changes nothing on the canvas and needs no repaint at all.
      if (this.showInset) this.render();
      return;
    }

    if (d.kind === "pan") {
      this.tx = d.tx + (cx - d.cx);
      this.ty = d.ty + (cy - d.cy);
    } else if (d.kind === "inset") {
      this.inset.x = cx - d.ox;
      this.inset.y = cy - d.oy;
      this.clampInset();
    } else if (d.kind === "exclude" || d.kind === "marker-template") {
      d.current = this.canvasToImage(cx, cy);
    } else if (d.kind === "template") {
      const [ix, iy] = this.canvasToImage(cx, cy);
      if (this.editTemplate(d.edges, ix - d.last[0], iy - d.last[1])) d.moved = true;
      d.last = [ix, iy];
      this.hooks.onTemplateChanged?.();
    } else if (d.kind === "point") {
      const m = this.maps();
      if (m) {
        const [ix, iy] = this.canvasToImage(cx, cy);
        this.session.state.points[d.index] = [m.mapX(ix), m.mapY(iy)];
        this.session.state.userEdited = true;
        d.moved = true;
        this.hooks.onPointsChanged?.();
      }
    } else if (d.kind === "calib") {
      const [ix, iy] = this.canvasToImage(cx, cy);
      this.session.state.calibration.px[d.index] = [ix, iy];
      d.moved = true;
      this.hooks.onCalibMoved?.();
    }
    this.render();
  }

  _onUp(ev) {
    const d = this.dragging;
    this.dragging = null;
    if (!d) return;

    if (d.kind === "exclude" || d.kind === "marker-template") {
      const r = rectFrom(d.start, d.current);
      // ignore an accidental click-without-drag
      if (r[1] - r[0] > 3 && r[3] - r[2] > 3) {
        if (d.kind === "exclude") this.hooks.onExclude?.(r);
        else this.hooks.onMarkerTemplate?.(r);
      }
    } else if (d.kind === "template") {
      if (d.moved) {
        this.session.markDirty();
        this.hooks.onTemplateCommitted?.();
      } else {
        this.session.dropUndo();
      }
    } else if (d.kind === "point" || d.kind === "calib") {
      if (d.moved) {
        this.session.markDirty();
      } else {
        // A click that selected but did not move must not leave a useless undo
        // entry, or Ctrl+Z appears to do nothing for several presses.
        this.session.dropUndo();
      }
      if (d.kind === "point") this.hooks.onPointsCommitted?.();
      else this.hooks.onCalibCommitted?.();
    }
    this.render();
  }

  /**
   * True when the arrow keys belong to a digitized point.
   *
   * The marker example and a selected calibration marker both take them first
   * (see `nudge`), and neither is part of a sequence, so neither has anything
   * to walk along: all four bare arrows go on moving them. The keyboard handler
   * asks this before claiming a bare arrow for the walk.
   */
  pointsOwnArrows() {
    const s = this.session.state;
    if (this.locked) return false;
    if (this.templateSelected && s.markerTemplate) return false;
    if (this.calibSelected >= 0 && s.calibration) return false;
    return s.points.length > 0;
  }

  /**
   * Arrow-key nudge: 1 px, or 5 px with Shift.
   *
   * For a data point the caller only sends the Ctrl+arrow presses here, because
   * a bare arrow walks the selection along the sequence instead. For the marker
   * example and the calibration markers all four bare arrows still arrive,
   * there being no sequence to walk.
   *
   * With the marker example selected the keys act on it, and ``resize`` (Ctrl
   * held) grows or shrinks it about its own center instead of moving it. About
   * the center because the whole point of adjusting the box is to frame one
   * marker, and a centered marker must stay centered while the box is sized.
   */
  nudge(dx, dy, coarse, resize = false) {
    if (this.locked) return false;
    const step = coarse ? 5 : 1;
    const s = this.session.state;

    if (this.templateSelected && s.markerTemplate) {
      this.session.pushUndo();
      if (resize) {
        this.editTemplate("l", -dx * step, 0);
        this.editTemplate("r", dx * step, 0);
        this.editTemplate("t", 0, -dy * step);
        this.editTemplate("b", 0, dy * step);
      } else {
        this.editTemplate("", dx * step, dy * step);
      }
      this.session.markDirty();
      this.hooks.onTemplateChanged?.();
      this.hooks.onTemplateCommitted?.();
      this.render();
      return true;
    }

    if (this.calibSelected >= 0 && s.calibration) {
      const p = s.calibration.px[this.calibSelected];
      this.session.pushUndo();
      s.calibration.px[this.calibSelected] = [p[0] + dx * step, p[1] + dy * step];
      this.session.markDirty();
      this.hooks.onCalibMoved?.();
      this.hooks.onCalibCommitted?.();
      this.render();
      return true;
    }

    const i = s.selectedIdx;
    const m = this.maps();
    if (i < 0 || !m) return false;
    this.session.pushUndo();
    const px = m.invX(s.points[i][0]) + dx * step;
    const py = m.invY(s.points[i][1]) + dy * step;
    s.points[i] = [m.mapX(px), m.mapY(py)];
    s.userEdited = true;
    this.session.markDirty();
    this.hooks.onPointsChanged?.();
    this.hooks.onPointsCommitted?.();
    this.render();
    return true;
  }

  // ---- rendering ---------------------------------------------------------

  /**
   * Request a repaint, coalesced to one per animation frame.
   *
   * A pointer move can fire many times per frame, and a state change repaints
   * through several call sites at once; painting on each of those redraws the
   * whole figure plus every extracted point for nothing.
   */
  render() {
    if (this._paintQueued) return;
    this._paintQueued = true;
    requestAnimationFrame(() => {
      this._paintQueued = false;
      this.paint();
    });
  }

  paint() {
    const ctx = this.ctx;
    const s = this.session.state;
    ctx.clearRect(0, 0, this.cssWidth || 0, this.cssHeight || 0);
    if (!s.bitmap) return;

    // Everything that lives in image space is clipped to the plot box. Panning
    // or zooming in pushes the figure past the box, and without the clip it
    // spills into the gutter and paints over the axis tick labels.
    const box = this.plotBox();
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.l, box.t, box.w, box.h);
    ctx.clip();

    ctx.imageSmoothingEnabled = this.scale < 3; // show real pixels when zoomed in
    ctx.drawImage(s.bitmap, this.tx, this.ty, s.width * this.scale, s.height * this.scale);

    this._drawExcludes();
    this._drawMarkerTemplate();
    this._drawFrame();
    this._drawGrid();
    this._drawPoints();
    this._drawCalibMarkers();
    this._drawRectDrag();
    ctx.restore();

    // The axes are drawn last and unclipped: their labels belong in the gutter.
    this._drawAxes();
    this._drawInset();
  }

  /**
   * Tick values for both axes, memoized per paint.
   *
   * The calibrated axes and the dashed verification grid deliberately share
   * ticks, and both are drawn on every frame; computing them once means a pan
   * does not re-derive the same two lists twice per frame.
   */
  _ticks() {
    const s = this.session.state;
    const m = this.maps();
    if (!m) return null;
    const dx0 = m.mapX(1);
    const dx1 = m.mapX(s.width);
    const dy0 = m.mapY(1);
    const dy1 = m.mapY(s.height);
    const key = [dx0, dx1, dy0, dy1, s.logX, s.logY];
    const prev = this._ticksKey;
    if (!prev || key.some((v, i) => v !== prev[i])) {
      this._ticksKey = key;
      this._ticksValue = {
        xs: niceTicks(Math.min(dx0, dx1), Math.max(dx0, dx1), s.logX, TICK_TARGET),
        ys: niceTicks(Math.min(dy0, dy1), Math.max(dy0, dy1), s.logY, TICK_TARGET),
      };
    }
    return this._ticksValue;
  }

  /**
   * Image-px -> draw-space mapper, shared by every overlay.
   *
   * With no `origin` that is the main canvas; with one it is the zoom inset's
   * own square, magnified by `zoom` about that image-pixel center.
   */
  _mapper(zoom = 1, origin = null) {
    if (!origin) return (ix, iy) => this.imageToCanvas(ix, iy);
    return (ix, iy) => [(ix - origin[0]) * zoom + INSET_SIZE / 2,
                        (iy - origin[1]) * zoom + INSET_SIZE / 2];
  }

  /**
   * Takes the same optional (target, zoom, origin) as _drawPoints so the zoom
   * inset gets the exclusions too. Placing a rectangle edge against a feature
   * of the figure is a pixel-level judgment, and the inset is where it is
   * actually made.
   */
  _drawExcludes(target = null, zoom = 1, origin = null) {
    const ctx = target || this.ctx;
    const toXY = this._mapper(zoom, origin);
    ctx.save();
    ctx.fillStyle = PALETTE.exclude;
    ctx.strokeStyle = PALETTE.excludeEdge;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    for (const r of this.session.state.excludeRegions) {
      const [x0, y0] = toXY(r[0], r[2]);
      const [x1, y1] = toXY(r[1], r[3]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }
    ctx.restore();
  }

  /**
   * The marker example: one rectangle around a single marker, in its own
   * color so it cannot be read as an exclusion (which means the opposite).
   *
   * Drawn in the zoom inset as well (the (target, zoom, origin) triple again).
   * Sizing this rectangle is exactly the fiddly, magnified job the inset is
   * for, and leaving it out would blank the inset of the one thing being
   * adjusted at the moment of adjusting it. The grab handles stay on the main
   * canvas: they are hit targets in canvas pixels, and the inset is a view, not
   * a second place to grab them.
   */
  _drawMarkerTemplate(target = null, zoom = 1, origin = null) {
    const r = this.session.state.markerTemplate;
    if (!r) return;
    const ctx = target || this.ctx;
    const toXY = this._mapper(zoom, origin);
    ctx.save();
    ctx.fillStyle = PALETTE.template;
    ctx.strokeStyle = PALETTE.templateEdge;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 3]);
    const [x0, y0] = toXY(r[0], r[2]);
    const [x1, y1] = toXY(r[1], r[3]);
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

    // Selected: solid outline plus the eight grab handles, so it reads as an
    // object you can resize rather than a mark left behind by a past drag.
    if (this.templateSelected) {
      ctx.setLineDash([]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      if (!origin) {
        ctx.fillStyle = "#fff";
        for (const h of this.templateHandles()) {
          ctx.fillRect(h.x - HANDLE_PX, h.y - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
          ctx.strokeRect(h.x - HANDLE_PX, h.y - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
        }
      }
    }
    ctx.restore();
  }

  /**
   * The rectangle being dragged out right now, exclusion or marker example.
   *
   * In the inset too: the rectangle is at its most interesting while it is
   * being drawn, and the inset tracks the cursor, so this is the magnified view
   * of the corner currently under the pointer.
   */
  _drawRectDrag(target = null, zoom = 1, origin = null) {
    const d = this.dragging;
    if (!d || (d.kind !== "exclude" && d.kind !== "marker-template")) return;
    const template = d.kind === "marker-template";
    const r = rectFrom(d.start, d.current);
    const ctx = target || this.ctx;
    const toXY = this._mapper(zoom, origin);
    ctx.save();
    ctx.fillStyle = template ? PALETTE.template : PALETTE.exclude;
    ctx.strokeStyle = template ? PALETTE.templateEdge : PALETTE.excludeEdge;
    ctx.setLineDash([4, 3]);
    const [x0, y0] = toXY(r[0], r[2]);
    const [x1, y1] = toXY(r[1], r[3]);
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }

  _drawFrame() {
    const f = this.session.state.frame;
    if (!f) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = PALETTE.frame;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    const [x0, y0] = this.imageToCanvas(f[0], f[2]);
    const [x1, y1] = this.imageToCanvas(f[1], f[3]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }

  /**
   * Calibrated axes with tick labels in the user's own units.
   *
   * Drawn in the gutter around the image rather than over it, so the figure is
   * never obscured. Ticks land on "nice" DATA values (shared with the dashed
   * verification grid), which is also what makes a mis-calibration obvious: the
   * drawn ticks stop lining up with the figure's own printed ones.
   */
  _drawAxes() {
    if (!this.hasAxes()) return;
    const s = this.session.state;
    const m = this.maps();
    const ctx = this.ctx;
    const { xs, ys } = this._ticks();

    const box = this.plotBox();
    const x0 = box.l;
    const x1 = box.l + box.w;
    const y0 = box.t;
    const y1 = box.t + box.h;

    ctx.save();
    ctx.strokeStyle = PALETTE.axis;
    ctx.fillStyle = PALETTE.axisText;
    ctx.lineWidth = 1;
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";

    // spines
    ctx.beginPath();
    ctx.moveTo(x0 + 0.5, y0);
    ctx.lineTo(x0 + 0.5, y1 + 0.5);
    ctx.lineTo(x1, y1 + 0.5);
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of xs) {
      const [cx] = this.imageToCanvas(m.invX(v), 1);
      if (cx < x0 - 0.5 || cx > x1 + 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(cx, y1);
      ctx.lineTo(cx, y1 + 5);
      ctx.stroke();
      ctx.fillText(formatTick(v, s.logX), cx, y1 + 8);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of ys) {
      const [, cy] = this.imageToCanvas(1, m.invY(v));
      if (cy < y0 - 0.5 || cy > y1 + 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(x0 - 5, cy);
      ctx.lineTo(x0, cy);
      ctx.stroke();
      ctx.fillText(formatTick(v, s.logY), x0 - 8, cy);
    }

    // axis titles, from the label fields
    ctx.fillStyle = PALETTE.axisTitle;
    ctx.font = "12px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(s.xlabel, (x0 + x1) / 2, (this.cssHeight || 0) - 4);
    ctx.save();
    ctx.translate(12, (y0 + y1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "top";
    ctx.fillText(s.ylabel, 0, 0);
    ctx.restore();
    ctx.restore();
  }

  /**
   * Dashed verification grid at round data values. If it lines up with the
   * figure's own printed gridlines the calibration is right, which is the whole
   * point of it, so it draws at "nice" data values rather than at even pixel
   * spacings.
   *
   * Takes the same optional (target, zoom, origin) as _drawPoints, so the zoom
   * inset gets the grid too. That is where it earns its keep: checking a
   * gridline against the figure's own printed one is a sub-pixel judgment, and
   * the inset is the only place it can actually be made.
   */
  _drawGrid(target = null, zoom = 1, origin = null) {
    const s = this.session.state;
    const m = this.maps();
    if (!m || !s.calibration) return;

    const ctx = target || this.ctx;
    const toXY = (ix, iy) =>
      origin
        ? [(ix - origin[0]) * zoom + INSET_SIZE / 2,
           (iy - origin[1]) * zoom + INSET_SIZE / 2]
        : this.imageToCanvas(ix, iy);

    // The image's own edges, so the grid stops at the figure.
    const [imgLeft, imgTop] = toXY(1, 1);
    const [imgRight, imgBottom] = toXY(s.width, s.height);
    const { xs, ys } = origin ? this._insetTicks(origin, zoom) : this._ticks();

    ctx.save();
    ctx.strokeStyle = PALETTE.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    for (const v of xs) {
      const [cx] = toXY(m.invX(v), 1);
      ctx.moveTo(cx, imgTop);
      ctx.lineTo(cx, imgBottom);
    }
    for (const v of ys) {
      const [, cy] = toXY(1, m.invY(v));
      ctx.moveTo(imgLeft, cy);
      ctx.lineTo(imgRight, cy);
    }
    ctx.stroke();
    ctx.restore();
  }

  /**
   * Gridline values for the inset's much smaller window.
   *
   * The main grid's step spans a good fraction of the whole figure, so at 7x
   * magnification a window of ~24 image px usually contains none of its lines
   * at all, an empty inset, which is what "no grid in the inset" would still
   * look like after adding one. So the step is SUBDIVIDED by a whole number
   * until a few lines fall inside. Whole numbers matter: every main gridline is
   * then still drawn, because a multiple of `step` is also a multiple of
   * `step/k`. The subdivisions are round data values in their own right (0.1
   * where the main grid runs in 0.5s), so they line up with whatever minor
   * gridlines the figure itself prints.
   */
  _insetTicks(origin, zoom) {
    const s = this.session.state;
    const m = this.maps();
    const base = this._ticks();
    const half = INSET_SIZE / 2 / zoom;
    const sub = (values, mapAt, lo_px, hi_px, isLog) => {
      const a = mapAt(lo_px);
      const b = mapAt(hi_px);
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      // A log axis has no single step to divide, and its decades are already
      // 1-2-5 subdivided by niceTicks; ask it directly for this window.
      if (isLog || values.length < 2) return niceTicks(lo, hi, isLog, 3);
      const step = Math.abs(values[1] - values[0]);
      let sz = step;
      for (const k of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) {
        sz = step / k;
        if ((hi - lo) / sz >= 3) break;
      }
      const out = [];
      for (let v = Math.ceil(lo / sz) * sz; v <= hi + sz * 1e-9; v += sz) {
        out.push(Math.abs(v) < sz * 1e-9 ? 0 : v);
      }
      return out;
    };
    return {
      xs: sub(base.xs, m.mapX, origin[0] - half, origin[0] + half, s.logX),
      ys: sub(base.ys, m.mapY, origin[1] - half, origin[1] + half, s.logY),
    };
  }

  _drawPoints(target = null, zoom = 1, origin = null) {
    const ctx = target || this.ctx;
    const s = this.session.state;
    const m = this.maps();
    if (!m || !s.points.length) return;

    const toXY = (p) => {
      const [ix, iy] = [m.invX(p[0]), m.invY(p[1])];
      if (!origin) return this.imageToCanvas(ix, iy);
      return [(ix - origin[0]) * zoom + INSET_SIZE / 2,
              (iy - origin[1]) * zoom + INSET_SIZE / 2];
    };

    ctx.save();
    // connecting polyline
    ctx.strokeStyle = PALETTE.mark;
    ctx.lineWidth = origin ? 1.2 : 1;
    ctx.beginPath();
    s.points.forEach((p, i) => {
      const [x, y] = toXY(p);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (s.curveMode === "closed" && s.points.length > 2) ctx.closePath();
    ctx.stroke();

    const r = origin ? 3.5 : 3;
    for (let i = 0; i < s.points.length; i++) {
      const [x, y] = toXY(s.points[i]);
      const sel = i === s.selectedIdx;
      ctx.beginPath();
      ctx.arc(x, y, sel ? r + 1.5 : r, 0, Math.PI * 2);
      ctx.fillStyle = sel ? PALETTE.select : PALETTE.markFace;
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = sel ? PALETTE.select : PALETTE.mark;
      ctx.stroke();
    }
    ctx.restore();
  }

  /**
   * The pink reference crosses.
   *
   * Takes the same optional (target, zoom, origin) as _drawPoints so the zoom
   * inset can draw them too. Nudging a marker a pixel at a time is exactly
   * when the magnified view is needed, so leaving them out of the inset made it
   * useless for the task it exists for.
   */
  _drawCalibMarkers(target = null, zoom = 1, origin = null) {
    const c = this.session.state.calibration;
    const ctx = target || this.ctx;

    const toXY = (px, py) => {
      if (!origin) return this.imageToCanvas(px, py);
      return [(px - origin[0]) * zoom + INSET_SIZE / 2,
              (py - origin[1]) * zoom + INSET_SIZE / 2];
    };

    ctx.save();
    ctx.lineWidth = 2;
    if (c) {
      ctx.strokeStyle = PALETTE.calib;
      // Four reference points come in pairs, one pair per axis, and which
      // marker belongs to which is not visible in a cross. Two points carry
      // both axes each, so there is nothing to tell apart.
      const named = c.px.length === 4;
      for (let i = 0; i < c.px.length; i++) {
        const [x, y] = toXY(c.px[i][0], c.px[i][1]);
        const r = i === this.calibSelected ? 11 : 8;
        ctx.beginPath();
        ctx.moveTo(x - r, y);
        ctx.lineTo(x + r, y);
        ctx.moveTo(x, y - r);
        ctx.lineTo(x, y + r);
        ctx.stroke();
        if (i === this.calibSelected) {
          ctx.beginPath();
          ctx.arc(x, y, r + 3, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (named) {
          ctx.save();
          ctx.fillStyle = PALETTE.calib;
          ctx.font = "bold 11px system-ui, sans-serif";
          ctx.textAlign = "left";
          ctx.textBaseline = "bottom";
          ctx.fillText(`${i < 2 ? "X" : "Y"}${(i % 2) + 1}`, x + r + 2, y - 2);
          ctx.restore();
        }
      }
    }
    // points collected but not yet confirmed
    ctx.strokeStyle = PALETTE.accent;
    for (const p of this.pendingCalib) {
      const [x, y] = toXY(p[0], p[1]);
      ctx.beginPath();
      ctx.moveTo(x - 8, y);
      ctx.lineTo(x + 8, y);
      ctx.moveTo(x, y - 8);
      ctx.lineTo(x, y + 8);
      ctx.stroke();
    }
    ctx.restore();
  }

  /**
   * Magnified view around the cursor (or the selected point), drawn over the
   * plot and draggable by its background. Precise placement of a point is
   * impossible at fit-to-window zoom without it.
   */
  _drawInset() {
    if (!this.showInset) return;
    const s = this.session.state;
    if (!s.bitmap) return;

    let center = this.cursorImg;
    if (!center && s.selectedIdx >= 0) {
      const m = this.maps();
      if (m) {
        const p = s.points[s.selectedIdx];
        center = [m.invX(p[0]), m.invY(p[1])];
      }
    }
    if (!center) return;

    const ctx = this.ctx;
    const { x, y } = this.inset;
    const half = INSET_SIZE / 2 / INSET_ZOOM;

    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, INSET_SIZE, INSET_SIZE);
    ctx.fillStyle = PALETTE.insetBg;
    ctx.fill();
    ctx.clip();

    ctx.imageSmoothingEnabled = false;
    // drawImage's source rectangle is in 0-based corner coordinates, where the
    // center of 1-based pixel k lies at k - 0.5. Using k - 1 slid the crop half
    // a pixel against the overlays drawn on top of it, which at INSET_ZOOM = 7
    // is a visible 3.5 canvas px, exactly where a half-pixel judgment is
    // being made.
    ctx.drawImage(
      s.bitmap,
      center[0] - 0.5 - half, center[1] - 0.5 - half, half * 2, half * 2,
      x, y, INSET_SIZE, INSET_SIZE
    );

    // overlay the regions, the grid and the points in inset coordinates
    ctx.translate(x, y);
    // `center` is in 1-based image pixels, which is the convention every
    // overlay helper expects (see _mapper).
    this._drawExcludes(ctx, INSET_ZOOM, center);
    this._drawMarkerTemplate(ctx, INSET_ZOOM, center);
    this._drawGrid(ctx, INSET_ZOOM, center);
    this._drawPoints(ctx, INSET_ZOOM, center);
    this._drawCalibMarkers(ctx, INSET_ZOOM, center);
    this._drawRectDrag(ctx, INSET_ZOOM, center);
    ctx.restore();

    // crosshair + border
    ctx.save();
    ctx.strokeStyle = PALETTE.insetEdge;
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, INSET_SIZE - 1, INSET_SIZE - 1);
    ctx.strokeStyle = "rgba(0,0,0,0.35)";
    ctx.beginPath();
    ctx.moveTo(x + INSET_SIZE / 2, y + INSET_SIZE / 2 - 8);
    ctx.lineTo(x + INSET_SIZE / 2, y + INSET_SIZE / 2 + 8);
    ctx.moveTo(x + INSET_SIZE / 2 - 8, y + INSET_SIZE / 2);
    ctx.lineTo(x + INSET_SIZE / 2 + 8, y + INSET_SIZE / 2);
    ctx.stroke();
    ctx.restore();
  }
}

/** Compact tick label: plain when readable, exponent form when not. */
export function formatTick(v, isLog) {
  if (!Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (isLog) {
    const e = Math.log10(a);
    if (Math.abs(e - Math.round(e)) < 1e-9) return `1e${Math.round(e)}`;
  }
  if (a >= 1e5 || a < 1e-3) return v.toExponential(1).replace("e+", "e");
  return String(parseFloat(v.toPrecision(4)));
}

/** Two image-px corners -> [xmin, xmax, ymin, ymax]. */
export function rectFrom(a, b) {
  return [
    Math.min(a[0], b[0]),
    Math.max(a[0], b[0]),
    Math.min(a[1], b[1]),
    Math.max(a[1], b[1]),
  ];
}
