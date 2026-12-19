// Promise-based RPC to the Pyodide worker.

export class Bridge {
  constructor(onProgress) {
    // Must be a module worker: Pyodide 314 refuses to start in a classic one.
    this.worker = new Worker("./js/worker.js", { type: "module" });
    this.pending = new Map();
    this.nextId = 1;
    this.onProgress = onProgress || (() => {});
    this.ready = null;
    this.booted = false;
    // Set once the worker has died. Without it, a call made afterwards posts
    // into nothing and its promise never settles, which leaves the UI stuck on
    // "Extracting..." with every button disabled and no way back but a reload.
    this.fatal = null;

    this.worker.onmessage = (ev) => {
      const { id, type } = ev.data;
      if (type === "progress") {
        this.onProgress(ev.data.message);
        return;
      }
      const slot = this.pending.get(id);
      if (!slot) return;
      this.pending.delete(id);
      if (type === "error") slot.reject(new Error(ev.data.error));
      else if (type === "ready") slot.resolve(true);
      else slot.resolve(JSON.parse(ev.data.json));
    };

    this.worker.onerror = (ev) => {
      this.fatal = new Error(
        (ev.message || "The Python runtime stopped unexpectedly") +
          ". Reload the page to restart it."
      );
      for (const slot of this.pending.values()) slot.reject(this.fatal);
      this.pending.clear();
    };
  }

  _send(msg, transfer) {
    if (this.fatal) return Promise.reject(this.fatal);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer || []);
    });
  }

  init() {
    if (this.fatal) return Promise.reject(this.fatal);
    if (!this.ready) {
      this.ready = this._send({ type: "init" }).then((v) => {
        this.booted = true;
        return v;
      });
    }
    return this.ready;
  }

  /** True once Python is up, so callers can say whether they are waiting on it. */
  isReady() {
    return !!this.booted;
  }

  /**
   * Call a plot_digitizer.web_api handler.
   * Rejects on a Python-side error so callers can just try/catch.
   */
  async call(action, payload = {}, buf = null) {
    await this.init();
    // The buffer is transferred, not copied: a figure can be several MB and
    // this runs on every image load.
    const transfer = buf ? [buf.buffer] : [];
    const res = await this._send({ type: "call", action, payload, buf }, transfer);
    if (!res.ok) throw new Error(res.error);
    return res.result;
  }
}
