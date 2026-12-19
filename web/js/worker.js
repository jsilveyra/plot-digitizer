// Pyodide host. Runs in a Web Worker so a multi-second extraction never freezes
// the page: the canvas stays live and the user can pan and zoom while the
// tracer runs.
//
// This is a **module** worker (`new Worker(url, {type:"module"})`). Pyodide 314
// requires one: it refuses to start under a classic worker ("Classic web
// workers are not supported") because its own loader uses ESM. That also avoids
// `importScripts`, whose cross-origin loads some proxies block even when CORS
// headers are correct.
//
// Protocol (both directions carry a monotonic `id` so replies can be matched):
//   in : {id, type:"init"}                        -> {id, type:"ready"} | {id, type:"error"}
//        {id, type:"call", action, payload, buf}  -> {id, type:"result", json}
//   out: {type:"progress", message}               (unsolicited, for the status bar)

import { CONFIG } from "./config.js";

let pyodide = null;
let webapi = null;

function progress(message) {
  self.postMessage({ type: "progress", message });
}

async function init() {
  progress("Loading Python runtime…");
  // Dynamic import so the URL can come from config (a static import specifier
  // has to be a literal). pyodide.mjs is the ESM entry point.
  const { loadPyodide } = await import(/* @vite-ignore */ CONFIG.PYODIDE_BASE + "pyodide.mjs");
  pyodide = await loadPyodide({ indexURL: CONFIG.PYODIDE_BASE });

  progress("Loading numpy…");
  await pyodide.loadPackage("numpy");

  progress("Loading digitizer…");
  const resp = await fetch(CONFIG.PACKAGE_URL);
  if (!resp.ok) {
    throw new Error(
      `The digitizer's Python package is missing (${resp.status} for ` +
        `${CONFIG.PACKAGE_URL}). This copy of the app is incomplete: ` +
        "unpack the whole folder again, keeping web/py/plot_digitizer.zip."
    );
  }
  // unpackArchive extracts into the CWD (/home/pyodide), which is on sys.path
  await pyodide.unpackArchive(await resp.arrayBuffer(), "zip");
  webapi = pyodide.pyimport("plot_digitizer.web_api");
}

self.onmessage = async (ev) => {
  const { id, type } = ev.data;
  try {
    if (type === "init") {
      await init();
      self.postMessage({ id, type: "ready" });
      return;
    }

    if (type === "call") {
      const { action, payload, buf } = ev.data;
      if (!webapi) throw new Error("The Python runtime is not ready yet.");
      // dispatch() returns a JSON string and never throws: it encodes failure
      // as {ok:false,error}, so a bad call cannot wedge the worker.
      //
      // The third argument is omitted entirely when there is no buffer: passing
      // JS `null` hands Python a `JsNull` proxy object rather than `None`, which
      // is truthy on the Python side and blows up in bytes() conversion.
      const payloadJson = JSON.stringify(payload || {});
      const json = buf
        ? webapi.dispatch(action, payloadJson, buf)
        : webapi.dispatch(action, payloadJson);
      self.postMessage({ id, type: "result", json });
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({ id, type: "error", error: String((err && err.message) || err) });
  }
};
