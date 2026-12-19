"""Serve web/ on http://localhost:8000, rebuilding the Python bundle first.

If that port is taken, the next free one is used; pass a port to insist on one.

This is the cross-platform launcher, and the one to use on macOS and Linux;
on Windows, double-clicking PlotDigitizer.exe does the same thing without
needing Python at all.

It stops by itself once the browser tab is closed, so nothing is left running
behind you. Ctrl+C still works, and ``--managed`` turns the self-stopping off
for a harness that owns the server's lifetime.

It also lends the page a file dialog, so Save writes back to the project's own
file in a browser that cannot (Firefox, Safari). ``--no-dialogs``, and
``--managed``, leave the page to download its files instead.

A plain file:// open will NOT work: the app uses ES modules and a Web Worker,
both of which browsers refuse to load from the filesystem. Any static server is
fine; this one just saves a step.

    python tools/serve.py [port] [--managed] [--no-dialogs]
"""

import base64
import http.server
import json
import pathlib
import os
import secrets
import socketserver
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# The same three rules tools/serve.ps1 applies, and for the same reasons; its
# "lifetime" section is where they are argued.
BYE_GRACE_S = 8
FIRST_CONTACT_S = 120
IDLE_S = 15 * 60


class Life:
    """When the server may stop, decided from what the page has told it.

    The page pings ``/__alive`` while it is open and beacons ``/__bye`` as it
    goes away. A reload beacons too, so a goodbye only takes effect once nothing
    has asked for anything for a few seconds afterwards.
    """

    def __init__(self, clock=time.monotonic):
        # The clock is an argument so the rules can be tested against one that
        # jumps: the real timeouts are minutes long, and a test that waited them
        # out would be the slowest thing in the suite by a wide margin.
        self.clock = clock
        self.started = clock()
        self.last_seen = self.started
        self.requests = 0
        self.bye_at = None
        self.lock = threading.Lock()

    def saw_request(self):
        with self.lock:
            self.last_seen = self.clock()
            self.requests += 1
            self.bye_at = None

    def saw_goodbye(self):
        with self.lock:
            self.bye_at = self.clock()

    def expired(self):
        with self.lock:
            now = self.clock()
            if self.requests == 0:
                return now - self.started >= FIRST_CONTACT_S
            if self.bye_at is not None:
                return now - self.bye_at >= BYE_GRACE_S
            return now - self.last_seen >= IDLE_S


LIFE = Life()


# --------------------------------------------------------------- saving to disk
#
# Firefox and Safari have no File System Access API, so a page running in them
# cannot write back to the file it opened: every save is a fresh download. When
# the app is served by this launcher the server can stand in for that API. It
# opens the desktop's own file dialog and writes the bytes the page sends to the
# path chosen there.
#
# The page never names a path. It asks for a dialog, gets a token back, and
# writes through the token, so the only files it can reach are the ones somebody
# chose in a dialog on this machine during this run.

class Targets:
    """Paths a file dialog has handed out, by token."""

    def __init__(self):
        self.paths = {}
        self.lock = threading.Lock()

    def issue(self, path):
        token = secrets.token_urlsafe(18)
        with self.lock:
            self.paths[token] = str(path)
        return token

    def resolve(self, token):
        with self.lock:
            return self.paths.get(str(token))


TARGETS = Targets()

# Set in main(): false when something else owns this server, since there is
# nobody at the desktop to answer a dialog and a modal window would hang the
# harness driving the browser.
DIALOGS_ALLOWED = False

# Whether Tk can actually open a window here, once anything has needed to know.
# Asked on the first request rather than at startup, so a Tk that is missing or
# slow to answer delays a question nobody has asked yet instead of the browser.
_DIALOGS_WORK = None

# What each kind of file is called in a dialog, and the extension it defaults to.
FILE_KINDS = {
    "project": ([["Plot Digitizer project", "*.pdig.json *.json *.pdig"],
                 ["All files", "*.*"]], ".pdig.json"),
    "csv": ([["Delimited text", "*.csv *.txt"], ["All files", "*.*"]], ".csv"),
    "xlsx": ([["Excel workbook", "*.xlsx"], ["All files", "*.*"]], ".xlsx"),
}

# The dialog runs in a child process: Tk wants the main thread, and this server
# answers requests on several.
_DIALOG_SCRIPT = r"""
import json
import sys
import tkinter as tk
from tkinter import filedialog

req = json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
kinds = [tuple(k) for k in req.get("filetypes") or []]
if req.get("mode") == "probe":
    path = ""
elif req.get("mode") == "open":
    path = filedialog.askopenfilename(
        title=req.get("title") or "Open", filetypes=kinds,
        initialdir=req.get("directory") or None)
else:
    path = filedialog.asksaveasfilename(
        title=req.get("title") or "Save", filetypes=kinds,
        initialfile=req.get("suggested") or None,
        initialdir=req.get("directory") or None,
        defaultextension=req.get("extension") or "")
root.destroy()
sys.stdout.write(json.dumps({"path": path or ""}))
"""

# Where the last dialog ended up, so the next one opens there.
_LAST_DIR = None


def run_dialog(request, timeout=900):
    """Show one native file dialog and return the chosen path, or ``""``."""
    proc = subprocess.run(
        [sys.executable, "-c", _DIALOG_SCRIPT, json.dumps(request)],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        lines = (proc.stderr or "").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "the file dialog could not be opened")
    return json.loads(proc.stdout or "{}").get("path", "")


def dialogs_available():
    """Whether this server can put a file dialog on screen. Settled once."""
    global _DIALOGS_WORK
    if not DIALOGS_ALLOWED:
        return False
    if _DIALOGS_WORK is None:
        try:
            run_dialog({"mode": "probe"}, timeout=20)
            _DIALOGS_WORK = True
        except Exception:
            _DIALOGS_WORK = False
    return _DIALOGS_WORK


def pick_path(mode, kind, suggested=""):
    """Ask for a path through a file dialog. Empty when the dialog was canceled."""
    global _LAST_DIR
    filetypes, extension = FILE_KINDS.get(kind, FILE_KINDS["project"])
    title = ("Open a Plot Digitizer project" if mode == "open"
             else "Save as" if kind == "project" else "Export points")
    path = run_dialog({
        "mode": mode, "title": title, "filetypes": filetypes,
        "suggested": suggested, "extension": extension, "directory": _LAST_DIR,
    })
    if path:
        _LAST_DIR = os.path.dirname(path)
    return path


def write_file(path, data):
    """Write bytes to ``path``, leaving the old file intact if this fails.

    A project is often the only copy of an afternoon's work, so the bytes go to
    a neighboring file first and replace the target once they are all on disk.
    """
    part = str(path) + ".part"
    with open(part, "wb") as fh:
        fh.write(data)
    os.replace(part, path)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def end_headers(self):
        # Never let a stale worker or module survive an edit.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _lifetime_endpoint(self):
        """Answer the page's ping or goodbye. True when it was one of them."""
        if self.path == "/__bye":
            LIFE.saw_goodbye()
        else:
            LIFE.saw_request()
            if self.path != "/__alive":
                return False
        self.send_response(204)
        self.end_headers()
        return True

    def _reply_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _file_endpoint(self):
        """Answer /__pick or /__write. True when the path was one of them."""
        if self.path not in ("/__pick", "/__write"):
            return False
        LIFE.saw_request()
        if not dialogs_available():
            self._reply_json({"error": "This server cannot open file dialogs."}, 503)
            return True
        try:
            body = self._body()
            if self.path == "/__pick":
                mode = "open" if body.get("mode") == "open" else "save"
                path = pick_path(mode, str(body.get("kind") or "project"),
                                 str(body.get("suggested") or ""))
                if not path:
                    self._reply_json({"canceled": True})
                    return True
                answer = {"token": TARGETS.issue(path), "path": path,
                          "name": os.path.basename(path)}
                if mode == "open":
                    with open(path, "rb") as fh:
                        answer["data"] = base64.b64encode(fh.read()).decode("ascii")
                self._reply_json(answer)
                return True

            path = TARGETS.resolve(body.get("token"))
            if path is None:
                # Every writable path comes from a dialog, so a token that is
                # not one names a file nobody chose.
                self._reply_json({"error": "That file was not chosen in a dialog."}, 403)
                return True
            write_file(path, base64.b64decode(body.get("data") or ""))
            self._reply_json({"ok": True, "path": path, "name": os.path.basename(path)})
        except Exception as exc:
            self._reply_json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        return True

    def do_GET(self):
        if self.path == "/__local":
            LIFE.saw_request()
            self._reply_json({"dialogs": dialogs_available()})
            return
        if not self._lifetime_endpoint():
            super().do_GET()

    def do_HEAD(self):
        if not self._lifetime_endpoint():
            super().do_HEAD()

    def do_POST(self):
        # sendBeacon posts the page's goodbye, and Save and Open post here too.
        if self._file_endpoint():
            return
        if not self._lifetime_endpoint():
            self.send_error(405)

    def log_message(self, fmt, *args):
        if "GET" in fmt % args and " 200" not in fmt % args:
            super().log_message(fmt, *args)


class Server(socketserver.ThreadingTCPServer):
    # Threaded on purpose: the page and its Web Worker fetch concurrently (the
    # worker pulls Pyodide and the package zip while the page is still loading
    # its modules), and a single-threaded server serializes those into a stall.
    allow_reuse_address = True
    daemon_threads = True


def rebuild_payload():
    """Rebuild web/py/plot_digitizer.zip, if there are sources to build it from.

    A distributed copy carries the prebuilt zip and no ``plot_digitizer/`` folder,
    so there is nothing to rebuild and nothing to import. Making that the quiet
    case is what lets this same script serve a handed-over folder on macOS or
    Linux, where the .cmd launcher does not apply.
    """
    if not (ROOT / "plot_digitizer").is_dir():
        return
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from build_web import build
    build()


def open_server(first_port, tries):
    """Bind the first free port at or after ``first_port``.

    A busy default port is ordinary, another copy of this app or anything else
    that likes 8000, and it is not worth the traceback and the stopped
    launcher that is all the recipient of a bundle would otherwise get.
    tools/serve.ps1 scans the same way on Windows.

    A port given on the command line is taken literally instead (``tries=1``):
    whoever asked for one is pointing something else at it, and quietly moving
    would send them to a dead address.
    """
    for port in range(first_port, first_port + tries):
        try:
            return Server(("127.0.0.1", port), Handler), port
        except OSError:
            continue
    if tries == 1:
        sys.exit(f"Port {first_port} is already in use.")
    sys.exit(f"No free port in {first_port}..{first_port + tries - 1}.")


def watch(httpd):
    """Stop the server once the page it was opened for has gone."""
    while not LIFE.expired():
        time.sleep(0.25)
    httpd.shutdown()


def main():
    global DIALOGS_ALLOWED

    managed = "--managed" in sys.argv
    positional = [a for a in sys.argv[1:] if not a.startswith("-")]

    # Save and Open offer a desktop file dialog to a browser that has no save
    # dialog of its own. Not under --managed, and not when Tk cannot open a
    # window here, which is settled on the first question rather than now. The
    # page asks before it needs one, and keeps to downloads if the answer is no.
    DIALOGS_ALLOWED = not managed and "--no-dialogs" not in sys.argv

    rebuild_payload()
    if not (WEB / "py" / "plot_digitizer.zip").is_file():
        sys.exit("web/py/plot_digitizer.zip is missing; this copy of the app is incomplete.")
    # Loopback only, matching tools/serve.ps1: this serves someone's unpublished
    # figure on their own machine and has no business being reachable from the
    # rest of the network. The address is handed out as 127.0.0.1 rather than
    # "localhost" so a browser cannot resolve it to ::1 first, miss the IPv4
    # listener, and look like a dead server.
    httpd, port = open_server(int(positional[0]) if positional else 8000,
                              1 if positional else 40)
    with httpd:
        url = f"http://127.0.0.1:{port}/"
        stops = "Ctrl+C to stop" if managed else "closes with the tab; Ctrl+C to stop"
        print(f"Serving {WEB} at {url}  ({stops})", flush=True)
        # PD_NO_OPEN keeps the automated browser test from spawning a real one.
        if not os.environ.get("PD_NO_OPEN"):
            webbrowser.open(url)
        if not managed:
            threading.Thread(target=watch, args=(httpd,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
