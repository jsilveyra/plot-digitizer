"""Saving to a real file through the launcher.

Firefox and Safari have no File System Access API, so a page running in them
cannot write back to the file it opened. When the app is served by its own
launcher the server stands in for that API: it opens the desktop's file dialog
and writes what the page sends to the path chosen there.

That is a web page writing to the disk, so what is tested here is mostly what it
CANNOT do. The page never names a path: it asks for a dialog, gets a token, and
writes through the token, and a token nobody issued names no file. The dialogs
themselves are stubbed, since a real one would wait for a person.

``tests/test_serve_lifetime.py`` covers the rest of the same server.
"""

import base64
import http.client
import importlib.util
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _serve_module():
    """Import tools/serve.py under its own name, without installing anything."""
    spec = importlib.util.spec_from_file_location("pdig_serve_save", ROOT / "tools" / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _serve_module()


# ---- the pieces, on their own --------------------------------------------

def test_a_token_only_names_a_path_the_dialog_handed_out(tmp_path):
    targets = serve.Targets()
    token = targets.issue(tmp_path / "chosen.pdig.json")
    assert targets.resolve(token) == str(tmp_path / "chosen.pdig.json")
    assert targets.resolve("made-up") is None
    assert targets.resolve(None) is None


def test_two_paths_get_two_tokens(tmp_path):
    targets = serve.Targets()
    first = targets.issue(tmp_path / "a.json")
    second = targets.issue(tmp_path / "b.json")
    assert first != second
    assert targets.resolve(first) != targets.resolve(second)


def test_a_write_replaces_the_file_and_leaves_nothing_beside_it(tmp_path):
    path = tmp_path / "project.pdig.json"
    path.write_text("the old project", encoding="utf-8")
    serve.write_file(path, b"the new project")
    assert path.read_bytes() == b"the new project"
    assert [p.name for p in tmp_path.iterdir()] == ["project.pdig.json"]


# ---- and wired to the server ---------------------------------------------

@pytest.fixture
def server(monkeypatch, tmp_path):
    """A live server with the file dialogs stubbed out.

    Yields ``(port, chosen)``, where ``chosen`` is the path the stub returns:
    the test moves it to say what somebody picked in the dialog.
    """
    chosen = {"path": str(tmp_path / "picked.pdig.json")}
    monkeypatch.setattr(serve, "DIALOGS_ALLOWED", True)
    monkeypatch.setattr(serve, "_DIALOGS_WORK", True)
    monkeypatch.setattr(serve, "TARGETS", serve.Targets())
    monkeypatch.setattr(serve, "pick_path",
                        lambda mode, kind, suggested="": chosen["path"])

    httpd = serve.Server(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd.server_address[1], chosen
    finally:
        httpd.shutdown()
        httpd.server_close()


def _call(port, path, payload=None, method="POST"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = None if payload is None else json.dumps(payload)
        headers = {"Content-Type": "application/json"} if body else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        conn.close()


def test_the_page_is_told_a_dialog_is_on_offer(server):
    port, _ = server
    status, answer = _call(port, "/__local", method="GET")
    assert status == 200 and answer == {"dialogs": True}


def test_saving_writes_where_the_dialog_said(server, tmp_path):
    port, chosen = server
    status, picked = _call(port, "/__pick", {"mode": "save", "kind": "project",
                                             "suggested": "figure.pdig.json"})
    assert status == 200
    assert picked["name"] == "picked.pdig.json"

    status, wrote = _call(port, "/__write", {
        "token": picked["token"],
        "data": base64.b64encode(b'{"format":"maganalyst-plot-digitizer"}').decode(),
    })
    assert status == 200 and wrote["ok"] is True
    assert (tmp_path / "picked.pdig.json").read_bytes() == \
        b'{"format":"maganalyst-plot-digitizer"}'


def test_saving_again_overwrites_the_same_file(server, tmp_path):
    """This is the whole point: Save, twice, and one file on disk."""
    port, _ = server
    _, picked = _call(port, "/__pick", {"mode": "save", "kind": "project"})
    for text in (b"first", b"second"):
        _call(port, "/__write", {"token": picked["token"],
                                 "data": base64.b64encode(text).decode()})
    assert (tmp_path / "picked.pdig.json").read_bytes() == b"second"
    assert len(list(tmp_path.iterdir())) == 1


def test_opening_hands_back_the_file_it_was_pointed_at(server, tmp_path):
    port, chosen = server
    source = tmp_path / "saved.pdig.json"
    source.write_bytes(b"a whole project")
    chosen["path"] = str(source)

    status, opened = _call(port, "/__pick", {"mode": "open", "kind": "project"})
    assert status == 200
    assert base64.b64decode(opened["data"]) == b"a whole project"
    # The same token writes back to it, which is what makes Save work after Open.
    _call(port, "/__write", {"token": opened["token"],
                             "data": base64.b64encode(b"edited").decode()})
    assert source.read_bytes() == b"edited"


def test_a_canceled_dialog_writes_nothing(server, tmp_path):
    port, chosen = server
    chosen["path"] = ""
    status, answer = _call(port, "/__pick", {"mode": "save", "kind": "csv"})
    assert status == 200 and answer == {"canceled": True}
    assert list(tmp_path.iterdir()) == []


def test_a_token_nobody_issued_reaches_no_file(server):
    """The page cannot name a path, so this is the only thing it could try."""
    port, _ = server
    status, answer = _call(port, "/__write", {
        "token": "../../etc/passwd",
        "data": base64.b64encode(b"x").decode(),
    })
    assert status == 403
    assert "not chosen in a dialog" in answer["error"]


# ---- when there is nobody at the desktop ----------------------------------

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_managed_server_offers_no_dialogs():
    """--managed means a harness owns this server, so a modal window would hang it.

    The browser test drives Save and Export for real; a desktop dialog opening
    there would wait for a person who is not watching.
    """
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "tools" / "serve.py"), str(port), "--managed"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        env={**os.environ, "PD_NO_OPEN": "1"},
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                status, answer = _call(port, "/__local", method="GET")
                break
            except (OSError, http.client.HTTPException):
                time.sleep(0.2)
        else:
            pytest.fail("tools/serve.py did not come up")

        assert status == 200 and answer == {"dialogs": False}
        status, refused = _call(port, "/__pick", {"mode": "save", "kind": "project"})
        assert status == 503 and "cannot open file dialogs" in refused["error"]
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


# ---- the Windows launcher's own server ------------------------------------
#
# tools/serve.ps1 answers the same three endpoints in a different language, and
# nothing else in the suite runs that code. The dialog is stubbed the same way,
# by standing a fake tools/file_dialog.ps1 next to a copy of the server, which
# is also the only way to reach the branch: a real dialog would wait for a
# person.

PS_STUB = """param(
    [string]$Mode = 'save', [string]$Filter = '', [string]$Suggested = '',
    [string]$Directory = '', [string]$Title = ''
)
if ($Mode -eq 'probe') { exit 0 }
Write-Output $env:PD_FAKE_DIALOG_PATH
"""

powershell = pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("powershell.exe") is None,
    reason="tools/serve.ps1 is the Windows launcher's server",
)


def _ps_call(port, path, payload=None, method="POST"):
    # "localhost", not 127.0.0.1: that is the prefix HttpListener registers, and
    # it is the only hostname a standard user may register without an admin-only
    # URL reservation.
    conn = http.client.HTTPConnection("localhost", port, timeout=30)
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request(method, path, body=body,
                     headers={"Content-Type": "application/json"} if body else {})
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        conn.close()


@pytest.fixture
def ps_server(tmp_path):
    """tools/serve.ps1, running over a copy of itself with a stubbed dialog.

    Yields ``(port, chosen)``: the path the stub answers with, which the test
    writes to say what somebody picked. Started without ``-Managed``, since that
    is what turns the dialogs off.
    """
    tools = tmp_path / "tools"
    tools.mkdir()
    shutil.copy(ROOT / "tools" / "serve.ps1", tools / "serve.ps1")
    (tools / "file_dialog.ps1").write_text(PS_STUB, encoding="utf-8")
    (tmp_path / "web" / "py").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<h1>stub</h1>", encoding="utf-8")
    shutil.copy(ROOT / "web" / "py" / "plot_digitizer.zip",
                tmp_path / "web" / "py" / "plot_digitizer.zip")

    chosen = tmp_path / "picked.pdig.json"
    port = _free_port()
    process = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(tools / "serve.ps1"), "-Port", str(port), "-NoBrowser"],
        cwd=str(tmp_path), env={**os.environ, "PD_FAKE_DIALOG_PATH": str(chosen)},
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            try:
                _ps_call(port, "/__local", method="GET")
                break
            except (OSError, http.client.HTTPException):
                time.sleep(0.5)
        else:
            pytest.fail("tools/serve.ps1 did not come up")
        yield port, chosen
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


@powershell
def test_the_powershell_server_offers_a_dialog(ps_server):
    port, _ = ps_server
    assert _ps_call(port, "/__local", method="GET") == (200, {"dialogs": True})


@powershell
def test_the_powershell_server_saves_where_the_dialog_said(ps_server):
    """Also covers the arguments reaching the dialog at all.

    An empty string does not survive the trip to an executable: PowerShell
    drops it, and the flag after it reads as the missing one's value, so the
    dialog refuses to open. Nothing suggests a name on a first save, and
    nothing names a directory before one has been chosen, which made those two
    the ordinary case rather than an edge.
    """
    port, chosen = ps_server
    status, picked = _ps_call(port, "/__pick", {"mode": "save", "kind": "project"})
    assert status == 200, picked
    assert picked["name"] == "picked.pdig.json"

    status, wrote = _ps_call(port, "/__write", {
        "token": picked["token"],
        "data": base64.b64encode(b"a whole project").decode(),
    })
    assert status == 200 and wrote["ok"] is True
    assert chosen.read_bytes() == b"a whole project"
    # The half-written file it goes through first must not be left behind.
    assert not list(chosen.parent.glob("*.part"))


@powershell
def test_the_powershell_server_opens_and_writes_back(ps_server):
    port, chosen = ps_server
    chosen.write_bytes(b"a saved project")
    status, opened = _ps_call(port, "/__pick", {"mode": "open", "kind": "project"})
    assert status == 200
    assert base64.b64decode(opened["data"]) == b"a saved project"

    _ps_call(port, "/__write", {"token": opened["token"],
                                "data": base64.b64encode(b"edited").decode()})
    assert chosen.read_bytes() == b"edited"


@powershell
def test_the_powershell_server_refuses_a_token_nobody_issued(ps_server):
    port, _ = ps_server
    status, answer = _ps_call(port, "/__write", {
        "token": "made-up", "data": base64.b64encode(b"x").decode()})
    assert status == 403
    assert "not chosen in a dialog" in answer["error"]
