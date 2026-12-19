"""The Windows double-click launchers actually launch something, and let go.

``PlotDigitizer.exe`` and ``PlotDigitizer.cmd`` are what a recipient of the
bundle uses, and nothing else here exercises them: the browser suite drives the
*server*, started by the test harness itself. A launcher that cannot find
PowerShell, mislocates ``tools\\serve.ps1`` or resolves its own folder wrongly
looks fine everywhere else and fails on the first double-click.

Since the server runs with no window of its own, its *ending* matters as much as
its beginning: there is nothing to close by hand, so the page's goodbye is the
only thing standing between a closed tab and a hidden process left running for
the rest of the day. That is checked here too, on the real launcher rather than
on the script, because it is the launcher's own process tree that has to go.

Both are checked against the built bundle rather than the repo, because that is
the copy that gets sent, and because its layout is assembled by a different code
path (``tools/make_dist.py``) from the one the repo has.
"""

import http.client
import os
import pathlib
import socket
import subprocess
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "dist" / "PlotDigitizer"

pytestmark = [
    pytest.mark.skipif(os.name != "nt", reason="the double-click launchers are Windows-only"),
    pytest.mark.skipif(not (BUNDLE / "web" / "index.html").is_file(),
                       reason="no bundle; build one with python tools/make_dist.py"),
]

# tools/serve.ps1 waits this long after a goodbye, so that a page RELOAD (which
# says goodbye too) does not take the server with it.
BYE_GRACE_S = 8


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _request(port, path, method="GET", timeout=1.5):
    conn = http.client.HTTPConnection("localhost", port, timeout=timeout)
    try:
        conn.request(method, path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _serving(port, timeout=1.5):
    try:
        return _request(port, "/", timeout=timeout)[0] == 200
    except (OSError, http.client.HTTPException):
        return False


def _listening(port):
    """Is the port still held, asked without making a request.

    This distinction is the whole difficulty in testing the shutdown: a request
    is exactly what cancels a pending goodbye, so polling with one would keep
    the server alive and then report that it never stopped. Opening a TCP
    connection and closing it again never reaches the request handler.
    """
    with socket.socket() as s:
        s.settimeout(1.5)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _wait_for_server(port, deadline):
    while time.time() < deadline:
        if _serving(port):
            return True
        time.sleep(0.4)
    return False


def _wait_until_gone(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _listening(port):
            return True
        time.sleep(0.5)
    return False


def _stop(port, process):
    """Stop the server the way a closed browser tab does, then make sure.

    The .cmd launcher detaches its server deliberately (that is what lets its
    console window close immediately), so killing the launcher's own process
    tree is not enough to reclaim the port for the next test.
    """
    try:
        _request(port, "/__bye", method="POST")
    except (OSError, http.client.HTTPException):
        pass
    _wait_until_gone(port, BYE_GRACE_S + 20)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


@pytest.mark.parametrize("launcher", ["PlotDigitizer.exe", "PlotDigitizer.cmd"])
def test_the_launcher_serves_the_app(launcher):
    """Start it exactly as a double-click would, and ask it for the app."""
    path = BUNDLE / launcher
    if not path.is_file():
        pytest.skip(f"{launcher} is not in the bundle")

    port = _free_port()
    process = subprocess.Popen(
        [str(path), "-NoBrowser", "-Port", str(port)],
        cwd=str(BUNDLE), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        assert _wait_for_server(port, time.time() + 90), (
            f"{launcher} did not serve anything on port {port}"
        )
        status, body = _request(port, "/")
        assert status == 200
        assert b"Plot Digitizer" in body

        # The payload matters more than the page: it is the file a copy without
        # Python cannot rebuild, and the one whose absence only shows up as a
        # runtime that never finishes starting.
        status, payload = _request(port, "/py/plot_digitizer.zip", timeout=10)
        assert status == 200 and payload[:2] == b"PK", "the Python payload is not served"

        # A path outside web/ must not be reachable, however it is spelled.
        for escape in ("/../LICENSE.txt", "/..%2fLICENSE.txt", "/web/../../LICENSE.txt"):
            status, _ = _request(port, escape)
            assert status in (403, 404), f"{escape} escaped the web folder ({status})"
    finally:
        _stop(port, process)


def test_the_server_stops_when_the_page_says_goodbye():
    """No window to close means the page's goodbye has to be what ends it.

    Checked on the launcher, not on serve.ps1 alone, because it is the whole
    chain that has to come down: a launcher still holding the port would fail
    the *next* thing that starts, rather than the thing that leaked.
    """
    exe = BUNDLE / "PlotDigitizer.exe"
    if not exe.is_file():
        pytest.skip("PlotDigitizer.exe is not in the bundle")

    port = _free_port()
    process = subprocess.Popen(
        [str(exe), "-NoBrowser", "-Port", str(port)],
        cwd=str(BUNDLE), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        assert _wait_for_server(port, time.time() + 90), "the launcher never came up"

        status, _ = _request(port, "/__alive")
        assert status == 204, "the keep-alive endpoint is missing"

        _request(port, "/__bye", method="POST")

        # A reload beacons a goodbye too, so nothing may happen immediately.
        time.sleep(BYE_GRACE_S / 2)
        assert _listening(port), "the server stopped before its grace period was up"

        assert _wait_until_gone(port, BYE_GRACE_S + 25), (
            "the server was still running well after the page said goodbye"
        )
        assert process.wait(timeout=20) == 0, "the launcher outlived its server"
    finally:
        _stop(port, process)


def test_a_reload_does_not_stop_the_server():
    """The goodbye a reload sends must not end the session it is reloading."""
    exe = BUNDLE / "PlotDigitizer.exe"
    if not exe.is_file():
        pytest.skip("PlotDigitizer.exe is not in the bundle")

    port = _free_port()
    process = subprocess.Popen(
        [str(exe), "-NoBrowser", "-Port", str(port)],
        cwd=str(BUNDLE), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        assert _wait_for_server(port, time.time() + 90), "the launcher never came up"
        _request(port, "/__bye", method="POST")
        time.sleep(1.0)
        # The reload's own first request, and the only one made from here on,
        # since every request cancels a pending goodbye and a second would prove
        # nothing about whether this one did.
        assert _serving(port), "the reload's own request never reached the server"
        time.sleep(BYE_GRACE_S + 6)
        assert _listening(port), "a reload was treated as the tab closing"
    finally:
        _stop(port, process)


def test_a_second_launch_reuses_the_running_server():
    """Double-clicking twice shows the app twice, not two hidden servers.

    Without this the second copy quietly takes the next port, and both stay
    alive with only one of them reachable at the address anyone was given.
    """
    exe = BUNDLE / "PlotDigitizer.exe"
    if not exe.is_file():
        pytest.skip("PlotDigitizer.exe is not in the bundle")

    port = _free_port()
    first = subprocess.Popen(
        [str(exe), "-NoBrowser", "-Port", str(port)],
        cwd=str(BUNDLE), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        assert _wait_for_server(port, time.time() + 90), "the first launcher never came up"
        second = subprocess.run(
            [str(exe), "-NoBrowser", "-Port", str(port)],
            cwd=str(BUNDLE), capture_output=True, timeout=90,
        )
        assert second.returncode == 0, "the second launch reported a failure"
        assert _serving(port), "the second launch disturbed the running server"
    finally:
        _stop(port, first)


def test_the_launcher_says_so_when_the_folder_was_broken_up(tmp_path):
    """The failure people actually hit: the .exe copied out of its folder.

    It has to say that rather than vanish, because a launcher with no window at
    all looks identical to a program that does not work. The message goes to a
    box when there is nobody to print it to, and to the console when there is,
    which is what makes it readable here.
    """
    exe = BUNDLE / "PlotDigitizer.exe"
    if not exe.is_file():
        pytest.skip("PlotDigitizer.exe is not in the bundle")

    lonely = tmp_path / "PlotDigitizer.exe"
    lonely.write_bytes(exe.read_bytes())
    result = subprocess.run([str(lonely)], cwd=str(tmp_path),
                            capture_output=True, timeout=60)
    message = (result.stdout + result.stderr).decode("utf-8", "replace")
    assert result.returncode == 1
    assert "serve.ps1" in message and "folder" in message
