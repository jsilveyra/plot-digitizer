"""The server knows when it is finished, and answers the page that tells it.

The app's server has no window: it is started by a double-click and has to stop
on its own, from what the page reports. Three rules decide that, and each one
fails in a way nobody would notice until much later: a stopped server looks
like a dead link, a server that never stops is an invisible process still
holding a port tomorrow morning.

The rules are unit-tested against the clock directly, because the real
timeouts are minutes long, and the endpoints are checked against a live
``tools/serve.py``, because a rule that works and an endpoint that is not wired
to it look the same from either side alone. ``tests/test_launcher.py`` covers
the same ground for the Windows launcher end to end.
"""

import http.client
import importlib.util
import os
import pathlib
import socket
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _serve_module():
    """Import tools/serve.py under its own name, without installing anything."""
    spec = importlib.util.spec_from_file_location("pdig_serve", ROOT / "tools" / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _serve_module()


class FakeClock:
    """A monotonic clock that only moves when the test says so."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def life():
    clock = FakeClock()
    obj = serve.Life(clock=clock)
    obj.tick = clock.advance
    return obj


def test_it_gives_up_when_no_browser_ever_arrives(life):
    """A browser that failed to open must not leave a process behind for hours."""
    life.tick(serve.FIRST_CONTACT_S - 1)
    assert not life.expired()
    life.tick(2)
    assert life.expired()


def test_an_open_page_keeps_it_alive_indefinitely(life):
    """The ping is the whole reason the idle timeout can be short enough to matter."""
    for _ in range(20):
        life.saw_request()
        life.tick(serve.IDLE_S - 1)
        assert not life.expired()


def test_it_stops_once_nothing_is_asking(life):
    """A page closed without a goodbye (a crash, a killed browser) still ends it."""
    life.saw_request()
    life.tick(serve.IDLE_S - 1)
    assert not life.expired()
    life.tick(2)
    assert life.expired()


def test_a_goodbye_stops_it_promptly(life):
    life.saw_request()
    life.saw_goodbye()
    life.tick(serve.BYE_GRACE_S - 1)
    assert not life.expired(), "it stopped before the reload grace period was up"
    life.tick(2)
    assert life.expired()


def test_a_reload_cancels_its_own_goodbye(life):
    """`pagehide` fires on a reload as well as on a close.

    Acting on it at once would make the server stop mid-reload, and the page
    coming back would land on nothing, the one failure that would look like
    the app itself being broken.
    """
    life.saw_request()
    life.saw_goodbye()
    life.tick(1)
    life.saw_request()                      # the reload's own first request
    life.tick(serve.BYE_GRACE_S * 3)
    assert not life.expired()


def test_a_second_tab_keeps_it_alive_after_the_first_closes(life):
    """Two tabs, one closed: the survivor's next ping has to countermand it."""
    life.saw_request()
    life.saw_goodbye()
    life.tick(serve.BYE_GRACE_S - 2)
    life.saw_request()                      # the other tab's keep-alive ping
    life.tick(serve.BYE_GRACE_S * 2)
    assert not life.expired()


# --------------------------------------------------------------- live server

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _request(port, path, method="GET", timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


@pytest.fixture
def running_server():
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "tools" / "serve.py"), str(port), "--managed"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        env={**os.environ, "PD_NO_OPEN": "1"},
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if _request(port, "/", timeout=1)[0] == 200:
                break
        except (OSError, http.client.HTTPException):
            time.sleep(0.2)
    else:
        process.kill()
        pytest.fail("tools/serve.py did not come up")
    try:
        yield port
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def test_the_lifetime_endpoints_are_wired_up(running_server):
    """Both, by the methods the page actually uses: fetch GET, sendBeacon POST."""
    assert _request(running_server, "/__alive")[0] == 204
    assert _request(running_server, "/__bye", method="POST")[0] == 204


def test_it_still_serves_the_app(running_server):
    status, body = _request(running_server, "/")
    assert status == 200 and b"Plot Digitizer" in body
