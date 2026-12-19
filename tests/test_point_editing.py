"""Editing a point, and taking it back.

Refining an extraction by hand is the step nothing else here reaches. The parity
suite stops at the numbers the tracer returns; the browser suite drags one point
and presses Ctrl+Z once, which proves the wiring but not the rules. Everything
between (inserting into the right place in a closed loop, renumbering a point
past the end of the list, undoing a reorder rather than the edit before it)
lives in ``web/js/state.js`` and is exactly the kind of index arithmetic that is
wrong in one direction only, at one end only, and looks fine until someone's
loop comes out with a chord across it.

The real module is driven through Node, so this tests the file the browser
loads rather than a description of it. Skipped when Node is not installed: it is
a development-time check, not a runtime dependency of anything.
"""

import json
import os
import shutil
import subprocess
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
JS_DIR = os.path.join(os.path.dirname(HERE), "web", "js")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not installed (JS point-editing check)"
)

_DRIVER = """
import {{ Session }} from {state_url};

const session = new Session();
const out = [];
// The app converts data units to pixels through the calibration before
// measuring which segment a new point belongs to. These figures are square in
// both, so the identity map is the honest stand-in for that.
const toPx = (xy) => xy;

const api = {{
  set: (points, curveMode) => {{
    session.state.points = points.map((p) => p.slice());
    session.state.curveMode = curveMode || "monovalued";
  }},
  insert: (xy) => session.insertPointNearestSegment(xy, toPx),
  reorder: (from, to) => {{ session.pushUndo(); if (!session.reorderPoint(from, to)) session.dropUndo(); }},
  reverse: () => {{ session.pushUndo(); if (!session.reverseOrder()) session.dropUndo(); }},
  select: (i) => {{ session.state.selectedIdx = i; }},
  move: (i, xy) => {{ session.pushUndo(); session.movePoint(i, xy); }},
  remove: (i) => {{ session.pushUndo(); session.removePoint(i); }},
  undo: () => session.undo(),
  canUndo: () => session.canUndo(),
  // Copied, not referenced: the session edits its points array in place, so a
  // recorded reference would show the end of the run at every step of it.
  record: () => out.push({{
    points: session.state.points.map((p) => p.slice()),
    selected: session.state.selectedIdx,
    edited: session.state.userEdited,
    dirty: session.state.dirty,
    canUndo: session.canUndo(),
  }}),
}};

for (const [name, ...args] of {script}) api[name](...args);
process.stdout.write(JSON.stringify(out));
"""


def run(script):
    """Run a list of ``[method, ...args]`` steps against a real Session."""
    state_url = json.dumps("file:///" + os.path.join(JS_DIR, "state.js").replace("\\", "/"))
    src = _DRIVER.format(state_url=state_url, script=json.dumps(script))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(["node", path], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AssertionError(f"node failed: {proc.stderr}")
    return json.loads(proc.stdout)


# A square, counter-clockwise, as a closed loop's four corners.
SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_a_point_is_inserted_where_it_belongs_in_the_ordering():
    """Not at the end. The ordering is the curve; appending puts a chord in it."""
    state = run([
        ["set", SQUARE, "monovalued"],
        ["insert", [10, 5]],          # on the segment from corner 2 to corner 3
        ["record"],
    ])[0]
    assert state["points"] == [[0, 0], [10, 0], [10, 5], [10, 10], [0, 10]]
    assert state["selected"] == 2, "the new point should be the selected one"
    assert state["edited"] is True and state["dirty"] is True


def test_a_closed_loop_has_a_segment_between_its_last_point_and_its_first():
    """The one segment a list of points does not spell out.

    Without it, a point dropped on the closing stretch of a hysteresis loop
    (the run from the lower tip back up to the upper one) is inserted at
    whichever ordinary segment happens to be next nearest, and the loop gains a
    line straight across itself.
    """
    # SQUARE's corners run 0,0 -> 10,0 -> 10,10 -> 0,10, so the stretch that
    # closes it is the left edge, from the last corner back to the first.
    on_closing_edge = [0, 3]
    closed = run([["set", SQUARE, "closed"], ["insert", on_closing_edge], ["record"]])[0]
    assert closed["points"][-1] == on_closing_edge, "not placed on the closing stretch"
    assert closed["selected"] == 4

    # The same click on a curve that is not closed has nowhere to go but the
    # nearest segment that does exist, which is a different answer and the
    # right one.
    monovalued = run([["set", SQUARE, "monovalued"],
                      ["insert", on_closing_edge], ["record"]])[0]
    assert monovalued["points"][1] == on_closing_edge


def test_the_first_two_points_need_no_segment_to_join():
    """A curve with fewer than two points has none, so there is nothing to split."""
    state = run([["set", [], "monovalued"], ["insert", [1, 2]],
                 ["insert", [3, 4]], ["record"]])[0]
    assert state["points"] == [[1, 2], [3, 4]]


def test_renumbering_moves_a_point_and_shifts_the_rest():
    """The "#" column: setting a point's number to N puts it at position N."""
    state = run([["set", SQUARE, "monovalued"], ["reorder", 3, 1], ["record"]])[0]
    assert state["points"] == [[0, 0], [0, 10], [10, 0], [10, 10]]
    assert state["selected"] == 1


@pytest.mark.parametrize("to,expected_index", [(-5, 0), (99, 3)])
def test_a_number_outside_the_list_lands_at_the_nearer_end(to, expected_index):
    """Typed by hand into a table cell, so it will be out of range sooner or later."""
    state = run([["set", SQUARE, "monovalued"], ["reorder", 0, to], ["record"]])[0]
    assert state["points"][expected_index] == [0, 0]
    assert len(state["points"]) == 4, "a point was lost or duplicated"


def test_renumbering_a_point_to_where_it_already_is_does_nothing():
    """Including leaving no undo step behind: Ctrl+Z must not need two presses.

    The snapshot is taken before the edit, so a no-op edit leaves one holding
    exactly the state already on screen. Tabbing down the "#" column past the
    numbers already in it, or typing one past either end, which clamps to
    where the point already is, makes several of those in a row, and each one
    then costs a Ctrl+Z that visibly does nothing. `reorderPoint` reports
    whether it moved anything so the caller can drop the snapshot again, which
    is what the drags and Reverse order already do.
    """
    state = run([["set", SQUARE, "monovalued"], ["reorder", 2, 2], ["record"]])[0]
    assert state["points"] == SQUARE
    assert state["canUndo"] is False

    # Clamped to its own position, by a number typed past the end of the table.
    clamped = run([["set", SQUARE, "monovalued"], ["reorder", 3, 99], ["record"]])[0]
    assert clamped["points"] == SQUARE
    assert clamped["canUndo"] is False

    # And the press that follows a real edit undoes that edit, not a no-op.
    restored = run([["set", SQUARE, "monovalued"], ["reorder", 0, 3],
                    ["reorder", 2, 2], ["undo"], ["record"]])[0]
    assert restored["points"] == SQUARE


def test_removing_the_last_point_leaves_the_selection_somewhere_real():
    """An index one past the end would delete nothing, or the wrong thing, next."""
    state = run([["set", SQUARE, "monovalued"], ["remove", 3], ["record"]])[0]
    assert state["selected"] == 2 and len(state["points"]) == 3

    empty = run([["set", [[1, 1]], "monovalued"], ["remove", 0], ["record"]])[0]
    assert empty["points"] == [] and empty["selected"] == -1


def test_undo_walks_back_one_edit_at_a_time():
    """Each edit, in order, and no further than the first."""
    steps = run([
        ["set", SQUARE, "monovalued"],
        ["move", 0, [-1, -1]], ["record"],
        ["remove", 3], ["record"],
        ["reorder", 0, 2], ["record"],
        ["undo"], ["record"],
        ["undo"], ["record"],
        ["undo"], ["record"],
        ["undo"], ["record"],
    ])
    moved, removed, reordered, back1, back2, back3, back4 = steps

    assert moved["points"][0] == [-1, -1]
    assert len(removed["points"]) == 3
    assert reordered["points"][2] == [-1, -1]

    assert back1["points"] == removed["points"], "undo did not reverse the reorder"
    assert back2["points"] == moved["points"], "undo did not reverse the removal"
    assert back3["points"] == SQUARE, "undo did not reverse the move"
    assert back3["canUndo"] is False
    assert back4["points"] == SQUARE, "an undo with nothing left to undo changed something"


def test_reversing_flips_the_sequence_end_to_end():
    """The direction the curve runs in, which extraction fixes and nothing else
    afterwards could change short of renumbering every point by hand."""
    state = run([["set", SQUARE, "monovalued"], ["reverse"], ["record"]])[0]
    assert state["points"] == list(reversed(SQUARE))
    assert state["edited"] is True and state["dirty"] is True


def test_reversing_carries_the_selection_with_its_own_point():
    """The highlighted point on the plot must still be the same point after the
    flip; keeping the index instead would jump the highlight across the curve."""
    state = run([["set", SQUARE, "monovalued"], ["select", 0], ["reverse"], ["record"]])[0]
    assert state["selected"] == 3
    assert state["points"][3] == SQUARE[0]

    # Nothing selected stays nothing selected, rather than becoming point n-1.
    none = run([["set", SQUARE, "monovalued"], ["select", -1], ["reverse"], ["record"]])[0]
    assert none["selected"] == -1


def test_reversing_twice_is_the_identity_and_undo_takes_it_back():
    twice = run([["set", SQUARE, "monovalued"], ["reverse"], ["reverse"], ["record"]])[0]
    assert twice["points"] == SQUARE

    undone = run([["set", SQUARE, "monovalued"], ["reverse"], ["undo"], ["record"]])[0]
    assert undone["points"] == SQUARE


@pytest.mark.parametrize("points", [[], [[1, 2]]])
def test_a_sequence_too_short_to_have_a_direction_is_left_alone(points):
    """And leaves no undo step behind, so Ctrl+Z does not spend a press doing
    nothing visible."""
    state = run([["set", points, "monovalued"], ["reverse"], ["record"]])[0]
    assert state["points"] == points
    assert state["canUndo"] is False
    assert state["edited"] is False


def test_an_undone_edit_still_counts_as_an_unsaved_change():
    """The file on disk does not match the session again just because it was
    edited back: it was never written in between."""
    state = run([["set", SQUARE, "monovalued"], ["move", 0, [9, 9]],
                 ["undo"], ["record"]])[0]
    assert state["dirty"] is True
