# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Every variable explains itself where it is offered: its hover text says what
it is.

What is checked:
(a) every variable the app offers (on an axis, in the criteria, in the queue)
    has a description in variables.DESCRIPTIONS;
(b) each description is a sentence, not a restated label, and fits in a
    hover box;
(c) an unknown variable has no description, never a placeholder;
(e) the queue's four fixed columns (the file and its three verdicts) explain
    themselves and the words they use ('stale params', 'unavailable' or
    'unusable', hit or non-hit), and the Hit column states what happens with
    no criteria;
(f) the segment selector says what happens to a curve with one segment, and
    each of the decomposition window's eight controls, whose labels are
    abbreviations, has hover text.

(f) reads the hover text from the app's source, because building those
windows needs real curve files.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from smfs_catalog import db as _db                      # noqa: E402
from smfs_catalog import variables as _vars             # noqa: E402

_PKG = _ROOT / "smfs_catalog"

# Long enough to be a sentence rather than a restated label.  The shortest
# real entry ("Deflection baseline offset subtracted before converting to
# force.") is 68 characters.
_MIN_DESCRIPTION = 40
_MAX_DESCRIPTION = 220


@pytest.fixture(scope="module")
def offered(tmp_path_factory):
    """Every variable the app would offer on an axis, against an empty DB."""
    db_path = str(tmp_path_factory.mktemp("desc") / "t.db")
    _db.initialise(db_path)
    return _vars.available([], db_path=db_path)


# ── (a)/(b) coverage and substance ───────────────────────────────────────────

def test_every_offered_variable_has_a_description(offered):
    missing = [v.key for v in offered if not v.description]
    assert not missing, (
        "offered on an axis with nothing saying what they are: "
        + ", ".join(missing))


def test_descriptions_say_something(offered):
    thin = [(v.key, v.description) for v in offered
            if len(v.description) < _MIN_DESCRIPTION]
    assert not thin, (
        "these restate the label rather than explaining the measurement: "
        + ", ".join(f"{k} ({d!r})" for k, d in thin))


def test_ui_descriptions_fit_in_a_tooltip(offered):
    long = [(v.key, len(v.description)) for v in offered
            if len(v.description) > _MAX_DESCRIPTION]
    assert not long, (
        "UI descriptions have become reference documentation again: "
        + ", ".join(f"{k} ({n} chars)" for k, n in long))


def test_description_matches_the_register(offered):
    """Variable.description must be the register, not a second field."""
    for v in offered:
        assert v.description == _vars.describe(v.key)


# ── (c) the missing case is empty, not a placeholder ─────────────────────────

def test_unknown_key_describes_as_empty_string():
    assert _vars.describe("no_such_variable_key") == ""
    assert _vars.describe("") == ""


# ── (e) the four fixed queue columns ─────────────────────────────────────────

def test_fixed_queue_columns_are_explained():
    from smfs_catalog import dashboard_window as dw
    fixed = [k for k, _ in dw._QUEUE_COLUMNS_FIXED]
    missing = [k for k in fixed if not dw._FIXED_COL_TOOLTIPS.get(k)]
    assert not missing, f"fixed queue columns with no hover text: {missing}"


@pytest.mark.parametrize("key,must_mention", [
    # Each of these is a closed vocabulary the column displays and nothing
    # else defines.  If a word is retired, this fails and says so.
    ("status", ["up to date", "stale params", "not analysed", "visited"]),
    ("event",  ["non_event", "unavailable", "unusable"]),
    ("hit",    ["non-hit"]),
])
def test_verdict_columns_spell_out_their_vocabulary(key, must_mention):
    from smfs_catalog import dashboard_window as dw
    tip = dw._FIXED_COL_TOOLTIPS[key]
    missing = [w for w in must_mention if w not in tip]
    assert not missing, (
        f"the {key!r} column can display {missing} and its hover text never "
        f"mentions them")


def test_hit_column_states_the_empty_criteria_rule():
    """
    No bounds set means EVERY event is a hit.  That is the basis of the
    hand-built cohort workflow and is the single most surprising thing about
    the gate, so the column that shows the verdict has to say it.
    """
    from smfs_catalog import dashboard_window as dw
    tip = dw._FIXED_COL_TOOLTIPS["hit"].lower()
    assert "no bounds set" in tip and "every event is a hit" in tip


def test_segment_selector_explains_single_segment_fallback():
    """Penultimate deliberately preserves one-segment curves; hover text that
    claims they become blank implies the dropdown filters."""
    src = (_PKG / "dashboard_window.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    tips = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setToolTip"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "_segment_select_combo"
                and node.args):
            tips.append(ast.literal_eval(node.args[0]))
    assert len(tips) == 1
    tip = tips[0].lower()
    assert "falls back to that same segment" in tip
    assert "does not become blank" in tip
    assert "roi segments ≥ 2" in tip


# ── (f) the decomposition window's controls ──────────────────────────────────

_DECOMP_CONTROLS = [
    "_cutoff_slider", "_trim_spinbox", "_var_win_spinbox",
    "_thresh_appr_spinbox", "_thresh_retr_spinbox", "_anchor_spinbox",
    "_invols_offset_spinbox", "_invols_window_spinbox",
]


@pytest.mark.parametrize("attr", _DECOMP_CONTROLS)
def test_decomposition_controls_have_hover_text(attr):
    """
    Source-level, like the other GUI guards here: constructing this window
    needs a QApplication, a populated DB and a real curve file.  What is
    checked is that setToolTip is called on the CONTROL — a setToolTip call
    on a status label beside it leaves the control itself with no hover text.
    """
    src = (_PKG / "decomposition_window.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    tipped = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setToolTip"
                and isinstance(node.func.value, ast.Attribute)):
            tipped.add(node.func.value.attr)
    assert attr in tipped, (
        f"decomposition_window.{attr} has no tooltip; its on-screen label is "
        f"an abbreviation and nothing else explains it")
