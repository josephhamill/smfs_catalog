# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Plot axes show the right unit, with the right prefix.

An axis in nanometres reads "Piezo (nm)", and 1800 nm reads 1.8 µm, never
"knm" (a prefix stacked on a prefix).  What is checked:
  * every unit that may take a prefix is one the app declares, and the units
    that must never take one (a ratio, points, decibels, counts) do not;
  * the text on a plot line or text item carries no typesetting markup, which
    those items would show as raw characters;
  * an axis label shows its unit and prefix as pyqtgraph draws them, for a
    long pull, a pinned axis and a squared unit.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from smfs_catalog import quantities as q

PKG = Path(__file__).resolve().parents[1] / "smfs_catalog"

# qt_utils.py draws the axes, so it is the one module allowed the raw calls.
EXEMPT = {"qt_utils.py"}


def _modules():
    return sorted(p for p in PKG.glob("*.py") if p.name not in EXEMPT)


# ── (a) The units the app declares ────────────────────────────────────────────

def _declared_units() -> set[str]:
    """Every unit string quantities.py declares, however it is spelled."""
    named = {v for k, v in vars(q).items()
             if k.isupper() and isinstance(v, str) and not k.startswith("_")}
    return named | {qty.unit for qty in q.QUANTITIES.values()} \
                 | {qty.shown_unit for qty in q.QUANTITIES.values()}


def _calls_to(tree, *names):
    """Every ast.Call whose callee is one of `names` (dotted or bare)."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        dotted = None
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            dotted = f"{f.value.id}.{f.attr}"
        if called in names or dotted in names:
            yield node


def test_every_si_unit_is_a_declared_unit():
    """SI_UNITS keys must be units the app actually uses, not aspirational."""
    declared = _declared_units()
    unknown = sorted(set(q.SI_UNITS) - declared)
    assert not unknown, f"SI_UNITS names units nothing declares: {unknown}"


def test_non_si_units_are_absent_on_purpose():
    """The units that must never be prefixed, asserted rather than assumed.

    A prefixed Angstrom, a prefixed ratio and a prefixed decibel are all
    meaningless; their absence from SI_UNITS is a decision, so it is stated
    here rather than left to whoever next edits the table.
    """
    for unit in (q.NM_PER_NM, q.PTS, q.DB, q.RATIO, q.COUNT):
        assert q.si_for(unit) is None, (
            f"{unit!r} must not be SI-prefixed — see the table in quantities.py"
        )


# ── (c) Typeset text never reaches a plain-text surface ───────────────────────

def test_typeset_constants_never_label_a_line_or_text_item():
    """An InfiniteLine label is rendered by setPlainText, not setHtml.

    The normalized 2DH's singularity line showed the literal characters
    '<i>x&#771;</i> = 1 (<i>l</i><sub>c</sub>)' on screen for months, on a plot
    this app exists to produce for publication.  style.py's typeset constants
    are correct for axis labels and titles and wrong here; the plain twins
    beside them are for this.
    """
    typeset = {"L_P", "L_C", "F_STAR", "X_STAR", "X_TILDE",
               "DELTA_X", "DELTA_F", "FORCE", "EXTENSION"}
    bad = []
    for p in _modules():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for call in _calls_to(tree, "pg.InfiniteLine", "pg.TextItem"):
            for node in ast.walk(call):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "style"
                        and node.attr in typeset):
                    bad.append(f"{p.name}:{node.lineno}: style.{node.attr}")
    assert not bad, (
        "typeset (HTML) constants on a plain-text item — use the *_PLAIN "
        "twins:\n  " + "\n  ".join(sorted(set(bad)))
    )


def test_plain_twins_carry_no_markup():
    """The plain spellings must actually be plain, or they fix nothing."""
    from smfs_catalog import style

    for name in dir(style):
        if not name.endswith("_PLAIN"):
            continue
        value = getattr(style, name)
        assert "<" not in value and "&" not in value, (
            f"style.{name} = {value!r} still contains markup"
        )


# ── (d) The claim itself, recomputed from pyqtgraph ───────────────────────────

@pytest.mark.parametrize("unit, value, expect", [
    # The reported bug: 1800 nm rendered as "-1.8 knm".
    (q.NM,  1800.0,  (1.8,   "µm")),
    (q.NM,    44.0,  (44.0,  "nm")),
    (q.NM,     0.26, (260.0, "pm")),   # l_p, the app's smallest real length
    (q.PN,   166.0,  (166.0, "pN")),   # median rupture force
    (q.PN,  4200.0,  (4.2,   "nN")),
    (q.HZ, 25000.0,  (25.0,  "kHz")),
])
def test_declared_factors_render_correctly(unit, value, expect):
    """What the user sees, computed by pyqtgraph's own siScale.

    This is the claim that was false before — not "the table says nm is 1e-9"
    but "a curve 1800 nm long is labelled in something a reader recognises".
    Asserting the table against itself would pass on the broken code too.
    """
    import pyqtgraph.functions as fn

    si = q.si_for(unit)
    assert si is not None, f"{unit} should be SI-prefixable"

    # Exactly what set_si_label arranges: setScale(factor) feeds
    # AxisItem.updateAutoSIPrefix, which calls siScale on range * scale.
    scale, prefix = fn.siScale(value * si.factor, power=si.power)
    shown = value * si.factor * scale
    want_value, want_unit = expect
    assert shown == pytest.approx(want_value, rel=1e-9)
    assert f"{prefix}{si.base}" == want_unit


# ── (e) The rendering, on a real axis ─────────────────────────────────────────
# The tests above check the arrangement and the arithmetic.  These two build an
# actual pyqtgraph axis and read what it would draw, because the one defect this
# pass introduced (and fixed) was invisible to both: a stale prefix left behind
# by pyqtgraph's own enableAutoSIPrefix.

def _axis_text(unit, lo, hi, *, si=True, relabel_after_range=False):
    """(label as plain text, first few tick strings) for a real axis."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PyQt6.QtWidgets import QApplication

    from smfs_catalog.qt_utils import set_si_label

    app = QApplication.instance() or QApplication([])
    pw = pg.PlotWidget()
    if not relabel_after_range:
        set_si_label(pw, "bottom", "X", unit, si=si)
    pw.setXRange(lo, hi, padding=0)
    if relabel_after_range:
        set_si_label(pw, "bottom", "X", unit, si=si)
    app.processEvents()

    ax = pw.getAxis("bottom")
    label = re.sub("<[^>]+>", "", ax.labelString()).strip()
    major = ax.tickValues(lo, hi, 500)[0][1]
    ticks = ax.tickStrings(sorted(major), ax.autoSIPrefixScale * ax.scale,
                           abs(hi - lo) / 5)
    return label, ticks


def test_a_long_pull_is_labelled_in_micrometres():
    """The reported bug, end to end: -1800 nm must not read "-1.8 knm"."""
    label, ticks = _axis_text(q.NM, -1800, -1100)
    assert label == "X (µm)", label
    assert any(t.startswith("-1.") for t in ticks), ticks


def test_a_pinned_axis_relabelled_over_a_live_range_keeps_its_unit():
    """The 2DH re-apply path, which is where a prefix could come back.

    base_2dh_window re-applies its axis labels every time Grid settings are
    applied — by then the plot spans a real ±2000 nm.  pyqtgraph's
    updateAutoSIPrefix() never consults the autoSIPrefix flag and
    enableAutoSIPrefix() calls it on the way past, so disabling prefixing at
    that moment SETS one.  set_si_label clears it; without that line this axis
    reads "X (knm)" with its ticks divided by a thousand, which is the original
    bug arriving through the fix for it.
    """
    label, ticks = _axis_text(q.NM, -2000, 2000, si=False,
                              relabel_after_range=True)
    assert label == "X (nm)", label
    assert "-2000" in ticks, ticks


def test_a_non_si_unit_is_never_prefixed():
    """A ratio has no prefix: "knm/nm" is not a unit, at any range."""
    label, _ = _axis_text(q.NM_PER_NM, 0, 4000, si=False)
    assert label == "X (nm/nm)", label


def test_a_pinned_squared_unit_stays_in_its_own_unit():
    """nm² IS SI-prefixable, so the variance axis has to be pinned, not lucky.

    Left free it would relabel itself pm² over the real 0.0016-0.037 nm² range
    (1 nm² = 1e6 pm²), while the two threshold spin boxes beside it — which set
    the very lines drawn on that axis — can carry no prefix at all.  That is the
    same one-number-two-scales trap an Ångström display hides.
    """
    assert q.si_for(q.NM2) is not None, "nm² is a prefixable SI unit"
    label, _ = _axis_text(q.NM2, 0.0, 0.04, si=False)
    assert label == "X (nm²)", label


def test_a_prefixed_unit_would_have_been_caught():
    """The null test: the unguarded arrangement produces the bug.

    Without this, the test above only proves the numbers are self-consistent.
    Feeding pyqtgraph the already-prefixed unit is what produces "knm" — which
    is why the unit register, not a habit, is what keeps it away.
    """
    import pyqtgraph.functions as fn

    scale, prefix = fn.siScale(1800.0)      # units="nm", scale left at 1.0
    assert f"{prefix}nm" == "knm"
    assert 1800.0 * scale == pytest.approx(1.8)
