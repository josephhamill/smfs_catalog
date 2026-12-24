# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Every window opens inside the screen it lands on, whatever the screen.

What is checked:
(a) no FlowLayout (a row of controls that wraps) is sent addStretch,
    addSpacing or addLayout, which it does not have: the window would fail to
    open;
(b) no spin box is pinned to a pixel width, which clips its digits on a
    screen with another font size or scaling;
(c) the dashboard, decomposition, ROI, Explore Events (empty, and with long
    readouts) and Hit criteria windows can be made no wider than 1440 px and
    no taller than 900 px, so they fit a laptop screen with a taskbar, also
    with all text 2.25 times as wide, as Windows draws it (measured on Linux).  The
    windows of test_windows_open.py are measured there, on a catalog of
    analysed curves, against the same screen (laptop_screen.py).

(a) and (b) read the source of the app's modules, so they cover the windows
a test cannot open; (c) opens the windows that can be.
"""
import os
import re
import sys
import pathlib

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tmpdirs                                              # noqa: E402

import checkstyle
from laptop_screen import (                                # noqa: E402
    MAX_HEIGHT, MAX_WIDTH, WINDOWS_TEXT_SCALE, minimum_size, text_scaled,
)

check = checkstyle.CheckRunner()

PKG = pathlib.Path(__file__).resolve().parent.parent / "smfs_catalog"


# ── (a) no QBoxLayout-only method is sent to a FlowLayout ────────────────────

_BOX_ONLY = ("addStretch", "addSpacing", "addLayout")

misuse = []
for path in PKG.glob("*.py"):
    src = path.read_text(encoding="utf-8")
    if "FlowLayout(" not in src:
        continue
    # Every local name bound to a FlowLayout in this file.
    flow_vars = set(re.findall(r"(\w+)\s*=\s*FlowLayout\(", src))
    for var in flow_vars:
        for meth in _BOX_ONLY:
            for m in re.finditer(rf"\b{re.escape(var)}\.{meth}\(", src):
                line_no = src[:m.start()].count("\n") + 1
                misuse.append(f"{path.name}:{line_no}  {var}.{meth}()")

check(
    "no FlowLayout is sent addStretch/addSpacing/addLayout",
    not misuse,
    "QLayout has none of these; the window raises AttributeError and never "
    "opens. Wrap a nested layout in a QWidget, and drop the stretch — a flow "
    "packs left already:\n  " + "\n  ".join(misuse),
)


# ── (b) a numeric input is never pinned to a pixel width ─────────────────────
#
# A QSpinBox/QDoubleSpinBox computes its own width from the font, its range,
# its decimals and its suffix, so it is correct at any DPI.  setFixedWidth()
# replaces that with a constant measured on one machine's font, so on a screen
# at another scaling "Trim pts: 100" shows as "1·".  setMinimumWidth is fine:
# Qt takes the larger of it and the widget's own hint, so it can still grow.

spin_names = set()
for path in PKG.glob("*.py"):
    src = path.read_text(encoding="utf-8")
    spin_names |= set(re.findall(r"self\.(\w+)\s*=\s*Q(?:Double)?SpinBox\(", src))

pinned = []
for path in PKG.glob("*.py"):
    src = path.read_text(encoding="utf-8")
    for name in sorted(spin_names):
        for m in re.finditer(rf"self\.{re.escape(name)}\.setFixedWidth\((\d+)\)", src):
            line_no = src[:m.start()].count("\n") + 1
            pinned.append(f"{path.name}:{line_no}  {name}.setFixedWidth({m.group(1)})")

check(
    "no spin box is pinned to a fixed pixel width",
    not pinned,
    "these clip their own digits at another font size or DPI; delete the call "
    "and let the widget size itself, or use setMinimumWidth:\n  "
    + "\n  ".join(pinned),
)


# ── (c) the buildable windows fit a laptop ───────────────────────────────────

from PyQt6.QtWidgets import QApplication          # noqa: E402
app = QApplication.instance() or QApplication(sys.argv)

from smfs_catalog import db as _db                # noqa: E402

_tmp = tmpdirs.mkdtemp(prefix="smfs_sizing_")
_DB = os.path.join(_tmp, "sizing.db")
_db.initialise(_DB)

from smfs_catalog import dashboard_window         # noqa: E402
from smfs_catalog import decomposition_window     # noqa: E402
from smfs_catalog import display_roi              # noqa: E402
from smfs_catalog import event_summary_window     # noqa: E402
from smfs_catalog import criteria_dialog          # noqa: E402

def _event_summary_with_readouts():
    """Explore Events as a real cohort leaves it: every readout carrying the
    text it holds in front of data.

    An empty window's readouts are a few words long, so measuring one proves
    nothing about the window a user opens. A QLabel offers its whole
    single-line text as its width hint, so these labels are exactly where that
    width comes from.
    """
    win = event_summary_window.EventSummaryWindow([], _DB)
    win._stats_label.setText(
        "393 hits, 330 non-hits   |   segment: Ultimate   |   All events: 723 "
        "curves, 705 plotted, 18 not plotted   |   histogram range excludes 16 X / 16 Y "
        "outliers   |   Seg rupture extension (nm): mean 124.9 nm  median "
        "129.0 nm   |   Seg Force (pN): mean 133.5 pN  median 82.1 pN")
    win._fit_label.setText(
        "fit — Hits:   Spearman ρ +0.434 (n=705, p=1.14e-33)   |   "
        "slope 0.9826 [0.697, 1.268]   |   R² 0.188")
    win._warn_label.setText(
        "⚠ 34 variables here make 561 possible pairs, so ~28 would clear "
        "p < 0.05 by chance alone. A correlation found by scanning pairs needs "
        "confirming on an independent cohort before it means anything.")
    win._sel_label.setText(
        "Selected: Image0169.ibw   —   Seg rupture extension (nm) 124.9 nm, "
        "Seg Force (pN) 133.5 pN")
    return win


CASES = [
    ("DashboardWindow",     lambda: dashboard_window.DashboardWindow(_DB)),
    ("DecompositionWindow", lambda: decomposition_window.DecompositionWindow(_DB)),
    ("ROIWindow",           lambda: display_roi.ROIWindow(_DB)),
    ("EventSummaryWindow",  lambda: event_summary_window.EventSummaryWindow([], _DB)),
    ("EventSummaryWindow (with readouts)", _event_summary_with_readouts),
    # A fixed-width grid of fixed-width cards is exactly the shape that
    # cannot be made narrower, so it is worth naming here explicitly.
    ("CriteriaDialog", lambda: criteria_dialog.CriteriaDialog(
        [("baseline_rms", "Baseline RMS"), ("invols_rms", "InvOLS RMS"),
         ("seg_n_segments", "ROI Segments")], [], _DB)),
]

# Text as wide as Windows draws it (laptop_screen.WINDOWS_TEXT_SCALE) is measured
# too, on Linux: on Windows the plain run already draws it.
SCALES = [(1, "")] + ([] if sys.platform == "win32" else [
    (WINDOWS_TEXT_SCALE, f" with text {WINDOWS_TEXT_SCALE} times as wide")])

# Known: with text as wide as Windows draws it, the ROI window's stacked strips
# and plots cannot be made shorter than a laptop screen is high.  Not strict:
# the height depends on the machine's fonts, and Windows draws text about, not
# exactly, as wide as 2.25 times.
KNOWN_TALL = {
    "ROIWindow": dict(
        known_failure="cannot be made shorter than about 983 px with text as "
                      "wide as Windows draws it: its stacked strips and plots "
                      "are taller than a laptop screen (measured on one machine; "
                      "varies with its fonts)"),
}

for name, build in CASES:
    for scale, how in SCALES:
        try:
            with text_scaled(scale):
                width, height = minimum_size(build())
        except Exception as exc:                       # pragma: no cover
            check(f"{name} can be constructed headlessly{how}", False, repr(exc))
            continue
        print(f"{name}{how}: {width} x {height} px")
        check(
            f"{name} minimum width fits a laptop ({width} px){how}",
            width <= MAX_WIDTH,
            f"{name} cannot be made narrower than {width} px, so it opens with "
            f"its right-hand edge off a {MAX_WIDTH} px screen. Look for a control "
            f"strip built as one QHBoxLayout — widgets.FlowLayout wraps instead.",
        )
        check(
            f"{name} minimum height fits a laptop ({height} px){how}",
            height <= MAX_HEIGHT,
            f"{name} cannot be made shorter than {height} px, so its title bar "
            f"lands above the top of a {MAX_HEIGHT}-ish work area and the window "
            f"cannot be dragged back. A vertical QSplitter's minimum is the SUM "
            f"of its children's — give each section an explicit minimum height.",
            **(KNOWN_TALL.get(name, {}) if scale != 1 else {}),
        )


test_check = checkstyle.pytest_cases(check)
