# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The colours that carry a meaning carry it the same way everywhere.

What is checked, from style.py's values:
(a) every verdict a queue row can carry has a row colour, "unusable" and
    "unavailable" differ, and a row being analysed shows as running;
(b) status text is dark enough to read on white;
(c) lists and tables share one selection colour.
What is checked from the source of every module in smfs_catalog/:
(d) no module uses pg.intColor, which gives clusters colours from outside the
    palette, so a cluster has the same colour in every window.
"""

from __future__ import annotations


def test_row_tints_cover_the_event_vocabulary():
    """The queue tint follows the files.event verdict (the vocabulary), so a
    verdict value cannot exist without a colour."""
    from smfs_catalog import style

    from smfs_catalog import db

    for verdict in ("running", "default"):
        assert verdict in style.ROW_TINT, verdict
        assert style.ROW_TINT[verdict].startswith("#")

    # Read the vocabulary from db, not from a list retyped here — otherwise
    # this test only checks that two hand-maintained lists agree, which is the
    # fork it exists to prevent. Adding a verdict without a colour fails here.
    for verdict in db.EVENT_VERDICTS:
        assert verdict in style.ROW_TINT, (
            f"set_event accepts {verdict!r} but ROW_TINT has no colour for it"
        )
        assert style.ROW_TINT[verdict].startswith("#")

    assert style.ROW_TINT["unusable"] != style.ROW_TINT["unavailable"], (
        "'unusable' (never retried) must not look like 'unavailable' (retried "
        "every pass) — that is the distinction the colour exists to carry"
    )

    assert style.row_tint("event", "running") == style.ROW_TINT["running"], (
        "'running' must outrank the stored verdict — a row being worked on now "
        "is the more urgent fact"
    )
    assert style.row_tint(None, None) == style.ROW_TINT["default"]
    assert style.row_tint("not_a_verdict", None) == style.ROW_TINT["default"]


def test_status_text_is_dark_enough_to_read():
    """style.STATUS_* are marks; TEXT_* are the same meanings as words.

    STATUS_GOOD and STATUS_WARNING are tuned to be seen as a dot or a line, and
    are far too light to read as 10px text on white.  TEXT_* must stay legible:
    4.5:1 contrast on white, the threshold for body text.
    """
    from smfs_catalog import style

    def relative_luminance(hex_colour: str) -> float:
        rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
               for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    for name in ("TEXT_GOOD", "TEXT_WARNING", "TEXT_BAD"):
        colour = getattr(style, name)
        contrast = 1.05 / (relative_luminance(colour) + 0.05)
        assert contrast >= 4.5, (
            f"style.{name} = {colour} is {contrast:.2f}:1 on white; body text "
            f"needs 4.5:1"
        )


def test_one_selection_highlight():
    """Lists and tables take their selection colour from one constant, so a
    table and a list can never disagree about what 'selected' looks like."""
    from smfs_catalog import style

    assert style.SELECTION_BG in style.LIST_QSS
    assert style.SELECTION_BG in style.TABLE_QSS
    assert "QListWidget::item:selected" in style.LIST_QSS
    assert "QTableView::item:selected" in style.TABLE_QSS
    assert "QTableWidget::item:selected" in style.TABLE_QSS


def test_cluster_colours_come_from_the_palette():
    """A cluster is the same colour in every window that draws it.

    The windows that draw clusters colour them with style.series_labeled(label).
    pg.intColor walks pyqtgraph's HSV wheel instead, so a window using it would
    give a cluster another colour, and would cycle into new hues without limit,
    which is what SERIES_LABELED exists to stop.
    """
    import pathlib
    import re

    pkg = pathlib.Path(__file__).resolve().parent.parent / "smfs_catalog"
    offenders = []
    for path in sorted(pkg.glob("*.py")):
        if path.name == "style.py":
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bpg\.intColor\s*\(", line):
                offenders.append(f"{path.name}:{n}  {line.strip()}")

    assert not offenders, (
        "pg.intColor bypasses style.py and cycles hues; use "
        "style.series_labeled(i) so every window agrees on a cluster's "
        "colour:\n  " + "\n  ".join(offenders)
    )
