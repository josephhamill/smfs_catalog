# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A fit made in a fit window is not stored in the catalog and no old one is
loaded back, so every fit in a window's comparison table was made in that
session, on the values the window holds.

What is checked:
(a) a new catalog has no table of stored distribution fits or of stored
    Gaussian mixture fits, and the database module has no function to save or
    read either;
(b) neither fit window names those tables or offers "Save fit", and neither
    window's model pane can save a fit; the distribution window cannot load
    one;
(c) clearing a window's session history leaves its history empty and redraws
    its comparison table.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smfs_catalog import db                                # noqa: E402

WINDOW_FILES = ("dist_fit_window.py", "gmm_fit_window.py")


def test_a_new_catalog_has_no_fit_tables(tmp_path):
    path = str(tmp_path / "c.db")
    db.initialise(path)
    con = sqlite3.connect(path)
    try:
        names = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        con.close()
    assert "distribution_fits" not in names
    assert "gmm_fits" not in names


@pytest.mark.parametrize("name", [
    "save_distribution_fit", "get_distribution_fits",
    "save_gmm_fit", "get_gmm_fits"])
def test_the_database_module_has_no_fit_storage(name):
    assert not hasattr(db, name)


@pytest.mark.parametrize("filename", WINDOW_FILES)
@pytest.mark.parametrize("text", ["distribution_fits", "gmm_fits", "Save fit"])
def test_a_fit_window_does_not_mention_stored_fits(filename, text):
    source = (ROOT / "smfs_catalog" / filename).read_text(encoding="utf-8")
    assert text not in source


def test_the_distribution_model_pane_cannot_save_or_load_a_fit():
    pytest.importorskip("PyQt6")
    from smfs_catalog import dist_fit_window
    assert not hasattr(dist_fit_window._ModelPane, "_save_fit")
    assert not hasattr(dist_fit_window._ModelPane, "_load_saved_fits")


def test_the_gmm_model_pane_cannot_save_a_fit():
    pytest.importorskip("PyQt6")
    from smfs_catalog import gmm_fit_window
    assert not hasattr(gmm_fit_window._ModelPane, "_save_fit")


@pytest.mark.parametrize("module", ["dist_fit_window", "gmm_fit_window"])
def test_clearing_the_session_history_empties_it_and_redraws_the_table(module):
    pytest.importorskip("PyQt6")
    window = __import__(f"smfs_catalog.{module}", fromlist=[module])
    redrawn = []
    pane = SimpleNamespace(_fit_history=[{"model": "a"}, {"model": "b"}],
                           _update_comparison_table=lambda: redrawn.append(True))
    window._ModelPane._clear_session_history(pane)
    assert pane._fit_history == []
    assert redrawn == [True]
