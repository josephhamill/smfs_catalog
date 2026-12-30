# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A fit is made from the population on screen and kept only as its export,
because a stored fit goes stale: the catalog changes under it and nothing
tells the reader which curves it was made from.

What is checked:
(a) neither fit window (distribution, 2D Gaussian mixture) has a button to
    save a fit to the catalog;
(b) the distribution fit window loads nothing from the catalog: fits left in
    an old catalog's table do not appear in its comparison table;
(c) "Clear session history" empties the comparison table in both windows;
(d) a new catalog has no table of fits;
(e) a catalog of version 1 that holds saved fits is upgraded: its fit tables
    are dropped and everything else stays.
"""
from __future__ import annotations

import os
import sqlite3

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6.QtWidgets import QApplication, QPushButton

from smfs_catalog import db
from smfs_catalog import dist_fit_window as dfw
from smfs_catalog.dist_fit_window import _ModelPane as _DistModelPane, _PlotPane
from smfs_catalog.gmm_fit_window import _ModelPane as _GmmModelPane, _ScatterPane
from smfs_catalog.plot_context import AxisLabels, FitContext

_APP = QApplication.instance() or QApplication([])

VARIABLE = "Rupture force"

_OLD_DISTRIBUTION_FITS = """
    CREATE TABLE IF NOT EXISTS distribution_fits (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        variable        TEXT    NOT NULL,
        units           TEXT    NOT NULL DEFAULT '',
        n_values        INTEGER NOT NULL,
        n_peaks         INTEGER NOT NULL,
        model_label     TEXT    NOT NULL,
        params_json     TEXT    NOT NULL,
        gof_json        TEXT    NOT NULL,
        fit_config_json TEXT    NOT NULL DEFAULT '{}',
        created_at      TEXT    NOT NULL,
        experimentalist TEXT    NOT NULL DEFAULT ''
    )
"""

_OLD_GMM_FITS = """
    CREATE TABLE IF NOT EXISTS gmm_fits (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        x_variable      TEXT    NOT NULL,
        y_variable      TEXT    NOT NULL,
        n_values        INTEGER NOT NULL,
        k_components    INTEGER NOT NULL,
        cov_type        TEXT    NOT NULL,
        means_json      TEXT    NOT NULL,
        covs_json       TEXT    NOT NULL,
        weights_json    TEXT    NOT NULL,
        gof_json        TEXT    NOT NULL,
        fit_config_json TEXT    NOT NULL DEFAULT '{}',
        created_at      TEXT    NOT NULL,
        experimentalist TEXT    NOT NULL DEFAULT ''
    )
"""

_OLD_GOF = ('{"k (for IC)": 3, "R²": 0.95, "AICc": -10.0, "BIC": -8.0, '
            '"ic_basis": "per_sample_loglik"}')


def _tables(path):
    con = sqlite3.connect(path)
    try:
        return {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        con.close()


def _insert_old_fits(path):
    """One row in each of the two tables an earlier version stored fits in."""
    con = sqlite3.connect(path)
    with con:
        con.execute(_OLD_DISTRIBUTION_FITS)
        con.execute(_OLD_GMM_FITS)
        con.execute(
            "INSERT INTO distribution_fits (variable, units, n_values, n_peaks, "
            "model_label, params_json, gof_json, created_at) "
            "VALUES (?, 'pN', 8, 1, 'Gaussian', '[]', ?, '2020-01-01T00:00:00')",
            (VARIABLE, _OLD_GOF))
        con.execute(
            "INSERT INTO gmm_fits (x_variable, y_variable, n_values, k_components, "
            "cov_type, means_json, covs_json, weights_json, gof_json, created_at) "
            "VALUES ('Length', 'Force', 8, 2, 'full', '[]', '[]', '[]', '{}', "
            "'2020-01-01T00:00:00')")
    con.close()


def _dist_pane(db_path="catalog.db"):
    rng = np.random.default_rng(3)
    data = rng.normal(100.0, 8.0, 60)
    plot = _PlotPane(data, VARIABLE, "pN", caption="pass | dist")
    pane = _DistModelPane(plot, VARIABLE, "pN",
                          FitContext(db_path, [f"{i}.ibw" for i in range(len(data))],
                                     "pass | dist"))
    return plot, pane


def _gmm_pane():
    rng = np.random.default_rng(4)
    xy = np.vstack([rng.normal([80.0, 60.0], [3.0, 4.0], size=(15, 2)),
                    rng.normal([160.0, 130.0], [5.0, 6.0], size=(10, 2))])
    axes = AxisLabels("Length", "Force", "nm", "pN")
    scatter = _ScatterPane(xy, axes, "pass | gmm")
    pane = _GmmModelPane(scatter, xy, axes,
                         FitContext("catalog.db", [f"{i}.ibw" for i in range(len(xy))],
                                    "pass | gmm"))
    return scatter, pane


def _button_texts(pane):
    return [b.text() for b in pane.findChildren(QPushButton)]


def _quiet_dialogs(monkeypatch):
    """No progress window and no bootstrap, so a fit runs without waiting."""
    class _Prog:
        cancelled = False

        def __init__(self, *_a, **_k): pass
        def tick(self, *_a): pass
        def close(self): pass

    monkeypatch.setattr(dfw, "CancelableProgress", _Prog)
    monkeypatch.setattr(dfw, "bootstrap_fit_ci", lambda *_a, **_k: None)


# -- (a) no save button ---------------------------------------------------------

def test_the_distribution_fit_window_has_no_save_button():
    _, pane = _dist_pane()
    assert not [t for t in _button_texts(pane) if "Save" in t], _button_texts(pane)


def test_the_gmm_fit_window_has_no_save_button():
    _, pane = _gmm_pane()
    assert not [t for t in _button_texts(pane) if "Save" in t], _button_texts(pane)


# -- (b) nothing is loaded from the catalog -------------------------------------

def test_the_distribution_fit_window_does_not_load_fits_left_in_the_catalog(tmp_path):
    path = str(tmp_path / "catalog.db")
    db.initialise(path)
    _insert_old_fits(path)
    _, pane = _dist_pane(path)
    assert pane._cmp_tbl.rowCount() == 0


# -- (c) clearing the session history -------------------------------------------

def test_clear_session_history_empties_the_distribution_comparison_table(monkeypatch):
    _quiet_dialogs(monkeypatch)
    _, pane = _dist_pane()
    pane._add_peak()
    pane._fit()
    pane._fit()
    assert pane._cmp_tbl.rowCount() == 2
    pane._clear_session_history()
    assert pane._cmp_tbl.rowCount() == 0


def test_clear_session_history_empties_the_gmm_comparison_table():
    _, pane = _gmm_pane()
    pane._k_spin.setValue(2)
    pane._fit()
    pane._fit()
    assert pane._cmp_tbl.rowCount() == 2
    pane._clear_session_history()
    assert pane._cmp_tbl.rowCount() == 0


# -- (d) a new catalog -----------------------------------------------------------

def test_a_new_catalog_has_no_table_of_fits(tmp_path):
    path = str(tmp_path / "catalog.db")
    db.initialise(path)
    assert not {"distribution_fits", "gmm_fits"} & _tables(path)


# -- (e) a version 1 catalog with saved fits --------------------------------------

def test_upgrading_a_version_1_catalog_drops_its_fit_tables_and_keeps_the_rest(tmp_path):
    path = str(tmp_path / "catalog.db")
    db.initialise(path)
    _insert_old_fits(path)
    con = sqlite3.connect(path)
    with con:
        con.execute("INSERT INTO files (path, filename, curve_type, first_seen, "
                    "last_seen) VALUES ('/d/a.ibw', 'a.ibw', 'force_extension', 'x', 'x')")
        con.execute("PRAGMA user_version = 1")
    con.close()
    assert {"distribution_fits", "gmm_fits"} <= _tables(path)

    db.initialise(path)

    con = sqlite3.connect(path)
    try:
        assert con.execute("PRAGMA user_version").fetchone()[0] == db.CATALOG_VERSION
        assert con.execute("SELECT path FROM files").fetchall() == [("/d/a.ibw",)]
    finally:
        con.close()
    assert not {"distribution_fits", "gmm_fits"} & _tables(path)
