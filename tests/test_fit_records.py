# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A saved fit, either peaks fitted to one variable's distribution or a Gaussian
mixture model (GMM) fitted to two variables, is stored in full in the catalog
and read back unchanged.

What is checked:
(a) a distribution fit saves every field and the time it was made, with or
    without an experimentalist;
(b) a mixture-model fit saves every field, with its settings ("{}" when none
    are given) and its experimentalist;
(c) the saved-fit history of one variable, or of one pair of variables,
    returns exactly the rows saved for it, and none saved for another.
"""
import json
import sqlite3

from smfs_catalog import db

DIST = dict(
    variable="rupture_force", units="pN", n_values=120, n_peaks=2,
    model_label="2-peak Gaussian",
    params_json=json.dumps([{"name": "mu1", "value": 41.5}]),
    gof_json=json.dumps({"r2": 0.97}),
    fit_config_json=json.dumps({"n_bins": 30, "constrained": False}),
)
GMM = dict(
    x_variable="rupture_force", y_variable="loading_rate", n_values=80,
    k_components=2, cov_type="full",
    means_json=json.dumps([[1.0, 2.0], [3.0, 4.0]]),
    covs_json=json.dumps([[[1.0, 0.0], [0.0, 1.0]]] * 2),
    weights_json=json.dumps([0.4, 0.6]),
    gof_json=json.dumps({"bic": 12.5}),
)


# -- adapters: the only code that knows how the savers are called -----------

def _save_dist(catalog, **kw):
    db.save_distribution_fit(_records().DistFitRecord(**{**DIST, **kw}), catalog)


def _save_gmm(catalog, **kw):
    db.save_gmm_fit(_records().GmmFitRecord(**{**GMM, **kw}), catalog)


def _rows(catalog, table):
    conn = sqlite3.connect(catalog)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
    finally:
        conn.close()


def _records():
    from smfs_catalog import fit_records
    return fit_records


# -- what is saved, and what is read back --------------------------------------

def test_distribution_fit_row_has_every_column(catalog):
    _save_dist(catalog)
    (row,) = _rows(catalog, "distribution_fits")
    created = row.pop("created_at")
    assert len(created) == 19 and created[10] == "T"
    assert row == {**DIST, "id": 1, "experimentalist": ""}


def test_distribution_fit_keeps_experimentalist(catalog):
    _save_dist(catalog, experimentalist="alice")
    (row,) = _rows(catalog, "distribution_fits")
    assert row["experimentalist"] == "alice"


def test_gmm_fit_row_has_every_column_and_default_config(catalog):
    _save_gmm(catalog)
    (row,) = _rows(catalog, "gmm_fits")
    created = row.pop("created_at")
    assert len(created) == 19 and created[10] == "T"
    assert row == {**GMM, "id": 1, "fit_config_json": "{}",
                   "experimentalist": ""}


def test_gmm_fit_keeps_config_and_experimentalist(catalog):
    _save_gmm(catalog, fit_config_json='{"n_init": 5}', experimentalist="bob")
    (row,) = _rows(catalog, "gmm_fits")
    assert row["fit_config_json"] == '{"n_init": 5}'
    assert row["experimentalist"] == "bob"


def test_saved_distribution_fits_load_back_unchanged(catalog):
    _save_dist(catalog)
    _save_dist(catalog, variable="other")
    got = db.get_distribution_fits("rupture_force", catalog)
    assert [dict(r) for r in got] == _rows(catalog, "distribution_fits")[:1]
    assert json.loads(got[0]["params_json"]) == [{"name": "mu1", "value": 41.5}]


def test_saved_gmm_fits_load_back_unchanged(catalog):
    _save_gmm(catalog)
    _save_gmm(catalog, y_variable="other")
    got = db.get_gmm_fits("rupture_force", "loading_rate", catalog)
    assert [dict(r) for r in got] == _rows(catalog, "gmm_fits")[:1]
    assert json.loads(got[0]["weights_json"]) == [0.4, 0.6]
