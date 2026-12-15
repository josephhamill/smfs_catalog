# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The variable registry (smfs_catalog/variables.py) is the one list of the
per-curve variables the app offers in its tables, plots and hit criteria, and
the one way to fetch their values for a set of curves.

What is checked:
(a) each variable is read from the right store, and all three stores are
    offered; nothing on the list of non-variables is offered, nor the stored
    results of a contour-length fit the app does not run (wlc_l_c_nm and the
    like) beside the segment fit's values; the dashboard queue names each
    variable as the registry does; every variable offered
    has a description, and its unit from the list of quantities;
(b) a missing value is reported as missing (None, or NaN in a column), and
    columns of values stay aligned with their curves;
(c) the measurement time is the full timestamp when there is one, else the
    date, else missing, and is offered as an ordinary variable;
(d) asking for an unknown file column is an error, never an empty value; the
    lookup takes many files at once and skips unknown ones;
(e) the hit criteria read the same values as the stored results and the
    per-curve segment rows give, and split the curves into the same hits and
    non-hits.

Then: a variable's name carries no unit, and its label shows the unit once,
on a plot axis too; the variables come in the display order, and a saved order
keeps a new variable beside its group; a hidden column stays hidden for the
whole catalog and can be shown again.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from smfs_catalog import db as _db
from smfs_catalog import variables as _vars
from smfs_catalog import criteria_gate as _gate

import tmpdirs

DB = os.path.join(tmpdirs.mkdtemp(), "vars.db")
_db.initialise(DB)

FULL = _db.normalize_path("/tank/testdata/vars/full.ibw")      # every source populated
SPARSE = _db.normalize_path("/tank/testdata/vars/sparse.ibw")  # analysis result only
BARE = _db.normalize_path("/tank/testdata/vars/bare.ibw")      # nothing but the row
ALL    = [FULL, SPARSE, BARE]

_conn = _db.get_connection(DB)
with _conn:
    for path, k, at, date in (
        (FULL,   42.5, "2026-07-01 09:30:00", "2026-07-01"),
        (SPARSE, None, None,                  "2026-07-02"),
        (BARE,   None, None,                  None),
    ):
        _conn.execute(
            "INSERT INTO files (path, filename, first_seen,"
            " last_seen, event, experimentalist, spring_constant_pn_nm,"
            " measured_at, measured_date)"
            " VALUES (?,?,datetime('now'),datetime('now'),'event','sam',?,?,?)",
            (path, os.path.basename(path), k, at, date))
    for path, val in ((FULL, 1.25), (SPARSE, 2.5)):
        fid = _conn.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()[0]
        _conn.execute(
            "INSERT INTO analysis_results (file_id, analysis_type, value,"
            " params_json, code_version, computed_at)"
            " VALUES (?,'baseline_rms',?,'{}','test',datetime('now'))", (fid, val))
    # A real upgraded catalog can still contain these retired result rows.
    # Their presence, rather than their absence from a synthetic DB, is what
    # the exclusion contract needs to survive.
    fid = _conn.execute("SELECT id FROM files WHERE path=?", (FULL,)).fetchone()[0]
    for key in ("wlc_l_c_nm", "wlc_l_p_nm", "wlc_l_c_err", "wlc_l_p_err",
                "rupture_force_pn", "baseline_r2", "invols_r2"):
        _conn.execute(
            "INSERT INTO analysis_results (file_id, analysis_type, value,"
            " params_json, code_version, computed_at)"
            " VALUES (?,?,1.0,'{}','legacy',datetime('now'))", (fid, key))
_conn.close()

# Criteria use the active queue cohort's owner. Establish the cohort this file
# claims to test instead of relying on an implicit per-file profile.
_db.enqueue_files([_db.get_file_id(path, DB) for path in ALL], DB)


# ── (a) routing ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key, source", [
    ("seg_l_c_nm",            _vars.SOURCE_SEGMENT),
    ("seg_edge_pinned",       _vars.SOURCE_SEGMENT),
    ("baseline_rms",          _vars.SOURCE_ANALYSIS),
    ("snapoff_piezo_nm",      _vars.SOURCE_ANALYSIS),
    ("spring_constant_pn_nm", _vars.SOURCE_FILE),
    (_vars.TIME_KEY,          _vars.SOURCE_FILE),
])
def test_every_key_routes_to_the_right_store(key, source):
    """seg_* CANNOT be served by the analysis_results query — it follows the
    live segment selection and any manual override — so a mis-route reads as
    'this curve has no value', silently, for the most interesting half of the
    catalog."""
    assert _vars.source_of(key) == source


def test_all_three_sources_are_offered():
    got = {v.source for v in _vars.available(ALL, DB)}
    assert got == {_vars.SOURCE_SEGMENT, _vars.SOURCE_ANALYSIS, _vars.SOURCE_FILE}


def test_nothing_in_not_a_variable_is_ever_offered():
    """The dead, the plumbing and the misleading, in one place.

    Written as a loop over the real set rather than as a handful of named
    keys, because the first attempt at this exclusion was a hand-written copy
    that invented two key names not in the database (`event_verdict`,
    `is_event`) and missed all fifteen real ones — including `event`, which
    has 132,453 rows. A test naming keys by hand could have made the same
    mistake and still passed.
    """
    keys = {v.key for v in _vars.available(ALL, DB)}
    assert not (keys & _vars.NOT_A_VARIABLE)


def test_a_key_is_shown_under_exactly_one_name():
    """The queue header and the scatter dropdown name a key the same way:
    both are the registry's `Name (unit)`."""
    pytest.importorskip("PyQt6.QtWidgets")
    from smfs_catalog import dashboard_window as _dash
    divergent = {
        key: (label, _vars.labelled(key))
        for key, label in _dash._QUEUE_DERIVED
        if label != _vars.labelled(key)
    }
    assert not divergent, (
        "queue header != registry label for:\n  "
        + "\n  ".join(f"{k}: {q!r} vs {r!r}" for k, (q, r) in divergent.items())
    )


def test_every_offered_variable_says_what_it_means():
    """A variable with no description reaches a dropdown as a bare label and a
    tooltip that says nothing — which is how rupture_dx_nm came to be read as
    the extension.  Offering a number without a definition is what this
    register exists to prevent."""
    undescribed = [v.key for v in _vars.available(ALL, DB) if not v.description]
    assert not undescribed, f"offered with no description: {undescribed}"


def test_the_dead_fitter_a_columns_can_never_be_plotted_beside_the_live_ones():
    """wlc_l_c_nm is Fitter A's contour length: fit to the RAW retract
    (sawtooth noise), one event per curve, on a cache key of frozen literals
    that never invalidated. It was deleted and its rows are
    frozen at that date. seg_l_c_nm is the SAME physical quantity measured
    correctly. Offering both puts a corpse on an axis beside the living thing
    under near-identical names, which is worse than offering neither."""
    keys = {v.key for v in _vars.available(ALL, DB)}
    for dead in ("wlc_l_c_nm", "wlc_l_p_nm", "wlc_l_c_err", "wlc_l_p_err",
                 "rupture_force_pn"):
        assert dead not in keys
    assert "seg_l_c_nm" in keys and "seg_l_p_nm" in keys and "seg_force_pN" in keys


def test_units_come_from_quantities_never_declared_here():
    from smfs_catalog import quantities as _q
    for v in _vars.available(ALL, DB):
        assert v.unit == _q.unit_of(v.key)


def test_every_offered_variable_is_an_explicit_quantity():
    """GENERIC keeps an unknown value renderable, but an offered variable is
    part of the public UI and must not silently acquire an unknown/blank unit."""
    from smfs_catalog import quantities as _q
    missing = [v.key for v in _vars.available(ALL, DB)
               if v.key not in _q.QUANTITIES]
    assert not missing


# ── (b) missing means present-and-None, never absent ─────────────────────────

def test_a_missing_value_is_none_not_a_missing_key():
    """A caller must be able to tell 'measured as nothing' from 'I forgot to
    ask'. An absent key silently reads as the first."""
    got = _vars.values(ALL, ["baseline_rms", "spring_constant_pn_nm"], DB)
    for path in ALL:
        rp = _db.normalize_path(path)
        assert set(got[rp]) == {"baseline_rms", "spring_constant_pn_nm"}
    assert got[_db.normalize_path(FULL)]["baseline_rms"] == 1.25
    assert got[_db.normalize_path(BARE)]["baseline_rms"] is None
    assert got[_db.normalize_path(SPARSE)]["spring_constant_pn_nm"] is None


def test_columns_are_aligned_with_the_paths_and_nan_where_missing():
    """Aligned by construction is the point: masking per-array rather than
    per-pair slides one axis against the other and confidently correlates the
    wrong curves together."""
    order, cols = _vars.columns(ALL, ["baseline_rms", "spring_constant_pn_nm"], DB)
    assert order == [_db.normalize_path(p) for p in ALL]
    assert cols["baseline_rms"][0] == 1.25
    assert np.isnan(cols["baseline_rms"][2])
    assert cols["spring_constant_pn_nm"][0] == 42.5
    assert np.isnan(cols["spring_constant_pn_nm"][1])
    assert all(a.shape == (len(ALL),) for a in cols.values())


# ── (c) acquisition time ─────────────────────────────────────────────────────

def test_time_prefers_the_full_timestamp_and_falls_back_to_the_date():
    """measured_at is second-resolution; measured_date is the day-only
    fallback for files not yet re-scanned with time capture. Preferring the
    wrong one silently quantises every drift fit to 24-hour steps."""
    got = _vars.values(ALL, [_vars.TIME_KEY], DB)
    full   = got[_db.normalize_path(FULL)][_vars.TIME_KEY]
    sparse = got[_db.normalize_path(SPARSE)][_vars.TIME_KEY]
    bare   = got[_db.normalize_path(BARE)][_vars.TIME_KEY]
    import datetime as _dt
    assert full == _dt.datetime(2026, 7, 1, 9, 30, 0).timestamp()
    assert sparse == _dt.datetime(2026, 7, 2).timestamp()
    assert np.isnan(bare), "no date at all must be NaN, never epoch zero"


def test_time_is_an_ordinary_variable_so_drift_is_a_special_case():
    """Drift is the registry with x = time. If time ever stops being offered,
    the drift fit becomes a second implementation of the same arithmetic."""
    keys = {v.key for v in _vars.available(ALL, DB)}
    assert _vars.TIME_KEY in keys
    assert next(v for v in _vars.available(ALL, DB) if v.key == _vars.TIME_KEY).is_time


# ── (d) get_file_columns refuses what it does not know ───────────────────────

def test_unknown_file_columns_raise_rather_than_read_as_missing():
    """These names reach an f-string in the SELECT. Beyond injection, a
    silently dropped column reads downstream as 'this file has no value',
    which is a quieter and worse kind of wrong."""
    with pytest.raises(ValueError):
        _db.get_file_columns([FULL], ["spring_constant_pn_nm", "nope"], DB)
    with pytest.raises(ValueError):
        _db.get_file_columns([FULL], ["1); DROP TABLE files;--"], DB)


def test_get_file_columns_is_bulk_and_skips_unknown_paths():
    got = _db.get_file_columns(ALL + ["/tank/nope.ibw"],
                               ["spring_constant_pn_nm"], DB)
    assert set(got) == {_db.normalize_path(p) for p in ALL}
    assert _db.get_file_columns([], ["spring_constant_pn_nm"], DB) == {}
    assert _db.get_file_columns(ALL, [], DB) == {}


# ── (e) THE ONE THAT MATTERS: the gate did not change ────────────────────────

def test_the_gate_reads_exactly_what_its_own_routing_used_to_read():
    """criteria_gate._values now delegates to variables.values. It decides
    which curves are hits, so 'equivalent' has to be checked, not assumed.

    This reproduces the pre-delegation implementation inline and compares.
    """
    from smfs_catalog.roi_pipeline import (
        SEG_SUMMARY_KEYS, SEG_SUMMARY_FIELD, read_segment_select,
        segment_summary_bulk,
    )

    def _old_values(event_paths, checked, db_path):
        plain = [k for k in checked if k not in SEG_SUMMARY_KEYS]
        segk  = [k for k in checked if k in SEG_SUMMARY_KEYS]
        out = {_db.normalize_path(p): {} for p in event_paths}
        if plain:
            derived = _db.get_derived_results_bulk_latest(event_paths, plain, db_path)
            for rp in out:
                d = derived.get(rp, {})
                for k in plain:
                    e = d.get(k)
                    out[rp][k] = e[0] if e is not None else None
        if segk:
            seg = segment_summary_bulk(event_paths, read_segment_select(db_path), db_path)
            for rp in out:
                d = seg.get(rp, {})
                for k in segk:
                    out[rp][k] = d.get(SEG_SUMMARY_FIELD[k])
        return out

    checked = ["baseline_rms", "seg_l_c_nm", "seg_force_pN", "seg_n_segments"]
    assert _gate._values(ALL, checked, DB) == _old_values(ALL, checked, DB)


def test_the_gate_still_produces_the_same_hit_split():
    """The end-to-end version of the above — the answer the app actually
    acts on."""
    _db.set_threshold("baseline_rms", 1.0, 2.0, "Baseline RMS", "sam", DB)
    cls = _gate.classify(ALL, DB)
    hits, non_hits = cls.population(_gate.HIT), cls.population(_gate.NON_HIT)
    assert _db.normalize_path(FULL) in hits           # 1.25, in bounds
    assert _db.normalize_path(SPARSE) in non_hits     # 2.5, out of bounds
    assert _db.normalize_path(BARE) in non_hits       # missing -> non-hit


def test_no_registered_name_carries_a_unit():
    """Units live in quantities.py; a name that spells one out shows it twice
    wherever the unit is added from the registry."""
    names = {**_vars._FILE_COLUMNS, **_vars._ANALYSIS_LABELS, **_vars._SEG_LABELS}
    with_unit = {k: n for k, n in names.items() if "(" in n}
    assert not with_unit, f"names carrying a unit — drop it, quantities.py owns it: {with_unit}"


def test_labelled_joins_the_name_and_the_registered_unit():
    assert _vars.labelled("seg_force_pN") == "Seg Force (pN)"
    assert _vars.labelled("seg_x_rupture_nm") == "Seg rupture extension (nm)"
    # A count has no unit, so it is the name alone — never "ROI Segments ()".
    assert _vars.labelled("seg_n_segments") == "ROI Segments"


def test_an_axis_shows_its_unit_exactly_once():
    """Built the way the Explore Events scatter builds its axes."""
    pytest.importorskip("PyQt6.QtWidgets")
    import sys
    import pyqtgraph as pg
    from PyQt6.QtWidgets import QApplication
    from smfs_catalog import style
    from smfs_catalog.qt_utils import set_si_label

    _app = QApplication.instance() or QApplication(sys.argv)
    plot = pg.PlotWidget()
    try:
        for key, unit in (("seg_x_rupture_nm", "nm"), ("seg_force_pN", "pN")):
            set_si_label(plot, "bottom", style.mathify(_vars.label(key)), key=key, si=False)
            text = plot.getAxis("bottom").labelString()
            assert text.count(f"({unit})") == 1, text
    finally:
        plot.deleteLater()


def test_offered_variables_follow_the_display_order():
    offered = [v.key for v in _vars.available(ALL, DB)]
    ordered = [k for k in offered if k in _vars.DISPLAY_ORDER]
    assert ordered == [k for k in _vars.DISPLAY_ORDER if k in offered]
    assert offered[:len(ordered)] == ordered


def test_a_hidden_column_is_stored_catalog_wide_and_can_be_shown_again():
    assert _vars.hidden_columns(DB) == frozenset()
    _vars.set_column_shown("seg_tau", False, DB)
    _vars.set_column_shown("seg_z_max", False, DB)
    assert _vars.hidden_columns(DB) == {"seg_tau", "seg_z_max"}
    _vars.set_column_shown("seg_tau", True, DB)
    assert _vars.hidden_columns(DB) == {"seg_z_max"}
    _vars.set_column_shown("seg_z_max", True, DB)


def test_a_saved_order_keeps_new_variables_beside_their_group():
    default = list(_vars.DISPLAY_ORDER)
    assert _vars.display_order(DB) == tuple(default)
    # Saved before seg_z_max existed, with seg_tau dragged to the front.
    saved = ["seg_tau"] + [k for k in default if k not in ("seg_tau", "seg_z_max")]
    _vars.set_display_order(saved, DB)
    got = list(_vars.display_order(DB))
    assert got[0] == "seg_tau"
    prev = default[default.index("seg_z_max") - 1]
    assert got.index("seg_z_max") == got.index(prev) + 1
    assert sorted(got) == sorted(default)
    offered = [v.key for v in _vars.available(ALL, DB)]
    assert offered[0] == "seg_tau"
    _vars.set_display_order(default, DB)
