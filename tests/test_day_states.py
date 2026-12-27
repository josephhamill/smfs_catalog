# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The calendar's per-day states agree with the analysis queue's states.

A stored result is up to date ("fresh") when its parameter signature and code
version equal the ones in force, stale when either differs, and "new" when the
file has no result.  The queue and the calendar judge files by this one rule.
The queue judges every queued file against the set of the owner at its head;
the calendar judges each file against its own owner's set, so the two agree on
the files of the owner heading the queue.

What is checked:
(a) queue_freshness gives fresh, stale (parameters), stale (code), new, and
    never fresh when the stored or the current code version is missing, since
    the fast path serves nothing without one;
(b) the signature the calendar holds for the owner heading the queue is the
    signature the queue itself uses, including for an owner whose profile
    holds only a few keys and for an owner with no profile at all, whose files
    are judged under Default's signature;
(c) reading the owners' parameter sets and the day counts writes nothing, also
    through a read-only connection;
(d) day_states counts fresh, stale and new files per day, each file under its
    own owner's signature whoever heads the queue;
(e) unusable files, duplicate copies, parse failures, files without a date and
    curve types without an analysis pipeline are left out, and a day holding
    only such files is absent;
(f) a scope narrows the counts, its date range is ignored, and a path search
    works through a read-only connection;
(g) the curve types with an analysis pipeline are those whose lane is not the
    placeholder lane;
(h) a profile holding a value its parameter cannot take raises an error that
    names its owner, so the calendar says whose profile to fix.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smfs_catalog import curve_analysis as _ca
from smfs_catalog import db as _db
from smfs_catalog.file_filter import FileFilter

CODE = "test-code"
STRETCH = "continuous_stretch"
EVENT = ("continuous_stretch",)


def _add(db, name, owner, date, curve_type=STRETCH, sha=None, unusable=None,
         parse_ok=1, folder="/data/run"):
    """Insert one file row and return its id."""
    path = _db.normalize_path(f"{folder}/{name}")
    conn = _db.get_connection(db)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO files (path, filename, experimentalist, curve_type,"
                " measured_date, content_sha256, unusable_reason, parse_ok,"
                " first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?,'t','t')",
                (path, name, owner, curve_type, date, sha, unusable, parse_ok))
            return cur.lastrowid
    finally:
        conn.close()


def _result(db, file_id, params, code=CODE):
    """Store an event result by hand, so a NULL code version is possible."""
    conn = _db.get_connection(db)
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO analysis_results (file_id, analysis_type,"
                " value, params_json, code_version, computed_at)"
                " VALUES (?, 'event', 1.0, ?, ?, 't')", (file_id, params, code))
    finally:
        conn.close()


def _profile(db, owner, **updates):
    """Store a profile for `owner`: Default's complete set with `updates`."""
    base = _db.profile_defaults()
    base.update(updates)
    _db.set_experimentalist_profile(owner, json.dumps(base), db)


def _partial_profile(db, owner, **keys):
    """Store a profile holding only `keys`."""
    _db.set_experimentalist_profile(owner, json.dumps(keys), db)


def _queue(db, *file_ids):
    _db.clear_analysis_queue(db)
    for fid in file_ids:
        _db.enqueue_files([fid], db)


def _sigs(db):
    return _ca.owner_signatures(db)[0]


def test_queue_freshness_fresh_stale_new(catalog):
    a = _add(catalog, "a.ibw", "Amy", "2026-01-01")
    b = _add(catalog, "b.ibw", "Amy", "2026-01-01")
    c = _add(catalog, "c.ibw", "Amy", "2026-01-01")
    d = _add(catalog, "d.ibw", "Amy", "2026-01-01")
    e = _add(catalog, "e.ibw", "Amy", "2026-01-01")
    _result(catalog, a, '{"p": 1}', "v1")
    _result(catalog, b, '{"p": 2}', "v1")      # parameters differ
    _result(catalog, c, '{"p": 1}', "v0")      # code differs
    _result(catalog, e, '{"p": 1}', None)      # no stored code version
    _queue(catalog, a, b, c, d)
    got = _db.queue_freshness('{"p": 1}', "v1", catalog)
    assert got == {a: "fresh", b: "stale", c: "stale", d: "new"}
    _queue(catalog, a, e)
    assert _db.queue_freshness('{"p": 1}', None, catalog) == {
        a: "stale", e: "stale"}
    assert _db.queue_freshness('{"p": 1}', "v1", catalog) == {
        a: "fresh", e: "stale"}


def test_no_code_version_is_never_up_to_date(catalog):
    sig = _sigs(catalog)["Default"]
    f1 = _add(catalog, "1.ibw", None, "2026-02-01")
    f2 = _add(catalog, "2.ibw", None, "2026-02-01")
    _result(catalog, f1, sig, None)
    _result(catalog, f2, sig, CODE)
    assert _db.day_states({"Default": sig}, None, catalog, curve_types=EVENT) == {
        "2026-02-01": {"fresh": 0, "stale": 2, "new": 0}}


def test_a_broken_profile_names_its_owner(catalog):
    _db.set_experimentalist_profile("Zed", '{"roi_window_pts": NaN}', catalog)
    with pytest.raises(ValueError, match="Zed"):
        _db.owner_param_sets(catalog)


def test_freshness_labels_cover_the_states():
    assert _db.FRESHNESS_LABEL == {
        "fresh": "up to date", "stale": "stale params", "new": "not analysed"}


def test_owner_signature_is_the_queues_signature(catalog):
    _profile(catalog, "Default", var_window_ms=4.0)
    _partial_profile(catalog, "Amy", spectral_cutoff_hz=1234.0,
                     baseline_anchor_nm=33.0)
    _partial_profile(catalog, "Dana", spectral_cutoff_hz=777.0)
    fa = _add(catalog, "a.ibw", "Amy", "2026-01-01")
    fd = _add(catalog, "d.ibw", "Dana", "2026-01-01")
    for head, owner in ((fa, "Amy"), (fd, "Dana")):
        _queue(catalog, head)
        assert _db.active_param_owner(catalog) == owner
        sigs, code = _ca.owner_signatures(catalog)     # before current_signature
        want_sig, want_code = _ca.current_signature(catalog)
        assert sigs[owner] == want_sig
        assert code == want_code
    assert sigs["Amy"] != sigs["Dana"]


def test_owner_without_profile_uses_default(catalog):
    _profile(catalog, "Default", var_window_ms=4.0, spectral_cutoff_hz=999.0)
    fe = _add(catalog, "e.ibw", "Eve", "2026-01-01")
    _queue(catalog, fe)
    sigs, code = _ca.owner_signatures(catalog)         # before current_signature
    assert "Eve" not in sigs and "Default" in sigs
    _result(catalog, fe, sigs["Default"], CODE)
    assert _db.day_states(sigs, CODE, catalog, curve_types=EVENT) == {
        "2026-01-01": {"fresh": 1, "stale": 0, "new": 0}}
    assert _ca.current_signature(catalog)[0] == sigs["Default"]


def _profile_rows(conn):
    return conn.execute(
        "SELECT * FROM experimentalist_profiles ORDER BY experimentalist"
    ).fetchall()


def test_reading_states_writes_nothing(catalog):
    _profile(catalog, "Amy", spectral_cutoff_hz=1234.0)
    fa = _add(catalog, "a.ibw", "Amy", "2026-01-01")
    _add(catalog, "e.ibw", "Eve", "2026-01-02")
    _queue(catalog, fa)
    sigs = _sigs(catalog)
    conn = _db.get_connection(catalog)
    try:
        before = [tuple(r) for r in _profile_rows(conn)]
        start = conn.total_changes
        sets = _db.owner_param_sets(catalog, conn=conn)
        _db.day_states(sigs, CODE, catalog, curve_types=EVENT, conn=conn)
        assert conn.total_changes == start == 0
        assert [tuple(r) for r in _profile_rows(conn)] == before
    finally:
        conn.close()
    assert {"Amy", "Default"} <= set(sets)
    ro = _db.connect_read_only(catalog)
    try:
        assert set(_db.owner_param_sets(catalog, conn=ro)) == set(sets)
        got = _db.day_states(sigs, CODE, catalog, curve_types=EVENT, conn=ro)
        assert got == {"2026-01-01": {"fresh": 0, "stale": 0, "new": 1},
                       "2026-01-02": {"fresh": 0, "stale": 0, "new": 1}}
    finally:
        ro.close()


def test_day_counts_over_several_days(catalog):
    sig = _sigs(catalog)["Default"]
    f1 = _add(catalog, "1.ibw", None, "2026-03-01")
    f2 = _add(catalog, "2.ibw", None, "2026-03-01")
    f3 = _add(catalog, "3.ibw", "", "2026-03-01")
    f4 = _add(catalog, "4.ibw", None, "2026-03-01")
    f5 = _add(catalog, "5.ibw", None, "2026-03-02")
    f6 = _add(catalog, "6.ibw", None, "2026-03-02")
    _result(catalog, f1, sig)
    _result(catalog, f2, sig)
    _result(catalog, f3, '{"old": 1}')                 # stale parameters
    _result(catalog, f5, sig, "other-code")            # stale code
    got = _db.day_states({"Default": sig}, CODE, catalog, curve_types=EVENT)
    assert got == {
        "2026-03-01": {"fresh": 2, "stale": 1, "new": 1},
        "2026-03-02": {"fresh": 0, "stale": 1, "new": 1},
    }


def test_each_file_is_judged_under_its_own_owner(catalog):
    _profile(catalog, "Amy", spectral_cutoff_hz=1111.0)
    _profile(catalog, "Dana", spectral_cutoff_hz=2222.0)
    fa = _add(catalog, "a.ibw", "Amy", "2026-04-01")
    fd = _add(catalog, "d.ibw", "Dana", "2026-04-01")
    fd2 = _add(catalog, "d2.ibw", "Dana", "2026-04-01")
    sigs = _sigs(catalog)
    assert sigs["Amy"] != sigs["Dana"]
    _result(catalog, fa, sigs["Amy"])
    _result(catalog, fd, sigs["Dana"])
    _result(catalog, fd2, sigs["Amy"])                 # Amy's signature on Dana's file
    _queue(catalog, fd)                                # the other owner heads the queue
    got = _db.day_states(sigs, CODE, catalog, curve_types=EVENT)
    assert got == {"2026-04-01": {"fresh": 2, "stale": 1, "new": 0}}


def test_files_that_are_not_counted(catalog):
    d = "2026-05-01"
    counted = _add(catalog, "ok.ibw", None, d, sha="same")
    _add(catalog, "dup.ibw", None, d, sha="same")      # higher id: not counted
    _add(catalog, "bad.ibw", None, d, unusable="no_data")
    _add(catalog, "hold.ibw", None, d, curve_type="stretch_hold")
    _add(catalog, "noparse.ibw", None, d, parse_ok=0)
    _add(catalog, "nodate.ibw", None, None)
    _add(catalog, "emptydate.ibw", None, "")
    only_junk = "2026-05-02"
    first = _add(catalog, "j1.ibw", None, only_junk, sha="other")
    assert first > counted
    conn = _db.get_connection(catalog)
    with conn:
        conn.execute("UPDATE files SET unusable_reason='x' WHERE id=?", (first,))
    conn.close()
    _add(catalog, "j2.ibw", None, only_junk, curve_type="image_ac")
    _add(catalog, "j3.ibw", None, only_junk, parse_ok=0)
    got = _db.day_states(_sigs(catalog), CODE, catalog, curve_types=EVENT)
    assert got == {d: {"fresh": 0, "stale": 0, "new": 1}}


def test_users_scope_narrows_and_dates_are_ignored(catalog):
    _add(catalog, "a.ibw", "Amy", "2026-06-01")
    _add(catalog, "d.ibw", "Dana", "2026-06-02")
    sigs = _sigs(catalog)
    new = {"fresh": 0, "stale": 0, "new": 1}
    got = _db.day_states(sigs, CODE, catalog, FileFilter(users=["Amy"]),
                         curve_types=EVENT)
    assert got == {"2026-06-01": new}
    got = _db.day_states(
        sigs, CODE, catalog,
        FileFilter(users=["Amy", "Dana"], date_from="2026-06-02",
                   date_to="2026-06-02"),
        curve_types=EVENT)
    assert got == {"2026-06-01": new, "2026-06-02": new}


def test_search_scope_works_on_a_read_only_connection(catalog):
    _add(catalog, "a.ibw", "Amy", "2026-07-01", folder="/data/alpha")
    _add(catalog, "b.ibw", "Amy", "2026-07-02", folder="/data/beta")
    sigs = _sigs(catalog)
    ro = _db.connect_read_only(catalog)
    try:
        got = _db.day_states(sigs, CODE, catalog, FileFilter(search="alpha"),
                             curve_types=EVENT, conn=ro)
    finally:
        ro.close()
    assert got == {"2026-07-01": {"fresh": 0, "stale": 0, "new": 1}}


def test_analysable_curve_types():
    got = _ca.analysable_curve_types()
    assert got == frozenset({"continuous_stretch"})
    for key, lane in _ca.MODALITY_PIPELINES.items():
        assert (key in got) == (lane is not _ca._lane_no_pipeline_yet), key


def test_no_curve_types_gives_no_days(catalog):
    _add(catalog, "a.ibw", "Amy", "2026-08-01")
    assert _db.day_states(_sigs(catalog), CODE, catalog, curve_types=()) == {}
