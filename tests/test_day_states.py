# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The per-day analysis states behind the calendar.

Checked: the freshness rule (a file is new without an event row, fresh only when
parameters and a known code version both match, stale otherwise); each owner's
parameter set and signature, read without writing, equal to what the queue head
would get; and day_states counting, per day, the analysable, parseable, usable,
canonical files of a scope by the signature of their own owner; and, for a file
with an ensemble InvOLS applied, results stored under its ensemble key counting
as fresh, results under the bare signature as stale, until the ensemble is
reverted.
"""
import json

import pytest

import invols_synth as synth
from smfs_catalog import curve_analysis, db, provenance
from smfs_catalog import invols_store as store
from smfs_catalog.invols_stats import cache_key
from smfs_catalog.file_filter import FileFilter

CODE = "code-v1"
CT = "continuous_stretch"


# -- helpers ----------------------------------------------------------------

def add_file(catalog, name, *, day="2026-03-01", owner="alice", curve_type=CT,
             parse_ok=1, unusable=None, sha=None, folder="/data/run"):
    """Insert one file row; return its id."""
    conn = db.get_connection(catalog)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO files (path, filename, first_seen, last_seen, "
                "parse_ok, curve_type, measured_date, experimentalist, "
                "unusable_reason, content_sha256) "
                "VALUES (?, ?, 'x', 'x', ?, ?, ?, ?, ?, ?)",
                (f"{folder}/{name}", name, parse_ok, curve_type, day, owner,
                 unusable, sha))
            return cur.lastrowid
    finally:
        conn.close()


def add_profile(catalog, owner, params):
    conn = db.get_connection(catalog)
    try:
        with conn:
            conn.execute(
                "INSERT INTO experimentalist_profiles "
                "(experimentalist, params_json, updated_at) VALUES (?, ?, 'x')",
                (owner, json.dumps(params)))
    finally:
        conn.close()


def profile_rows(catalog):
    conn = db.get_connection(catalog)
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT * FROM experimentalist_profiles ORDER BY experimentalist")]
    finally:
        conn.close()


def result(catalog, file_id, params_json, code):
    db.write_analysis_result(file_id, "event", 1.0, params_json, code, catalog)


def null_code_result(catalog, file_id, params_json):
    conn = db.get_connection(catalog)
    try:
        with conn:
            conn.execute(
                "INSERT INTO analysis_results (file_id, analysis_type, value, "
                "params_json, code_version, computed_at) "
                "VALUES (?, 'event', 1.0, ?, NULL, 'x')", (file_id, params_json))
    finally:
        conn.close()


def states(catalog, signatures, code=CODE, flt=None, conn=None):
    return db.day_states(signatures, code, catalog, flt,
                         curve_types=curve_analysis.analysable_curve_types(),
                         conn=conn)


def counts(fresh=0, stale=0, new=0):
    return {"fresh": fresh, "stale": stale, "new": new}


# -- freshness rule ---------------------------------------------------------

def test_freshness_label_names_every_class():
    assert db.FRESHNESS_LABEL == {"fresh": "up to date",
                                  "stale": "stale params",
                                  "new": "not analysed"}
    assert set(db.FRESHNESS_LABEL) == set(db.QUEUE_FRESHNESS)


def test_queue_freshness_with_a_code_version(catalog):
    ids = [add_file(catalog, f"f{i}.ibw") for i in range(4)]
    result(catalog, ids[0], "P", CODE)           # fresh
    result(catalog, ids[1], "OTHER", CODE)       # params differ
    result(catalog, ids[2], "P", "code-v0")      # code differs
    db.enqueue_files(ids, catalog)               # ids[3] has no result
    out = db.queue_freshness("P", CODE, catalog)
    assert out == {ids[0]: "fresh", ids[1]: "stale",
                   ids[2]: "stale", ids[3]: "new"}


def test_queue_freshness_without_a_code_version_has_nothing_fresh(catalog):
    a = add_file(catalog, "a.ibw")
    b = add_file(catalog, "b.ibw")
    c = add_file(catalog, "c.ibw")
    result(catalog, a, "P", CODE)
    null_code_result(catalog, b, "P")            # matching params, NULL code
    db.enqueue_files([a, b, c], catalog)
    out = db.queue_freshness("P", None, catalog)
    assert out == {a: "stale", b: "stale", c: "new"}


# -- owner parameter sets and signatures ------------------------------------

def test_analysable_curve_types():
    assert curve_analysis.analysable_curve_types() == frozenset({CT})


def test_owner_param_sets_match_load_analysis_params_for_each_head(catalog):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})
    add_profile(catalog, "bob", {"spectral_cutoff_hz": 900.0})
    sets = db.owner_param_sets(catalog)
    assert {"alice", "bob", "Default"} <= set(sets)
    for owner in ("alice", "bob", "Default"):
        fid = add_file(catalog, f"{owner}.ibw",
                       owner=None if owner == "Default" else owner)
        db.clear_analysis_queue(catalog)
        db.enqueue_files([fid], catalog)
        assert db.load_analysis_params(catalog) == sets[owner]
    assert sets["alice"] != sets["bob"]


def test_owner_signatures_match_current_signature_for_the_queue_head(catalog):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})  # partial
    add_profile(catalog, "bob", {"spectral_cutoff_hz": 900.0})
    sigs, code = curve_analysis.owner_signatures(catalog)   # before any fill-in
    for owner in ("alice", "bob"):
        fid = add_file(catalog, f"{owner}.ibw", owner=owner)
        db.clear_analysis_queue(catalog)
        db.enqueue_files([fid], catalog)
        head_sig, head_code = curve_analysis.current_signature(catalog)
        assert sigs[owner] == head_sig
        assert code == head_code
    assert sigs["alice"] != sigs["bob"]


def test_owner_without_profile_is_served_by_default(catalog):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})
    sigs, _ = curve_analysis.owner_signatures(catalog)
    assert "carol" not in sigs
    assert "Default" in sigs
    fid = add_file(catalog, "carol.ibw", owner="carol")
    db.enqueue_files([fid], catalog)
    assert curve_analysis.current_signature(catalog)[0] == sigs["Default"]


def test_owner_signatures_are_the_pipeline_all_params(catalog):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})
    sets = db.owner_param_sets(catalog)
    sigs, code = curve_analysis.owner_signatures(catalog)
    assert set(sigs) == set(sets)
    for owner, p in sets.items():
        assert sigs[owner] == curve_analysis.pipeline_params_from(p).all_params
    from smfs_catalog.provenance import cache_version
    assert code == cache_version()


# -- reads only -------------------------------------------------------------

def test_owner_param_sets_and_day_states_write_nothing(catalog):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})  # partial
    add_file(catalog, "a.ibw", owner="alice")
    before = profile_rows(catalog)

    conn = db.get_connection(catalog)
    try:
        db.owner_param_sets(catalog, conn=conn)
        assert conn.total_changes == 0
        states(catalog, {"alice": "S", "Default": "S"}, conn=conn)
        assert conn.total_changes == 0
    finally:
        conn.close()
    assert profile_rows(catalog) == before

    db.owner_param_sets(catalog)
    states(catalog, {"alice": "S", "Default": "S"})
    assert profile_rows(catalog) == before


# -- day_states -------------------------------------------------------------

def test_day_states_counts_fresh_stale_new_on_one_day(catalog):
    f = add_file(catalog, "f.ibw")
    s = add_file(catalog, "s.ibw")
    s2 = add_file(catalog, "s2.ibw")
    add_file(catalog, "n.ibw")
    result(catalog, f, "P", CODE)
    result(catalog, s, "OTHER", CODE)
    result(catalog, s2, "P", "code-v0")
    sigs = {"alice": "P", "Default": "P"}
    assert states(catalog, sigs) == {"2026-03-01": counts(1, 2, 1)}


def test_day_states_without_a_code_version_has_nothing_fresh(catalog):
    f = add_file(catalog, "f.ibw")
    result(catalog, f, "P", CODE)
    sigs = {"alice": "P", "Default": "P"}
    assert states(catalog, sigs, code=None) == {"2026-03-01": counts(0, 1, 0)}


def test_day_states_returns_all_three_keys_per_day(catalog):
    add_file(catalog, "a.ibw", day="2026-03-01")
    add_file(catalog, "b.ibw", day="2026-03-02")
    out = states(catalog, {"alice": "P", "Default": "P"})
    assert set(out) == {"2026-03-01", "2026-03-02"}
    for day in out.values():
        assert set(day) == {"fresh", "stale", "new"}


def test_day_states_default_owner_for_null_and_empty_experimentalist(catalog):
    a = add_file(catalog, "a.ibw", owner=None)
    b = add_file(catalog, "b.ibw", owner="")
    c = add_file(catalog, "c.ibw", owner="alice")
    result(catalog, a, "D", CODE)
    result(catalog, b, "D", CODE)
    result(catalog, c, "D", CODE)
    sigs = {"alice": "A", "Default": "D"}
    # a and b are judged by Default's signature, c by alice's.
    assert states(catalog, sigs) == {"2026-03-01": counts(2, 1, 0)}


def test_day_states_unknown_owner_falls_back_to_default(catalog):
    a = add_file(catalog, "a.ibw", owner="carol")
    result(catalog, a, "D", CODE)
    assert states(catalog, {"alice": "A", "Default": "D"}) == {
        "2026-03-01": counts(1, 0, 0)}


@pytest.mark.parametrize("head_owner", ["alice", "bob"])
def test_day_states_judge_each_file_by_its_own_owner(catalog, head_owner):
    add_profile(catalog, "alice", {"spectral_cutoff_hz": 1500.0})
    add_profile(catalog, "bob", {"spectral_cutoff_hz": 900.0})
    a = add_file(catalog, "a.ibw", owner="alice")
    b = add_file(catalog, "b.ibw", owner="bob")
    sigs, code = curve_analysis.owner_signatures(catalog)
    assert sigs["alice"] != sigs["bob"]
    result(catalog, a, sigs["alice"], code or CODE)   # fresh for alice
    result(catalog, b, sigs["alice"], code or CODE)   # bob's file under alice's
    head = a if head_owner == "alice" else b
    rest = b if head_owner == "alice" else a
    db.clear_analysis_queue(catalog)
    db.enqueue_files([head], catalog)
    db.enqueue_files([rest], catalog)
    out = db.day_states(sigs, code or CODE, catalog,
                        curve_types=curve_analysis.analysable_curve_types())
    assert out == {"2026-03-01": counts(fresh=1, stale=1)}


def test_day_states_skips_unusable_duplicate_unparsed_and_other_types(catalog):
    add_file(catalog, "unusable.ibw", day="2026-04-01", unusable="bad")
    add_file(catalog, "orig.ibw", day="2026-04-02", sha="abc")     # canonical
    add_file(catalog, "copy.ibw", day="2026-04-03", sha="abc")     # duplicate
    add_file(catalog, "unparsed.ibw", day="2026-04-04", parse_ok=0)
    add_file(catalog, "clamp.ibw", day="2026-04-05", curve_type="force_clamp")
    add_file(catalog, "unk.ibw", day="2026-04-06", curve_type="unknown")
    out = states(catalog, {"alice": "P", "Default": "P"})
    assert out == {"2026-04-02": counts(new=1)}


def test_day_states_ignores_files_without_a_measured_date(catalog):
    add_file(catalog, "none.ibw", day=None)
    add_file(catalog, "empty.ibw", day="")
    assert states(catalog, {"alice": "P", "Default": "P"}) == {}


def test_day_states_users_scope_narrows(catalog):
    add_file(catalog, "a.ibw", owner="alice", day="2026-05-01")
    add_file(catalog, "b.ibw", owner="bob", day="2026-05-02")
    out = states(catalog, {"alice": "P", "bob": "P", "Default": "P"},
                 flt=FileFilter(users=["alice"]))
    assert out == {"2026-05-01": counts(new=1)}


def test_day_states_ignores_the_scope_date_range(catalog):
    add_file(catalog, "a.ibw", day="2026-05-01")
    add_file(catalog, "b.ibw", day="2026-05-02")
    out = states(catalog, {"alice": "P", "Default": "P"},
                 flt=FileFilter(date_from="2099-01-01"))
    assert set(out) == {"2026-05-01", "2026-05-02"}
    out = states(catalog, {"alice": "P", "Default": "P"},
                 flt=FileFilter(date_to="2000-01-01"))
    assert set(out) == {"2026-05-01", "2026-05-02"}


def test_day_states_search_scope_works_on_a_read_only_connection(catalog):
    add_file(catalog, "a.ibw", day="2026-05-01", folder="/data/lysozyme")
    add_file(catalog, "b.ibw", day="2026-05-02", folder="/data/titin")
    sigs = {"alice": "P", "Default": "P"}
    conn = db.connect_read_only(catalog)
    try:
        out = states(catalog, sigs, flt=FileFilter(search="lysozyme"),
                     conn=conn)
        assert out == {"2026-05-01": counts(new=1)}
        both = states(catalog, sigs, flt=FileFilter(search="lysozyme,titin"),
                      conn=conn)
        assert set(both) == {"2026-05-01", "2026-05-02"}
    finally:
        conn.close()


def test_read_only_connection_registers_path_matches(catalog):
    add_file(catalog, "a.ibw", folder="/data/lysozyme")
    conn = db.connect_read_only(catalog)
    try:
        n = conn.execute(
            "SELECT COUNT(*) FROM files WHERE path_matches(path, 'lysozyme')"
        ).fetchone()[0]
    finally:
        conn.close()
    assert n == 1


# -- files with an ensemble InvOLS applied ----------------------------------

@pytest.fixture
def pinned_code(monkeypatch):
    """The code identity is pinned, as the invOLS store tests do, so applying
    an ensemble works without a git checkout."""
    monkeypatch.setattr(provenance, "cache_version", lambda: "test-build")
    # the store judges an own fit current only under the running code version,
    # and invols_synth writes its slope rows under synth.CODE
    monkeypatch.setattr(store, "cache_version", lambda: synth.CODE,
                        raising=False)


def ensemble_catalog(tmp_path):
    """Three analysable files on days 1, 2 and 3 of March, owner alice, each
    with an instrument invOLS and an own slope. Files 1 and 2 get an ensemble
    (members 1-3); file 3 stays on its own fit. Returns (db_path, ids)."""
    files = [{"instrument": 199.14, "slope": s, "curve_type": CT}
             for s in (-0.95, -1.0, -1.05)]
    db_path, ids = synth.make_catalog(tmp_path, files)
    conn = db.get_connection(db_path)
    try:
        with conn:
            for n, fid in enumerate(ids, start=1):
                conn.execute(
                    "UPDATE files SET parse_ok = 1, measured_date = ?, "
                    "experimentalist = 'alice' WHERE id = ?",
                    (f"2026-03-0{n}", fid))
    finally:
        conn.close()
    synth.stamp_fit_key(db_path, ids)       # slopes current, so members count
    request = store.EnsembleRequest(tuple(ids), tuple(ids[:2]), "all", None,
                                    store.fit_settings_now(db_path))
    store.apply_ensemble(request, db_path)
    return db_path, ids


def owner_signature_and_code(db_path):
    sigs, code = curve_analysis.owner_signatures(db_path)
    return sigs, code


def test_day_states_count_an_ensemble_file_fresh_under_its_ensemble_key(
        tmp_path, pinned_code):
    """A file whose ensemble InvOLS is applied and whose events were computed
    under it must show as up to date in the date picker; if the picker compared
    the bare signature only, every such day would show stale and Joseph would
    re-run analysis he has already done. A file with no ensemble must still be
    fresh under the bare signature, and an ensemble file whose result sits
    under the bare signature (computed before the ensemble) must show stale."""
    db_path, ids = ensemble_catalog(tmp_path)
    sigs, code = owner_signature_and_code(db_path)
    sig = sigs["alice"]
    divisor = db.ensemble_divisors(ids, db_path=db_path)
    assert set(divisor) == {ids[0], ids[1]}
    key = cache_key(sig, divisor[ids[0]])
    assert key != sig
    result(db_path, ids[0], key, code)     # ensemble file, ensemble key
    result(db_path, ids[1], sig, code)     # ensemble file, bare signature
    result(db_path, ids[2], sig, code)     # no ensemble, bare signature
    out = states(db_path, sigs, code=code)
    assert out == {"2026-03-01": counts(fresh=1),
                   "2026-03-02": counts(stale=1),
                   "2026-03-03": counts(fresh=1)}


def test_day_states_count_a_reverted_ensemble_file_stale(
        tmp_path, pinned_code):
    """After an ensemble is reverted to the file's own fit, results computed
    under the ensemble no longer describe it: the day must turn stale so
    Joseph re-analyses it, not stay green on numbers from the old InvOLS."""
    db_path, ids = ensemble_catalog(tmp_path)
    sigs, code = owner_signature_and_code(db_path)
    key = cache_key(sigs["alice"], db.ensemble_divisors(
        ids, db_path=db_path)[ids[0]])
    result(db_path, ids[0], key, code)
    assert states(db_path, sigs, code=code)["2026-03-01"] == counts(fresh=1)
    assert store.apply_own([ids[0]], db_path) == 1
    assert states(db_path, sigs, code=code)["2026-03-01"] == counts(stale=1)
