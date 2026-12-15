# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The analysis gives the recorded results on the synthetic curves.

Five synthetic curves are analysed under each of the three rupture algorithms,
and every result (events, segments, fits, the catalog's summary rows) is
compared with the record in tests/snapshots/recorded_curve_results.json.
tests/recorded_curve_results.py says what is recorded, what is left out and
how it is compared.  A result read back from the cache must equal the result
computed fresh.

RECORDED_REL_TOL is the fraction by which a number may differ from the recorded
one.  It is set above what another computer's rounding does to these results
(1.5 in a million) and far below any change in a force, length or threshold
that could be seen.

Known: the case two_outer_events/muggeo_segmented can fail on another computer
with no change to the code.  Rounding in the last digits of the deflection can
decide whether its first segment gets a Muggeo fit at all.  On Windows it gets
none, so that case is expected to fail there (curve_factory.ROUNDING_DECIDES);
it still runs, and a pass shows as "xpassed".
"""
import json
import sys

import pytest

import curve_factory as cf
import recorded_curve_results as snap
from smfs_catalog import db

RECORDED_REL_TOL = 1e-5


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    """Everything recorded now: one catalog, all 15 cases, the summaries."""
    path = str(tmp_path_factory.mktemp("recorded") / "catalog.db")
    db.initialise(path)   # the same throwaway catalog the `catalog` fixture builds
    return snap.to_json_data(snap.collect_all(path))


@pytest.fixture(scope="module")
def recorded():
    return json.loads(snap.SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _assert_same(now, then):
    where = snap.first_difference(now, then, rel_tol=RECORDED_REL_TOL)
    assert where is None, f"output changed (now != recorded) at {where}"


def test_the_snapshot_covers_every_case(collected, recorded):
    assert sorted(recorded["cases"]) == sorted(snap._case_labels())
    assert sorted(collected["cases"]) == sorted(recorded["cases"])


def _cases():
    rounding_decides = "/".join(cf.ROUNDING_DECIDES)
    on_windows = pytest.mark.xfail(sys.platform == "win32", strict=False,
                                   reason=cf.ROUNDING_DECIDES_REASON)
    return [pytest.param(label, marks=on_windows) if label == rounding_decides else label
            for label in snap._case_labels()]


@pytest.mark.parametrize("label", _cases())
def test_case_output_is_unchanged(label, collected, recorded):
    _assert_same(collected["cases"][label], recorded["cases"][label])


def test_segment_summary_is_unchanged(collected, recorded):
    _assert_same(collected["summary"], recorded["summary"])


def test_cache_hit_returns_what_the_fresh_call_returned(collected):
    """Second (cached) call == first, for every case and both cached calls."""
    for label, out in collected["cases"].items():
        assert snap.first_difference(
            out["compute_cache_second"], out["compute_cache_first"]) is None, label
        assert snap.first_difference(
            out["compute_forced_on_conn"], out["compute_cache_first"]) is None, label


def test_calibrations_read_back_from_analyse_curve_rows_give_the_fresh_result(collected):
    """The real batch flow (offset, invOLS, snap-off all from cache) == no cache."""
    for label, out in collected["cases"].items():
        assert snap.first_difference(
            out["compute_after_analyse"], out["compute_no_cache"]) is None, label


@pytest.mark.parametrize("a, b", [
    (True, 1), (1, True), (False, 0), (None, 0), (0, None), ("1", 1), (None, "None"),
])
def test_the_comparison_tells_apart_values_that_are_equal_but_of_another_kind(a, b):
    assert snap.first_difference(a, b) is not None


def _curve_record(value, sha="a"):
    """A long array as the snapshot stores it, with one sample set to `value`."""
    return {"ndarray": {"shape": [17000], "sha256": sha,
                        "head": [{"float": repr(value)}], "max": {"float": "9.0"}}}


def test_the_tolerance_accepts_rounding_and_refuses_a_real_change():
    then = _curve_record(100.0, sha="a")
    rounding, change = _curve_record(100.0001, sha="b"), _curve_record(100.01, sha="b")
    assert snap.first_difference(rounding, then, rel_tol=RECORDED_REL_TOL) is None
    assert "head[0]" in snap.first_difference(change, then, rel_tol=RECORDED_REL_TOL)
    assert snap.first_difference(rounding, then) is not None, "exact without a tolerance"


@pytest.mark.parametrize("now, then", [
    ({"float": "nan"}, {"float": "1.0"}), ({"float": "1.0"}, 1),
    (3, 4), ("wlc", "fjc"), (True, 1),
])
def test_the_tolerance_is_for_floats_only(now, then):
    assert snap.first_difference(now, then, rel_tol=RECORDED_REL_TOL) is not None


def test_the_comparison_accepts_identical_leaves_and_nan_strings():
    same = {"dict": [["k", [True, 1, "x", None, {"float": "nan"}]]]}
    assert snap.first_difference(same, json.loads(json.dumps(same))) is None
