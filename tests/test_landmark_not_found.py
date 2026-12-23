# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A contact or snap-off that is not found is stored as missing, never as the end
of the trace.  A search that found nothing but reported the last sample would
be stored as a measured landmark: it would fake Contact->snap-off and every
landmark measured from it, and hide a curve with no snap-off from the
no-snap-off check.

The curves are the two malformed ones of curve_factory.MALFORMED_VARIANTS, with
default parameters.  no_contact is one_rupture whose approach is as quiet off
the surface as on it; no_snapoff is a flat approach with a retract as quiet off
the surface as on it.

What is checked:
(a) A curve with no snap-off is a non-event with a NaN snap-off and a finite
    contact, and the ROI stage never runs for it.
(b) A curve with no contact is still an event: NaN contact, finite snap-off,
    rupture and onset.
(c) On a catalog analysed as the app's worker does it, for the six VARIANTS
    and the two malformed curves: the verdicts are the expected ones;
    Contact found is 0 for no_contact and 1 for the other seven; the missing
    landmarks are NULL rows; variables.values gives Contact->snap-off None and
    Contact found 0 for no_contact.
(d) A second analysis of the same file with the same cache identity reads the
    stored outcome, missing landmarks included, without searching again.
(e) A trace-end value stored under an older code version is overwritten with
    NULL by the new analysis, so it no longer reads back.
(f) Contact found is registered as a per-curve variable: offered, labelled,
    described, counted in whole numbers, and placed after Contact->snap-off.
(g) The criterion "Contact found >= 1" makes the curve with no contact a
    non-hit and a curve with contact a hit.
"""
import math

import numpy as np
import pytest

import curve_factory as cf
from smfs_catalog import criteria_gate, curve_analysis as ca, db, quantities, variables
from smfs_catalog.analysis_params import AnalysisParams

MALFORMED = list(cf.MALFORMED_VARIANTS)
ALL_VARIANTS = list(cf.VARIANTS) + MALFORMED
NON_EVENTS = {"flat", "no_snapoff"}
NOT_PUBLISHED = ("unanalysed", "unusable", "unavailable")
CONTACT_FOUND_DESCRIPTION = (
    "Whether contact with the surface was found on approach (1 = found, 0 = not "
    "found). The curve is analysed either way, but a missing contact suggests a "
    "malformed trace; a bound of at least 1 excludes such curves.")


def _params():
    return ca.pipeline_params_from(AnalysisParams())


def _add_file(db_path: str, name: str) -> tuple[str, int]:
    raw = f"/data/session/{name}.ibw"
    db.upsert_file(
        {"path": raw, "filename": f"{name}.ibw",
         "first_seen": "2026-01-01T00:00:00", "last_seen": "2026-01-01T00:00:00",
         "parse_ok": 1, "curve_type": "continuous_stretch"}, db_path)
    stored = db.normalize_path(raw)
    return stored, db.get_file_id(stored, db_path)


def _row(db_path: str, file_id: int, key: str):
    """(exists, value) of the stored analysis row `key` of a file."""
    conn = db.get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT value FROM analysis_results WHERE file_id = ? AND analysis_type = ?",
            (file_id, key)).fetchone()
    finally:
        conn.close()
    return (row is not None), (None if row is None else row["value"])


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """(db_path, {variant: stored path}, {variant: file id}, {variant: verdict})."""
    folder = tmp_path_factory.mktemp("landmark_not_found")
    db_path = str(folder / "catalog.db")
    db.initialise(db_path)
    paths, ids = {}, {}
    for variant in ALL_VARIANTS:
        paths[variant], ids[variant] = _add_file(db_path, variant)
    variant_of = {path: variant for variant, path in paths.items()}

    db.enqueue_files(list(ids.values()), db_path)
    verdicts = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("smfs_catalog.curve_analysis.load_force_curve",
                   lambda p: cf.make_curve(variant_of[db.normalize_path(p)]))
        for variant in ALL_VARIANTS:
            verdict, _ = ca.analyse_file(ids[variant], paths[variant], db_path)
            verdicts[variant] = verdict
            if verdict not in NOT_PUBLISHED:
                db.set_event(ids[variant], verdict, db_path)
    return db_path, paths, ids, verdicts


def _refuse_to_search(monkeypatch):
    """Both contact searches raise: a call to either is a search that should not happen."""
    def refuse(*args, **kwargs):
        raise AssertionError("a contact search ran")
    monkeypatch.setattr("smfs_catalog.signal_processing.find_begin_in_contact", refuse)
    monkeypatch.setattr("smfs_catalog.signal_processing.find_end_in_contact", refuse)


def test_a_curve_with_no_snapoff_is_a_non_event_before_the_roi_stage():
    result, stage1 = ca.analyse_curve(cf.make_curve("no_snapoff"), _params())
    assert not result.event
    assert math.isnan(result.snapoff_z)
    assert math.isfinite(result.contact_z)
    assert stage1.snapoff_idx is None
    assert stage1.sigs is None
    assert stage1.mask_postsnap_idx is None


def test_a_curve_with_no_contact_is_still_an_event():
    result, _ = ca.analyse_curve(cf.make_curve("no_contact"), _params())
    assert result.event
    assert math.isnan(result.contact_z)
    for landmark in (result.snapoff_z, result.rupture_z, result.onset_z):
        assert math.isfinite(landmark)


def test_the_catalog_gives_the_expected_verdicts(analysed):
    _, _, _, verdicts = analysed
    assert verdicts == {v: ("non_event" if v in NON_EVENTS else "event")
                        for v in ALL_VARIANTS}


def test_contact_found_is_stored_as_1_or_0(analysed):
    db_path, _, ids, _ = analysed
    for variant in ALL_VARIANTS:
        expected = 0.0 if variant == "no_contact" else 1.0
        assert _row(db_path, ids[variant], "contact_found") == (True, expected), variant


def test_a_missing_landmark_is_a_null_row(analysed):
    db_path, _, ids, _ = analysed
    assert _row(db_path, ids["no_contact"], "contact_piezo_nm") == (True, None)
    assert _row(db_path, ids["no_snapoff"], "snapoff_piezo_nm") == (True, None)
    assert _row(db_path, ids["no_snapoff"], "snapoff_idx") == (True, None)
    # the landmarks that were found are numbers
    found, value = _row(db_path, ids["no_contact"], "snapoff_piezo_nm")
    assert found and value is not None and math.isfinite(value)
    found, value = _row(db_path, ids["no_snapoff"], "contact_piezo_nm")
    assert found and value is not None and math.isfinite(value)


def test_variables_show_no_contact_as_missing_and_not_found(analysed):
    db_path, paths, _, _ = analysed
    shown = variables.values([paths["no_contact"]], ["contact_dx_nm", "contact_found"],
                             db_path)[paths["no_contact"]]
    assert shown["contact_dx_nm"] is None
    assert shown["contact_found"] == 0.0


def _same(a, b):
    np.testing.assert_equal(
        [a.event, a.contact_z, a.snapoff_z, a.rupture_z, a.onset_z],
        [b.event, b.contact_z, b.snapoff_z, b.rupture_z, b.onset_z])


@pytest.fixture(scope="module")
def cache_catalog(tmp_path_factory):
    folder = tmp_path_factory.mktemp("landmark_cache")
    db_path = str(folder / "catalog.db")
    db.initialise(db_path)
    return db_path


@pytest.mark.parametrize("variant", MALFORMED)
def test_a_stored_not_found_is_a_cache_hit(cache_catalog, monkeypatch, variant):
    db_path = cache_catalog
    _, file_id = _add_file(db_path, f"cache_{variant}")
    p = _params()
    cache = ca.CacheContext(db_path=db_path, code_ver="code-a", file_id=file_id, conn=None)
    curve = cf.make_curve(variant)
    first, _ = ca.analyse_curve(curve, p, cache=cache)   # searches for real
    assert _row(db_path, file_id, "contact_found")[0]
    _refuse_to_search(monkeypatch)
    second, _ = ca.analyse_curve(curve, p, cache=cache)
    _same(first, second)


def test_an_old_trace_end_landmark_is_overwritten(cache_catalog):
    db_path = cache_catalog
    path, file_id = _add_file(db_path, "old_fallback")
    p = _params()
    db.write_analysis_result(file_id, "contact_piezo_nm", 123.0, p.params_cd,
                             "code-old", db_path)
    assert variables.values([path], ["contact_piezo_nm"], db_path)[path][
        "contact_piezo_nm"] == 123.0
    ca.analyse_curve(cf.make_curve("no_contact"), p,
                     cache=ca.CacheContext(db_path, "code-new", file_id, None))
    assert variables.values([path], ["contact_piezo_nm"], db_path)[path][
        "contact_piezo_nm"] is None


def test_contact_found_is_registered_as_a_per_curve_variable(analysed):
    db_path, paths, _, _ = analysed
    offered = {v.key: v for v in variables.available(list(paths.values()), db_path)}
    assert "contact_found" in offered
    assert offered["contact_found"].label == "Contact found"
    assert offered["contact_found"].source == variables.SOURCE_ANALYSIS
    assert variables.label("contact_found") == "Contact found"

    quantity = quantities.get("contact_found")
    assert quantity.unit == quantities.COUNT
    assert quantity.decimals == 0
    assert quantity.integer is True
    assert variables.describe("contact_found") == CONTACT_FOUND_DESCRIPTION

    order = list(variables.DISPLAY_ORDER)
    assert order.index("contact_found") == order.index("contact_dx_nm") + 1


def test_the_contact_found_criterion_excludes_a_curve_with_no_contact(analysed):
    db_path, paths, _, _ = analysed
    owner = criteria_gate.active_owner(db_path)
    db.set_threshold("contact_found", 1.0, None, experimentalist=owner, db_path=db_path)
    try:
        cohort = [paths["no_contact"], paths["one_rupture"]]
        classified = criteria_gate.classify(cohort, db_path)
        assert classified.population(criteria_gate.NON_HIT) == [paths["no_contact"]]
        assert classified.population(criteria_gate.HIT) == [paths["one_rupture"]]
    finally:
        db.set_threshold("contact_found", None, None, experimentalist=owner, db_path=db_path)
