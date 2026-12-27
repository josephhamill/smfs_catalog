# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The catalog of analysed curves that the window tests open on, built by the
app's own code.

Six files are registered, one per synthetic curve in curve_factory
(one_rupture, two_rupture, noisy_two_rupture, two_outer_events,
rising_two_rupture, flat), given a temperature and an analyte, and analysed as
the app's worker does: queued, analysed, and the verdict published.  Only the
reading of the curve file is replaced, by the synthetic curve of that file.
Five files come out as events and the flat one as a non-event; build asserts
that, so a failure there says the catalog is wrong, not a window.  Three files
are measured on each of two dates.  No file has an experimentalist.

The `analysed` fixture in conftest.py builds it once per test file.
"""
import pytest

import curve_factory as cf
from smfs_catalog import curve_analysis, db

# one file per variant, in this order, and its measured date: three files on each date
VARIANT_ORDER = ["one_rupture", "two_rupture", "noisy_two_rupture",
                 "two_outer_events", "rising_two_rupture", "flat"]
DATES = ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"]
NOT_PUBLISHED = ("unanalysed", "unusable", "unavailable")


def build(folder):
    """(db_path, stored paths in order, {stored path: variant}, event paths)."""
    db_path = str(folder / "catalog.db")
    db.initialise(db_path)

    paths, variant_of, ids = [], {}, []
    for variant, date in zip(VARIANT_ORDER, DATES):
        raw = f"/data/session/{variant}.ibw"
        db.upsert_file(
            {"path": raw, "filename": f"{variant}.ibw",
             "first_seen": "2026-01-01T00:00:00", "last_seen": "2026-01-01T00:00:00",
             "parse_ok": 1, "curve_type": "continuous_stretch", "analyte": "titin",
             "measured_date": date}, db_path)
        stored = db.normalize_path(raw)
        paths.append(stored)
        variant_of[stored] = variant
        ids.append(db.get_file_id(stored, db_path))
        db.write_file_metadata(ids[-1], {"ThermalTemperature": 298.15}, db_path)

    db.enqueue_files(ids, db_path)
    verdicts = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("smfs_catalog.curve_analysis.load_force_curve",
                   lambda p: cf.make_curve(variant_of[db.normalize_path(p)]))
        for file_id, path in zip(ids, paths):
            verdict, _ = curve_analysis.analyse_file(file_id, path, db_path)
            verdicts[variant_of[path]] = verdict
            if verdict not in NOT_PUBLISHED:
                db.set_event(file_id, verdict, db_path)

    assert verdicts == {v: ("non_event" if v == "flat" else "event") for v in VARIANT_ORDER}
    event_paths = [p for p in paths if variant_of[p] != "flat"]
    return db_path, paths, variant_of, event_paths
