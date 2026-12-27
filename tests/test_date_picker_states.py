# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The date picker colours each calendar day, and completes each list line, by the
analysis state of that day's files, worked out in a background thread.

The states come from db.day_states (tested in test_day_states.py); this file
checks what the dialog does with them, on the catalog of analysed curves in
analysed_catalog.py: three files on each of two dates.

What is checked:
(a) until the states arrive the list shows the dates and their file counts, as
    before, and each data day is bold with no colour;
(b) once they arrive each list line reads the day's counts of up to date,
    stale and not analysed files, with the files left out of those counts
    named, and each data day's background colour and tooltip follow the same
    counts; shown for the real counts of the catalog and for crafted counts
    that give an orange day and a grey one; each list line also carries its
    full text as a tooltip, since the list may cut it off; and the date the
    calendar has selected is drawn in its state colour, with no selection
    highlight, and a selected day without data looks like an unselected one;
    every coloured day, Saturday and Sunday included, writes its number in the
    app's ink colour, not Qt's red for weekends, which is unreadable on the
    state colours;
(c) day_state and count_line give the right state and line for each mix of
    counts, with thousands separators;
(d) closing the dialog while the read is still running stops the read at once
    and leaves no thread running, and shows no failure, also when the close
    comes while no query is running and the next query starts afterwards;
    a dialog destroyed without being closed, during a read, stops the read and
    does not abort the program;
(e) a read that fails shows "Day states failed: <type>: <message>" under the
    calendar.
"""
import threading
import time

import pytest
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

import analysed_catalog
from smfs_catalog import crashlog, curve_analysis, db, style
from smfs_catalog.date_picker_dialog import DatePickerDialog, count_line, day_state
from smfs_catalog.scope import scope_to_query

PER_DATE = {d: analysed_catalog.DATES.count(d) for d in sorted(set(analysed_catalog.DATES))}
WORKING_TEXT = "Working out each day's analysis state\u2026"
FRESH_LABELS = (db.FRESHNESS_LABEL["fresh"], db.FRESHNESS_LABEL["stale"],
                db.FRESHNESS_LABEL["new"])


def _shown(dlg):
    dlg.show()
    QApplication.processEvents()
    return dlg


def _list_texts(dlg):
    return [dlg._list.item(i).text() for i in range(dlg._list.count())]


def _arrived(dlg):
    """Wait for the worker to finish, then deliver its signal."""
    assert dlg._worker.wait(10000)
    QApplication.processEvents()


def _format(dlg, ds):
    y, m, d = (int(x) for x in ds.split("-"))
    return dlg._cal.dateTextFormat(QDate(y, m, d))


def _real_states(db_path):
    conn = db.connect_read_only(db_path)
    try:
        signatures, code_version = curve_analysis.owner_signatures(db_path, conn=conn)
        return db.day_states(signatures, code_version, db_path, scope_to_query({}),
                             curve_types=curve_analysis.analysable_curve_types(), conn=conn)
    finally:
        conn.close()


def _fake_states(monkeypatch, result):
    monkeypatch.setattr(db, "day_states", lambda *a, **k: result)


def _check_states_shown(dlg, states):
    assert _list_texts(dlg) == [count_line(ds, n, states.get(ds, {}))
                                for ds, n in PER_DATE.items()]
    for ds, n in PER_DATE.items():
        counts = states.get(ds, {})
        fmt = _format(dlg, ds)
        want = style.DAY_STATE_COLOUR[day_state(counts)]
        assert fmt.background().color().name() == want.lower(), ds
        assert fmt.toolTip() == count_line(ds, n, counts), ds


# ── (a) before the states arrive ─────────────────────────────────────────────

def test_before_the_states_arrive_the_list_shows_the_dates_and_file_counts(
        analysed, monkeypatch):
    release = threading.Event()

    def blocked(*args, **kwargs):
        release.wait(10)
        return {}

    monkeypatch.setattr(db, "day_states", blocked)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        assert _list_texts(dlg) == [f"{d}    ({n:,} files)" for d, n in PER_DATE.items()]
        assert dlg._state_line.text() == WORKING_TEXT
        for ds in PER_DATE:
            fmt = _format(dlg, ds)
            assert fmt.fontWeight() == QFont.Weight.Bold
            assert fmt.background().style() == Qt.BrushStyle.NoBrush
    finally:
        release.set()
        dlg.close()


# ── (b) after they arrive ────────────────────────────────────────────────────

def test_the_list_and_calendar_follow_the_catalogs_day_states(analysed):
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        states = _real_states(analysed[0])
        assert states, "the fixture catalog has analysed files, so some day has a state"
        _check_states_shown(dlg, states)
    finally:
        dlg.close()


def test_a_day_with_some_files_left_out_is_orange_and_a_day_with_none_counted_is_grey(
        analysed, monkeypatch):
    first, second = list(PER_DATE)
    states = {first: {"fresh": 1, "stale": 1, "new": 0}}
    _fake_states(monkeypatch, states)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        _check_states_shown(dlg, states)
        assert _list_texts(dlg)[0].endswith(" \u00b7 1 left out")
        assert _list_texts(dlg)[1].endswith(" \u00b7 3 left out")
        assert _format(dlg, first).background().color().name() == \
            style.DAY_STATE_COLOUR["stale"].lower()
        assert _format(dlg, second).background().color().name() == \
            style.DAY_STATE_COLOUR["none"].lower()
    finally:
        dlg.close()


def test_each_list_line_carries_its_full_text_as_a_tooltip(analysed, monkeypatch):
    states = {list(PER_DATE)[0]: {"fresh": 1, "stale": 1, "new": 0}}
    _fake_states(monkeypatch, states)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        assert _list_texts(dlg)
        for i in range(dlg._list.count()):
            item = dlg._list.item(i)
            assert item.toolTip() == item.text()
    finally:
        dlg.close()


def _cell_pixel(dlg, day):
    """The colour at the top-left corner of the calendar cell of that day of January 2026."""
    from PyQt6.QtWidgets import QTableView
    view = dlg._cal.findChild(QTableView)
    model = view.model()
    for row in range(model.rowCount()):
        for col in range(1, model.columnCount()):     # column 0 holds week numbers
            index = model.index(row, col)
            if row > 0 and str(index.data(Qt.ItemDataRole.DisplayRole)) == str(day):
                img = view.grab().toImage()
                ratio = img.devicePixelRatio()
                rect = view.visualRect(index)
                return img.pixelColor(int((rect.left() + 3) * ratio),
                                      int((rect.top() + 3) * ratio)).name()
    raise AssertionError(f"no cell for day {day}")


def test_the_selected_date_does_not_hide_its_state_colour(analysed, monkeypatch):
    first = list(PER_DATE)[0]
    _fake_states(monkeypatch, {first: {"fresh": 1, "stale": 1, "new": 0}})
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        dlg._cal.setSelectedDate(QDate(2026, 1, 1))
        QApplication.processEvents()
        assert _cell_pixel(dlg, 1) == style.DAY_STATE_COLOUR["stale"].lower()
        plain = _cell_pixel(dlg, 14)
        dlg._cal.setSelectedDate(QDate(2026, 1, 15))
        QApplication.processEvents()
        assert _cell_pixel(dlg, 15) == plain
    finally:
        dlg.close()


def test_every_coloured_day_writes_its_number_in_ink_weekends_included(analysed, monkeypatch):
    first, second = list(PER_DATE)
    _fake_states(monkeypatch, {first: {"fresh": 1, "stale": 1, "new": 0}})
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        weekend = dlg._cal.weekdayTextFormat(Qt.DayOfWeek.Saturday).foreground()
        assert weekend.color().name() != style.INK.lower(), \
            "Qt writes weekends in its own colour, which the day's format must override"
        for ds in (first, second):
            assert _format(dlg, ds).foreground().color().name() == style.INK.lower(), ds
    finally:
        dlg.close()


# ── (c) the rules ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("counts,state", [
    ({"fresh": 5, "stale": 0, "new": 0}, "fresh"),
    ({"fresh": 5}, "fresh"),
    ({"fresh": 2, "new": 1}, "new"),
    ({"fresh": 2, "stale": 1}, "stale"),
    ({"stale": 1, "new": 1}, "new"),
    ({"new": 4}, "new"),
    ({"stale": 4}, "stale"),
    ({}, "none"),
    ({"fresh": 0, "stale": 0, "new": 0}, "none"),
])
def test_day_state_is_the_least_up_to_date_state_of_the_days_files(counts, state):
    assert day_state(counts) == state


def test_count_line_names_each_state_and_the_files_left_out():
    assert FRESH_LABELS == ("up to date", "stale params", "not analysed")
    assert count_line("2026-01-01", 6, {"fresh": 3, "stale": 2, "new": 1}) == \
        "2026-01-01 \u00b7 6 files: 3 up to date \u00b7 2 stale params \u00b7 1 not analysed"
    assert count_line("2026-01-01", 6, {"fresh": 3, "stale": 1, "new": 1}) == \
        ("2026-01-01 \u00b7 6 files: 3 up to date \u00b7 1 stale params \u00b7 1 not analysed"
         " \u00b7 1 left out")
    assert count_line("2026-01-01", 3, {}) == \
        "2026-01-01 \u00b7 3 files: 0 up to date \u00b7 0 stale params \u00b7 0 not analysed" \
        " \u00b7 3 left out"


def test_count_line_uses_thousands_separators():
    assert count_line("2026-01-01", 12345, {"fresh": 12000, "stale": 300, "new": 10}) == \
        ("2026-01-01 \u00b7 12,345 files: 12,000 up to date \u00b7 300 stale params"
         " \u00b7 10 not analysed \u00b7 35 left out")


# ── (d) closing during a read ────────────────────────────────────────────────

def test_closing_during_a_read_stops_it_at_once(analysed, monkeypatch):
    started = threading.Event()

    def endless(*args, conn=None, **kwargs):
        started.set()
        return conn.execute(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
            "SELECT count(*) FROM c").fetchone()

    monkeypatch.setattr(db, "day_states", endless)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        assert started.wait(10)
        t0 = time.monotonic()
        dlg.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"closing took {elapsed:.2f} s"
        assert not dlg._worker.isRunning()
        QApplication.processEvents()
        assert "failed" not in dlg._state_line.text()
    finally:
        dlg._worker.cancel()
        dlg._worker.wait(10000)


def test_destroying_the_dialog_during_a_read_stops_the_read_without_aborting(
        analysed, monkeypatch):
    from PyQt6 import sip
    started = threading.Event()

    def endless(*args, conn=None, **kwargs):
        started.set()
        return conn.execute(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
            "SELECT count(*) FROM c").fetchone()

    monkeypatch.setattr(db, "day_states", endless)
    dlg = DatePickerDialog(analysed[0])
    assert started.wait(10)
    t0 = time.monotonic()
    sip.delete(dlg)           # no done(): Qt aborts the process if a thread still runs
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"destroying took {elapsed:.2f} s"


FINITE_QUERY_ROWS = 40_000_000    # about 7 s of SQL on the development machine


def test_closing_between_two_queries_stops_the_next_one_at_once(analysed, monkeypatch):
    started = threading.Event()

    def signatures(*args, **kwargs):
        started.set()
        time.sleep(0.3)               # no SQL runs now: an interrupt finds nothing to stop
        return {"Default": "x"}, "v"

    def finite(*args, conn=None, **kwargs):
        return conn.execute(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c "
            f"WHERE x < {FINITE_QUERY_ROWS}) SELECT count(*) FROM c").fetchone()

    monkeypatch.setattr(curve_analysis, "owner_signatures", signatures)
    monkeypatch.setattr(db, "day_states", finite)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        assert started.wait(10)
        t0 = time.monotonic()
        dlg.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"closing took {elapsed:.2f} s"
        assert not dlg._worker.isRunning()
        QApplication.processEvents()
        assert "failed" not in dlg._state_line.text()
    finally:
        dlg._worker.cancel()
        dlg._worker.wait(20000)


# ── (e) a failing read ───────────────────────────────────────────────────────

def test_a_failing_read_is_shown_under_the_calendar(analysed, monkeypatch):
    monkeypatch.setattr(crashlog, "log_handled", lambda *a, **k: None)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(db, "day_states", boom)
    dlg = _shown(DatePickerDialog(analysed[0]))
    try:
        _arrived(dlg)
        assert dlg._state_line.text() == "Day states failed: RuntimeError: boom"
    finally:
        dlg.close()
