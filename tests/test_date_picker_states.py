# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The date picker colours each day of its calendar by the analysis state of that
day's files.

Checked: the rule that turns a day's counts into one state and the count line
written for a day; the dialog opening at once with the plain file-count lines
and its working line, then showing the count lines, tooltips and day colours
when the states arrive; closing, cancelling and destroying the dialog while a
read is running stopping the read and its thread; a dialog nobody closed being
freed and stopping its read; a failed read reported in the dialog with the
list still usable; today's date drawn in its state colour, a coloured day's
number in the ink colour, and an uncoloured today following the theme; weekend
numbers drawn like weekday numbers; one impossible date not clearing the other
days' colours, and a range with an impossible end keeping its valid dates; the
legend; and the dashboard button's tooltip.
"""
import gc
import json
import sqlite3
import threading
import time
import weakref

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import QApplication, QGridLayout, QLabel, QPushButton, QTableView, QVBoxLayout

from smfs_catalog import crashlog, curve_analysis, db, style
from smfs_catalog.date_picker_dialog import (
    DatePickerDialog, _DayStateWorker, count_line, day_state)

CT = "continuous_stretch"

# A query that runs for many seconds unless it is interrupted.
SLOW_QUERY = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c "
              "WHERE x < 300000000) SELECT max(x) FROM c")

WORKING = "Working out each day's analysis state…"


# -- helpers ----------------------------------------------------------------

def add_file(catalog, name, *, day, owner="alice", curve_type=CT,
             unusable=None, folder="/data/run"):
    """Insert one file row; return its id."""
    conn = db.get_connection(catalog)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO files (path, filename, first_seen, last_seen, "
                "parse_ok, curve_type, measured_date, experimentalist, "
                "unusable_reason) "
                "VALUES (?, ?, 'x', 'x', 1, ?, ?, ?, ?)",
                (f"{folder}/{name}", name, curve_type, day, owner, unusable))
            return cur.lastrowid
    finally:
        conn.close()


def result(catalog, file_id, params_json, code):
    db.write_analysis_result(file_id, "event", 1.0, params_json, code, catalog)


def fresh_file(catalog, name, day):
    """A file analysed with its owner's current signature and code version."""
    fid = add_file(catalog, name, day=day)
    sigs, code = curve_analysis.owner_signatures(catalog)
    result(catalog, fid, sigs["Default"], code)
    return fid


def stale_file(catalog, name, day):
    fid = add_file(catalog, name, day=day)
    _, code = curve_analysis.owner_signatures(catalog)
    result(catalog, fid, json.dumps({"not": "the owner's parameters"}), code)
    return fid


def expected_states(catalog):
    sigs, code = curve_analysis.owner_signatures(catalog)
    return db.day_states(sigs, code, catalog,
                         curve_types=curve_analysis.analysable_curve_types())


def mixed_catalog(catalog):
    """Days covering fresh, stale, new and none, plus a day with files left out."""
    fresh_file(catalog, "f1.ibw", "2026-03-01")
    stale_file(catalog, "s1.ibw", "2026-03-02")
    add_file(catalog, "n1.ibw", day="2026-03-03")
    add_file(catalog, "u1.ibw", day="2026-03-04", unusable="bad")
    add_file(catalog, "i1.ibw", day="2026-03-05", curve_type="image_ac")
    fresh_file(catalog, "f2.ibw", "2026-03-06")
    add_file(catalog, "u2.ibw", day="2026-03-06", unusable="bad")
    expected = expected_states(catalog)
    assert {d: day_state(c) for d, c in expected.items()} == {
        "2026-03-01": "fresh", "2026-03-02": "stale", "2026-03-03": "new",
        "2026-03-06": "fresh"}
    return expected


def _wait_for_states(dlg, timeout=10):
    """Process events until the dialog's worker has finished and its signals arrived."""
    deadline = time.monotonic() + timeout
    while not dlg._worker.isFinished():
        if time.monotonic() > deadline:
            pytest.fail(f"the day-state worker did not finish within {timeout} s")
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()


def _close(dlg):
    if not sip.isdeleted(dlg):
        dlg.close()
        QApplication.processEvents()


def _spy(worker):
    ready, failed = [], []
    worker.ready.connect(ready.append)
    worker.failed.connect(failed.append)
    return ready, failed


def _bg(dlg, ds):
    qd = DatePickerDialog._qdate(ds)
    return dlg._cal.dateTextFormat(qd).background().color().name()


def _tip(dlg, ds):
    return dlg._cal.dateTextFormat(DatePickerDialog._qdate(ds)).toolTip()


def _list_lines(dlg):
    return [dlg._list.item(i).text() for i in range(dlg._list.count())]


def _blocking_fake(started, interrupted, completed=None):
    """A day_states that runs a slow bounded query on the connection it is given."""
    def fake(signatures, code_version, db_path, flt=None, *, curve_types,
             conn=None):
        started.set()
        try:
            conn.execute(SLOW_QUERY).fetchone()
        except sqlite3.OperationalError:
            interrupted.set()
            raise
        if completed is not None:
            completed.set()
        return {}
    return fake


# -- day_state ---------------------------------------------------------------

def test_day_state_all_fresh_is_fresh():
    assert day_state({"fresh": 3, "stale": 0, "new": 0}) == "fresh"


def test_day_state_fresh_and_new_is_new():
    assert day_state({"fresh": 2, "stale": 0, "new": 1}) == "new"


def test_day_state_fresh_and_stale_is_stale():
    assert day_state({"fresh": 2, "stale": 1, "new": 0}) == "stale"


def test_day_state_stale_and_new_is_new():
    assert day_state({"fresh": 0, "stale": 2, "new": 1}) == "new"


def test_day_state_none_is_none():
    assert day_state(None) == "none"


def test_day_state_all_zeros_is_none():
    assert day_state({"fresh": 0, "stale": 0, "new": 0}) == "none"


# -- count_line ---------------------------------------------------------------

def test_count_line_example_with_files_left_out():
    assert count_line("2026-03-01", 1234,
                      {"fresh": 1000, "stale": 100, "new": 30}) == (
        "2026-03-01 · 1,234 files: 1,000 up to date · 100 stale params · "
        "30 not analysed · 104 left out")


def test_count_line_without_files_left_out_has_no_left_out_part():
    line = count_line("2026-03-01", 6, {"fresh": 3, "stale": 2, "new": 1})
    assert line == ("2026-03-01 · 6 files: 3 up to date · 2 stale params · "
                    "1 not analysed")
    assert "left out" not in line


def test_count_line_uses_thousands_separators():
    line = count_line("2026-03-01", 12345,
                      {"fresh": 10000, "stale": 2000, "new": 345})
    assert line == ("2026-03-01 · 12,345 files: 10,000 up to date · "
                    "2,000 stale params · 345 not analysed")


def test_count_line_without_counts_leaves_every_file_out():
    assert count_line("2026-03-01", 7, None) == (
        "2026-03-01 · 7 files: 0 up to date · 0 stale params · "
        "0 not analysed · 7 left out")


# -- before the states arrive -------------------------------------------------

def test_list_shows_the_file_count_lines_while_the_states_are_worked_out(
        catalog, monkeypatch):
    mixed_catalog(catalog)
    gate = threading.Event()

    def blocked(signatures, code_version, db_path, flt=None, *, curve_types,
                conn=None):
        gate.wait(10)
        return {}

    monkeypatch.setattr("smfs_catalog.db.day_states", blocked)
    dlg = DatePickerDialog(catalog)
    try:
        dlg.show()
        QApplication.processEvents()
        counts = dict(db.get_distinct_dates(catalog, None))
        assert _list_lines(dlg) == [f"{ds}    ({n:,} files)"
                                    for ds, n in counts.items()]
        assert dlg._status.text() == WORKING
        gate.set()
        _wait_for_states(dlg)
    finally:
        gate.set()
        _close(dlg)


# -- after the states arrive --------------------------------------------------

def test_after_the_states_arrive_lines_tooltips_and_day_colours_show_them(
        catalog):
    expected = mixed_catalog(catalog)
    counts = dict(db.get_distinct_dates(catalog, None))
    dlg = DatePickerDialog(catalog)
    try:
        dlg.show()
        _wait_for_states(dlg)
        assert list(counts) == [dlg._list.item(i).data(Qt.ItemDataRole.UserRole)
                                for i in range(dlg._list.count())]
        seen_states = set()
        for i in range(dlg._list.count()):
            item = dlg._list.item(i)
            ds = item.data(Qt.ItemDataRole.UserRole)
            line = count_line(ds, counts[ds], expected.get(ds))
            assert item.text() == line
            assert item.toolTip() == line
            state = day_state(expected.get(ds))
            seen_states.add(state)
            assert _bg(dlg, ds) == style.DAY_STATE_COLOUR[state]
            assert _tip(dlg, ds) == line
        assert seen_states == {"fresh", "stale", "new", "none"}
        assert dlg._status.text() == ""
    finally:
        _close(dlg)


# -- closing, cancelling, destroying ------------------------------------------

def test_closing_during_a_read_returns_at_once_with_no_running_thread(
        catalog, monkeypatch):
    mixed_catalog(catalog)
    started, interrupted = threading.Event(), threading.Event()
    monkeypatch.setattr("smfs_catalog.db.day_states",
                        _blocking_fake(started, interrupted))
    dlg = DatePickerDialog(catalog)
    try:
        ready, failed = _spy(dlg._worker)
        assert started.wait(10)
        time.sleep(0.2)
        t0 = time.monotonic()
        dlg.reject()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert not dlg._worker.isRunning()
        assert interrupted.is_set()
        QApplication.processEvents()
        assert ready == [] and failed == []
    finally:
        _close(dlg)


def test_a_cancel_between_two_queries_stops_the_second(catalog, monkeypatch):
    mixed_catalog(catalog)
    real_signatures = curve_analysis.owner_signatures
    holder = {}

    def cancelling_signatures(*args, **kwargs):
        out = real_signatures(*args, **kwargs)
        holder["worker"].cancel()
        return out

    started, interrupted, completed = (threading.Event() for _ in range(3))
    monkeypatch.setattr("smfs_catalog.curve_analysis.owner_signatures",
                        cancelling_signatures)
    monkeypatch.setattr("smfs_catalog.db.day_states",
                        _blocking_fake(started, interrupted, completed))
    w = _DayStateWorker(catalog)
    holder["worker"] = w
    ready, failed = _spy(w)
    w.start()
    try:
        assert w.wait(2000)
    finally:
        w.cancel()
        w.wait(30000)
    QApplication.processEvents()
    assert not completed.is_set()
    assert ready == [] and failed == []


def test_destroying_the_dialog_during_a_read_stops_its_thread(
        catalog, monkeypatch):
    mixed_catalog(catalog)
    started, interrupted = threading.Event(), threading.Event()
    monkeypatch.setattr("smfs_catalog.db.day_states",
                        _blocking_fake(started, interrupted))
    dlg = DatePickerDialog(catalog)
    worker = dlg._worker
    try:
        assert started.wait(10)
        time.sleep(0.2)
        sip.delete(dlg)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not interrupted.is_set():
            QApplication.processEvents()
            time.sleep(0.01)
        assert interrupted.is_set()
        assert sip.isdeleted(worker) or not worker.isRunning()
    finally:
        if not sip.isdeleted(worker):
            worker.cancel()
            worker.wait(30000)
        _close(dlg)


def test_a_dialog_nobody_closed_is_freed_and_stops_its_read(
        catalog, monkeypatch):
    mixed_catalog(catalog)
    started, interrupted = threading.Event(), threading.Event()
    monkeypatch.setattr("smfs_catalog.db.day_states",
                        _blocking_fake(started, interrupted))
    dlg = DatePickerDialog(catalog)
    dref = weakref.ref(dlg)
    wref = weakref.ref(dlg._worker)
    try:
        assert started.wait(10)
        time.sleep(0.2)
        del dlg
        gc.collect()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not interrupted.is_set():
            QApplication.processEvents()
            time.sleep(0.01)
        assert interrupted.is_set()
        assert dref() is None
        w = wref()
        assert w is None or sip.isdeleted(w) or not w.isRunning()
    finally:
        w = wref()
        if w is not None and not sip.isdeleted(w):
            w.cancel()
            w.wait(30000)


# -- a failing read -------------------------------------------------------------

def test_a_failing_read_is_reported_and_the_list_stays(catalog, monkeypatch):
    mixed_catalog(catalog)
    monkeypatch.setattr(crashlog, "log_handled", lambda ctx, exc: None)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("smfs_catalog.db.day_states", boom)
    dlg = DatePickerDialog(catalog)
    try:
        dlg.show()
        _wait_for_states(dlg)
        assert dlg._status.text() == "Day states failed: RuntimeError: boom"
        counts = dict(db.get_distinct_dates(catalog, None))
        assert _list_lines(dlg) == [f"{ds}    ({n:,} files)"
                                    for ds, n in counts.items()]
    finally:
        _close(dlg)


# -- today, weekends, impossible dates -----------------------------------------

def test_today_with_data_is_drawn_in_its_state_colour(catalog):
    today = QDate.currentDate().toString("yyyy-MM-dd")
    stale_file(catalog, "today.ibw", today)
    assert day_state(expected_states(catalog)[today]) == "stale"
    dlg = DatePickerDialog(catalog)
    try:
        dlg.show()
        _wait_for_states(dlg)
        view = dlg._cal.findChild(QTableView, "qt_calendar_calendarview")
        indexes = view.selectionModel().selectedIndexes()
        assert len(indexes) == 1
        rect = view.visualRect(indexes[0])
        image = view.viewport().grab().toImage()
        pixel = image.pixelColor(rect.left() + 3, rect.top() + 3)
        want = style.DAY_STATE_COLOUR["stale"].lstrip("#")
        wanted = [int(want[i:i + 2], 16) for i in (0, 2, 4)]
        got = [pixel.red(), pixel.green(), pixel.blue()]
        assert all(abs(g - w) <= 12 for g, w in zip(got, wanted)), (got, wanted)
    finally:
        _close(dlg)


def test_weekend_numbers_are_drawn_like_weekday_numbers(catalog):
    fresh_file(catalog, "f.ibw", "2026-03-01")
    dlg = DatePickerDialog(catalog)
    try:
        monday = dlg._cal.weekdayTextFormat(Qt.DayOfWeek.Monday)
        for day in (Qt.DayOfWeek.Saturday, Qt.DayOfWeek.Sunday):
            assert dlg._cal.weekdayTextFormat(day) == monday
        _wait_for_states(dlg)
    finally:
        _close(dlg)


def test_a_coloured_day_draws_its_number_in_the_ink_colour(catalog):
    mixed_catalog(catalog)
    dlg = DatePickerDialog(catalog)
    try:
        _wait_for_states(dlg)
        qd = DatePickerDialog._qdate("2026-03-01")
        assert dlg._cal.dateTextFormat(qd).foreground().color().name() == style.INK
    finally:
        _close(dlg)


def test_an_uncoloured_today_follows_the_theme_while_states_are_unknown(
        catalog, monkeypatch):
    from PyQt6.QtGui import QPalette
    fresh_file(catalog, "f.ibw", "2026-03-01")
    gate = threading.Event()

    def blocked(signatures, code_version, db_path, flt=None, *, curve_types,
                conn=None):
        gate.wait(10)
        return {}

    monkeypatch.setattr("smfs_catalog.db.day_states", blocked)
    dlg = DatePickerDialog(catalog)
    try:
        dlg.show()
        QApplication.processEvents()
        view = dlg._cal.findChild(QTableView, "qt_calendar_calendarview")
        pal = view.palette()
        active = QPalette.ColorGroup.Active
        assert (pal.color(active, QPalette.ColorRole.HighlightedText)
                == pal.color(active, QPalette.ColorRole.Text))
        assert (pal.color(active, QPalette.ColorRole.Highlight)
                == pal.color(active, QPalette.ColorRole.Base))
        gate.set()
        _wait_for_states(dlg)
    finally:
        gate.set()
        _close(dlg)


def test_a_range_with_an_impossible_end_keeps_the_valid_dates(catalog):
    add_file(catalog, "a.ibw", day="2026-02-30")
    add_file(catalog, "b.ibw", day="2026-03-01")
    add_file(catalog, "c.ibw", day="2026-03-05")
    dlg = DatePickerDialog(catalog)
    try:
        for i in range(dlg._list.count()):
            dlg._list.item(i).setSelected(True)
        dlg._on_accept()
        assert dlg.date_from == QDate(2026, 3, 1)
        assert dlg.date_to == QDate(2026, 3, 5)
    finally:
        _close(dlg)


def test_only_an_impossible_date_selected_gives_no_range(catalog):
    add_file(catalog, "a.ibw", day="2026-02-30")
    add_file(catalog, "b.ibw", day="2026-03-01")
    dlg = DatePickerDialog(catalog)
    try:
        for i in range(dlg._list.count()):
            item = dlg._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == "2026-02-30":
                item.setSelected(True)
        dlg._on_accept()
        assert dlg.date_from is None and dlg.date_to is None
    finally:
        _close(dlg)


def test_an_impossible_date_leaves_the_other_days_coloured(catalog):
    fresh_file(catalog, "ok.ibw", "2026-03-01")
    add_file(catalog, "bad.ibw", day="2026-02-30")
    assert DatePickerDialog._qdate("2026-02-30") is None
    expected = expected_states(catalog)
    counts = dict(db.get_distinct_dates(catalog, None))
    dlg = DatePickerDialog(catalog)
    try:
        _wait_for_states(dlg)
        assert _bg(dlg, "2026-03-01") == style.DAY_STATE_COLOUR["fresh"]
        lines = {dlg._list.item(i).data(Qt.ItemDataRole.UserRole):
                 dlg._list.item(i).text() for i in range(dlg._list.count())}
        assert lines["2026-02-30"] == count_line(
            "2026-02-30", counts["2026-02-30"], expected.get("2026-02-30"))
    finally:
        _close(dlg)


# -- legend and dashboard button -------------------------------------------------

def test_the_legend_names_the_four_states_in_order(catalog):
    fresh_file(catalog, "f.ibw", "2026-03-01")
    dlg = DatePickerDialog(catalog)
    try:
        wanted = [db.FRESHNESS_LABEL["fresh"], db.FRESHNESS_LABEL["new"],
                  db.FRESHNESS_LABEL["stale"],
                  "only files left out (unusable, duplicate, or a type the "
                  "app does not analyse)"]
        assert wanted[:3] == ["up to date", "not analysed", "stale params"]
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        for text in wanted:
            assert text in texts
        positions = [texts.index(t) for t in wanted]
        assert positions == sorted(positions)
        _wait_for_states(dlg)
    finally:
        _close(dlg)


def test_the_dialog_says_each_file_is_judged_under_its_own_experimentalist(
        catalog):
    fresh_file(catalog, "f.ibw", "2026-03-01")
    dlg = DatePickerDialog(catalog)
    try:
        wanted = ("Each file is judged under its own experimentalist's "
                  "current parameters and the code now running.")
        labels = [lbl for lbl in dlg.findChildren(QLabel)
                  if lbl.text() == wanted]
        assert len(labels) == 1, "the dialog does not say whose parameters judge a file"
        note = labels[0]
        side = next(lay for lay in dlg.findChildren(QVBoxLayout)
                    if lay.indexOf(dlg._cal) >= 0)
        legend = next(side.itemAt(i).layout() for i in range(side.count())
                      if isinstance(side.itemAt(i).layout(), QGridLayout))
        items = [side.itemAt(i) for i in range(side.count())]
        order = [it.widget() if it.widget() is not None else it.layout()
                 for it in items]
        assert (order.index(dlg._cal) < order.index(note)
                < order.index(legend))
        _wait_for_states(dlg)
    finally:
        _close(dlg)


def test_the_dashboard_available_button_says_it_is_coloured_by_state(tmp_path):
    from smfs_catalog.dashboard_window import DashboardWindow
    db_path = str(tmp_path / "dash.db")
    db.initialise(db_path)
    win = DashboardWindow(db_path)
    try:
        buttons = [b for b in win.findChildren(QPushButton)
                   if b.text() == "📅 Available…"]
        assert len(buttons) == 1
        assert buttons[0].toolTip() == (
            "Show a calendar of the dates that have data, coloured by their "
            "analysis state")
    finally:
        win.close()
