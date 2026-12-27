# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

# smfs_catalog/date_picker_dialog.py
#
# Date-range picker.  Primary control is a DENSE LIST of the dates that
# actually have data (sparse catalogues have only a few per month), with file
# counts.  Pick one day, or select a range (click first, Shift-click last) and
# BOTH 'from' and 'to' are filled in a single window — no reopen/renavigate.
#
# A read-only calendar sits alongside as a map of the days with data.  A
# background thread works out each day's analysis state (up to date, stale,
# not analysed) under each owner's current parameters; when it finishes, each
# list line gives the day's counts and each calendar day takes its state's
# colour (style.DAY_STATE_COLOUR), explained by the legend under the calendar.
# Closing the dialog cancels the read and waits for the thread to stop.

from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, QDate, QThread, pyqtSignal
from PyQt6.QtGui import QTextCharFormat, QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QCalendarWidget, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QAbstractItemView,
)

from . import curve_analysis
from . import db as _db
from . import style
from .scope import scope_to_query
from .qt_utils import fit_on_screen, report_handled


def day_state(counts: dict[str, int]) -> str:
    """A day's state from its file counts: "none" when nothing is counted,
    "fresh" when every counted file is up to date, else "new" when any file is
    not analysed, else "stale"."""
    fresh, stale, new = (counts.get(k, 0) for k in ("fresh", "stale", "new"))
    if fresh + stale + new == 0:
        return "none"
    if stale + new == 0:
        return "fresh"
    return "new" if new else "stale"


def count_line(ds: str, n_files: int, counts: dict[str, int]) -> str:
    """One line for a day: its files and how many are in each analysis state,
    plus the files left out of those counts when there are any."""
    fresh, stale, new = (counts.get(k, 0) for k in ("fresh", "stale", "new"))
    label = _db.FRESHNESS_LABEL
    line = (f"{ds} · {n_files:,} files: {fresh:,} {label['fresh']}"
            f" · {stale:,} {label['stale']} · {new:,} {label['new']}")
    left_out = n_files - fresh - stale - new
    if left_out > 0:
        line += f" · {left_out:,} left out"
    return line


# SQLite virtual-machine steps between two checks of the cancel flag: a
# cancelled read stops within microseconds, at a negligible cost per check.
_CANCEL_CHECK_STEPS = 10_000


class _DayStateWorker(QThread):
    """Works out the day states in its own thread, on its own read-only
    connection.  Emits ready(states), or failed(exc); emits nothing once
    cancelled."""

    ready = pyqtSignal(dict)
    failed = pyqtSignal(object)

    def __init__(self, db_path: str, scope: dict, parent=None) -> None:
        super().__init__(parent)
        self._db_path = db_path
        self._scope = scope
        self._lock = threading.Lock()
        self._conn = None
        self._cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._conn is not None:
                self._conn.interrupt()

    def stop(self) -> None:
        """Cancel the read and block until the thread has ended."""
        self.cancel()
        self.wait()

    def run(self) -> None:
        try:
            with self._lock:
                if self._cancelled:
                    return
                self._conn = _db.connect_read_only(self._db_path)
                # interrupt() stops only a statement already running; this
                # aborts every statement that runs after a cancel, so a cancel
                # landing between two queries still stops the read.
                self._conn.set_progress_handler(
                    lambda: self._cancelled, _CANCEL_CHECK_STEPS)
            conn = self._conn
            try:
                signatures, code_version = curve_analysis.owner_signatures(
                    self._db_path, conn=conn)
                result = _db.day_states(
                    signatures, code_version, self._db_path,
                    scope_to_query(self._scope),
                    curve_types=curve_analysis.analysable_curve_types(),
                    conn=conn)
            finally:
                with self._lock:
                    self._conn = None
                    conn.close()
        except Exception as exc:
            if not self._cancelled:
                self.failed.emit(exc)
            return
        if not self._cancelled:
            self.ready.emit(result)


class _StateCalendar(QCalendarWidget):
    """A read-only calendar that draws its selected date like any other day.

    Qt fills the selected date (today, unless set) with the highlight colour,
    which would hide that day's state colour and read as a state of its own.
    The highlight is made transparent, and the selected date's own background
    is painted under the cell.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSelectionMode(QCalendarWidget.SelectionMode.NoSelection)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Highlight, QColor(0, 0, 0, 0))
        pal.setColor(QPalette.ColorRole.HighlightedText,
                     pal.color(QPalette.ColorRole.Text))
        self.setPalette(pal)

    def paintCell(self, painter, rect, date) -> None:
        if date == self.selectedDate():
            background = self.dateTextFormat(date).background()
            if background.style() != Qt.BrushStyle.NoBrush:
                painter.fillRect(rect, background)
        super().paintCell(painter, rect, date)


class DatePickerDialog(QDialog):
    """
    Modal date-range picker.  Result accessors after exec():
        self.date_from — QDate (earliest selected) or None
        self.date_to   — QDate (latest selected)   or None
    Both None if the user cancelled or selected nothing.
    """

    def __init__(
        self,
        db_path: str = _db.DEFAULT_DB_PATH,
        parent=None,
        scope: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select date range")
        fit_on_screen(self, 1000, 520)
        self.date_from: QDate | None = None
        self.date_to:   QDate | None = None

        # Dates available for the CURRENT scope (other dimensions), not the
        # whole DB.  Empty scope → every date.
        scope = scope or {}
        date_counts = _db.get_distinct_dates(db_path, scope_to_query(scope))
        self._counts = {ds: n for ds, n in date_counts}

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Pick one day, or a range: click the first date then Shift-click the "
            "last.  ‘From’ and ‘To’ fill together — no need to reopen."
        )
        hint.setStyleSheet(style.qss_text())
        hint.setWordWrap(True)
        layout.addWidget(hint)

        body = QHBoxLayout()

        # ── Dense list of available dates (primary control) ───────────────────
        self._list = QListWidget()
        self._list.setStyleSheet(style.LIST_QSS)
        self._list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        for ds, n in date_counts:
            item = QListWidgetItem(f"{ds}    ({n:,} files)")
            item.setData(Qt.ItemDataRole.UserRole, ds)
            self._list.addItem(item)
        self._list.itemSelectionChanged.connect(self._on_sel_changed)
        body.addWidget(self._list, 1)

        # ── Calendar (read-only availability map) ─────────────────────────────
        self._cal = _StateCalendar()
        self._cal.setGridVisible(True)
        avail_fmt = QTextCharFormat()
        avail_fmt.setFontWeight(QFont.Weight.Bold)
        for ds in self._counts:
            qd = self._qdate(ds)
            if qd is not None:
                self._cal.setDateTextFormat(qd, avail_fmt)

        cal_col = QVBoxLayout()
        cal_col.addWidget(self._cal, 1)
        self._state_line = QLabel("Working out each day's analysis state…")
        self._state_line.setStyleSheet(style.qss_text())
        self._state_line.setWordWrap(True)
        cal_col.addWidget(self._state_line)
        cal_col.addLayout(self._legend())
        # The list takes the width the calendar leaves, so a day's full line
        # of counts shows.
        body.addLayout(cal_col, 0)

        layout.addLayout(body, 1)

        self._summary = QLabel("No dates selected.")
        f = self._summary.font(); f.setBold(True); self._summary.setFont(f)
        layout.addWidget(self._summary)

        btn_row = QHBoxLayout()
        clear = QPushButton("Clear"); clear.clicked.connect(self._list.clearSelection)
        cancel = QPushButton("Cancel"); cancel.clicked.connect(self.reject)
        ok = QPushButton("OK"); ok.setDefault(True); ok.clicked.connect(self._on_accept)
        btn_row.addWidget(clear)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel)
        btn_row.addWidget(ok)
        layout.addLayout(btn_row)

        self._worker = _DayStateWorker(db_path, scope, self)
        self._worker.ready.connect(self._on_states)
        self._worker.failed.connect(self._on_states_failed)
        # A dialog destroyed without done(), with its parent window for one,
        # stops the read first: Qt aborts the program when a running thread is
        # destroyed.  The dialog emits destroyed before it deletes the worker.
        worker = self._worker
        self.destroyed.connect(lambda *_: worker.stop())
        self._worker.start()

    # ── Day states ────────────────────────────────────────────────────────────

    def _legend(self) -> QVBoxLayout:
        """The four state colours with their meaning, and how files are judged."""
        box = QVBoxLayout()
        row = QHBoxLayout()
        for state, text in (
            ("fresh", _db.FRESHNESS_LABEL["fresh"]),
            ("new", _db.FRESHNESS_LABEL["new"]),
            ("stale", _db.FRESHNESS_LABEL["stale"]),
            ("none", "only files left out"),
        ):
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(
                f"background-color: {style.DAY_STATE_COLOUR[state]};"
                f" border: 1px solid {style.INK_MUTED};")
            label = QLabel(text)
            label.setStyleSheet(style.qss_text())
            row.addWidget(swatch)
            row.addWidget(label)
        row.addStretch(1)
        box.addLayout(row)
        note = QLabel(
            "Each file is judged under its own experimentalist's current "
            "analysis parameters and the running code.  ‘Left out’ means "
            "unusable files, duplicates, and curve types the app does not "
            "analyse."
        )
        note.setStyleSheet(style.qss_text())
        note.setWordWrap(True)
        box.addWidget(note)
        return box

    def _on_states(self, states: dict) -> None:
        for i in range(self._list.count()):
            item = self._list.item(i)
            ds = item.data(Qt.ItemDataRole.UserRole)
            line = count_line(ds, self._counts.get(ds, 0), states.get(ds, {}))
            item.setText(line)
            item.setToolTip(line)
        for ds, n in self._counts.items():
            qd = self._qdate(ds)
            if qd is None:
                continue
            counts = states.get(ds, {})
            fmt = QTextCharFormat()
            fmt.setFontWeight(QFont.Weight.Bold)
            # Qt writes Saturday and Sunday in red, unreadable on these colours.
            fmt.setForeground(QColor(style.INK))
            fmt.setBackground(QColor(style.DAY_STATE_COLOUR[day_state(counts)]))
            fmt.setToolTip(count_line(ds, n, counts))
            self._cal.setDateTextFormat(qd, fmt)
        self._state_line.hide()

    def _on_states_failed(self, exc: object) -> None:
        report_handled(self._state_line.setText, "Day states", exc)

    def done(self, r: int) -> None:
        self._worker.stop()
        super().done(r)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _qdate(ds: str) -> "QDate | None":
        try:
            y, m, d = (int(x) for x in ds.split("-"))
            return QDate(y, m, d)
        except (ValueError, AttributeError):
            return None

    def _selected_dates(self) -> list[str]:
        return sorted(
            it.data(Qt.ItemDataRole.UserRole) for it in self._list.selectedItems()
        )

    def _on_sel_changed(self) -> None:
        ds_list = self._selected_dates()
        if not ds_list:
            self._summary.setText("No dates selected.")
            return
        d_from, d_to = ds_list[0], ds_list[-1]
        n_files = sum(self._counts.get(d, 0) for d in ds_list)
        if d_from == d_to:
            self._summary.setText(f"{d_from}   ·   {n_files:,} files")
        else:
            self._summary.setText(
                f"{d_from}  →  {d_to}   ·   {len(ds_list)} dates   ·   "
                f"{n_files:,} files"
            )

    def _on_accept(self) -> None:
        ds_list = self._selected_dates()
        if ds_list:
            self.date_from = self._qdate(ds_list[0])
            self.date_to   = self._qdate(ds_list[-1])
        self.accept()
