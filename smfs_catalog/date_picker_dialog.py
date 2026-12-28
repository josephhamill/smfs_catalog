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
# A read-only calendar sits alongside as a visual availability map.  The
# dialog opens at once with the file counts; a background thread then works
# out the analysis state of each day's files (up to date, stale params, not
# analysed) and the list lines, the calendar's day colours and tooltips show
# it; under the calendar, a sentence says how files are judged, above a
# legend of the colours.  Closing or destroying the dialog cancels that
# thread and waits for it.

from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, QDate, QThread, pyqtSignal
from PyQt6.QtGui import QTextCharFormat, QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QCalendarWidget, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QAbstractItemView, QTableView,
)

from . import curve_analysis
from . import db as _db
from . import style
from .scope import scope_to_query
from .file_filter import FileFilter
from .qt_utils import fit_on_screen, report_handled

# Interval, in SQLite virtual-machine steps, between checks of the cancel flag.
_PROGRESS_STEPS = 1000

_WORKING = "Working out each day's analysis state…"
_RULE = ("Each file is judged under its own experimentalist's current "
         "parameters and the code now running.")
_LEFT_OUT = ("only files left out (unusable, duplicate, or a type the app "
             "does not analyse)")


def day_state(counts: dict[str, int] | None) -> str:
    """The one state of a day from its counts: 'none' when nothing is counted,
    'fresh' when every counted file is up to date, 'new' when any is not
    analysed, else 'stale'."""
    if not counts or not any(counts.values()):
        return "none"
    if counts["new"]:
        return "new"
    return "stale" if counts["stale"] else "fresh"


def count_line(ds: str, n_files: int, counts: dict[str, int] | None) -> str:
    """One line for a day: its files and how many are in each analysis state,
    plus how many are left out of the three counts."""
    counts = counts or {}
    a, b, c = (counts.get(k, 0) for k in ("fresh", "stale", "new"))
    line = (f"{ds} · {n_files:,} files: "
            f"{a:,} {_db.FRESHNESS_LABEL['fresh']} · "
            f"{b:,} {_db.FRESHNESS_LABEL['stale']} · "
            f"{c:,} {_db.FRESHNESS_LABEL['new']}")
    left_out = n_files - a - b - c
    return f"{line} · {left_out:,} left out" if left_out > 0 else line


class _DayStateWorker(QThread):
    """Reads, off the GUI thread, the analysis-state counts of each day.

    Signals:
        ready(dict)    day_states' result
        failed(object) the exception, unless the worker was cancelled

    cancel() may be called from any thread; stop() is for the GUI thread.
    """

    ready = pyqtSignal(dict)
    failed = pyqtSignal(object)

    def __init__(self, db_path: str, flt: FileFilter | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self._db_path = db_path
        self._flt = flt
        self._cancelled = False
        self._lock = threading.Lock()      # guards _conn
        self._conn = None                  # opened in run(): thread-affine

    def cancel(self) -> None:
        """Make the read stop: set the flag and interrupt the running query."""
        self._cancelled = True
        with self._lock:
            if self._conn is not None:
                self._conn.interrupt()

    def stop(self) -> None:
        """Cancel, then wait for the thread to end."""
        self.cancel()
        self.wait()

    def run(self) -> None:
        conn = None
        states = None
        try:
            # Opened outside the lock: a slow open must never block cancel().
            conn = _db.connect_read_only(self._db_path)
            with self._lock:
                self._conn = conn
            if self._cancelled:            # a cancel that came before the open
                return
            conn.set_progress_handler(
                lambda: 1 if self._cancelled else 0, _PROGRESS_STEPS)
            sigs, code_version = curve_analysis.owner_signatures(
                self._db_path, conn=conn)
            states = _db.day_states(
                sigs, code_version, self._db_path, self._flt,
                curve_types=curve_analysis.analysable_curve_types(), conn=conn)
        except Exception as exc:
            if not self._cancelled:        # a cancelled read ends silently
                self.failed.emit(exc)
            return
        finally:
            with self._lock:
                self._conn = None
            if conn is not None:
                conn.close()
        if not self._cancelled:
            self.ready.emit(states)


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
        flt = scope_to_query(scope or {})
        date_counts = _db.get_distinct_dates(db_path, flt)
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
        self._cal = QCalendarWidget()
        self._cal.setGridVisible(True)
        self._cal.setSelectionMode(QCalendarWidget.SelectionMode.NoSelection)
        # Qt paints Saturday and Sunday numbers red by default; an empty format
        # draws them like weekdays, in the theme's text colour.
        for day in (Qt.DayOfWeek.Saturday, Qt.DayOfWeek.Sunday):
            self._cal.setWeekdayTextFormat(day, QTextCharFormat())
        # Qt selects today even with no selection mode; it is drawn as an
        # ordinary day until its state is known (see _paint_selected_day).
        self._view = self._cal.findChild(QTableView, "qt_calendar_calendarview")
        self._paint_selected_day(None)
        bold = QTextCharFormat()
        bold.setFontWeight(QFont.Weight.Bold)
        for ds in self._counts:
            qd = self._qdate(ds)
            if qd is not None:
                self._cal.setDateTextFormat(qd, bold)

        side = QVBoxLayout()
        side.addWidget(self._cal)
        rule = QLabel(_RULE)
        rule.setStyleSheet(style.qss_text())
        rule.setWordWrap(True)
        side.addWidget(rule)
        side.addLayout(self._legend())
        self._status = QLabel(_WORKING)
        self._status.setWordWrap(True)
        side.addWidget(self._status)
        side.addStretch(1)
        body.addLayout(side)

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

        # No Qt parent: a parent would delete the worker with the dialog while
        # it may still be running.  The dialog's destruction stops it first.
        self._worker = _DayStateWorker(db_path, flt)
        self._worker.ready.connect(self._on_states)
        self._worker.failed.connect(self._on_failed)
        # The lambda holds the worker, not the dialog, so the worker outlives
        # the dialog's destruction until it is stopped.
        self.destroyed.connect(lambda *_, w=self._worker: w.stop())
        self._worker.start()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _legend() -> QGridLayout:
        """One row per state: a swatch in its calendar colour and its meaning."""
        grid = QGridLayout()
        rows = [("fresh", _db.FRESHNESS_LABEL["fresh"]),
                ("new", _db.FRESHNESS_LABEL["new"]),
                ("stale", _db.FRESHNESS_LABEL["stale"]),
                ("none", _LEFT_OUT)]
        for r, (state, text) in enumerate(rows):
            swatch = QLabel()
            swatch.setFixedSize(16, 16)
            swatch.setStyleSheet(
                f"background-color: {style.DAY_STATE_COLOUR[state]};")
            label = QLabel(text)
            label.setWordWrap(True)
            grid.addWidget(swatch, r, 0)
            grid.addWidget(label, r, 1)
        grid.setColumnStretch(1, 1)
        return grid

    def _paint_selected_day(self, colour: QColor | None) -> None:
        """Draw the calendar's selected cell in the state `colour`, with ink
        numbers, instead of Qt's blue.  None draws it like an ordinary day,
        in the view's own background and text colours."""
        palette = self._view.palette()
        if colour is None:
            colour = palette.color(QPalette.ColorRole.Base)
            text = palette.color(QPalette.ColorRole.Text)
        else:
            text = QColor(style.INK)
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                      QPalette.ColorGroup.Disabled):
            palette.setColor(group, QPalette.ColorRole.Highlight, colour)
            palette.setColor(group, QPalette.ColorRole.HighlightedText, text)
        self._view.setPalette(palette)

    def _on_failed(self, exc: BaseException) -> None:
        report_handled(self._status.setText, "Day states", exc)

    def _on_states(self, states: dict) -> None:
        """Show each day's analysis state in the list and the calendar."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            ds = item.data(Qt.ItemDataRole.UserRole)
            line = count_line(ds, self._counts[ds], states.get(ds))
            item.setText(line)
            item.setToolTip(line)
            qd = self._qdate(ds)
            if qd is not None:
                fmt = QTextCharFormat()
                fmt.setBackground(QColor(
                    style.DAY_STATE_COLOUR[day_state(states.get(ds))]))
                fmt.setForeground(QColor(style.INK))
                fmt.setFontWeight(QFont.Weight.Bold)
                fmt.setToolTip(line)
                self._cal.setDateTextFormat(qd, fmt)
        selected = self._cal.selectedDate().toString("yyyy-MM-dd")
        if selected in self._counts:
            self._paint_selected_day(QColor(
                style.DAY_STATE_COLOUR[day_state(states.get(selected))]))
        self._status.setText("")

    def done(self, r: int) -> None:
        self._worker.stop()
        super().done(r)

    @staticmethod
    def _qdate(ds: str) -> "QDate | None":
        try:
            y, m, d = (int(x) for x in ds.split("-"))
        except (ValueError, AttributeError):
            return None
        qd = QDate(y, m, d)
        return qd if qd.isValid() else None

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
        valid = [qd for qd in map(self._qdate, ds_list) if qd is not None]
        if valid:
            self.date_from = valid[0]
            self.date_to   = valid[-1]
        self.accept()
