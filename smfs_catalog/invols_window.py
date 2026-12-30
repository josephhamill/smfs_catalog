# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""The invOLS window: one point per trace, the mean of all or of the boxed
traces, and Apply.  It reads and writes the catalog only through
``invols_store`` and does nothing until the user presses Apply."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QRadioButton, QVBoxLayout, QWidget,
)

from . import db as _db
from . import invols_store as store
from . import quantities, style, variables
from .invols_fit_controls import InvolsFitControls
from .invols_plot import InvolsPlot
from .invols_stats import (
    AVERAGES, TRANSFORM_KEY, Summary, applied_value, box_cut_count,
    in_time_span, is_drawn, pick, plural, points_in_box, summarise,
    usable_instrument,
)
from .qt_utils import fit_on_screen, report_handled, signals_blocked
from .scope import scope_paths
from .widgets import keep_minimum_height

# Repeats of the height settling at the first show: it converges in two or three.
_SETTLE_STEPS = 5

_CHOICES = (
    ("own", "Each trace's own fit",
     "Use when the contact is deep and clean on every trace, or the value "
     "may change between traces."),
    ("all", "Mean of all traces shown",
     "Use when the scope has been curated to one cantilever and one laser "
     "alignment, and the points agree."),
    ("box", "Mean of the boxed traces",
     "Use when some traces have a poor or missing contact region, or the "
     "setup changed partway: click and drag a box on the plot."),
)
_AVERAGE_NAMES = {"arithmetic": "Arithmetic mean", "harmonic": "Harmonic mean"}
_AVERAGE_TIP = (
    "Which average is applied to every trace in the window. The arithmetic "
    "mean and the harmonic mean differ by about the square of the relative "
    "scatter. The harmonic mean is the less biased when the scatter comes "
    "from the per-curve slope fits.")
_APPLY_NOTE = ("Forces and extensions update the next time the queue visits "
               "each trace. Own-fit values are kept.")
_OPEN_TIP = ("Opens this trace in the curve view. The trace is added to the "
             "analysis queue and the worker is paused so the curve stays on "
             "screen.")
_NO_POINT = "No trace selected. Click a point on the plot to see its details."
_DRAW_BOX = ("Draw a box on the plot: click and drag over the traces to "
             "include.")
_OWN_HINT = ("Each trace keeps its own fit. Choose a mean above to see its "
             "statistics.")


# ── the readout: pure text ───────────────────────────────────────────────────

@dataclass(frozen=True)
class ReadoutInput:
    summary: Summary | None
    instrument_nm_v: tuple[float, ...]
    method: str
    average: str
    n_cut: int
    n_old_settings: int


def _instrument_text(values: Sequence[float | None]) -> str:
    shown = [v for v in values if v is not None]
    if not shown:
        return store.NO_VALUE
    low, high = (quantities.format_value(TRANSFORM_KEY, f(shown)) for f in (min, max))
    unit = quantities.get(TRANSFORM_KEY).shown_unit
    return f"{low} {unit}" if low == high else f"{low} – {high} {unit}"


def _average_lines(summary: Summary, average: str) -> list[str]:
    rows = (("arithmetic", "arithmetic mean", summary.mean),
            ("harmonic", "harmonic mean", summary.harmonic_mean))
    return [f"{label}: {store.nm_v(value)}" + (" (applied)" if key == average else "")
            for key, label, value in rows]


def _spread_lines(summary: Summary) -> list[str]:
    return [
        f"standard deviation of the per-trace values: {store.nm_v(summary.sd)}",
        "standard error of the mean of the per-trace values (scatter only; "
        f"shared calibration errors are not included): {store.nm_v(summary.se)}",
    ]


def _cut_line(n_cut: int) -> str:
    unit = quantities.get(TRANSFORM_KEY).shown_unit
    return (f"{plural(n_cut, 'trace', 'traces')} inside the box's time span "
            f"{pick(n_cut, 'lies', 'lie')} outside its {unit} limits; the "
            "standard deviation and standard error describe only the traces "
            "inside the limits")


def _old_settings_line(n_old: int) -> str:
    return (f"{plural(n_old, 'trace', 'traces')} "
            f"{pick(n_old, 'has', 'have')} an own fit made under earlier fit "
            f"settings or by an earlier version of the app (drawn hollow); "
            f"{pick(n_old, 'it is', 'they are')} left out until the queue "
            f"fits {pick(n_old, 'it', 'them')} again")


def readout_text(info: ReadoutInput) -> str:
    summary = info.summary if info.summary is not None else summarise([])
    lines = [f"n = {summary.n}",
             f"instrument value {_instrument_text(info.instrument_nm_v)}"]
    if summary.n:
        lines += _average_lines(summary, info.average)
        lines += _spread_lines(summary)
    if info.method == "box" and info.n_cut > 0:
        lines.append(_cut_line(info.n_cut))
    if info.n_old_settings > 0:
        lines.append(_old_settings_line(info.n_old_settings))
    return "\n".join(lines)


# ── which traces a method uses ───────────────────────────────────────────────

@dataclass(frozen=True)
class _Selection:
    member_ids: tuple[int, ...]
    summary: Summary
    n_cut: int
    n_old: int


def _in_box(rows: Sequence[store.TraceRow],
            box: tuple[float, float, float, float]) -> tuple[list, int]:
    times = [r.time_s for r in rows]
    values = [r.own_nm_v for r in rows]
    inside = points_in_box(times, values, box)
    return ([r for r, keep in zip(rows, inside) if keep],
            box_cut_count(times, values, box))


def _in_span(rows: Sequence[store.TraceRow],
             box: tuple[float, float, float, float]) -> list:
    keep = in_time_span([r.time_s for r in rows], [r.own_nm_v for r in rows], box)
    return [r for r, inside in zip(rows, keep) if inside]


def _select(rows: Sequence[store.TraceRow], method: str,
            box: tuple[float, float, float, float] | None) -> _Selection:
    """Members and counts for 'all' or 'box'.  Membership is decided on the
    real own-fit values, never on where a pinned marker is drawn."""
    drawn = [r for r in rows if is_drawn(r.own_nm_v, r.time_s)]
    if method == "box":
        drawn = _in_span(drawn, box)
    current = [r for r in drawn if r.fit_current]
    n_old, n_cut = len(drawn) - len(current), 0
    if method == "box":
        current, n_cut = _in_box(current, box)
    return _Selection(tuple(r.file_id for r in current),
                      summarise(r.own_nm_v for r in current), n_cut, n_old)


def _no_instrument_text(n: int) -> str:
    if n == 0:
        return ""
    return (f"{plural(n, 'trace', 'traces')} {pick(n, 'has', 'have')} no "
            f"instrument InvOLS in {pick(n, 'its', 'their')} file: "
            f"{pick(n, 'it keeps its', 'they keep their')} own fit and "
            "cannot take an ensemble value.")


def _no_time_text(n: int) -> str:
    if n == 0:
        return ""
    return (f"{plural(n, 'trace', 'traces')} {pick(n, 'has', 'have')} no "
            f"acquisition time: {pick(n, 'it is', 'they are')} not drawn and "
            f"not part of the mean, but {pick(n, 'it receives', 'they receive')} "
            "the applied value.")


def _selection_text(row: store.TraceRow | None, source: str) -> str:
    if row is None:
        return _NO_POINT
    rms = quantities.format_value("invols_rms", row.rms_nm, with_unit=True)
    lines = [Path(row.path).name,
             f"{variables.OWN_INVOLS_LABEL}: {store.nm_v(row.own_nm_v)}",
             f"{variables.label('invols_rms')}: {rms or store.NO_VALUE}",
             f"Source: {source}"]
    if row.source == "ensemble":
        lines.append(f"{variables.IN_USE_INVOLS_LABEL}: {store.nm_v(row.in_use_nm_v)}")
    return "\n".join(lines)


def _stale_group_text(group_ids: Sequence[int]) -> str:
    if not group_ids:
        return ""
    n = len(group_ids)
    named = ", ".join(f"#{i}" for i in group_ids)
    return (f"Warning: {pick(n, 'group', 'groups')} {named} "
            f"{pick(n, 'was', 'were')} applied under different fit settings "
            "than those in force now.")


# ── the window ───────────────────────────────────────────────────────────────

class InvolsWindow(QMainWindow):
    applied = pyqtSignal(int)

    def __init__(self, paths: Sequence[str], db_path: str, *,
                 open_trace: Callable[[str], None] | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._paths = list(paths)
        self._db = db_path
        self._open_trace = open_trace
        self._rows: list[store.TraceRow] = []
        self._method = "own"
        self._average = store.get_average(db_path)
        self._summary: Summary | None = None
        self._applied = False
        self._selected_id: int | None = None
        self._owner: str | None = None
        self._unread = False
        self._build()
        self._reload()
        fit_on_screen(self, 980, 820)
        self._opening_height = self.height()
        self._settled = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._settled:
            self._settled = True
            QTimer.singleShot(0, self._settle_height)

    def _settle_height(self) -> None:
        # fit_on_screen asked for a width below the window's minimum width, so
        # the wrapped explanations were measured narrow and set a minimum
        # height that Qt kept after widening the window. Once the layout has
        # settled at the real width, the height drops to what was asked for,
        # or to what the window needs if that is more. Each step lowers the
        # minimum height, so it repeats until the height stops changing.
        QApplication.sendPostedEvents(None, 0)
        for _ in range(_SETTLE_STEPS):
            target = max(self._opening_height, self.minimumSizeHint().height())
            if self.height() <= target:
                return
            self.resize(self.width(), target)
            QApplication.sendPostedEvents(None, 0)
            QApplication.processEvents()

    # -- building --------------------------------------------------------

    def _build(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.addLayout(self._build_header())
        self._stale_label = self._note_label(emphasis=True)
        layout.addWidget(self._stale_label)
        self._plot = InvolsPlot()
        self._plot.box_drawn.connect(lambda *_: self._refresh_view())
        self._plot.point_selected.connect(self._on_point_selected)
        self._plot.point_opened.connect(self._on_point_opened)
        layout.addWidget(self._plot, 1)
        layout.addLayout(self._build_middle())
        layout.addLayout(self._build_selection_row())
        self._no_instrument_label = self._note_label()
        self._no_time_label = self._note_label()
        notes = QHBoxLayout()
        notes.addWidget(self._no_instrument_label, 1)
        notes.addWidget(self._no_time_label, 1)
        layout.addLayout(notes)
        self._build_apply(layout)
        keep_minimum_height(root)
        self.setCentralWidget(root)

    @staticmethod
    def _note_label(text: str = "", emphasis: bool = False) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(style.qss_emphasis() if emphasis else style.qss_text())
        return label

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._owner_label = QLabel()
        row.addWidget(self._owner_label)
        self.fit_controls = InvolsFitControls(self._db)
        self.fit_controls.changed.connect(self._reload)
        row.addWidget(self.fit_controls)
        row.addStretch(1)
        return row

    def _build_middle(self) -> QHBoxLayout:
        # The choices sit side by side and the readout beside them, so the
        # explanations and the readout use the window's width rather than its
        # height, and a long readout does not raise the minimum height.
        row = QHBoxLayout()
        row.addWidget(self._build_choices(), 1)
        self._readout_label = QLabel()
        self._readout_label.setWordWrap(True)
        self._readout_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self._readout_label, 1, Qt.AlignmentFlag.AlignTop)
        return row

    def _build_choices(self) -> QGroupBox:
        box = QGroupBox("How to set the InvOLS")
        layout = QGridLayout(box)
        self._radios: dict[str, QRadioButton] = {}
        group = QButtonGroup(box)
        for column, (key, title, when) in enumerate(_CHOICES):
            radio = QRadioButton(title)
            radio.setChecked(key == self._method)
            radio.toggled.connect(lambda on, k=key: self._on_choice(k, on))
            group.addButton(radio)
            self._radios[key] = radio
            layout.addWidget(radio, 0, column)
            layout.addWidget(self._note_label(when), 1, column,
                             Qt.AlignmentFlag.AlignTop)
            layout.setColumnStretch(column, 1)
        layout.addLayout(self._build_average_row(), 2, 0, 1, len(_CHOICES))
        return box

    def _build_average_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        label = QLabel("Average:")
        self._average_box = QComboBox()
        for key in AVERAGES:
            self._average_box.addItem(_AVERAGE_NAMES[key], key)
        self._average_box.setCurrentIndex(AVERAGES.index(self._average))
        for widget in (label, self._average_box):
            widget.setToolTip(_AVERAGE_TIP)
        self._average_box.currentIndexChanged.connect(
            lambda i: self.set_average(self._average_box.itemData(i)))
        row.addWidget(label)
        row.addWidget(self._average_box)
        row.addStretch(1)
        return row

    def _build_selection_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._selection_label = QLabel()
        self._selection_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._open_button = QPushButton("Open this trace")
        self._open_button.clicked.connect(self._on_open_clicked)
        row.addWidget(self._selection_label, 1)
        row.addWidget(self._open_button)
        return row

    def _build_apply(self, layout: QVBoxLayout) -> None:
        self._apply_button = QPushButton()
        self._apply_button.setStyleSheet(style.QSS_PRIMARY_ACTION)
        self._apply_button.clicked.connect(self._on_apply)
        row = QHBoxLayout()
        row.addWidget(self._apply_button)
        row.addWidget(self._note_label(_APPLY_NOTE), 1)
        self._status_label = self._note_label()
        row.addWidget(self._status_label, 1)
        layout.addLayout(row)

    # -- the public contract ---------------------------------------------

    def _report(self, action: str, exc: sqlite3.Error) -> None:
        """Log a catalog error and show it on the status line."""
        report_handled(self._status_label.setText, action, exc)
        self._status_label.setStyleSheet(style.qss_emphasis())

    def _mark_unread(self) -> None:
        """A reload failed, so the traces shown may not be the catalog's: Apply
        stays off until a reload succeeds."""
        self._unread = True
        self._update_apply(self._current_selection())

    def apply_scope(self, scope: dict) -> None:
        """Show the files of `scope`.  A catalog error goes to the caller, the
        dashboard, which shows and logs it, as for its other windows; this
        window says what failed and turns Apply off."""
        try:
            paths = scope_paths(scope, self._db)
            if paths != self._paths:
                self._plot.clear_box()
            self._paths = paths
            self._reload()
        except sqlite3.Error as exc:
            self._show_status(f"Change of scope failed: {type(exc).__name__}: "
                              f"{str(exc)[:120]}", emphasis=True)
            self._mark_unread()
            raise

    def refresh_params(self) -> None:
        try:
            self.fit_controls.refresh_from_db()
            self._reload()
        except sqlite3.Error as exc:
            self._report("Refresh of the fit settings", exc)
            self._mark_unread()

    def refresh_if_owner_changed(self) -> None:
        """Refresh the fit settings when the analysis queue now belongs to
        another person's parameter set than the one shown."""
        try:
            changed = _db.active_param_owner(self._db) != self._owner
        except sqlite3.Error as exc:
            self._report("Check of the parameter set", exc)
            return
        if changed:
            self.refresh_params()

    def method(self) -> str:
        return self._method

    def set_method(self, method: str) -> None:
        if method not in self._radios:
            raise ValueError(f"unknown method: {method!r}")
        self._radios[method].setChecked(True)

    def average(self) -> str:
        return self._average

    def set_average(self, average: str) -> None:
        try:
            store.set_average(average, self._db)
            self._average = average
            self._average_box.blockSignals(True)
            self._average_box.setCurrentIndex(AVERAGES.index(average))
            self._average_box.blockSignals(False)
            self._refresh_view()
        except sqlite3.Error as exc:
            # The box shows the average in use, not the one that failed to save.
            with signals_blocked(self._average_box):
                self._average_box.setCurrentIndex(AVERAGES.index(self._average))
            self._report("Change of average", exc)

    def readout(self) -> Summary | None:
        return self._summary

    # -- refreshing ------------------------------------------------------

    def _on_choice(self, method: str, checked: bool) -> None:
        if checked:
            self._method = method
            try:
                self._refresh_view()
            except sqlite3.Error as exc:
                self._report("Change of method", exc)

    def _reload(self, summary: Summary | None = None) -> None:
        self._rows = store.trace_rows(self._paths, self._db)
        self._plot.set_traces(self._rows)
        self.setWindowTitle(
            f"InvOLS — {plural(len(self._rows), 'trace', 'traces')}")
        owner = _db.active_param_owner(self._db)
        if owner != self._owner:
            # Another person's set is in force: its offset and window too.
            self.fit_controls.refresh_from_db()
        self._owner = owner
        self._owner_label.setText(f"Parameters: {self._owner}'s set")
        self._stale_label.setText(_stale_group_text(
            store.stale_setting_groups(self._paths, self._db)))
        self._unread = False
        self._refresh_view(summary)

    def _targets(self) -> list[store.TraceRow]:
        return [r for r in self._rows if usable_instrument(r.instrument_nm_v)]

    def _current_selection(self) -> _Selection | None:
        if self._method == "own":
            return None
        box = self._plot.box()
        if self._method == "box" and box is None:
            return None
        return _select(self._rows, self._method, box)

    def _refresh_view(self, summary: Summary | None = None) -> None:
        selection = self._current_selection()
        self._summary = None if selection is None else (summary or selection.summary)
        self._applied = summary is not None
        self._readout_label.setText(self._readout_message(selection))
        shown = self._summary
        self._plot.set_mean_line(
            applied_value(shown, self._average) if shown and shown.n else None)
        self._update_notes()
        self._update_apply(selection)
        self._update_selection()
        self._show_status("")

    def _show_status(self, text: str, emphasis: bool = False) -> None:
        self._status_label.setStyleSheet(
            style.qss_emphasis() if emphasis else style.qss_text())
        self._status_label.setText(text)

    def _readout_message(self, selection: _Selection | None) -> str:
        if self._method == "own":
            return _OWN_HINT
        if selection is None:
            return _DRAW_BOX
        return readout_text(ReadoutInput(
            self._summary, tuple(r.instrument_nm_v for r in self._targets()),
            self._method, self._average, selection.n_cut, selection.n_old))

    def _update_notes(self) -> None:
        no_instrument = [r for r in self._rows
                         if not usable_instrument(r.instrument_nm_v)]
        no_time = [r for r in self._targets() if r.time_s is None]
        self._no_instrument_label.setText(_no_instrument_text(len(no_instrument)))
        self._no_time_label.setText(_no_time_text(len(no_time)))

    # -- Apply -----------------------------------------------------------

    def _block_reason(self, selection: _Selection | None) -> str | None:
        if self._unread:
            return ("The catalog could not be read, so the traces shown may not "
                    "be the catalog's. Apply is off until it is read again: "
                    "change the scope, or close and reopen the window.")
        if not self._targets():
            return ("No trace in the window has an instrument InvOLS, so no "
                    "value can be applied.")
        if self._method == "own":
            if any(r.source == "ensemble" for r in self._rows):
                return None
            return ("Nothing to revert: every trace is already on its own fit. "
                    "Choose a mean to apply an ensemble value.")
        if selection is None:
            return "Draw a box on the plot first: click and drag over the traces to include."
        if self._applied:
            return "Already applied. Change the method, average, box, scope or fit settings to apply again."
        if selection.summary.n:
            return None
        if selection.n_old:
            return ("No trace has an own fit made under the fit settings in "
                    "force now by this version of the app; they are left out "
                    "until the queue fits them again.")
        return "No trace has an own fit to take a mean of."

    def _update_apply(self, selection: _Selection | None) -> None:
        reason = self._block_reason(selection)
        count = plural(len(self._targets()), "trace", "traces")
        self._apply_button.setText(f"Apply to all {count} in the window")
        self._apply_button.setEnabled(reason is None)
        self._apply_button.setToolTip(
            reason or f"Stores the value for all {count} in the window.")

    def _on_apply(self) -> None:
        action = "Revert to own fits" if self._method == "own" else "Apply"
        try:
            summary, message, written = self._write()
        except store.InvolsApplyError as exc:
            try:
                self._reload()
            except sqlite3.Error as reload_exc:
                self._report(action, reload_exc)
                self._mark_unread()
                return
            self._show_status(str(exc), emphasis=True)
            return
        except sqlite3.Error as exc:
            self._report(action, exc)
            return
        try:
            self._reload(summary)
        except sqlite3.Error as exc:
            self._report(action, exc)
            self._mark_unread()
        else:
            self._show_status(message)
        self.applied.emit(written)

    def _write(self) -> tuple[Summary | None, str, int]:
        target_ids = tuple(r.file_id for r in self._targets())
        if self._method == "own":
            written = store.apply_own(target_ids, self._db)
            return None, f"{plural(written, 'trace', 'traces')} returned to their own fits.", written
        selection = self._current_selection()
        box = self._plot.box() if self._method == "box" else None
        result = store.apply_ensemble(store.EnsembleRequest(
            selection.member_ids, target_ids, self._method, box,
            store.fit_settings_now(self._db), self._average), self._db)
        value = store.nm_v(applied_value(result.summary, self._average))
        message = f"Applied {value} to {plural(result.n_written, 'trace', 'traces')}."
        return result.summary, message, result.n_written

    # -- selecting and opening a trace -----------------------------------

    def _on_point_selected(self, index: int) -> None:
        if 0 <= index < len(self._rows):
            self._selected_id = self._rows[index].file_id
            try:
                self._update_selection()
            except sqlite3.Error as exc:
                self._report("Selection of a trace", exc)

    def _on_point_opened(self, index: int) -> None:
        self._on_point_selected(index)
        self._on_open_clicked()

    def _selected_row(self) -> store.TraceRow | None:
        return next((r for r in self._rows if r.file_id == self._selected_id), None)

    def _update_selection(self) -> None:
        row = self._selected_row()
        source = "" if row is None else store.source_labels(
            [row.file_id], self._db)[row.file_id]
        self._selection_label.setText(_selection_text(row, source))
        if row is None:
            reason = "Select a trace first: click a point on the plot."
        elif self._open_trace is None:
            reason = "No curve view is available to open this trace in."
        else:
            reason = None
        self._open_button.setEnabled(reason is None)
        self._open_button.setToolTip(reason or _OPEN_TIP)

    def _on_open_clicked(self) -> None:
        row = self._selected_row()
        if row is not None and self._open_trace is not None:
            self._open_trace(row.path)
