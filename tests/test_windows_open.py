# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Each of these windows and dialogs opens on a catalog of analysed curves and
shows that catalog's data: the force spectrum, the categorical statistics, the
WLC fit viewer, the isoforce viewer, the InvOLS window, and the Add data,
Remove files, Repoint, Define metadata and Date picker dialogs.  A window
that raises when it opens, or opens empty, fails here; so does one that,
showing that data, cannot be made small enough for a laptop screen
(laptop_screen.py, the screen test_window_sizing.py holds the other windows
to).  That check runs at the text size drawn here, and on Linux again with
all text 2.25 times as wide, as Windows draws it.  The InvOLS window is also
held to open no larger than the screen allows or it needs, and to stay no taller
than the screen with a mean chosen, a box drawn and its longest texts showing.  The FFT window is
left out on purpose: the owner calls it vestigial.

The catalog is made once for the whole file, by the app's own code.  Six files
are registered, one per synthetic curve in curve_factory (one_rupture,
two_rupture, noisy_two_rupture, two_outer_events, rising_two_rupture, flat),
given a temperature and an analyte, and analysed as the app's worker does:
queued, analysed, and the verdict published.  Only the reading of the curve file
is replaced, by the synthetic curve of that file.  Five files come out as
events and the flat one as a non-event; the fixture asserts that, so a failure
there says the catalog is wrong, not a window.  Every window but Add data reads
this catalog and does not write to it.  Add data scans, and a scan writes, so it
opens on an empty catalog of its own.
"""
import os
import sys
import time

import pytest
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialogButtonBox, QLabel, QLineEdit, QListWidget,
    QPushButton, QRadioButton, QTableWidget,
)

import curve_factory as cf
import laptop_screen
from smfs_catalog import curve_analysis, db, invols_window, qt_utils, quantities, roi_pipeline, style, variables

# one file per variant, in this order, and its measured date: three files on each date
VARIANT_ORDER = ["one_rupture", "two_rupture", "noisy_two_rupture",
                 "two_outer_events", "rising_two_rupture", "flat"]
DATES = ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"]
NOT_PUBLISHED = ("unanalysed", "unusable", "unavailable")


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """(db_path, stored paths in order, {stored path: variant}, event paths)."""
    folder = tmp_path_factory.mktemp("windows_open")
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


@pytest.fixture
def curve_files(monkeypatch, analysed):
    """The two windows that read the curve file when they draw get the synthetic curve."""
    _, _, variant_of, _ = analysed

    def load(path):
        return cf.make_curve(variant_of[db.normalize_path(path)])

    monkeypatch.setattr("smfs_catalog.wlc_view_window.load_force_curve", load)
    monkeypatch.setattr("smfs_catalog.isoforce_window.load_force_curve", load)
    return load


def _shown(window):
    window.show()
    QApplication.processEvents()
    return window


def _label_texts(window):
    return [lbl.text() for lbl in window.findChildren(QLabel)]


def _table_rows(table):
    return [[table.item(r, c).text() if table.item(r, c) else ""
             for c in range(table.columnCount())] for r in range(table.rowCount())]


def _list_texts(widget):
    return [widget.item(i).text() for i in range(widget.count())]


def test_force_spectrum_window_plots_the_catalogs_rupture_forces(analysed):
    from smfs_catalog.force_spectrum_window import ForceSpectrumWindow
    db_path, _, _, event_paths = analysed
    forces = variables.columns(event_paths, ["seg_force_pN"], db_path)[1]["seg_force_pN"]
    win = _shown(ForceSpectrumWindow(event_paths, db_path, caption="test"))
    try:
        header = next(t for t in _label_texts(win) if "ruptures fitted" in t)
        assert f"{len(event_paths)} ruptures fitted" in header
        assert "0 dropped" in header
        assert "T = 298.1 K" in header
        scatters = [item for plot in win.findChildren(pg.PlotWidget)
                    for item in plot.plotItem.items if isinstance(item, pg.ScatterPlotItem)]
        assert len(scatters) == 1
        assert sorted(scatters[0].getData()[1]) == pytest.approx(sorted(forces))
        tables = win.findChildren(QTableWidget)
        assert tables
        shown = " ".join(" ".join(row) for t in tables for row in _table_rows(t))
        for model in ("Bell-Evans", "DHS cusp", "DHS linear-cubic"):
            assert model in shown
    finally:
        win.close()


def test_categorical_window_counts_the_catalogs_event_verdicts(analysed):
    from smfs_catalog.categorical_window import CategoricalStatsWindow
    db_path, paths, _, event_paths = analysed
    pairs = [(r["path"], r["event"]) for r in db.list_queue(db_path)]
    win = _shown(CategoricalStatsWindow("event", "Event", pairs, db_path, session_info=None))
    try:
        info = next(t for t in _label_texts(win) if "files" in t and "categories" in t)
        assert f"{len(paths)} files" in info
        assert "2 categories" in info
        assert f"event: {len(event_paths)}" in info
        assert f"non_event: {len(paths) - len(event_paths)}" in info
        listed = " ".join(t for lw in win.findChildren(QListWidget) for t in _list_texts(lw))
        for path in paths:
            assert os.path.basename(path) in listed
    finally:
        win.close()


def test_wlc_view_window_draws_the_first_curve_and_its_stored_fit(analysed, curve_files):
    from smfs_catalog.wlc_view_window import WlcViewWindow
    db_path, _, variant_of, event_paths = analysed
    dates = db.get_measured_dates(event_paths, db_path)
    ordered = sorted(event_paths, key=lambda p: (dates.get(p) or "", p))
    first = cf.make_curve(variant_of[ordered[0]])
    win = _shown(WlcViewWindow(ordered, 0, db_path))
    try:
        texts = _label_texts(win)
        assert f"1 / {len(ordered)}" in texts
        assert any(os.path.basename(ordered[0]) in t for t in texts)
        plots = win.findChildren(pg.PlotWidget)
        titles = [p.plotItem.titleLabel.text or "" for p in plots]
        assert any(t.startswith("segments") for t in titles)
        for bad in ("Could not load curve file", "No ROI found", "rror"):
            assert not any(bad in t for t in titles)
        drawn = [item.getData() for p in plots for item in p.plotItem.listDataItems()]
        retract = [(x, y) for x, y in drawn if x is not None and len(x) == len(first.piezo_retr)]
        assert len(retract) == 1
        assert retract[0][0] == pytest.approx(first.piezo_retr)
    finally:
        win.close()


def test_isoforce_window_reads_out_the_isoforce_distance_of_the_catalog(analysed, curve_files):
    from smfs_catalog.isoforce_window import IsoforceWindow
    db_path, _, variant_of, event_paths = analysed
    seg = roi_pipeline.segment_summary_bulk(
        event_paths, roi_pipeline.read_segment_select(db_path), db_path)
    cohort = [p for p in event_paths if seg[p]["dX_iso_nm"] is not None]
    assert [variant_of[p] for p in cohort] == ["rising_two_rupture"]
    dX = seg[cohort[0]]["dX_iso_nm"]
    expected = "ΔX_iso (isoforce distance) = " + quantities.format_value(
        "seg_dX_iso_nm", dX, with_unit=True)
    win = _shown(IsoforceWindow(cohort, 0, db_path, population="hit"))
    try:
        texts = _label_texts(win)
        assert any(expected in t for t in texts)
        assert "1 / 1" in texts
    finally:
        win.close()


def test_add_data_dialog_scans_a_folder_and_reports_what_it_found(
        catalog, tmp_path, monkeypatch):
    from smfs_catalog import add_data_dialog
    from smfs_catalog.add_data_dialog import AddDataDialog
    messages = {"information": [], "warning": [], "critical": []}
    monkeypatch.setattr(add_data_dialog.QMessageBox, "information",
                        lambda *a, **k: messages["information"].append(a[1:3]))
    monkeypatch.setattr(add_data_dialog.QMessageBox, "warning",
                        lambda *a, **k: messages["warning"].append(a[1:3]))
    monkeypatch.setattr(add_data_dialog.QMessageBox, "critical",
                        lambda *a, **k: messages["critical"].append(a[1:3]))
    folder = tmp_path / "empty_folder"
    folder.mkdir()
    dlg = _shown(AddDataDialog(catalog))
    try:
        assert dlg.windowTitle() == "Add data"
        edits = dlg.findChildren(QLineEdit)
        assert len(edits) == 1 and edits[0].text() == ""
        edits[0].setText(str(folder))
        dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        QApplication.processEvents()
        assert messages["warning"] == [] and messages["critical"] == []
        assert len(messages["information"]) == 1
        text = " ".join(str(part) for part in messages["information"][0])
        assert "New folder." in text
        assert "Found 0 .ibw files" in text
        assert dlg.result() == dlg.DialogCode.Accepted
    finally:
        dlg.close()


def test_remove_files_dialog_counts_the_cohort_and_defaults_to_keeping_the_files(analysed):
    from smfs_catalog.remove_files_dialog import RemoveFilesDialog
    db_path, paths, _, event_paths = analysed
    info = db.describe_removal_scope(paths, db_path)
    dlg = _shown(RemoveFilesDialog(paths, db_path))
    try:
        texts = _label_texts(dlg)
        assert f"{len(paths)} file(s) in this cohort" in texts
        assert (f"  {info['n_classified']} carry an analysis verdict "
                f"({len(event_paths)} classified as events)\n"
                f"  {info['n_with_fits']} hold stored ROI/WLC fits\n"
                f"  {len(paths)} are currently in the analysis queue") in texts
        assert info["n_classified"] == len(paths)
        checked = [rb.text() for rb in dlg.findChildren(QRadioButton) if rb.isChecked()]
        assert checked == ["Erase the analysis, keep the files in the catalog"]
    finally:
        dlg.close()


def test_repoint_dialog_lists_the_folder_the_catalog_holds_and_its_file_count(analysed):
    from smfs_catalog.repoint_dialog import RepointDataDialog
    db_path, paths, _, _ = analysed
    # The folder as the catalog stores it: on Windows a drive letter and backslashes.
    folder = os.path.dirname(paths[0])
    dlg = _shown(RepointDataDialog(db_path))
    try:
        rows = [row for t in dlg.findChildren(QTableWidget) for row in _table_rows(t)]
        assert len(rows) == 1
        assert rows[0][0] == folder
        assert rows[0][1] == str(len(paths))
        assert rows[0][2] == str(len(paths))
    finally:
        dlg.close()


def test_define_metadata_dialog_offers_the_analyte_the_catalog_holds(analysed):
    from smfs_catalog.bulk_metadata_dialog import BulkMetadataDialog
    db_path, paths, _, _ = analysed
    dlg = _shown(BulkMetadataDialog(paths, db_path))
    try:
        assert f"{len(paths)} file(s) in this cohort" in _label_texts(dlg)
        offered = [{box.itemText(i) for i in range(box.count())}
                   for box in dlg.findChildren(QComboBox)]
        assert any("titin" in items for items in offered)
    finally:
        dlg.close()


def test_date_picker_dialog_lists_each_measured_date_with_its_file_count(analysed):
    from smfs_catalog.date_picker_dialog import DatePickerDialog
    db_path, _, _, _ = analysed
    per_date = {d: DATES.count(d) for d in sorted(set(DATES))}
    sigs, code = curve_analysis.owner_signatures(db_path)
    states = db.day_states(sigs, code, db_path,
                           curve_types=curve_analysis.analysable_curve_types())
    assert states == {d: {"fresh": n, "stale": 0, "new": 0}
                      for d, n in per_date.items()}
    dlg = _shown(DatePickerDialog(db_path))
    try:
        deadline = time.monotonic() + 10
        while not dlg._worker.isFinished() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
        listed = [t for lw in dlg.findChildren(QListWidget) for t in _list_texts(lw)]
        assert listed == [
            "2026-01-01 · 3 files: 3 up to date · 0 stale params · 0 not analysed",
            "2026-01-02 · 3 files: 3 up to date · 0 stale params · 0 not analysed",
        ]
    finally:
        dlg.close()


WINDOWS = ["ForceSpectrumWindow", "CategoricalStatsWindow", "WlcViewWindow",
           "IsoforceWindow", "AddDataDialog", "RemoveFilesDialog",
           "RepointDataDialog", "BulkMetadataDialog", "DatePickerDialog",
           "InvolsWindow"]


# What the app passes the two viewers as `session_info`, with invented values as
# long as the longest real ones: a directory of 67 characters with spaces, an
# experimentalist of 12, an analyte of 20, a technique of 10.
SESSION_INFO = {
    "experimentalist": "Experiment A",
    "directory": "/data/afm/Experimentalist A/250826 SAMPLE-AB-01 Drop 6/5001-6000 PR",
    "analyte": "Analyte sample AB-01",
    "technique": "Technique1",
    "n_curves": 1000,
}


def _build(name, analysed, empty_catalog):
    """The window called `name`, built on the catalog as its test above builds it."""
    from smfs_catalog.add_data_dialog import AddDataDialog
    from smfs_catalog.bulk_metadata_dialog import BulkMetadataDialog
    from smfs_catalog.categorical_window import CategoricalStatsWindow
    from smfs_catalog.date_picker_dialog import DatePickerDialog
    from smfs_catalog.force_spectrum_window import ForceSpectrumWindow
    from smfs_catalog.invols_window import InvolsWindow
    from smfs_catalog.isoforce_window import IsoforceWindow
    from smfs_catalog.remove_files_dialog import RemoveFilesDialog
    from smfs_catalog.repoint_dialog import RepointDataDialog
    from smfs_catalog.wlc_view_window import WlcViewWindow
    db_path, paths, variant_of, event_paths = analysed
    builders = {
        "InvolsWindow": lambda: InvolsWindow(event_paths, db_path),
        "ForceSpectrumWindow": lambda: ForceSpectrumWindow(
            event_paths, db_path, caption="test"),
        "CategoricalStatsWindow": lambda: CategoricalStatsWindow(
            "event", "Event", [(r["path"], r["event"]) for r in db.list_queue(db_path)],
            db_path, session_info=None),
        "WlcViewWindow": lambda: WlcViewWindow(
            event_paths, 0, db_path, session_info=SESSION_INFO),
        "IsoforceWindow": lambda: IsoforceWindow(
            [p for p in event_paths if variant_of[p] == "rising_two_rupture"], 0, db_path,
            population="hit", session_info=SESSION_INFO),
        "AddDataDialog": lambda: AddDataDialog(empty_catalog),
        "RemoveFilesDialog": lambda: RemoveFilesDialog(paths, db_path),
        "RepointDataDialog": lambda: RepointDataDialog(db_path),
        "BulkMetadataDialog": lambda: BulkMetadataDialog(paths, db_path),
        "DatePickerDialog": lambda: DatePickerDialog(db_path),
    }
    return builders[name]()


@pytest.mark.parametrize("scale", [
    pytest.param(1, id="text-as-drawn-here"),
    pytest.param(laptop_screen.WINDOWS_TEXT_SCALE, id="text-as-wide-as-on-windows",
                 marks=pytest.mark.skipif(
                     sys.platform == "win32",
                     reason="on Windows the plain run already measures text that wide"))])
@pytest.mark.parametrize("name", WINDOWS)
def test_the_window_fits_a_laptop_screen(name, scale, analysed, curve_files, catalog):
    with laptop_screen.text_scaled(scale):
        width, height = laptop_screen.minimum_size(_build(name, analysed, catalog))
    print(f"{name}: {width} x {height} px")
    measured = (f" (measured with text {scale} times as wide, as Windows draws it)"
                if scale != 1 else "")
    assert width <= laptop_screen.MAX_WIDTH, (
        f"{name} cannot be made narrower than {width} px, so it opens with its "
        f"right-hand edge off a {laptop_screen.MAX_WIDTH} px screen{measured}.")
    assert height <= laptop_screen.MAX_HEIGHT, (
        f"{name} cannot be made shorter than {height} px, so its title bar lands "
        f"above the top of a {laptop_screen.MAX_HEIGHT} px screen and the window "
        f"cannot be dragged back{measured}.")


TEXT_SCALES = [
    pytest.param(1, id="text-as-drawn-here"),
    pytest.param(laptop_screen.WINDOWS_TEXT_SCALE, id="text-as-wide-as-on-windows",
                 marks=pytest.mark.skipif(
                     sys.platform == "win32",
                     reason="on Windows the plain run already measures text that wide"))]


# Known: with text as wide as Windows draws it, these two are not too wide, but
# their word-wrapped labels need more height than a laptop screen has.
TALL_WHEN_WRAPPED = {
    "RemoveFilesDialog": "needs about 937 px of height at its minimum width of "
                         "633 px once its word-wrapped labels wrap, more than a "
                         "laptop screen; its labels are clipped when it opens "
                         "(measured on one machine; varies with its fonts)",
    "RepointDataDialog": "needs about 1001 px of height at its minimum width of "
                         "336 px once its word-wrapped labels wrap, more than a "
                         "laptop screen; its labels are clipped when it opens "
                         "(measured on one machine; varies with its fonts)",
}


@pytest.mark.parametrize("scale", TEXT_SCALES)
@pytest.mark.parametrize("name", WINDOWS)
def test_the_window_fits_a_laptop_screen_with_its_rows_and_labels_wrapped(
        name, scale, analysed, curve_files, catalog, request):
    """The height of minimumSizeHint counts each wrapping row and word-wrapped
    label as one line.  This is the height the window needs at its minimum
    width with them wrapped."""
    if name in TALL_WHEN_WRAPPED:
        if scale != 1 or sys.platform == "win32":
            # Not strict: the size depends on the machine's fonts, and Windows
            # draws text about, not exactly, as wide as 2.25 times.
            request.applymarker(pytest.mark.xfail(
                strict=False, reason=TALL_WHEN_WRAPPED[name]))
    with laptop_screen.text_scaled(scale):
        width = laptop_screen.minimum_size(_build(name, analysed, catalog))[0]
        height = laptop_screen.wrapped_height(_build(name, analysed, catalog))
    print(f"{name}: {height} px needed at {width} px wide")
    assert height <= laptop_screen.MAX_HEIGHT, (
        f"{name} needs {height} px of height at its minimum width of {width} px, "
        f"with its rows and labels wrapped, so its title bar lands above the top of "
        f"a {laptop_screen.MAX_HEIGHT} px screen (text {scale} times as wide).")


@pytest.mark.parametrize("scale", TEXT_SCALES)
@pytest.mark.parametrize("name", ["WlcViewWindow", "IsoforceWindow", "AddDataDialog",
                                  "ClassLinePlotWindow", "VariableStatsWindow",
                                  "InvolsWindow"])
def test_nothing_is_drawn_over_or_clipped_at_the_opening_or_the_smallest_size(
        name, scale, analysed, curve_files, catalog):
    with laptop_screen.text_scaled(scale):
        window = (_header_windows(analysed, catalog)[name]()
                  if name in ("ClassLinePlotWindow", "VariableStatsWindow")
                  else _build(name, analysed, catalog))
        opened, smallest, when_opened, at_minimum = (
            laptop_screen.squeezed_when_opened_and_at_minimum(window))
    report = []
    if when_opened:
        report.append(f"at {opened[0]}x{opened[1]}, the size it opens at: "
                      + "; ".join(when_opened))
    if at_minimum:
        report.append(f"at {smallest[0]}x{smallest[1]}, the smallest size it reports: "
                      + "; ".join(at_minimum))
    assert not report, f"{name}, text {scale} times as wide: " + " | ".join(report)


@pytest.mark.parametrize("scale", TEXT_SCALES)
def test_the_invols_window_opens_no_larger_than_the_screen_allows_or_it_needs(
        scale, analysed, curve_files, catalog):
    """fit_on_screen bounds the size a window asks for; a window whose minimum is
    larger than that asks is widened or lengthened by Qt, and may then be taller
    than the screen allows with its bottom edge, and its buttons, below the
    screen.  The size it opens at may exceed the bound only by what it needs."""
    with laptop_screen.text_scaled(scale):
        window = _build("InvolsWindow", analysed, catalog)
        try:
            _shown(window)
            avail = (window.screen() or QApplication.primaryScreen()).availableGeometry()
            allowed = (avail.width() - qt_utils._SCREEN_MARGIN,
                       avail.height() - qt_utils._SCREEN_MARGIN)
            opened = (window.width(), window.height())
            needed = (window.minimumSizeHint().width(),
                      window.minimumSizeHint().height())
        finally:
            window.close()
    print(f"InvolsWindow: opens at {opened}, allowed {allowed}, needs {needed}")
    for axis, label in ((0, "wide"), (1, "tall")):
        assert opened[axis] <= max(allowed[axis], needed[axis]), (
            f"InvolsWindow opens {opened[axis]} px {label} (text {scale} times as "
            f"wide), but the screen allows {allowed[axis]} px and it needs only "
            f"{needed[axis]} px at its minimum, so it opens {label}er than both "
            f"and its bottom can land below a laptop screen.")


@pytest.mark.parametrize("method", ["all", "box"])
@pytest.mark.parametrize("scale", TEXT_SCALES)
def test_the_invols_window_in_its_tallest_state_still_fits_a_laptop_screen(
        scale, method, analysed, curve_files, catalog):
    """The readout under the method choices, the stale-settings warning, the
    notes and the status line are word-wrapped labels whose heights the window
    adds to its minimum height.  With a mean chosen, a box drawn and the longest
    texts showing, the window must still be no taller than a laptop screen
    (frame included, as the other height checks count it) and keep its Apply
    row inside; if the minimum rises past the screen, Apply lands below it and
    you cannot reach it."""
    with laptop_screen.text_scaled(scale):
        window = _build("InvolsWindow", analysed, catalog)
        try:
            window.set_method(method)
            window._plot.commit_box(-1e9, 1e9, -1e9, 1e9)
            window._stale_label.setText(invols_window._stale_group_text(range(1, 7)))
            window._no_instrument_label.setText(
                invols_window._no_instrument_text(99))
            window._no_time_label.setText(invols_window._no_time_text(99))
            window._show_status("Applied 123.456 nm/V to 99 traces. " * 2)
            window.show()
            QApplication.processEvents()
            frame = window.frameGeometry().height() - window.height()
            hint = window.minimumSizeHint().height()
            window.resize(window.width(), hint)
            QApplication.processEvents()
            apply_bottom = window._apply_button.mapTo(
                window, window._apply_button.rect().bottomLeft()).y()
            readout_lines = window._readout_label.height() // max(
                1, window._readout_label.fontMetrics().lineSpacing())
        finally:
            window.close()
    print(f"InvolsWindow {method}: minimum height {hint} + frame {frame}, "
          f"Apply bottom {apply_bottom}, readout about {readout_lines} lines")
    assert hint + frame <= laptop_screen.MAX_HEIGHT, (
        f"InvolsWindow needs {hint + frame} px of height at its minimum with the "
        f"method '{method}' chosen and its longest texts showing (text {scale} "
        f"times as wide), more than a {laptop_screen.MAX_HEIGHT} px laptop screen.")
    assert apply_bottom + frame <= laptop_screen.MAX_HEIGHT, (
        f"InvolsWindow's Apply button ends {apply_bottom + frame} px down with the "
        f"method '{method}' chosen (text {scale} times as wide), below a "
        f"{laptop_screen.MAX_HEIGHT} px laptop screen.")


def test_the_invols_window_settles_to_its_real_minimum_when_layout_changes_are_pending(
        analysed, curve_files, catalog):
    """The window settles its height once, after it is first shown.  If layout
    changes are still waiting to be processed at that moment, the minimum height
    it reads is stale and it stops there for good; the waiting changes then
    leave it taller than it asked for or needs, with its bottom and Apply button
    pushed down the screen.  Afterwards its height must be the one it asked for,
    or what it really needs if that is more."""
    window = _build("InvolsWindow", analysed, catalog)
    try:
        _shown(window)
        QApplication.processEvents()
        asked = window._opening_height
        window._status_label.setText("a long status line " * 400)
        QApplication.processEvents()
        window._status_label.setText("")
        window._settle_height()
        QApplication.processEvents()
        needed = window.minimumSizeHint().height()
        height = window.height()
    finally:
        window.close()
    print(f"InvolsWindow settles at {height} px; asked {asked}, needs {needed}")
    assert height == max(asked, needed), (
        f"InvolsWindow is {height} px tall after it settles, but it asked for "
        f"{asked} px and needs {needed} px, so it should be {max(asked, needed)} px.")


@pytest.mark.parametrize("scale", [1, laptop_screen.WINDOWS_TEXT_SCALE])
def test_the_session_header_is_drawn_at_the_caption_size_as_it_is_when_made(scale):
    """text_scaled scales style.FONT_CAPTION_PT; a header that took its size
    from a copy made at import would stay small beside text that has grown."""
    with laptop_screen.text_scaled(scale):
        header = qt_utils._make_session_header(SESSION_INFO)
        assert header.font().pointSize() == style.FONT_CAPTION_PT
        assert style.FONT_CAPTION_PT == round(8 * scale)


@pytest.mark.parametrize("name", ["WlcViewWindow", "IsoforceWindow"])
def test_stepping_through_the_curves_does_not_move_the_buttons(
        name, analysed, curve_files, catalog):
    """The Go to buttons and Export follow two labels whose width changes with
    each curve (its number and its file name); they stay where they are, at the
    widest screen a window must fit."""
    _, _, variant_of, event_paths = analysed
    names = [os.path.basename(p) for p in event_paths]
    assert len({len(n) for n in names}) > 1, "the curves' file names are all as long"
    from smfs_catalog.isoforce_window import IsoforceWindow
    from smfs_catalog.wlc_view_window import WlcViewWindow
    db_path = analysed[0]
    if name == "WlcViewWindow":
        win = WlcViewWindow(event_paths, 0, db_path, session_info=SESSION_INFO)
    else:
        win = IsoforceWindow(event_paths, 0, db_path, population="hit",
                             session_info=SESSION_INFO)
    win = _shown(win)
    # Wide enough for the whole row to sit on one line, as it does on the screens
    # the windows ask to open on (1300 and 1100 px wide); the test screen is smaller.
    win.resize(laptop_screen.MAX_WIDTH, 700)
    QApplication.processEvents()
    try:
        go_buttons = win._go_btns[0].parentWidget().findChildren(QPushButton)
        buttons = go_buttons + [win._export_btn]
        nav = next(f for f in laptop_screen.flow_layouts(win)
                   if any(f.itemAt(i).widget() is win._counter for i in range(f.count())))

        def state():
            QApplication.processEvents()
            return ([b.mapTo(win, b.rect().topLeft()).x() for b in buttons],
                    nav.geometry().height(), win._fname_label.text())

        x0, height0, _ = state()
        seen = []
        for _ in range(len(event_paths) - 1):
            win._next_btn.click()
            x, height, fname = state()
            seen.append((fname, x, height))
        assert len({f for f, _, _ in seen} | {win._fname_label.text()}) > 1
        for fname, x, height in seen:
            assert x == x0, (f"with {fname} on screen the buttons "
                             f"{[b.text() for b in buttons]} are at x = {x}, "
                             f"not at {x0} as with the first curve")
            assert height == height0, (f"with {fname} on screen the navigation row "
                                       f"is {height} px high, not {height0} px")
    finally:
        win.close()


def test_reserved_label_widths_hold_every_name_among_names_of_equal_length():
    """The reserve must come from the widest name in px, not the one with most
    characters: two names of the same length can differ a lot in width."""
    from PyQt6.QtWidgets import QLabel
    from smfs_catalog.widgets import reserve_label_widths
    paths = ["/d/a/Line0001.ibw", "/d/b/Mwmw0001.ibw", "/d/c/iiii0001.ibw"]
    assert len({len(os.path.basename(p)) for p in paths}) == 1
    counter, fname = QLabel(), QLabel()
    reserve_label_widths(counter, fname, paths)
    for path in paths:
        name = os.path.basename(path)
        fname.setText(name)
        assert fname.sizeHint().width() <= fname.minimumWidth(), (
            f"{name} needs {fname.sizeHint().width()} px but {fname.minimumWidth()} "
            f"px are reserved for the file name")
    for k in range(1, len(paths) + 1):
        counter.setText(f"{k} / {len(paths)}")
        assert counter.sizeHint().width() <= counter.minimumWidth()


# What the WLC viewer's manual row shows beside its controls: its shortest and
# its longest form, as _load_and_fit writes them.
MANUAL_STATUS_SHORTEST = "Primary: none   Secondary: none"
MANUAL_STATUS_LONGEST = ("Primary: seg 12   Secondary: seg 12   "
                         "(stored choice needs review)")


@pytest.mark.parametrize("scale", TEXT_SCALES)
def test_the_manual_row_controls_stay_put_when_its_status_text_changes(
        scale, analysed, curve_files):
    """The status label is set on the label directly, not by stepping to curves
    with and without a stored segment choice: the fixture curves have none."""
    from smfs_catalog.wlc_view_window import WlcViewWindow
    with laptop_screen.text_scaled(scale):
        win = _shown(WlcViewWindow(analysed[3], 0, analysed[0], session_info=SESSION_INFO))
        win.resize(laptop_screen.MAX_WIDTH, 700)
        QApplication.processEvents()
        try:
            row = next(f for f in laptop_screen.flow_layouts(win)
                       if any(f.itemAt(i).widget() is win._manual_status_label
                              for i in range(f.count())))
            combos = [win._view_combo, win._chain_combo]

            def state(text):
                win._manual_status_label.setText(text)
                QApplication.processEvents()
                return ([c.mapTo(win, c.rect().topLeft()).x() for c in combos],
                        row.geometry().height())

            short_x, short_height = state(MANUAL_STATUS_SHORTEST)
            long_x, long_height = state(MANUAL_STATUS_LONGEST)
        finally:
            win.close()
    assert long_x == short_x, (
        f"the View and Chain model boxes are at x = {short_x} with the shortest "
        f"status text and at x = {long_x} with the longest")
    assert long_height == short_height, (
        f"the manual row is {short_height} px high with the shortest status text "
        f"and {long_height} px with the longest")


def _header_windows(analysed, catalog):
    """{name: builder} of the windows that draw the session header and that
    the suite can build, each given SESSION_INFO."""
    from smfs_catalog.categorical_window import CategoricalStatsWindow
    from smfs_catalog.class_lineplot_window import ClassLinePlotWindow
    from smfs_catalog.decomposition_window import DecompositionWindow
    from smfs_catalog.display_roi import ROIWindow
    from smfs_catalog.event_summary_window import EventSummaryWindow
    from smfs_catalog.fft_window import FftWindow
    from smfs_catalog.normalized_2dh_window import Normalized2DHWindow
    from smfs_catalog.rawcurve_window import RawCurveWindow
    from smfs_catalog.variable_window import VariableStatsWindow
    import fakeworker
    db_path, _, _, event_paths = analysed
    return {
        "CategoricalStatsWindow": lambda: CategoricalStatsWindow(
            "event", "Event", [(r["path"], r["event"]) for r in db.list_queue(db_path)],
            db_path, session_info=SESSION_INFO),
        "ClassLinePlotWindow": lambda: ClassLinePlotWindow(
            "non_event", db_path, session_info=SESSION_INFO),
        "DecompositionWindow": lambda: DecompositionWindow(
            db_path, session_info=SESSION_INFO),
        "ROIWindow": lambda: ROIWindow(db_path, session_info=SESSION_INFO),
        "EventSummaryWindow": lambda: EventSummaryWindow(
            [], db_path, session_info=SESSION_INFO),
        "FftWindow": lambda: FftWindow(session_info=SESSION_INFO),
        "Normalized2DHWindow": lambda: Normalized2DHWindow(
            [], db_path, SESSION_INFO),
        "RawCurveWindow": lambda: RawCurveWindow(
            fakeworker.FakeWorker(), db_path=db_path, session_info=SESSION_INFO),
        "VariableStatsWindow": lambda: VariableStatsWindow(
            "seg_force_pN", event_paths, db_path, session_info=SESSION_INFO),
    }


@pytest.mark.parametrize("scale", TEXT_SCALES)
@pytest.mark.parametrize("name", [
    "CategoricalStatsWindow", "ClassLinePlotWindow", "DecompositionWindow",
    "ROIWindow", "EventSummaryWindow", "FftWindow", "Normalized2DHWindow",
    "RawCurveWindow", "VariableStatsWindow", "WlcViewWindow", "IsoforceWindow"])
def test_the_session_header_is_kept_whole_in_every_window_that_shows_it(
        name, scale, analysed, curve_files, catalog):
    with laptop_screen.text_scaled(scale):
        if name in ("WlcViewWindow", "IsoforceWindow"):
            window = _build(name, analysed, catalog)
        else:
            window = _header_windows(analysed, catalog)[name]()
        opened, smallest, when_opened, at_minimum = (
            laptop_screen.squeezed_when_opened_and_at_minimum(window))
    # Only the header is judged here: what else a window squeezes is the business
    # of its own tests.
    header = f"the label {SESSION_INFO['experimentalist']!r}"[:-1]
    when_opened = [p for p in when_opened if header in p]
    at_minimum = [p for p in at_minimum if header in p]
    report = []
    if when_opened:
        report.append(f"at {opened[0]}x{opened[1]}, the size it opens at: "
                      + "; ".join(when_opened))
    if at_minimum:
        report.append(f"at {smallest[0]}x{smallest[1]}, the smallest size it reports: "
                      + "; ".join(at_minimum))
    assert not report, f"{name}, text {scale} times as wide: " + " | ".join(report)


def test_a_widget_kept_at_its_minimum_height_is_freed_without_a_garbage_collector_pass():
    """keep_minimum_height must not leave a reference cycle: the window is freed
    when Python drops its last reference to it, not when the collector next
    runs.  No deleteLater: Qt would then free it whatever Python still holds."""
    import gc
    import weakref
    from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
    from smfs_catalog.widgets import keep_minimum_height
    gc.collect()
    gc.disable()
    try:
        widget = QWidget()
        QVBoxLayout(widget).addWidget(QLabel("text"))
        keep_minimum_height(widget)
        alive = weakref.ref(widget)
        del widget
        assert alive() is None, "the widget is still alive after its last reference went"
    finally:
        gc.enable()


# Known: with text as wide as Windows draws it, this window cannot be made
# shorter than a laptop screen, from rows this test does not look at.
TOO_WIDE_WITH_WIDE_TEXT = {
    "ROIWindow": "cannot be made shorter than about 1037 px with text as wide "
                 "as Windows draws it: its stacked strips and plots are taller "
                 "than a laptop screen (measured on one machine; varies with "
                 "its fonts)",
}


@pytest.mark.parametrize("scale", TEXT_SCALES)
@pytest.mark.parametrize("name", [
    "CategoricalStatsWindow", "ClassLinePlotWindow", "DecompositionWindow",
    "ROIWindow", "EventSummaryWindow", "FftWindow", "Normalized2DHWindow",
    "RawCurveWindow", "VariableStatsWindow"])
def test_the_windows_with_a_session_header_fit_a_laptop_screen(
        name, scale, analysed, curve_files, catalog, request):
    """Each window that shows the session header, with the header, can be made
    no larger than the screen; its rows and labels are held whole at the size
    it is made."""
    if name in TOO_WIDE_WITH_WIDE_TEXT and (scale != 1 or sys.platform == "win32"):
        # Not strict: the size depends on the machine's fonts, and Windows
        # draws text about, not exactly, as wide as 2.25 times.
        request.applymarker(pytest.mark.xfail(
            strict=False, reason=TOO_WIDE_WITH_WIDE_TEXT[name]))
    with laptop_screen.text_scaled(scale):
        window = _header_windows(analysed, catalog)[name]()
        width, height = laptop_screen.minimum_size(window)
        widest = laptop_screen.widest_parts(window)
    print(f"{name}: {width} x {height} px")
    assert width <= laptop_screen.MAX_WIDTH, (
        f"{name} cannot be made narrower than {width} px (text {scale} times as "
        f"wide); its widest parts: {widest}")
    assert height <= laptop_screen.MAX_HEIGHT, (
        f"{name} cannot be made shorter than {height} px (text {scale} times as wide)")


NON_EVENT_FILES = ["one_rupture.ibw", "two_rupture.ibw", "noisy_two_rupture.ibw",
                   "two_outer_events.ibw", "rising_two_rupture.ibw"]


def test_stepping_through_the_class_lineplot_curves_does_not_move_the_buttons(
        analysed, monkeypatch):
    """The Go to buttons and Export list follow two labels whose width changes
    with each curve (its number and its file name); they stay where they are,
    at the widest screen a window must fit.  The window lists the queue's
    non-events, so the queue is given five, as the Non-events window reads it."""
    from types import SimpleNamespace
    import numpy as np
    from smfs_catalog import class_lineplot_window as clw
    assert len({len(n) for n in NON_EVENT_FILES}) > 1, "the file names are all as long"
    rows = [{"path": f"/data/session/{n}", "filename": n, "event": "non_event",
             "status": "done"} for n in NON_EVENT_FILES]
    monkeypatch.setattr(clw._db, "list_queue", lambda _db: rows)
    monkeypatch.setattr(clw, "load_force_curve", lambda _p: SimpleNamespace(
        piezo_retr=np.array([1.0, 2.0]), defl_retr=np.array([3.0, 4.0])))
    win = _shown(clw.ClassLinePlotWindow(
        "non_event", analysed[0], session_info=SESSION_INFO))
    win.resize(laptop_screen.MAX_WIDTH, 700)
    QApplication.processEvents()
    try:
        buttons = list(win._go_btns) + [win._export_btn]
        nav = laptop_screen.row_containing(win, win._counter)

        def state():
            QApplication.processEvents()
            return ([laptop_screen.x_in(win, b) for b in buttons],
                    nav.geometry().height(), win._fname_label.text())

        x0, height0, _ = state()
        seen = []
        for _ in range(len(rows) - 1):
            win._next_btn.click()
            seen.append(state())
        for fname, (x, height) in ((f, (x, h)) for x, h, f in seen):
            assert x == x0, (f"with {fname} on screen the buttons "
                             f"{[b.text() for b in buttons]} are at x = {x}, "
                             f"not at {x0} as with the first curve")
            assert height == height0, (f"with {fname} on screen the navigation row "
                                       f"is {height} px high, not {height0} px")
    finally:
        win.close()


# The longest text the Variable window's two labels hold: the applied bounds at
# six decimals with units, and the drift readout with its verdict and rho.
APPLIED_LONGEST = "applied: -1234.567890 nm ≤ x ≤ 1234.567890 nm"
DRIFT_LONGEST = ("drift -1234.5678 nm/h  [-1234.5678, 1234.5678] 95% CI  "
                 "(consistent with no drift)   —   Spearman ρ -0.12 (n=10000)")


def test_the_variable_windows_buttons_stay_put_when_its_labels_change(
        analysed, curve_files):
    """The labels are set on the label directly with the shortest and the
    longest text the window writes there: the window writes them from its
    thresholds and its drift fit, which the fixture's five curves would give
    only short readouts."""
    from smfs_catalog.variable_window import VariableStatsWindow
    db_path, _, _, event_paths = analysed
    win = _shown(VariableStatsWindow(
        "seg_force_pN", event_paths, db_path, session_info=SESSION_INFO))
    win.resize(laptop_screen.MAX_WIDTH, 700)
    QApplication.processEvents()
    try:
        rows = {"applied bounds": (win._applied_lbl, APPLIED_LONGEST,
                                   [win._apply_btn, win._fit_btn, win._export_btn]),
                "drift fit": (win._drift_lbl, DRIFT_LONGEST, [])}
        for what, (label, longest, buttons) in rows.items():
            row = laptop_screen.row_containing(win, label)
            after = buttons + laptop_screen.widgets_after(row, label)

            def state(text):
                label.setText(text)
                QApplication.processEvents()
                return ([laptop_screen.x_in(win, w) for w in after],
                        row.geometry().height())

            empty_x, empty_height = state("")
            long_x, long_height = state(longest)
            assert long_x == empty_x, (
                f"with the {what} label empty, the widgets after it are at x = "
                f"{empty_x}; with its longest text, at x = {long_x}")
            assert long_height == empty_height, (
                f"the row of the {what} label is {empty_height} px high when it is "
                f"empty and {long_height} px with its longest text")
    finally:
        win.close()
