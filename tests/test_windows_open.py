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
WLC fit viewer, the isoforce viewer, and the Add data, Remove files, Repoint,
Define metadata and Date picker dialogs.  A window that raises when it opens,
or opens empty, fails here; so does one that, showing that data, cannot be
made small enough for a laptop screen (laptop_screen.py, the screen
test_window_sizing.py holds the other windows to).  That check runs at the text
size drawn here, and on Linux again with all text 2.25 times as wide, as
Windows draws it.  The FFT window is left
out on purpose: the owner calls it vestigial.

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

import pytest
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialogButtonBox, QLabel, QLineEdit, QListWidget,
    QRadioButton, QTableWidget,
)

import curve_factory as cf
import laptop_screen
from smfs_catalog import curve_analysis, db, quantities, roi_pipeline, variables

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
    dlg = _shown(DatePickerDialog(db_path))
    try:
        listed = [t for lw in dlg.findChildren(QListWidget) for t in _list_texts(lw)]
        assert listed == [f"{d}    ({n} files)" for d, n in per_date.items()]
    finally:
        dlg.close()


WINDOWS = ["ForceSpectrumWindow", "CategoricalStatsWindow", "WlcViewWindow",
           "IsoforceWindow", "AddDataDialog", "RemoveFilesDialog",
           "RepointDataDialog", "BulkMetadataDialog", "DatePickerDialog"]


def _build(name, analysed, empty_catalog):
    """The window called `name`, built on the catalog as its test above builds it."""
    from smfs_catalog.add_data_dialog import AddDataDialog
    from smfs_catalog.bulk_metadata_dialog import BulkMetadataDialog
    from smfs_catalog.categorical_window import CategoricalStatsWindow
    from smfs_catalog.date_picker_dialog import DatePickerDialog
    from smfs_catalog.force_spectrum_window import ForceSpectrumWindow
    from smfs_catalog.isoforce_window import IsoforceWindow
    from smfs_catalog.remove_files_dialog import RemoveFilesDialog
    from smfs_catalog.repoint_dialog import RepointDataDialog
    from smfs_catalog.wlc_view_window import WlcViewWindow
    db_path, paths, variant_of, event_paths = analysed
    builders = {
        "ForceSpectrumWindow": lambda: ForceSpectrumWindow(
            event_paths, db_path, caption="test"),
        "CategoricalStatsWindow": lambda: CategoricalStatsWindow(
            "event", "Event", [(r["path"], r["event"]) for r in db.list_queue(db_path)],
            db_path, session_info=None),
        "WlcViewWindow": lambda: WlcViewWindow(event_paths, 0, db_path),
        "IsoforceWindow": lambda: IsoforceWindow(
            [p for p in event_paths if variant_of[p] == "rising_two_rupture"], 0, db_path,
            population="hit"),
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
