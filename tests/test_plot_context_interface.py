# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
What a plot window is told about its data (`smfs_catalog/plot_context.py`): the
labels, the units, the view and what an export records.  Each keeps what it is
given, is empty where nothing was given, and cannot be changed by a window: a
window that needs another one builds it with dataclasses.replace.
"""
import dataclasses
import importlib
from pathlib import Path

import pytest

from smfs_catalog import event_processor
from source_inspect import imported_names

PKG = Path(event_processor.__file__).resolve().parent
_PLOT_CONTEXT = PKG / "plot_context.py"


def _ctx():
    assert _PLOT_CONTEXT.exists(), "smfs_catalog/plot_context.py does not exist"
    return importlib.import_module("smfs_catalog.plot_context")


# -- the four dataclasses -----------------------------------------------------

@pytest.mark.parametrize("name", [
    "AxisLabels", "HistView", "ExportContext", "FitContext"])
def test_dataclass_is_frozen(name):
    cls = getattr(_ctx(), name)
    assert cls.__dataclass_params__.frozen


def test_axis_labels_unit_fields_default_to_empty():
    axes = _ctx().AxisLabels("Extension", "Force")
    assert (axes.x_label, axes.y_label, axes.x_unit, axes.y_unit) == (
        "Extension", "Force", "", "")
    with pytest.raises(dataclasses.FrozenInstanceError):
        axes.x_label = "other"


def test_hist_view_stores_what_it_is_given():
    import numpy as np
    counts, lut = np.ones((2, 3)), np.zeros((256, 4), dtype=np.uint8)
    view = _ctx().HistView(counts, 2.5, 80, lut, (0.0, 1.0), (-1.0, 1.0))
    assert view.counts is counts and view.lut is lut
    assert (view.auto_max, view.z_pct) == (2.5, 80)
    assert (view.x_range, view.f_range) == ((0.0, 1.0), (-1.0, 1.0))


def test_export_context_is_all_optional_and_empty_by_default():
    ctx = _ctx().ExportContext()
    assert ctx.caption == ""
    assert not ctx.provenance and not ctx.paths
    assert ctx.db_path is None and ctx.physical is False
    assert ctx.overlay_fn is None


def test_fit_context_needs_only_the_database():
    ctx = _ctx().FitContext("catalog.db")
    assert ctx.db_path == "catalog.db"
    assert not ctx.paths and ctx.caption == ""


def test_plot_context_imports_no_qt_and_no_database():
    assert _PLOT_CONTEXT.exists(), "smfs_catalog/plot_context.py does not exist"
    banned = {"pyqt6", "pyqtgraph", "sqlite3", "db", "qt_utils"}
    bad = [n for n in imported_names(_PLOT_CONTEXT)
           if banned & {part.lower() for part in n.split(".")}]
    assert not bad, f"plot_context.py imports {bad}"
