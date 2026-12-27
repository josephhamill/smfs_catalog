# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A failure message stays on screen until the same action next succeeds.

This guards the rule that errors are shown: a failure reaches the screen and
the crash log, and never looks like an empty result. A message that ordinary
code writes over a moment later is a failure nobody sees.

Each test makes an action fail, runs the code that rewrites the window's
labels next, and checks that "... failed: <error>" is still on one of them;
then lets the action succeed and checks the message is gone. The windows are
stand-ins, built without a display. The decomposition and ROI stand-ins
replace the curve redraw with a stub that only rewrites the label; the two
"premise" tests read the source of the real redraws to check they still
rewrite that label, so the stubs stay true.

What is checked:
(a) dashboard: a failed refresh of the filter options survives the file count
    update;
(b) dashboard: a child window that fails to take the new scope stays reported
    through the count refresh, and a healthy sibling does not clear it;
(c) dashboard: a failed freshness check survives the worker status line;
(d) decomposition and ROI windows: a failed profile lookup survives the
    curve redraw;
(e) distribution fit window: both bootstrap notes ("No confidence
    interval", "did not converge") reach the status label, and a note is still
    shown when the fit has finished.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from smfs_catalog import crashlog
from smfs_catalog import dashboard_window as dash
from smfs_catalog import decomposition_window as dw
from smfs_catalog import dist_fit_window as dfw
from smfs_catalog import display_roi as roi
from smfs_catalog.scope import new_scope

PKG = Path(__file__).resolve().parents[1] / "smfs_catalog"
FAILED = " failed: OSError: boom"


# -- stand-in `self` ----------------------------------------------------------

class _Label:
    def __init__(self):
        self.text = ""

    def setText(self, text):
        self.text = text

    def setStyleSheet(self, _qss): pass
    def setToolTip(self, _tip): pass
    def setVisible(self, _v): pass


class _Probe:
    """Unbound-method `self`: fake labels for real QLabel attributes, None else."""

    def __init__(self, module: str, **attrs):
        src = (PKG / f"{module}.py").read_text(encoding="utf-8")
        object.__setattr__(self, "_label_names",
                           set(re.findall(r"self\.(\w+) = QLabel\(", src)))
        object.__setattr__(self, "_made", {})
        for k, v in attrs.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self._label_names:
            return self._made.setdefault(name, _Label())
        return None

    def shown(self) -> list[str]:
        return [lbl.text for lbl in self._made.values() if lbl.text]


def _failure_visible(p) -> bool:
    return any(FAILED in t for t in p.shown())


def _boom(*_a, **_k):
    raise OSError("boom")


@pytest.fixture(autouse=True)
def _no_real_crashlog(monkeypatch):
    monkeypatch.setattr(crashlog, "log_handled", lambda ctx, exc: None)


# -- dashboard: facets failure vs the count refresh ---------------------------

class _Model:
    def set_rows(self, _rows): pass


def _dash_probe(**extra):
    p = _Probe("dashboard_window", _db_path="x.db", _scope=new_scope(),
               _lists={}, _db_model=_Model(),
               _refresh_queue_table=lambda: None, **extra)
    p._refresh_facets = lambda: dash.DashboardWindow._refresh_facets(p)
    return p


def _facets(monkeypatch, fn):
    monkeypatch.setattr(dash._db, "get_facet_options", fn)
    monkeypatch.setattr(dash._db, "list_files", lambda *_a, **_k: [1, 2, 3])


def test_facets_failure_survives_the_count_refresh(monkeypatch):
    _facets(monkeypatch, _boom)
    p = _dash_probe()
    dash.DashboardWindow._refresh_db_and_counts(p)
    assert _failure_visible(p), p.shown()


def test_facets_failure_clears_when_facets_next_succeed(monkeypatch):
    _facets(monkeypatch, _boom)
    p = _dash_probe()
    dash.DashboardWindow._refresh_db_and_counts(p)
    _facets(monkeypatch, lambda *_a, **_k: {})
    dash.DashboardWindow._refresh_db_and_counts(p)
    assert not _failure_visible(p), p.shown()
    assert any("3 files" in t for t in p.shown()), "normal count text still shown"


# -- dashboard: child apply_scope failure vs the count timer ------------------

class _Sig:
    def emit(self, *_): pass


class _Timer:
    def start(self): pass


class _Child:
    def __init__(self, fail):
        self.fail = fail

    def isVisible(self): return True
    def windowTitle(self): return "Some Child"

    def apply_scope(self, _scope):
        if self.fail:
            raise OSError("boom")


def _scope_probe(monkeypatch, children):
    _facets(monkeypatch, lambda *_a, **_k: {})
    return _dash_probe(_current_scope=lambda: new_scope(), _count_timer=_Timer(),
                       scope_changed=_Sig(), _prune_children=lambda: None,
                       _children=children)


def test_child_failure_survives_the_count_timer(monkeypatch):
    p = _scope_probe(monkeypatch, [_Child(fail=True)])
    dash.DashboardWindow._on_scope_edit(p)
    dash.DashboardWindow._refresh_db_and_counts(p)   # what the 250 ms timer runs
    assert _failure_visible(p), p.shown()


def test_child_failure_clears_when_apply_scope_next_succeeds(monkeypatch):
    kid = _Child(fail=True)
    p = _scope_probe(monkeypatch, [kid])
    dash.DashboardWindow._on_scope_edit(p)
    dash.DashboardWindow._refresh_db_and_counts(p)
    kid.fail = False
    dash.DashboardWindow._on_scope_edit(p)
    dash.DashboardWindow._refresh_db_and_counts(p)
    assert not _failure_visible(p), p.shown()


def test_child_failure_not_cleared_by_a_healthy_sibling(monkeypatch):
    p = _scope_probe(monkeypatch, [_Child(fail=True), _Child(fail=False)])
    dash.DashboardWindow._on_scope_edit(p)
    dash.DashboardWindow._refresh_db_and_counts(p)
    assert _failure_visible(p), p.shown()


# -- dashboard: freshness failure vs the worker status line -------------------

def _freshness_probe():
    return _Probe("dashboard_window", _db_path="x.db", _worker=None,
                  _current_direction=1, _current_playhead_id=None,
                  _loaded_count=0, _cached_count=0, _queue_id_to_row={},
                  _queue_total=0, _current_rate=lambda: 0.0,
                  _eta_text=lambda: None)


def _freshness(monkeypatch, fn):
    import smfs_catalog.curve_analysis as ca
    monkeypatch.setattr(ca, "current_signature", lambda _db: ("{}", "v"))
    monkeypatch.setattr(dash._db, "queue_freshness", fn)


def test_freshness_failure_survives_the_worker_status_update(monkeypatch):
    _freshness(monkeypatch, _boom)
    p = _freshness_probe()
    assert dash.DashboardWindow._compute_freshness(p) == {}
    dash.DashboardWindow._update_location_label(p)
    assert _failure_visible(p), p.shown()


def test_freshness_failure_clears_when_freshness_next_succeeds(monkeypatch):
    _freshness(monkeypatch, _boom)
    p = _freshness_probe()
    dash.DashboardWindow._compute_freshness(p)
    dash.DashboardWindow._update_location_label(p)
    _freshness(monkeypatch, lambda *_a, **_k: {1: "fresh"})
    assert dash.DashboardWindow._compute_freshness(p) == {1: "fresh"}
    dash.DashboardWindow._update_location_label(p)
    assert not _failure_visible(p), p.shown()
    assert any(t.startswith("Worker:") for t in p.shown()), "status line still shown"


# -- _sync_profile_owner in the two windows -----------------------------------

def _function(module: str, cls: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((PKG / f"{module}.py").read_text(encoding="utf-8"))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in klass.body
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _writes_label(fn: ast.FunctionDef, label: str) -> bool:
    return any(isinstance(n, ast.Call) and ast.unparse(n.func) == f"self.{label}.setText"
               for n in ast.walk(fn))


def test_premise_decomposition_update_curve_rewrites_context_label():
    assert _writes_label(_function("decomposition_window", "DecompositionWindow",
                                   "update_curve"), "_context_label")


def test_premise_display_roi_redraw_rewrites_status_label():
    assert _writes_label(_function("display_roi", "ROIWindow",
                                   "_recompute_and_draw"), "_status_label")


def _decomp_probe(monkeypatch):
    monkeypatch.setattr(dw, "load_force_curve", lambda path: SimpleNamespace(path=path))
    p = _Probe("decomposition_window", _db_path="x.db",
               _owner_synced=True, _experimentalist="alice")
    p._sync_profile_owner = lambda path: dw.DecompositionWindow._sync_profile_owner(p, path)
    p._clear = lambda: None
    # What the real update_curve does to the label on every normal curve.
    p.update_curve = lambda curve: p._context_label.setText(
        f"{curve.path}   |   parameters: alice")
    return p


def _roi_probe(monkeypatch):
    monkeypatch.setattr(roi, "load_force_curve", lambda path: SimpleNamespace(path=path))
    p = _Probe("display_roi", _db_path="x.db", _results=[{"path": "a.ibw"}],
               _owner_synced=True, _experimentalist="alice")
    p._set_file_label = lambda path: None
    p._sync_profile_owner = lambda path: roi.ROIWindow._sync_profile_owner(p, path)
    p._clear = lambda: None
    # What the real _recompute_and_draw does to the label on every normal curve.
    p._recompute_and_draw = lambda curve: p._status_label.setText(
        "detector: x   |   no ROI found")
    return p


def test_decomposition_owner_failure_survives_the_curve_redraw(monkeypatch):
    p = _decomp_probe(monkeypatch)
    monkeypatch.setattr(dw._db, "active_param_owner", _boom)
    dw.DecompositionWindow._on_nav_curve_selected(p, "a.ibw", 1)
    assert _failure_visible(p), p.shown()


def test_decomposition_owner_failure_clears_when_lookup_next_succeeds(monkeypatch):
    p = _decomp_probe(monkeypatch)
    monkeypatch.setattr(dw._db, "active_param_owner", _boom)
    dw.DecompositionWindow._on_nav_curve_selected(p, "a.ibw", 1)
    monkeypatch.setattr(dw._db, "active_param_owner", lambda _p: "alice")
    dw.DecompositionWindow._on_nav_curve_selected(p, "a.ibw", 1)
    assert not _failure_visible(p), p.shown()


def test_display_roi_owner_failure_survives_the_curve_redraw(monkeypatch):
    p = _roi_probe(monkeypatch)
    monkeypatch.setattr(roi._db, "active_param_owner", _boom)
    roi.ROIWindow.update_curve(p, 0)
    assert _failure_visible(p), p.shown()


def test_display_roi_owner_failure_clears_when_lookup_next_succeeds(monkeypatch):
    p = _roi_probe(monkeypatch)
    monkeypatch.setattr(roi._db, "active_param_owner", _boom)
    roi.ROIWindow.update_curve(p, 0)
    monkeypatch.setattr(roi._db, "active_param_owner", lambda _p: "alice")
    roi.ROIWindow.update_curve(p, 0)   # same owner as before: early-return path
    assert not _failure_visible(p), p.shown()


# -- dist_fit_window bootstrap notes -------------------------------------------

class _Prog:
    cancelled = False

    def __init__(self, *_a, **_k): pass
    def tick(self, *_a): pass
    def close(self): pass


@pytest.mark.parametrize("boot,expected", [
    (None, "No confidence interval"),
    (SimpleNamespace(n_failed=3, n_draws=10, n_ok=7), "did not converge"),
], ids=["no-interval", "some-did-not-converge"])
def test_both_bootstrap_notes_reach_the_status_label(monkeypatch, boot, expected):
    monkeypatch.setattr(dfw, "CancelableProgress", _Prog)
    monkeypatch.setattr(dfw, "bootstrap_fit_ci", lambda *_a, **_k: boot)
    lbl = _Label()
    p = SimpleNamespace(_status_label=lbl,
                        _plot=SimpleNamespace(edges=None, normalized=False))
    dfw._ModelPane._run_bootstrap(p, [], [], [], [], [])
    assert expected in lbl.text, lbl.text


def test_the_bootstrap_note_is_still_shown_when_the_fit_has_finished(monkeypatch):
    """The note is written part-way through a fit; nothing later in the same
    fit may clear it."""
    import numpy as np
    from PyQt6.QtWidgets import QApplication
    from smfs_catalog.plot_context import FitContext
    _app = QApplication.instance() or QApplication([])   # noqa: F841
    monkeypatch.setattr(dfw, "CancelableProgress", _Prog)
    monkeypatch.setattr(dfw, "bootstrap_fit_ci", lambda *_a, **_k: None)
    data = np.random.default_rng(0).normal(100.0, 10.0, 200)
    plot = dfw._PlotPane(data, "Rupture force", "pN", caption="")
    pane = dfw._ModelPane(plot, "Rupture force", "pN",
                          FitContext("catalog.db", [], ""))
    pane._model_combo.setCurrentText("Gaussian")
    pane._add_peak()
    pane._fit()
    assert pane._last_fit, "precondition: the fit ran"
    assert "No confidence interval" in pane._status_label.text()
