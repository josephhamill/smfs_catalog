"""The PCA window: principal component analysis of the curves' 2D histograms,
and loading maps that always show the whole histogram grid.

What is checked:
(a) each curve's histogram is scaled to the same total before the PCA, so a
    curve with more points does not weigh more, and duplicating the set of
    curves changes nothing;
(b) the scores equal those of the textbook calculation (standardise each bin,
    then a singular value decomposition), the number of components is
    limited by the bins that hold data, a set with no data is refused, and
    the export records the solver used;
(c) each loading map covers exactly the histogram grid, and returns to it
    after a zoom when the plot or the window is resized; shrinking the window
    clips no plot.
"""

from __future__ import annotations

import numpy as np
import pytest


pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication

from smfs_catalog.pca_window import (
    PCAWindow,
    _PCA_SVD_SOLVER,
    _relative_frequency_rows,
)
from smfs_catalog.qt_utils import FixedDomainPlot


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pca(histograms, x_bins, f_bins, x_range, f_range) -> PCAWindow:
    from smfs_catalog.event_processor import HistGrid
    from smfs_catalog.plot_context import AxisLabels, ExportContext
    return PCAWindow(histograms, HistGrid(x_bins, f_bins, x_range, f_range),
                     AxisLabels("x̃", "F̃"), ExportContext())


def _window() -> PCAWindow:
    rng = np.random.default_rng(7)
    histograms = {
        f"trace-{i}": rng.poisson(0.2, size=(5, 4)).astype(np.float32)
        for i in range(4)
    }
    return _pca(histograms, 5, 4, (1.25, 3.75), (-2.0, 6.0))


def test_pca_records_the_solver_it_used(qapp):
    window = _window()
    assert window.export_provenance()["pca_svd_solver"] == _PCA_SVD_SOLVER
    window.close()


def test_loading_plot_covers_exact_feature_space(qapp):
    window = _window()
    plot = window._make_loading_plot(0, embedded=False)

    assert plot.viewRange()[0] == pytest.approx([1.25, 3.75])
    assert plot.viewRange()[1] == pytest.approx([-2.0, 6.0])

    image = next(item for item in plot.items() if hasattr(item, "image"))
    mapped = image.mapRectToParent(image.boundingRect())
    assert mapped == QRectF(1.25, -2.0, 2.5, 8.0)

    # A deliberate zoom remains possible, but any later layout resize must
    # restore the complete loading matrix rather than crop it by widget size.
    plot.show()
    qapp.processEvents()
    plot.getViewBox().scaleBy((2.0, 2.0))
    assert plot.viewRange()[0] != pytest.approx([1.25, 3.75])
    plot.resize(plot.width() + 137, plot.height() + 91)
    qapp.processEvents()
    assert plot.viewRange()[0] == pytest.approx([1.25, 3.75])
    assert plot.viewRange()[1] == pytest.approx([-2.0, 6.0])

    # Plot titles/axes can resize the inner ViewBox without another outer
    # PlotWidget resize. This is the event ordering used by the Windows UI.
    plot.getViewBox().scaleBy((2.0, 2.0))
    inner = plot.getViewBox()
    inner.resize(inner.size().width() - 17, inner.size().height() - 11)
    qapp.processEvents()
    assert plot.viewRange()[0] == pytest.approx([1.25, 3.75])
    assert plot.viewRange()[1] == pytest.approx([-2.0, 6.0])

    plot.close()
    window.close()


def test_embedded_loading_ranges_survive_parent_window_resize(qapp):
    window = _window()
    window.show()
    qapp.processEvents()

    def assert_full_ranges():
        plots = window.findChildren(FixedDomainPlot)
        assert len(plots) == 3
        for plot in plots:
            assert plot.viewRange()[0] == pytest.approx([1.25, 3.75])
            assert plot.viewRange()[1] == pytest.approx([-2.0, 6.0])

    assert_full_ranges()
    window.resize(1900, 1000)
    qapp.processEvents()
    assert_full_ranges()
    window.resize(1100, 760)
    qapp.processEvents()
    assert_full_ranges()
    window.close()


def test_pca_layout_shrinks_without_clipping_plots(qapp):
    window = _window()
    window._caption = (
        "Hits · 29 events · seg: Last · grid: 128×128 · z-clip: 100% "
        "· align: rupture · PCA feature space: 67×105 bins "
        "· Δx: −239.0625–75 nm · F: −75–581.25 pN"
    )
    for width, height in ((1100, 760), (600, 500)):
        window.resize(width, height)
        window.show()
        qapp.processEvents()
        assert window.width() == width
        for plot in window.findChildren(FixedDomainPlot):
            assert plot.parentWidget().rect().contains(plot.geometry())
            assert plot.centralWidget.geometry().width() <= plot.viewport().width()
            assert plot.viewRange()[0] == pytest.approx([1.25, 3.75])
            assert plot.viewRange()[1] == pytest.approx([-2.0, 6.0])
    window.close()


def test_pca_component_count_is_bounded_by_live_features(qapp):
    histograms = {
        f"trace-{i}": np.array([[i + 1, 4 - i], [0, 0]], dtype=np.uint32)
        for i in range(4)
    }
    window = _pca(histograms, 2, 2, (0.0, 2.0), (0.0, 2.0))
    assert window._scores.shape == (4, 1)
    window.close()


def test_pca_rejects_an_empty_feature_space(qapp):
    histograms = {
        f"trace-{i}": np.zeros((2, 2), dtype=np.float32)
        for i in range(2)
    }
    with pytest.raises(ValueError, match="no non-zero bins"):
        _pca(histograms, 2, 2, (0.0, 2.0), (0.0, 2.0))


def test_pca_profiles_give_each_trace_equal_total_weight():
    counts = np.array([[1, 3], [10, 30], [0, 0]], dtype=np.uint32)
    profiles = _relative_frequency_rows(counts).toarray()
    np.testing.assert_allclose(profiles[:2], [[0.25, 0.75], [0.25, 0.75]])
    np.testing.assert_array_equal(profiles[2], [0.0, 0.0])


def test_duplicating_a_cohort_does_not_change_pca_profiles():
    counts = np.array([[1, 3], [3, 1]], dtype=np.uint32)
    original = _relative_frequency_rows(counts).toarray()
    duplicated = _relative_frequency_rows(np.vstack([counts, counts])).toarray()
    np.testing.assert_allclose(duplicated, np.vstack([original, original]))


def test_sparse_pca_matches_dense_standardised_pca(qapp):
    rng = np.random.default_rng(3)
    histograms = {
        f"trace-{i}": rng.poisson(0.3, size=(8, 6)).astype(np.float32)
        for i in range(12)
    }
    window = _pca(histograms, 8, 6, (0.0, 1.0), (0.0, 1.0))

    X = np.stack([H.ravel() for H in histograms.values()]).astype(np.float64)
    X = X / X.sum(axis=1, keepdims=True)
    X = X[:, X.any(axis=0)]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    k = window._scores.shape[1]
    expected = U[:, :k] * s[:k]

    np.testing.assert_allclose(
        np.abs(window._scores), np.abs(expected), rtol=1e-3, atol=1e-4)
    window.close()
