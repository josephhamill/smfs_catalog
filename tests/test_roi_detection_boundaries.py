"""
The detection signals (the derivative d1, which the rupture search reads) on
curves at the edge of what can be analysed.

What is checked:
(a) A smoothing window longer than the curve is shortened to fit it.
(b) A curve of fewer than 3 samples, or a retract and piezo of different
    lengths, is refused with an error that says why.
"""
import numpy as np
import pytest

from smfs_catalog.roi_detection import compute_detection_signals


def test_detection_window_is_bounded_to_short_odd_trace():
    result = compute_detection_signals(
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 1.0, 2.0]),
        window_pts=31,
    )
    assert result.d1.shape == (3,)


def test_detection_rejects_trace_too_short_for_derivative():
    with pytest.raises(ValueError, match="at least 3 samples"):
        compute_detection_signals(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), window_pts=31,
        )


def test_detection_rejects_mismatched_signal_lengths():
    with pytest.raises(ValueError, match="same length"):
        compute_detection_signals(
            np.zeros(5), np.arange(4, dtype=float), window_pts=5,
        )
