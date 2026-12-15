"""A control quietened while the app sets its value wakes up again as it was.

While the app fills in a control (a box, a slider), it silences the control so
that filling it in does not count as a user's change.  signals_blocked does
that, and afterwards restores each control to the state it was in, also when
an error happens in between and when the same control is silenced twice.  The
tests use a stand-in control, so they need no Qt.
"""
import pytest


def _signals_blocked():
    from smfs_catalog.qt_utils import signals_blocked
    return signals_blocked


class StubWidget:
    """Mimics QObject.blockSignals: sets the flag, returns the previous one."""

    def __init__(self, blocked=False):
        self.blocked = blocked
        self.calls = []

    def blockSignals(self, flag):
        self.calls.append(flag)
        prev = self.blocked
        self.blocked = flag
        return prev


def test_blocked_inside_and_restored_after_normal_exit():
    w = StubWidget()
    with _signals_blocked()(w):
        assert w.blocked is True
    assert w.blocked is False


def test_restored_after_exception_and_exception_propagates():
    w = StubWidget()
    with pytest.raises(ValueError):
        with _signals_blocked()(w):
            assert w.blocked is True
            raise ValueError("boom")
    assert w.blocked is False


def test_already_blocked_widget_stays_blocked_after_inner_with():
    w = StubWidget(blocked=True)
    with _signals_blocked()(w):
        assert w.blocked is True
    assert w.blocked is True


def test_nested_on_same_widget_inner_exit_keeps_outer_block():
    w = StubWidget()
    sb = _signals_blocked()
    with sb(w):
        with sb(w):
            pass
        assert w.blocked is True
    assert w.blocked is False


def test_multiple_widgets_all_blocked_inside_each_restored_to_own_state():
    a, b = StubWidget(blocked=False), StubWidget(blocked=True)
    with _signals_blocked()(a, b):
        assert a.blocked is True and b.blocked is True
    assert a.blocked is False
    assert b.blocked is True


def test_multiple_widgets_restored_after_exception():
    a, b = StubWidget(blocked=False), StubWidget(blocked=True)
    with pytest.raises(RuntimeError):
        with _signals_blocked()(a, b):
            raise RuntimeError("boom")
    assert a.blocked is False
    assert b.blocked is True
