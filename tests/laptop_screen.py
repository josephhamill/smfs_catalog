# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The smallest screen every window must fit, and how a window is measured
against it, also with all text as wide as Windows draws it.  Used by
test_window_sizing.py and test_windows_open.py.
"""
import contextlib

from PyQt6.QtWidgets import QApplication, QLabel, QLayout, QMainWindow, QWidget

from smfs_catalog import style
from smfs_catalog.widgets import FlowLayout

# A laptop screen with a taskbar.  Height matters as much as width and is
# worse when it fails: a window taller than the screen puts its title bar
# above the desktop, and there is then nothing left to grab to drag it back.
# 900 leaves room for a taskbar on a 1080 screen.
MAX_WIDTH = 1440
MAX_HEIGHT = 900

# Text measures 2.0 to 2.1 times as wide on Windows as on Linux (a checkbox
# label is 1428 px there, 694 px on Linux).  2.25 is the smallest round factor
# at which the windows sort here as they sort on Windows: those too wide there
# are too wide here, and the rest fit.  2 would let a window 1387 px wide here
# pass that is too wide there.
WINDOWS_TEXT_SCALE = 2.25


@contextlib.contextmanager
def text_scaled(factor):
    """Make all text `factor` times as wide while the block runs, then restore it.
    Build the window inside the block: fonts are set when a widget is made.

    Scaled: the application font, and the named sizes style.FONT_CAPTION_PT,
    FONT_SMALL_PT and FONT_TITLE_PT.  QFont.setPointSize takes an int, so those
    three become round(value * factor): 8, 9 and 16 become 18, 20 and 36 at 2.25.

    Not scaled: sizes written in px in stylesheets, and the module-level copies
    taken at import (_SMALL_FONT_PT in qt_utils, rawcurve_window, fft_window and
    decomposition_window).  Of those, the nine windows measured in
    test_windows_open.py draw two, both in ForceSpectrumWindow: a 10 px label
    under "Model Comparison" and the caption of its plot title (qt_utils's
    _SMALL_FONT_PT).  Neither sets the window's minimum size: with either left
    out, it stays 1127 x 411 px at 2.25.  The session header of the WLC and
    Isoforce viewers reads style.FONT_CAPTION_PT when it is made, so it is
    scaled."""
    app_font = QApplication.font()
    names = ("FONT_CAPTION_PT", "FONT_SMALL_PT", "FONT_TITLE_PT")
    saved = {name: getattr(style, name) for name in names}
    try:
        scaled = QApplication.font()
        scaled.setPointSizeF(scaled.pointSizeF() * factor)
        QApplication.setFont(scaled)
        for name, value in saved.items():
            setattr(style, name, round(value * factor))
        yield
    finally:
        QApplication.setFont(app_font)
        for name, value in saved.items():
            setattr(style, name, value)


def minimum_size(window):
    """Show the window, shrink it as far as it allows, close it, and return the
    smallest size it can really be made: (width, height) in px.

    minimumSizeHint alone is not that size: for a top-level QWidget or QDialog
    it leaves out a minimum height set on the window, and for a QMainWindow it
    gives the height at the width the window has.  So the window is resized to
    the width it reports, again until the size stops changing (the height a
    window needs depends on its width), and the size is what it then holds and
    reports."""
    window.show()
    QApplication.processEvents()
    try:
        for _ in range(5):
            before = (window.width(), window.height())
            hint = window.minimumSizeHint()
            window.resize(hint.width(), 1)
            QApplication.processEvents()
            if (window.width(), window.height()) == before:
                break
        hint = window.minimumSizeHint()
        size = window.minimumSize().expandedTo(hint).expandedTo(window.size())
        return size.width(), size.height()
    finally:
        window.close()


def wrapped_height(window):
    """Show the window, close it, and return the height in px that it needs at
    its minimum width, with its FlowLayout rows and word-wrapped labels wrapped
    as they are at that width.  Qt counts each of those as one line in
    minimumSizeHint of a top-level window, so minimum_size cannot see them.

    The height is that of the layout (the central widget's, for a main window)
    at the minimum width less the layout's own margins, as measured through the
    layouts' height-for-width, plus what the window adds around it: a visible
    menu bar and status bar, and the window frame."""
    window.show()
    QApplication.processEvents()
    try:
        width = window.minimumSizeHint().width()
        main = isinstance(window, QMainWindow)
        host = window.centralWidget() if main else window
        layout = host.layout()
        inner = width - (window.width() - host.width() if main else 0)
        needed = layout.minimumHeightForWidth(inner)
        if needed < 0:
            needed = layout.minimumSize().height()
        extra = window.frameGeometry().height() - window.height()
        if main:
            for bar in (window.menuBar(), window.statusBar()):
                if bar.isVisible():
                    extra += bar.height()
        return needed + extra
    finally:
        window.close()


def widest_parts(window, n=3):
    """Show the window, close it, and describe its `n` widest visible parts by
    their smallest width, so a width failure names what sets the width."""
    window.show()
    QApplication.processEvents()
    try:
        parts = sorted(
            ((w.minimumSizeHint().width(), type(w).__name__,
              (getattr(w, "text", lambda: "")() or "")[:40])
             for w in window.findChildren(QWidget) if w.isVisible()),
            key=lambda part: part[0], reverse=True)
        return "; ".join(f"{cls} {text!r} {width} px" for width, cls, text in parts[:n])
    finally:
        window.close()


def flow_layouts(window):
    """Every FlowLayout in the window."""
    return window.findChildren(FlowLayout)


def wrapped_labels(window):
    """Every visible word-wrapped QLabel in the window."""
    return [lbl for lbl in window.findChildren(QLabel)
            if lbl.wordWrap() and lbl.isVisible()]


def row_containing(window, widget):
    """The layout of the window that holds `widget` directly (a FlowLayout or a
    box layout), or None."""
    for layout in window.findChildren(QLayout):
        if layout.indexOf(widget) >= 0:
            return layout
    return None


def widgets_after(layout, widget):
    """The widgets that follow `widget` in `layout`, in order."""
    items = [layout.itemAt(i) for i in range(layout.count())]
    index = next(i for i, item in enumerate(items) if item.widget() is widget)
    return [item.widget() for item in items[index + 1:] if item.widget() is not None]


def x_in(window, widget):
    """The x position of `widget`'s left edge in `window`."""
    return widget.mapTo(window, widget.rect().topLeft()).x()


def squeezed(window):
    """Descriptions of what the window, as it is now, gives less height than it
    needs: each FlowLayout whose height is below its heightForWidth at its width,
    and each visible word-wrapped QLabel likewise.  Empty when nothing is drawn
    over or clipped."""
    problems = []
    for flow in flow_layouts(window):
        geometry = flow.geometry()
        needs = flow.heightForWidth(geometry.width())
        if geometry.height() < needs:
            first = flow.itemAt(0).widget() if flow.count() else None
            problems.append(f"a FlowLayout row starting with {first!r} is "
                            f"{geometry.width()} px wide and gets {geometry.height()} px "
                            f"of the {needs} px it needs")
    for lbl in wrapped_labels(window):
        needs = lbl.heightForWidth(lbl.width())
        if lbl.height() < needs:
            problems.append(f"the label {lbl.text()[:40]!r} is {lbl.width()} px wide "
                            f"and gets {lbl.height()} px of the {needs} px it needs")
    return problems


def squeezed_when_opened_and_at_minimum(window, resizes=3):
    """Show the window and collect what squeezed() finds at the size it opens at
    and again after it is resized to the smallest size it then reports.  The
    smallest size can change once the window is smaller, so it is resized again
    until it is stable, at most `resizes` times.  Returns (opened_size,
    minimum_size, problems_when_opened, problems_at_minimum); the window is
    closed."""
    window.show()
    QApplication.processEvents()
    try:
        opened = (window.width(), window.height())
        when_opened = squeezed(window)
        for _ in range(resizes):
            hint = window.minimumSizeHint()
            before = (window.width(), window.height())
            window.resize(hint)
            QApplication.processEvents()
            if (window.width(), window.height()) == before:
                break
        smallest = (window.width(), window.height())
        return opened, smallest, when_opened, squeezed(window)
    finally:
        window.close()
