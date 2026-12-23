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

from PyQt6.QtWidgets import QApplication

from smfs_catalog import style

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
    decomposition_window).  None of them is drawn by the windows measured here."""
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
    """Show the window, let it lay itself out, close it, and return the
    smallest size it can be made: (width, height) in px."""
    window.show()
    QApplication.processEvents()
    hint = window.minimumSizeHint()
    window.close()
    return hint.width(), hint.height()
