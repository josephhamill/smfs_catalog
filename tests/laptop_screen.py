# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The smallest screen every window must fit, and how a window is measured
against it.  Used by test_window_sizing.py and test_windows_open.py.
"""
from PyQt6.QtWidgets import QApplication

# A laptop screen with a taskbar.  Height matters as much as width and is
# worse when it fails: a window taller than the screen puts its title bar
# above the desktop, and there is then nothing left to grab to drag it back.
# 900 leaves room for a taskbar on a 1080 screen.
MAX_WIDTH = 1440
MAX_HEIGHT = 900


def minimum_size(window):
    """Show the window, let it lay itself out, close it, and return the
    smallest size it can be made: (width, height) in px."""
    window.show()
    QApplication.processEvents()
    hint = window.minimumSizeHint()
    window.close()
    return hint.width(), hint.height()
