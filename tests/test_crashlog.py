# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The crash log records how every run ended, and every error the app catches.

Each fatal case crashes a real child Python process, because calling the
crash hooks by hand would pass even if they were never installed.

What is checked:
(a) a clean run writes SESSION START, then CLEAN EXIT;
(b) a hard crash (a segmentation fault) writes the stack of the crashing
    thread;
(c) an unhandled Python error writes its traceback;
(d) an unhandled error on a background thread does too, with the thread's
    name; the analysis runs on such threads;
(e) none of (b)-(d) writes CLEAN EXIT, so a SESSION START with no CLEAN EXIT
    is a run that crashed;
(f) CLEAN EXIT is written once, however often shutdown asks for it;
(g) a log over its size limit is renamed crash.log.1, with its content, when
    the app starts, and a new log begins;
(h) an error the app catches and reports is written as HANDLED EXCEPTION,
    with the process id, the thread, what was being done and the traceback,
    and is not counted as a crash;
(i) reporting a caught error when no log is open does nothing and does not
    fail.
"""
import os
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from smfs_catalog import crashlog

# Each check(...) below becomes its own named pytest case — see checkstyle.py.
import checkstyle                                          # noqa: E402
import tmpdirs                                              # noqa: E402

check = checkstyle.CheckRunner()


_tmp = tmpdirs.mkdtemp(prefix="smfs_crashlog_test_")


def _db_path(name):
    """A DB path in its own directory — the log lands beside it."""
    d = os.path.join(_tmp, name)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "smfs_catalog.db")


def _run_child(db, body):
    """Run body in a fresh interpreter with crash logging installed; return the log text."""
    script = (
        f"import sys; sys.path.insert(0, {_ROOT!r})\n"
        f"from smfs_catalog import crashlog\n"
        f"crashlog.install({db!r})\n"
        + body
    )
    subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    path = crashlog.log_path(db)
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


# -- (a) clean run ------------------------------------------------------------
db_clean = _db_path("clean")
text = _run_child(db_clean, "crashlog.mark_clean_exit()\n")
check("(a) a clean run writes SESSION START", "=== SESSION START" in text)
check("(a) a clean run writes CLEAN EXIT", "=== CLEAN EXIT" in text)

# -- (b) hard fault -----------------------------------------------------------
# faulthandler._sigsegv() dereferences a null pointer on purpose: the closest
# thing available to what killed the app.
db_segv = _db_path("segv")
text = _run_child(db_segv, "import faulthandler; faulthandler._sigsegv()\n")
check("(b) a segfault writes a fatal-error dump",
      "Fatal Python error" in text or "Segmentation fault" in text)
check("(b) the dump names the crashing thread's stack", "File " in text)
check("(e) a segfault does NOT write CLEAN EXIT", "=== CLEAN EXIT" not in text)

# -- (c) unhandled Python exception -------------------------------------------
db_exc = _db_path("exc")
text = _run_child(db_exc, "raise RuntimeError('boom-from-main')\n")
check("(c) an unhandled exception is logged", "=== UNHANDLED EXCEPTION" in text)
check("(c) the exception's message is in the log", "boom-from-main" in text)
check("(c) the traceback is in the log", "RuntimeError" in text and "Traceback" in text)
check("(e) an unhandled exception does NOT write CLEAN EXIT", "=== CLEAN EXIT" not in text)

# -- (d) unhandled exception on a plain thread --------------------------------
db_thr = _db_path("thread")
text = _run_child(
    db_thr,
    "import threading\n"
    "def _boom():\n"
    "    raise ValueError('boom-from-thread')\n"
    "t = threading.Thread(target=_boom, name='worker-under-test')\n"
    "t.start(); t.join()\n",
)
check("(d) a thread exception is logged", "UNHANDLED EXCEPTION IN THREAD" in text)
check("(d) the thread's name is recorded", "worker-under-test" in text)
check("(d) the thread exception's message is in the log", "boom-from-thread" in text)
check("(e) a thread exception does NOT write CLEAN EXIT", "=== CLEAN EXIT" not in text)

# -- (f) CLEAN EXIT is written once -------------------------------------------
db_twice = _db_path("twice")
text = _run_child(db_twice, "crashlog.mark_clean_exit()\ncrashlog.mark_clean_exit()\n")
check("(f) mark_clean_exit is idempotent", text.count("=== CLEAN EXIT") == 1)

# -- (g) rotation at install --------------------------------------------------
db_rot = _db_path("rotate")
path = crashlog.log_path(db_rot)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text("x" * (crashlog.MAX_BYTES + 1), encoding="utf-8")
_run_child(db_rot, "crashlog.mark_clean_exit()\n")
rolled = path.with_suffix(path.suffix + ".1")
check("(g) an oversized log is rolled to crash.log.1", rolled.exists())
check("(g) the rolled file keeps the old content",
      rolled.exists() and rolled.stat().st_size > crashlog.MAX_BYTES)
check("(g) the new log starts fresh",
      path.exists() and path.stat().st_size < crashlog.MAX_BYTES)


# -- (h) log_handled: a caught exception is recorded --------------------------
db_hand = _db_path("handled")
text = _run_child(
    db_hand,
    "def _raise_it():\n"
    "    raise KeyError('boom-handled-marker')\n"
    "try:\n"
    "    _raise_it()\n"
    "except KeyError as exc:\n"
    "    crashlog.log_handled('loading widget-ctx', exc)\n"
    "crashlog.mark_clean_exit()\n",
)
_hdr = [ln for ln in text.splitlines() if ln.startswith("=== HANDLED EXCEPTION")]
check("(h) a handled exception writes a HANDLED EXCEPTION header", len(_hdr) == 1)
_h = _hdr[0] if _hdr else ""
# Only what follows the HANDLED header counts, so another entry's traceback
# (e.g. the child dying on a missing function) cannot satisfy these checks.
_entry = text.split("=== HANDLED EXCEPTION", 1)[1] if _hdr else ""
_entry = _entry.split("=== UNHANDLED EXCEPTION", 1)[0].split("=== CLEAN EXIT", 1)[0]
check("(h) the header carries the pid", " pid=" in _h)
check("(h) the header carries the thread name", " thread=MainThread" in _h)
check("(h) the header carries the context string", "loading widget-ctx" in _h)
check("(h) the traceback is in the log",
      "Traceback (most recent call last)" in _entry and "KeyError" in _entry)
check("(h) the exception message is in the log", "boom-handled-marker" in _entry)
check("(h) the raising frame is in the log", "in _raise_it" in _entry)
check("(h) the handled entry follows SESSION START",
      "=== SESSION START" in text
      and "=== HANDLED EXCEPTION" in text
      and text.index("=== SESSION START") < text.index("=== HANDLED EXCEPTION"))
check("(h) a handled exception does not disturb CLEAN EXIT",
      "=== HANDLED EXCEPTION" in text
      and text.count("=== SESSION START") == 1 and text.count("=== CLEAN EXIT") == 1)
check("(h) a handled exception is not logged as UNHANDLED",
      "=== HANDLED EXCEPTION" in text and "=== UNHANDLED EXCEPTION" not in text)

# -- (i) log_handled without an installed log is a silent no-op ---------------
_noop = subprocess.run(
    [sys.executable, "-c",
     f"import sys; sys.path.insert(0, {_ROOT!r})\n"
     "from smfs_catalog import crashlog\n"
     "try:\n"
     "    raise ValueError('x')\n"
     "except ValueError as exc:\n"
     "    crashlog.log_handled('ctx', exc)\n"
     "print('survived')\n"],
    capture_output=True, text=True)
check("(i) log_handled with no log installed does not raise",
      _noop.returncode == 0 and "survived" in _noop.stdout)


# Every check above becomes its own named pytest case.  Must be last:
# pytest_cases reads what the module body recorded.
test_check = checkstyle.pytest_cases(check)
