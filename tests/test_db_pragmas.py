# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Every connection the app opens to the catalog has the three SQLite settings
that keep the catalog fast and consistent.  SQLite forgets two of them with
each new connection, so the app must set them every time it connects.

What is checked:
(a) journal_mode is WAL (a write-ahead log), which is stored in the catalog
    file and makes (b) safe;
(b) synchronous is NORMAL, not FULL: a save does not wait for the disk each
    time, which keeps a scan fast; with WAL, only a system crash or power cut
    can lose the last few saves, and a scan can be run again;
(c) foreign_keys is ON, so a stored result cannot point at a file that is not
    in the catalog;
(d) all three hold on a second, separately opened connection too.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tmpdirs                                              # noqa: E402

from smfs_catalog import db as _db

# Each check(...) below becomes its own named pytest case — see checkstyle.py.
import checkstyle                                          # noqa: E402

check = checkstyle.CheckRunner()


_tmp = tmpdirs.mkdtemp(prefix="smfs_pragma_test_")
DB   = os.path.join(_tmp, "pragmas.db")
_db.initialise(DB)


def _pragma(conn, name):
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


# -- first connection ---------------------------------------------------------
conn = _db.get_connection(DB)
jm   = _pragma(conn, "journal_mode")
sync = _pragma(conn, "synchronous")
fk   = _pragma(conn, "foreign_keys")
conn.close()

check("(a) journal_mode is WAL (persistent; set by initialise)",
      str(jm).lower() == "wal")
check(f"(b) synchronous is NORMAL (1), not FULL (2) — got {sync}",
      sync == 1)
check("(c) foreign_keys is ON",
      fk == 1)

# -- second, independent connection -------------------------------------------
# The one that matters: per-connection PRAGMAs must be re-issued every time.
conn2 = _db.get_connection(DB)
jm2   = _pragma(conn2, "journal_mode")
sync2 = _pragma(conn2, "synchronous")
fk2   = _pragma(conn2, "foreign_keys")
conn2.close()

check("(d) journal_mode still WAL on a second connection",
      str(jm2).lower() == "wal")
check(f"(d) synchronous still NORMAL on a second connection — got {sync2}",
      sync2 == 1)
check("(d) foreign_keys still ON on a second connection",
      fk2 == 1)


# Every check above becomes its own named pytest case.  Must be last:
# pytest_cases reads what the module body recorded.
test_check = checkstyle.pytest_cases(check)
