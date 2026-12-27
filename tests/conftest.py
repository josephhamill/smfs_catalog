"""Shared test setup and fixtures.

No test may touch a person's own catalog.  The app opens its default catalog
whenever code is not told which one to use, so the default is pointed here at
a folder that does not exist: code that falls back on it cannot open anything.
This runs before smfs_catalog.db is imported, because db reads the path once,
at import.

Windows are drawn off screen, and one Qt application lives for the whole run.
Qt allows one at a time, and Python discards one that only a finished test
held, after which building the next window crashes the interpreter.

`catalog` is the shared mock catalog: a real-schema database in a temp folder,
built by db.initialise.  `add_files` puts a known number of file rows in it.
`analysed` is a catalog of six analysed files, made once per test file by
analysed_catalog.py.
"""
import os

import pytest

import tmpdirs

os.environ["SMFS_DB_PATH"] = os.path.join(
    tmpdirs.mkdtemp(prefix="smfs-no-default-"), "absent", "smfs_catalog.db")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication                     # noqa: E402

from smfs_catalog import db                                  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def qt_application():
    """The one Qt application, held until the last test has finished."""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def catalog(tmp_path):
    """Path to a freshly initialised, empty catalog database."""
    path = str(tmp_path / "catalog.db")
    db.initialise(path)
    return path


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """(db_path, stored paths in order, {stored path: variant}, event paths); see analysed_catalog.py."""
    import analysed_catalog
    return analysed_catalog.build(tmp_path_factory.mktemp("analysed"))


def add_files(catalog, n):
    """Insert n file rows (file_000.ibw ... ) and return their paths as stored (normalised)."""
    paths = []
    conn = db.get_connection(catalog)
    try:
        with conn:  # one connection, one commit for all rows
            for i in range(n):
                path = f"/data/session/file_{i:03d}.ibw"
                db.upsert_file(
                    {"path": path, "filename": f"file_{i:03d}.ibw",
                     "first_seen": "2026-01-01T00:00:00",
                     "last_seen": "2026-01-01T00:00:00"},
                    catalog, conn=conn,
                )
                paths.append(db.normalize_path(path))
    finally:
        conn.close()
    return paths
