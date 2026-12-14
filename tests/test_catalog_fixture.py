"""The shared mock catalog gives a real-schema database with known rows, and no
test can open the catalog a person works in."""
import os
import sqlite3

import pytest

from conftest import add_files
from smfs_catalog import db


def test_the_default_catalog_cannot_be_opened_from_a_test():
    assert db.DEFAULT_DB_PATH == os.environ["SMFS_DB_PATH"]
    assert not os.path.exists(os.path.dirname(db.DEFAULT_DB_PATH))
    with pytest.raises(sqlite3.OperationalError):
        db.get_connection()


def _count(path, table="files"):
    con = sqlite3.connect(path)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def test_catalog_is_initialised_and_empty(catalog):
    assert db.catalog_version(catalog) == db.CATALOG_VERSION
    assert _count(catalog) == 0


def test_add_files_leaves_exactly_that_many_rows(catalog):
    paths = add_files(catalog, 3)
    assert _count(catalog) == 3
    assert len(set(paths)) == 3
    con = sqlite3.connect(catalog)
    try:
        stored = [r[0] for r in con.execute("SELECT path FROM files")]
    finally:
        con.close()
    assert sorted(paths) == sorted(stored)
