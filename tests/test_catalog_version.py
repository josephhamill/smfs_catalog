# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The catalog's version number keeps a person's catalog safe across app
versions: a catalog newer than the app is refused and left byte for byte as it
was; an older one is upgraded only after the person agrees and its backup is
written; and the catalog's layout cannot change without the number changing
with it.

What is checked:
(a) the number: a new catalog carries the app's catalog version; a missing or
    empty file is no catalog yet; a catalog made before numbering reads 0; a
    file that is not a database, another program's database and a negative
    number are refused; every version has its upgrade step; the layout matches
    the one recorded for the version;
(b) a newer catalog is refused unchanged; a current one opens unchanged; an
    unnumbered one gets every step and ends in the current layout; a step that
    fails at its end leaves the catalog as it was;
(c) the backup is a complete copy in one file that replaces the previous
    backup, reports its progress, and when cancelled keeps the previous backup
    and leaves no partial file;
(d) at start-up: Quit leaves an older catalog unchanged with no backup;
    Upgrade writes the backup, then upgrades, after a question naming both
    files and how many curves carry an older curve type; cancelling the backup
    changes nothing; the progress window follows the copy and can cancel it;
    Enter or Escape presses Quit; a newer catalog, a file that is not a
    catalog, another program's database, and a disk with no room for the
    backup are refused unchanged; a catalog another window upgraded while the
    question was open keeps the backup of the original; a new or current
    catalog opens with no question; a built app does the same;
(e) curves typed by an older version are counted and checked again;
(f) the catalog v1.3.0 built upgrades with every bound kept and every curve
    marked to be checked again;
(g) the upgrade question names the app version and the code branch, and the
    window title shows the app version, the catalog and its number, and the
    branch unless it is main; a built app names no branch.

One test, test_curve_types_lists_every_type_the_classifier_returns, reads the
classifier's source instead of running it, to find every curve type the
classifier can report: a type missing from the app's list of current types
would mark its curves as typed by an older version and send them all to be
checked again.

The test of the catalog v1.3.0 built needs
~/.local/share/smfs_catalog/test_v1.3.0.db, made by
`python scripts/build_catalog.py v1.3.0`, and skips without it.
"""
import ast
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import catalog_v1                                            # noqa: E402
from smfs_catalog import curve_loader, db, scanner          # noqa: E402
import run_dashboard as rd                                   # noqa: E402

BUILT_V130 = os.path.expanduser("~/.local/share/smfs_catalog/test_v1.3.0.db")

# The layout each version stands for, as a fingerprint of every table and its
# columns.  When the layout changes, the layout test fails: raise
# db.CATALOG_VERSION, add the step that carries the version before it, and
# record the new fingerprint here.
LAYOUT = {1: "1b441cda936a3478ae5b30846ae353daef1a2ee7853a6a7165c0e376d6951de4",
          2: "b59acbdf315851aff4fc226349d7c15ce395ce35a340c2b91e036a677a96e959",
          # Version 2 plus invols_groups, invols_group_members and
          # invols_assignments, as their CREATE TABLE statements declare them;
          # worked out from tests/catalog_v1.py, less the two fit tables
          # version 2 drops, plus that SQL, not from db.py.
          3: "26bb37b48fa48acf62dd5c6547044d93ee6b088f19e81bba9ce44d123a39ee73"}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _layout(path):
    """Every table and its columns."""
    con = sqlite3.connect(path)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {t: sorted(r[1] for r in con.execute(f"PRAGMA table_info({t})"))
                for t in tables}
    finally:
        con.close()


def _fingerprint(layout):
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def _version(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("PRAGMA user_version").fetchone()[0]
    finally:
        con.close()


def _set_version(path, n):
    con = sqlite3.connect(path)
    con.execute(f"PRAGMA user_version = {n}")
    con.close()


def _new(tmp_path, name="catalog.db"):
    path = str(tmp_path / name)
    db.initialise(path)
    return path


def _unnumbered_v130_layout(tmp_path):
    """A catalog in v1.3.0's layout with no version number.

    It has watched_directories and files.directory_id, lacks substrate and
    sample_prep, has the tables distribution_fits and gmm_fits that v1.3.0
    stored fits in, and holds one curve v1.3.0 typed force_extension.
    """
    path = _new(tmp_path, "older.db")
    con = sqlite3.connect(path)
    with con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS distribution_fits (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                variable        TEXT    NOT NULL,
                units           TEXT    NOT NULL DEFAULT '',
                n_values        INTEGER NOT NULL,
                n_peaks         INTEGER NOT NULL,
                model_label     TEXT    NOT NULL,
                params_json     TEXT    NOT NULL,
                gof_json        TEXT    NOT NULL,
                fit_config_json TEXT    NOT NULL DEFAULT '{}',
                created_at      TEXT    NOT NULL,
                experimentalist TEXT    NOT NULL DEFAULT ''
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS gmm_fits (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                x_variable      TEXT    NOT NULL,
                y_variable      TEXT    NOT NULL,
                n_values        INTEGER NOT NULL,
                k_components    INTEGER NOT NULL,
                cov_type        TEXT    NOT NULL,
                means_json      TEXT    NOT NULL,
                covs_json       TEXT    NOT NULL,
                weights_json    TEXT    NOT NULL,
                gof_json        TEXT    NOT NULL,
                fit_config_json TEXT    NOT NULL DEFAULT '{}',
                created_at      TEXT    NOT NULL,
                experimentalist TEXT    NOT NULL DEFAULT ''
            )""")
        con.execute("ALTER TABLE files DROP COLUMN substrate")
        con.execute("ALTER TABLE files DROP COLUMN sample_prep")
        con.execute("CREATE TABLE watched_directories (id INTEGER PRIMARY KEY, path TEXT)")
        con.execute("ALTER TABLE files ADD COLUMN directory_id INTEGER")
        con.execute("CREATE INDEX idx_files_directory_id ON files(directory_id)")
        con.execute("INSERT INTO files (path, filename, curve_type, first_seen, last_seen) "
                    "VALUES ('/d/a.ibw', 'a.ibw', 'force_extension', 'x', 'x')")
    con.close()
    _set_version(path, 0)
    return path


# ── The number ────────────────────────────────────────────────────────────────

def test_a_new_catalog_carries_this_version(tmp_path):
    assert _version(_new(tmp_path)) == db.CATALOG_VERSION


def test_no_file_and_a_file_with_no_tables_are_no_catalog_yet(tmp_path):
    assert db.catalog_version(str(tmp_path / "absent.db")) is None
    empty = tmp_path / "empty.db"
    sqlite3.connect(str(empty)).close()
    assert db.catalog_version(str(empty)) is None


def test_a_catalog_made_before_the_number_reads_0(tmp_path):
    assert db.catalog_version(_unnumbered_v130_layout(tmp_path)) == 0


def test_a_file_that_is_not_a_database_raises(tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database " * 100)
    with pytest.raises(sqlite3.DatabaseError):
        db.catalog_version(str(junk))


def _other_database(tmp_path):
    """Another program's SQLite database, carrying a version number of its own."""
    path = tmp_path / "other.db"
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE t (x)")
    con.execute("PRAGMA user_version = 1")
    con.close()
    return str(path)


def test_a_database_with_no_files_table_is_not_a_catalog(tmp_path):
    with pytest.raises(db.NotACatalog):
        db.catalog_version(_other_database(tmp_path))


def test_a_negative_version_is_not_a_catalog(tmp_path):
    path = _new(tmp_path)
    _set_version(path, -1)
    with pytest.raises(db.NotACatalog):
        db.catalog_version(path)


def test_every_version_has_its_step():
    assert sorted(db._UPGRADES) == list(range(1, db.CATALOG_VERSION + 1))


def test_the_version_1_builder_makes_the_layout_recorded_for_version_1(tmp_path):
    """The upgrade tests start from tests/catalog_v1.py; it must stay version 1."""
    path = str(tmp_path / "v1.db")
    catalog_v1.build_v1(path)
    assert _fingerprint(_layout(path)) == LAYOUT[1]
    assert _version(path) == 1


def test_the_layout_cannot_change_without_the_version(tmp_path):
    layout = _layout(_new(tmp_path))
    assert LAYOUT.get(db.CATALOG_VERSION) == _fingerprint(layout), (
        "the catalog layout is not the one recorded for version %d.  Raise "
        "db.CATALOG_VERSION, add the step that carries the version before it, "
        "and record this fingerprint: %s\nlayout:\n%s"
        % (db.CATALOG_VERSION, _fingerprint(layout),
           json.dumps(layout, indent=1, sort_keys=True)))


def test_a_new_catalog_has_the_layout_recorded_for_version_3(tmp_path):
    assert _fingerprint(_layout(_new(tmp_path))) == LAYOUT[3]


def test_a_changed_table_no_longer_matches_the_layout_recorded_for_version_3(tmp_path):
    """The layout guard has teeth: one extra column and the fingerprint moves."""
    path = _new(tmp_path)
    con = sqlite3.connect(path)
    with con:
        con.execute("ALTER TABLE files ADD COLUMN not_in_the_layout TEXT")
    con.close()
    assert _fingerprint(_layout(path)) != LAYOUT[3]


# ── Newer, current, older ─────────────────────────────────────────────────────

def test_a_newer_catalog_is_refused_and_left_byte_for_byte(tmp_path):
    path = _new(tmp_path)
    _set_version(path, db.CATALOG_VERSION + 1)
    before = _digest(path)
    with pytest.raises(db.CatalogTooNew) as exc:
        db.initialise(path)
    assert _digest(path) == before
    assert path in str(exc.value)
    assert "version %d" % (db.CATALOG_VERSION + 1) in str(exc.value)


def test_a_current_catalog_opens_with_its_layout_unchanged(tmp_path):
    path = _new(tmp_path)
    before = _layout(path)
    db.initialise(path)
    assert _layout(path) == before
    assert _version(path) == db.CATALOG_VERSION


def test_an_unnumbered_catalog_gets_every_step(tmp_path):
    fresh = _layout(_new(tmp_path, "fresh.db"))
    path = _unnumbered_v130_layout(tmp_path)
    db.initialise(path)
    assert _layout(path) == fresh
    assert _version(path) == db.CATALOG_VERSION


def test_an_interrupted_step_leaves_the_catalog_as_it_was(tmp_path, monkeypatch):
    """A step and its number are one transaction: a failure at its very end
    undoes the schema changes it already made."""
    path = _unnumbered_v130_layout(tmp_path)
    before = _layout(path)
    real = db._UPGRADES[1]

    def fails_at_the_end(conn):
        real(conn)
        raise RuntimeError("interrupted")

    monkeypatch.setitem(db._UPGRADES, 1, fails_at_the_end)
    with pytest.raises(RuntimeError):
        db.initialise(path)
    assert _layout(path) == before
    assert _version(path) == 0


# ── The backup ────────────────────────────────────────────────────────────────

def test_the_backup_is_the_catalog_and_replaces_the_one_before(tmp_path):
    path = _unnumbered_v130_layout(tmp_path)
    backup = db.backup_catalog(path)
    assert backup == db.backup_path(path)
    assert _layout(backup) == _layout(path)
    original, copy = sqlite3.connect(path), sqlite3.connect(backup)
    try:
        assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert copy.execute("PRAGMA user_version").fetchone()[0] == 0
        assert (copy.execute("SELECT * FROM files").fetchall()
                == original.execute("SELECT * FROM files").fetchall())
    finally:
        original.close()
        copy.close()

    db.backup_catalog(path)
    kept = sorted(p.name for p in tmp_path.iterdir()
                  if p.name.startswith("older.db.backup")
                  and not p.name.endswith(("-wal", "-shm")))
    assert kept == ["older.db.backup"], "one backup, and no partial one left"


def test_the_backup_is_one_self_contained_file(tmp_path):
    """No write-ahead log of its own, and none left from the backup it replaces."""
    path = _unnumbered_v130_layout(tmp_path)
    backup = db.backup_path(path)
    Path(backup + "-wal").write_bytes(b"a log left beside an older backup")
    db.backup_catalog(path)
    assert not os.path.exists(backup + "-wal")
    con = sqlite3.connect(backup)
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        con.close()


def test_the_backup_reports_its_progress_step_by_step(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "BACKUP_PAGES_PER_STEP", 1)
    path = _unnumbered_v130_layout(tmp_path)
    seen = []
    db.backup_catalog(path, progress=lambda done, total: seen.append((done, total)))
    assert len(seen) > 1
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)
    assert seen[-1][0] == seen[-1][1]


def test_a_cancelled_backup_keeps_the_last_backup_and_leaves_no_partial(tmp_path,
                                                                       monkeypatch):
    monkeypatch.setattr(db, "BACKUP_PAGES_PER_STEP", 1)
    path = _unnumbered_v130_layout(tmp_path)
    backup = db.backup_catalog(path)
    last_backup, catalog = _digest(backup), _digest(path)
    with pytest.raises(db.BackupCancelled):
        db.backup_catalog(path, progress=lambda done, total: done < 2)
    assert _digest(backup) == last_backup
    assert _digest(path) == catalog
    assert not [p for p in tmp_path.iterdir() if ".partial" in p.name]


# ── At start-up: run_dashboard.open_catalog ───────────────────────────────────

class _Dialogs:
    """Stands in for the two dialogs, answering the upgrade question with `answer`."""

    def __init__(self, answer):
        self.answer = answer
        self.asked = []
        self.refused = []

    def confirm(self, text):
        self.asked.append(text)
        return self.answer

    def refuse(self, text):
        self.refused.append(text)


def test_quit_leaves_an_older_catalog_unchanged_and_writes_no_backup(tmp_path):
    path = _unnumbered_v130_layout(tmp_path)
    before = _digest(path)
    dialogs = _Dialogs(answer=False)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is False
    assert len(dialogs.asked) == 1
    assert _digest(path) == before
    assert not os.path.exists(db.backup_path(path))


def test_upgrade_writes_the_backup_then_upgrades(tmp_path):
    path = _unnumbered_v130_layout(tmp_path)
    old_layout = _layout(path)
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is True

    backup = db.backup_path(path)
    text = dialogs.asked[0]
    assert path in text and backup in text
    assert "1 curve carries a curve type from the older version" in text
    assert _layout(backup) == old_layout
    assert _version(backup) == 0
    assert _version(path) == db.CATALOG_VERSION


def test_cancelling_the_backup_leaves_the_catalog_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "BACKUP_PAGES_PER_STEP", 1)
    path = _unnumbered_v130_layout(tmp_path)
    before = _digest(path)
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse,
                           progress=lambda done, total: False) is False
    assert _digest(path) == before
    assert _version(path) == 0
    assert not os.path.exists(db.backup_path(path))


def test_the_progress_window_follows_the_copy_and_cancels(tmp_path):
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    bar = rd._BackupProgress(str(tmp_path / "smfs_catalog.db"))
    assert bar(1, 4) is True
    assert bar.box.windowTitle() == "Backing up catalog"
    assert bar.box.labelText() == "Copying smfs_catalog.db to smfs_catalog.db.backup"
    assert bar.box.value() == 25
    bar.box.cancel()
    assert bar(2, 4) is False
    bar.close()


def test_a_stray_enter_or_escape_presses_quit():
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    box, upgrade = rd._upgrade_box("upgrade?")
    assert box.defaultButton().text() == "Quit"
    assert box.escapeButton().text() == "Quit"
    assert upgrade.text() == "Upgrade"


def test_a_newer_catalog_is_refused_at_start_up_without_asking(tmp_path):
    path = _new(tmp_path)
    _set_version(path, db.CATALOG_VERSION + 1)
    before = _digest(path)
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is False
    assert dialogs.asked == []
    assert len(dialogs.refused) == 1
    assert _digest(path) == before


def test_no_room_for_the_backup_refuses_unchanged(tmp_path, monkeypatch):
    path = _unnumbered_v130_layout(tmp_path)
    before = _digest(path)
    monkeypatch.setattr(rd.shutil, "disk_usage", lambda _p: types.SimpleNamespace(free=0))
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is False
    assert dialogs.asked == []
    assert "free" in dialogs.refused[0]
    assert _digest(path) == before


def test_a_file_that_is_not_a_catalog_is_refused_at_start_up(tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database " * 100)
    before = _digest(junk)
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(str(junk), dialogs.confirm, dialogs.refuse) is False
    assert len(dialogs.refused) == 1
    assert _digest(junk) == before


def test_another_programs_database_is_refused_at_start_up(tmp_path):
    other = _other_database(tmp_path)
    before = _digest(other)
    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(other, dialogs.confirm, dialogs.refuse) is False
    assert dialogs.asked == []
    assert len(dialogs.refused) == 1
    assert _digest(other) == before


def test_a_catalog_upgraded_while_the_dialog_was_open_keeps_its_backup(tmp_path):
    path = _unnumbered_v130_layout(tmp_path)
    db.backup_catalog(path)                 # the other window's backup of the original
    original = _digest(db.backup_path(path))

    def another_window_upgrades_first(_text):
        db.initialise(path)
        return True

    assert rd.open_catalog(path, another_window_upgrades_first, lambda _t: None) is True
    assert _digest(db.backup_path(path)) == original
    assert _version(path) == db.CATALOG_VERSION


def test_a_new_or_current_catalog_opens_without_a_dialog(tmp_path):
    path = str(tmp_path / "new.db")
    dialogs = _Dialogs(answer=False)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is True
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is True
    assert dialogs.asked == []
    assert dialogs.refused == []


def test_a_frozen_build_takes_the_same_path(tmp_path):
    path = _new(tmp_path)
    _set_version(path, db.CATALOG_VERSION + 1)
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ROOT)!r})
        sys.frozen = True
        sys._MEIPASS = "/tmp/nope"
        import run_dashboard as rd
        refused = []
        ok = rd.open_catalog({path!r}, lambda text: True, refused.append)
        print(ok, len(refused))
    """)
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False 1"


# ── Curve types an older version wrote ────────────────────────────────────────

def test_curve_types_lists_every_type_the_classifier_returns():
    tree = ast.parse(Path(curve_loader.__file__).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_modality")
    returned = {c.value for node in ast.walk(fn) if isinstance(node, ast.Return)
                for c in ast.walk(node.value)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    assert returned == set(curve_loader.CURVE_TYPES)


def test_fill_in_visits_a_curve_typed_by_an_older_version(tmp_path):
    path = _new(tmp_path)
    con = sqlite3.connect(path)
    with con:
        con.executemany(
            "INSERT INTO files (path, filename, curve_type, content_sha256, "
            "first_seen, last_seen) VALUES (?, ?, ?, 'x', 'x', 'x')",
            [(str(tmp_path / "old.ibw"), "old.ibw", "force_extension"),
             (str(tmp_path / "today.ibw"), "today.ibw", "continuous_stretch")])
    con.close()
    assert scanner.count_outdated_curve_types(path) == 1
    assert scanner.count_needing_recheck(path) == 1
    # Neither file exists, so the visit reads nothing and writes nothing.
    summary = scanner.requalify_catalog(path, only_missing=True)
    assert summary["seen"] == 1
    assert summary["unreadable"] == 1


# ── The catalog v1.3.0 built ──────────────────────────────────────────────────

@pytest.mark.skipif(not os.path.exists(BUILT_V130),
                    reason="needs test_v1.3.0.db from scripts/build_catalog.py")
def test_the_v130_built_catalog_upgrades_with_its_bounds_kept(tmp_path):
    path = str(tmp_path / "test_v1.3.0.db")
    shutil.copy(BUILT_V130, path)
    fresh = _layout(_new(tmp_path, "fresh.db"))
    bounds_sql = ("SELECT COUNT(*) FROM thresholds "
                  "WHERE lower_bound IS NOT NULL OR upper_bound IS NOT NULL")
    con = sqlite3.connect(path)
    bounds = con.execute(bounds_sql).fetchone()[0]
    n_files = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    con.close()
    assert db.catalog_version(path) == 0
    assert bounds > 0
    # v1.3.0 typed every curve it could analyse force_extension.
    assert scanner.count_outdated_curve_types(path) == n_files

    dialogs = _Dialogs(answer=True)
    assert rd.open_catalog(path, dialogs.confirm, dialogs.refuse) is True

    assert _version(path) == db.CATALOG_VERSION
    assert _layout(path) == fresh
    con = sqlite3.connect(path)
    assert con.execute(bounds_sql).fetchone()[0] == bounds
    con.close()
    assert scanner.count_needing_recheck(path) == n_files
    assert len(db.list_files(db_path=path)) == n_files


# ── Which code and which catalog are open ─────────────────────────────────────

def test_the_upgrade_message_names_the_app_version_and_branch(tmp_path, monkeypatch):
    from smfs_catalog import __version__
    monkeypatch.setattr(rd._provenance, "code_branch", lambda: "some-branch")
    dialogs = _Dialogs(answer=False)
    rd.open_catalog(_unnumbered_v130_layout(tmp_path), dialogs.confirm, dialogs.refuse)
    assert f"This is SMFS Catalog {__version__}, on branch some-branch." in dialogs.asked[0]


def test_the_upgrade_message_from_a_built_app_names_no_branch(tmp_path, monkeypatch):
    from smfs_catalog import __version__
    monkeypatch.setattr(rd._provenance, "code_branch", lambda: None)
    dialogs = _Dialogs(answer=False)
    rd.open_catalog(_unnumbered_v130_layout(tmp_path), dialogs.confirm, dialogs.refuse)
    assert f"This is SMFS Catalog {__version__}.\n" in dialogs.asked[0]


def test_the_window_title_shows_version_catalog_and_any_branch_but_main(
        tmp_path, monkeypatch):
    from smfs_catalog import __version__
    from smfs_catalog import dashboard_window as dw
    path = _new(tmp_path, "smfs_catalog.db")
    on_main = (f"SMFS Catalog {__version__} — smfs_catalog.db, "
               f"catalog version {db.CATALOG_VERSION}")
    for branch, expected in (("main", on_main),
                             (None, on_main),
                             ("121-invols", on_main + " — branch 121-invols")):
        monkeypatch.setattr(dw._provenance, "code_branch", lambda b=branch: b)
        assert dw.window_title(path) == expected


def test_code_branch_reads_the_checkout_and_is_none_in_a_built_app(monkeypatch):
    from smfs_catalog import provenance
    on = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip()
    if not on:
        on = subprocess.run(["git", "describe", "--tags", "--always"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    provenance.code_branch.cache_clear()
    assert provenance.code_branch() == on

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    provenance.code_branch.cache_clear()
    assert provenance.code_branch() is None
    monkeypatch.undo()
    provenance.code_branch.cache_clear()
