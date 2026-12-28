# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The files in the dashboard's scope can be taken out of the catalog at two
levels: their analysis erased (level 2), or the files removed from the catalog
(level 1).  Both touch only the selected files, and neither touches the files
on disk.

What is checked:
(a) erasing the analysis deletes the selected files' event maps and clears
    their event verdict, and keeps the files in the catalog; the catalog has
    no stored hit verdict to go stale;
(b) erasing keeps the Primary and Secondary segments a person picked by hand;
(c) removing deletes the files from the catalog with their event maps, note
    settings and queue entries, without a database integrity error;
(d) at both levels, a file outside the selection, even in the same folder,
    keeps its verdict, analysis and queue entry;
(e) a folder is listed once, appears while it holds a file in the catalog,
    and stops appearing once it holds none;
(f) the summary shown before the user confirms counts the files, the files
    classified, the events, the files with fits and the files queued, and
    changes nothing;
(g) the files on disk survive both levels.

An empty selection removes nothing.
"""
import os
import sys
import sqlite3

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tmpdirs                                              # noqa: E402

from smfs_catalog import db as _db

tmp = tmpdirs.mkdtemp(prefix="remove_files_")
DB = os.path.join(tmp, "test.sqlite")
_db.initialise(DB)

# A real directory with a real file in it, so (g) can check the disk.
DATA_DIR = os.path.join(tmp, "cohort")
OTHER_DIR = os.path.join(tmp, "empty_dir")
os.makedirs(DATA_DIR)
os.makedirs(OTHER_DIR)

IN_SCOPE_A = os.path.join(DATA_DIR, "Image0001.ibw")
IN_SCOPE_B = os.path.join(DATA_DIR, "Image0002.ibw")
OUT_OF_SCOPE = os.path.join(DATA_DIR, "Image0003.ibw")   # same dir, NOT in cohort
for p in (IN_SCOPE_A, IN_SCOPE_B, OUT_OF_SCOPE):
    with open(p, "wb") as fh:
        fh.write(b"not really an ibw, just has to exist on disk")

COHORT = [IN_SCOPE_A, IN_SCOPE_B]

# Each check(...) below becomes its own named pytest case — see checkstyle.py.
import checkstyle                                          # noqa: E402

check = checkstyle.CheckRunner()


def seed():
    """Rebuild the whole fixture — two dirs, three files, full analysis."""
    conn = _db.get_connection(DB)
    with conn:
        for tbl in ("invols_assignments", "invols_group_members", "invols_groups",
                    "event_map", "event_histograms", "analysis_results",
                    "file_metadata", "analysis_queue", "files"):
            conn.execute(f"DELETE FROM {tbl}")
        for path in (IN_SCOPE_A, IN_SCOPE_B, OUT_OF_SCOPE):
            conn.execute(
                "INSERT INTO files (path, filename, first_seen,"
                " last_seen, solvent, event, primary_segment_idx,"
                " secondary_segment_idx, segment_override_params_json)"
                " VALUES (?, ?, datetime('now'), datetime('now'),"
                " 'PBS', 'event', 2, 1, '{\"p\": 1}')",
                (_db.normalize_path(path), os.path.basename(path)))
        for path in (IN_SCOPE_A, IN_SCOPE_B, OUT_OF_SCOPE):
            fid = conn.execute(
                "SELECT id FROM files WHERE path = ?",
                (_db.normalize_path(path),)).fetchone()["id"]
            conn.execute(
                "INSERT INTO analysis_results (file_id, analysis_type, value,"
                " params_json, code_version, computed_at)"
                " VALUES (?, 'seg_force_pN', 42.0, '{}', 'v1', datetime('now'))",
                (fid,))
            conn.execute(
                "INSERT INTO event_histograms (file_id, histogram, x_bins,"
                " f_bins, params_json, computed_at)"
                " VALUES (?, ?, 10, 10, '{}', datetime('now'))",
                (fid, b"hist"))
            conn.execute(
                "INSERT INTO event_map (file_id, params_json, code_version,"
                " payload_json, computed_at)"
                " VALUES (?, '{}', 'v1', '{}', datetime('now'))",
                (fid,))
            conn.execute(
                "INSERT INTO file_metadata (file_id, key, value_text)"
                " VALUES (?, 'SpringConstant', '0.04')", (fid,))
            conn.execute(
                "INSERT INTO analysis_queue (file_id, enqueued_at, status)"
                " VALUES (?, datetime('now'), 'pending')", (fid,))
        # One applied invOLS group holding all three files.
        gid = conn.execute(
            "INSERT INTO invols_groups (created_at, method, n, average,"
            " transform_nm_v, fit_settings_json)"
            " VALUES (datetime('now'), 'all', 3, 'arithmetic', 210.0, '{}')"
        ).lastrowid
        conn.execute(
            "INSERT INTO invols_group_members (group_id, file_id)"
            " SELECT ?, id FROM files", (gid,))
        conn.execute(
            "INSERT INTO invols_assignments (file_id, group_id)"
            " SELECT id, ? FROM files", (gid,))
    conn.close()


def rows(sql, params=()):
    conn = _db.get_connection(DB)
    out = conn.execute(sql, params).fetchall()
    conn.close()
    return out


def n_rows(table, path):
    r = rows(
        f"SELECT COUNT(*) AS n FROM {table} WHERE file_id ="
        " (SELECT id FROM files WHERE path = ?)", (_db.normalize_path(path),))
    return r[0]["n"]


def file_exists_in_db(path):
    return bool(rows("SELECT 1 FROM files WHERE path = ?",
                     (_db.normalize_path(path),)))


# -- (f) describe_removal_scope is read-only and honest -----------------------
seed()
info = _db.describe_removal_scope(COHORT, DB)
check("(f) describe reports the cohort size", info["n_files"] == 2)
check("(f) describe counts classified files", info["n_classified"] == 2)
check("(f) describe counts events", info["n_events"] == 2)
check("(f) describe counts files holding stored fits", info["n_with_fits"] == 2)
check("(f) describe counts queued files", info["n_queued"] == 2)
check("(f) describe changed nothing — all 3 files still present",
      len(rows("SELECT id FROM files")) == 3)
check("(f) describe changed nothing — event_map intact",
      len(rows("SELECT file_id FROM event_map")) == 3)

# -- a folder lists once, however many files it holds -------------------------
seed()
check("list_directories names the folder once, with all three of its files",
      [(r["path"], r["n_files"]) for r in _db.list_directories(DB)]
      == [(_db.normalize_path(DATA_DIR), 3)])

# -- (a)(b)(d) level 2: erase analysis ---------------------------------------
seed()
out = _db.erase_analysis_for_files(COHORT, DB)
check("(a) erase reports the cohort size", out["n_files"] == 2)
check("(a) erase deleted both cohort event_map rows", out["event_map"] == 2)

check("(a) erase KEEPS the file rows", file_exists_in_db(IN_SCOPE_A))
check("(a) erase cleared files.event",
      rows("SELECT event FROM files WHERE path = ?",
           (_db.normalize_path(IN_SCOPE_A),))[0]["event"] is None)
check("(a) files.hit does not exist to go stale",
      "hit" not in {r["name"] for r in
                    _db.get_connection(DB).execute("PRAGMA table_info(files)")})

seg = rows("SELECT primary_segment_idx, secondary_segment_idx FROM files"
           " WHERE path = ?", (_db.normalize_path(IN_SCOPE_A),))[0]
check("(b) erase KEEPS the manual Primary pick (human curation, not output)",
      seg["primary_segment_idx"] == 2)
check("(b) erase KEEPS the manual Secondary pick",
      seg["secondary_segment_idx"] == 1)

check("(a) erase deleted the cohort's invOLS assignments",
      n_rows("invols_assignments", IN_SCOPE_A) == 0
      and n_rows("invols_assignments", IN_SCOPE_B) == 0)
check("(a) erase KEEPS the cohort's group membership (it goes with the file)",
      n_rows("invols_group_members", IN_SCOPE_A) == 1)
check("(d) erase left the out-of-scope file's invOLS assignment alone",
      n_rows("invols_assignments", OUT_OF_SCOPE) == 1)
check("(d) erase left the out-of-scope file's verdict alone",
      rows("SELECT event FROM files WHERE path = ?",
           (_db.normalize_path(OUT_OF_SCOPE),))[0]["event"] == "event")
check("(d) erase left the out-of-scope file's fits alone",
      n_rows("event_map", OUT_OF_SCOPE) == 1)

# -- (c)(d)(e)(g) level 1: remove from catalog --------------------------------
seed()
try:
    out = _db.remove_files_from_catalog(COHORT, DB)
    integrity_ok = True
except sqlite3.IntegrityError as exc:
    integrity_ok = False
    out = {}
    print(f"      IntegrityError: {exc}")
check("(c) removal does not trip a foreign-key constraint "
      "(children deleted before parents)", integrity_ok)
check("(c) removal reports the cohort size", out.get("n_files") == 2)
check("(c) the file rows are gone", not file_exists_in_db(IN_SCOPE_A))
check("(c) their event_map rows are gone",
      len(rows("SELECT file_id FROM event_map")) == 1)
check("(c) their file_metadata rows are gone",
      len(rows("SELECT file_id FROM file_metadata")) == 1)
check("(c) their queue entries are gone",
      len(rows("SELECT file_id FROM analysis_queue")) == 1)

check("(c) their invOLS assignments are gone",
      len(rows("SELECT file_id FROM invols_assignments")) == 1)
check("(c) their invOLS group membership is gone",
      len(rows("SELECT file_id FROM invols_group_members")) == 1)

check("(d) the out-of-scope file survives intact", file_exists_in_db(OUT_OF_SCOPE))
check("(d) so does its invOLS assignment and membership",
      n_rows("invols_assignments", OUT_OF_SCOPE) == 1
      and n_rows("invols_group_members", OUT_OF_SCOPE) == 1)
check("(d) so does its analysis", n_rows("event_map", OUT_OF_SCOPE) == 1)
check("(d) so does its queue entry", n_rows("analysis_queue", OUT_OF_SCOPE) == 1)

check("(e) the folder still lists while it holds the out-of-scope file",
      _db.normalize_path(DATA_DIR) in
      {r["path"] for r in _db.list_directories(DB)})

check("(g) every .ibw is still on disk after a catalog removal",
      all(os.path.exists(p) for p in (IN_SCOPE_A, IN_SCOPE_B, OUT_OF_SCOPE)))

# Take the last file too — the folder simply stops appearing.
out = _db.remove_files_from_catalog([OUT_OF_SCOPE], DB)
check("(e) a folder holding no catalogued files stops listing",
      not _db.list_directories(DB))
check("(g) the files are still on disk after removing every catalog entry",
      all(os.path.exists(p) for p in (IN_SCOPE_A, IN_SCOPE_B, OUT_OF_SCOPE)))

# -- empty input is a no-op, not a wipe ---------------------------------------
seed()
before = len(rows("SELECT id FROM files"))
_db.erase_analysis_for_files([], DB)
_db.remove_files_from_catalog([], DB)
check("an empty cohort removes NOTHING (never a whole-table delete)",
      len(rows("SELECT id FROM files")) == before
      and len(rows("SELECT file_id FROM event_map")) == 3)


# Every check above becomes its own named pytest case.  Must be last:
# pytest_cases reads what the module body recorded.
test_check = checkstyle.pytest_cases(check)
