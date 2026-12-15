# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The classification report's manifest records the dashboard scope it was made
from: each facet with its selected values, the date range, the search, and the
three eligibility rules (parsed, usable, unique), and only those set.
"""
import json

from smfs_catalog.scope import new_scope, scope_to_query


def _full_scope():
    scope = new_scope()
    scope.update({
        "users": ["Alice"], "analytes": ["titin"], "solvents": ["PBS"],
        "techniques": ["SMFS"], "substrates": ["mica"],
        "sample_preps": ["drop-cast"], "afm_units": ["AFM-1"],
        "curve_types": ["force_extension"], "date_from": "2026-01-01",
        "date_to": "2026-01-31", "search": "Image0001",
    })
    return scope


def test_scope_note_records_every_facet_and_rule_set():
    note = scope_to_query(_full_scope()).set_fields()
    assert json.loads(json.dumps(note)) == {
        "users": ["Alice"], "analytes": ["titin"], "solvents": ["PBS"],
        "techniques": ["SMFS"], "substrates": ["mica"],
        "sample_preps": ["drop-cast"], "afm_units": ["AFM-1"],
        "curve_types": ["force_extension"], "date_from": "2026-01-01",
        "date_to": "2026-01-31", "search": "Image0001",
        "parse_ok": True, "usable": True, "unique": True}


def test_a_partial_scope_records_only_what_is_set():
    scope = {**new_scope(), "search": "x", "users": ["A"], "only_unusable": True}
    note = scope_to_query(scope).set_fields()
    assert set(note) == {"users", "search", "parse_ok", "usable", "unique"}
    assert note["usable"] is False
