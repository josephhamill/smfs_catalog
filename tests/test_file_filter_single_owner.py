# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The dashboard scope -> filter mapping is written once, in
`scope.scope_to_query`.  dashboard_window and date_picker_dialog call it;
neither copies the mapping out by hand (`scope.get("users") or None`, ...), so
the two windows cannot come to select different files for the same scope.
"""
import ast
from pathlib import Path

import pytest

from smfs_catalog import scope

_PKG = Path(scope.__file__).parent
_FACET_KEYS = {"users", "analytes", "solvents", "techniques", "substrates",
               "sample_preps", "afm_units", "curve_types"}


def _tree(path):
    return ast.parse(Path(path).read_text(encoding="utf-8"))


def _functions(tree):
    return [n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _facet_key_reads(fn):
    """Distinct facet keys read as ``x.get("key")`` or ``x["key"]`` in `fn`."""
    keys = set()
    for n in ast.walk(fn):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get" and n.args
                and isinstance(n.args[0], ast.Constant)):
            keys.add(n.args[0].value)
        elif (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)):
            keys.add(n.slice.value)
    return keys & _FACET_KEYS


def _names_used(tree):
    return ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)})


@pytest.mark.parametrize("module", ["dashboard_window.py", "date_picker_dialog.py"])
def test_window_uses_scope_to_query_and_keeps_no_mapping_of_its_own(module):
    tree = _tree(_PKG / module)
    assert "scope_to_query" in _names_used(tree), (
        f"{module} should turn its scope into a filter with scope_to_query")
    for fn in _functions(tree):
        assert len(_facet_key_reads(fn)) < 3, (
            f"{module}:{fn.name} hand-copies the scope -> facet mapping; "
            "use scope.scope_to_query")


def test_no_module_but_scope_maps_scope_keys_to_filters():
    offenders = []
    for path in sorted(_PKG.glob("*.py")):
        if path.name == "scope.py":
            continue
        for fn in _functions(_tree(path)):
            if len(_facet_key_reads(fn)) >= 3:
                offenders.append(f"{path.name}:{fn.name}")
    assert not offenders, f"scope -> filter mapping copied outside scope.py: {offenders}"
