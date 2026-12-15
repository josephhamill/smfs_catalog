# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Every name a module of the app uses is defined or imported in that module.

A name that is used but never defined or imported does not stop the module
loading: it crashes the window only when the code that uses it runs, which is
often when a person opens that window or clicks that control. So this test
reads the source of every module in smfs_catalog/ and fails on any such name.

It is deliberately loose, so that it never flags a correct file: a name
defined anywhere in a file counts as defined everywhere in it. What it catches
is a name the file never defines at all, which is a missing import. The second
test checks that the check still catches a missing import.
"""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "smfs_catalog"

BUILTINS = set(dir(builtins))

# Names Python itself provides to a module or a method body.  __class__ is the
# implicit cell that a no-argument super() reads.
IMPLICIT = {
    "__name__", "__file__", "__doc__", "__spec__", "__package__",
    "__loader__", "__builtins__", "__debug__", "__class__", "__path__",
}


def _modules():
    return sorted(p for p in PKG.glob("*.py"))


def _bound_names(tree: ast.AST) -> set[str]:
    """Every name the file binds, anywhere, by any means."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                # `import a.b.c` binds `a`; `import a.b as ab` binds `ab`.
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Global):
            bound.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            bound.update(node.names)
        elif isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            bound.add(node.name)
    return bound


def _star_imported(tree: ast.AST) -> bool:
    return any(alias.name == "*"
               for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for alias in node.names)


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_every_name_read_is_bound_somewhere_in_its_own_file(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))

    # `from x import *` makes the bound set unknowable without importing x.
    if _star_imported(tree):
        pytest.skip("star import — bound names not statically knowable")

    bound = _bound_names(tree) | BUILTINS | IMPLICIT
    read = {n.id for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    missing = sorted(read - bound)
    assert not missing, (
        f"{path.name} reads {missing} but never binds them — a missing import.\n"
        "This fires at runtime only when the enclosing function runs, which in "
        "this app means when a user opens that window."
    )


def test_the_guard_would_have_caught_the_bug_it_was_written_for():
    """A guard nobody validates is just a second thing to be wrong.

    Re-create the exact defect — a module-alias call with no import —
    and assert the checker flags it, so a future refactor of _bound_names that
    quietly stops detecting anything fails here rather than passing silently
    across the whole package.
    """
    broken = ast.parse(
        "from . import style\n"
        "class W:\n"
        "    def build(self):\n"
        "        _quant.configure_spinbox(self._spin)\n"
    )
    bound = _bound_names(broken) | BUILTINS | IMPLICIT
    read = {n.id for n in ast.walk(broken)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert "_quant" in read - bound

    fixed = ast.parse(
        "from . import style\n"
        "from . import quantities as _quant\n"
        "class W:\n"
        "    def build(self):\n"
        "        _quant.configure_spinbox(self._spin)\n"
    )
    bound = _bound_names(fixed) | BUILTINS | IMPLICIT
    read = {n.id for n in ast.walk(fixed)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (read - bound)
