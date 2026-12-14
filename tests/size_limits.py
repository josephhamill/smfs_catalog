# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The limits every function of the app is held to, and how they are counted.

LIMITS holds them; change a number there to change the rule for the whole app:

  lines      from `def` to the last line of the function
  branches   each if / for / while / conditional expression / except /
             comprehension / match case, plus one per extra operand of
             `and` / `or`
  nesting    how deep if / for / while / try / with sit inside each other
  arguments  every parameter, `self` included; `*args` and `**kwargs` one each

A function that breaks a limit must be listed in function_limit_exceptions.json
with the number it is allowed.  It may shrink but not grow: the number is a
ceiling.  tests/test_function_limits.py checks this.

After shortening a listed function, bring the list down to match:

    python tests/size_limits.py --update

That only lowers numbers and drops functions that meet the limits or are gone.
It never adds a function or raises a number; that is done by hand in the list,
where a reviewer sees it.
"""
import ast
import json
import sys
from pathlib import Path

LIMITS = {"lines": 50, "branches": 10, "nesting": 4, "arguments": 5}

PACKAGE = Path(__file__).resolve().parent.parent / "smfs_catalog"
EXCEPTIONS_PATH = Path(__file__).with_name("function_limit_exceptions.json")

_BRANCH_NODES = (ast.If, ast.For, ast.While, ast.IfExp, ast.ExceptHandler,
                 ast.comprehension, ast.match_case)
_NEST_NODES = (ast.If, ast.For, ast.While, ast.Try, ast.With)
_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _branches(fn) -> int:
    n = 0
    for node in ast.walk(fn):
        if isinstance(node, _BRANCH_NODES):
            n += 1
        elif isinstance(node, ast.BoolOp):
            n += len(node.values) - 1
    return n


def _nesting(node, d=0) -> int:
    deepest = d
    for child in ast.iter_child_nodes(node):
        deepest = max(deepest, _nesting(child, d + isinstance(child, _NEST_NODES)))
    return deepest


def _arguments(fn) -> int:
    a = fn.args
    return len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs) + bool(a.vararg) + bool(a.kwarg)


def measure(fn) -> dict:
    """One function's four numbers, under the names LIMITS uses."""
    return {"lines": fn.end_lineno - fn.lineno + 1, "branches": _branches(fn),
            "nesting": _nesting(fn), "arguments": _arguments(fn)}


def _collect(node, prefix: str, found: dict) -> None:
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (*_FUNCTION_NODES, ast.ClassDef)):
            _collect(child, prefix, found)
            continue
        name = f"{prefix}{child.name}"
        if isinstance(child, _FUNCTION_NODES):
            now, before = measure(child), found.get(name, {})
            # A property and its setter share a name: the larger number counts.
            found[name] = {k: max(v, before.get(k, 0)) for k, v in now.items()}
        _collect(child, f"{name}.", found)


def functions_in(source: str, module: str) -> dict:
    """{"module.py:Class.method": its four numbers} for every function in `source`."""
    found = {}
    _collect(ast.parse(source), f"{module}:", found)
    return found


def package_functions() -> dict:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        module = path.relative_to(PACKAGE).as_posix()
        found.update(functions_in(path.read_text(encoding="utf-8"), module))
    return found


def read_exceptions() -> dict:
    return json.loads(EXCEPTIONS_PATH.read_text(encoding="utf-8"))


def problems(functions: dict, exceptions: dict) -> list:
    """One message for each function over its limit, and each exception not needed."""
    found = []
    for name, numbers in functions.items():
        allowed = exceptions.get(name, {})
        for what, number in numbers.items():
            ceiling = max(LIMITS[what], allowed.get(what, 0))
            if number > ceiling:
                found.append(f"{name} has {number} {what}; at most {ceiling} allowed")
    for name in exceptions:
        if name not in functions:
            found.append(f"{name} is listed as an exception but does not exist")
        elif all(functions[name][what] <= LIMITS[what] for what in LIMITS):
            found.append(f"{name} meets the limits now: take it off the list of exceptions")
    return found


def lowered(functions: dict, exceptions: dict) -> dict:
    """The exceptions brought down to today's numbers; nothing added or raised."""
    out = {}
    for name, allowed in exceptions.items():
        now = functions.get(name)
        if now is None:
            continue
        kept = {what: min(ceiling, now[what]) for what, ceiling in allowed.items()
                if now[what] > LIMITS[what]}
        if kept:
            out[name] = kept
    return out


def write_exceptions(exceptions: dict) -> None:
    lines = [f"  {json.dumps(name)}: {json.dumps(exceptions[name])}"
             for name in sorted(exceptions)]
    EXCEPTIONS_PATH.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        sys.exit("usage: python tests/size_limits.py --update")
    before = read_exceptions()
    after = lowered(package_functions(), before)
    write_exceptions(after)
    print(f"exceptions: {len(before)} before, {len(after)} now")
