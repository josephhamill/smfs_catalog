# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Turns each check(...) of the test files that run their checks as they load
into a named pytest case.

Some test files are written as a story: a run of `check(label, condition)`
calls at the top level of the file, which run when pytest loads it. Such a
file sets `check = checkstyle.CheckRunner()`, which records each result, and
ends with

    test_check = checkstyle.pytest_cases(check)

which makes every recorded check its own pytest case, named by its label. A
failed check is then an ordinary failure: the run goes on, the report names
the check, and the other files still report. A file that recorded no check at
all fails, because its body did not run.

The checks run while pytest loads the file, not inside a test function, so
`--collect-only` still runs them and `-k` does not skip them.
"""
from __future__ import annotations

import pytest


class CheckRunner:
    """
    Drop-in replacement for the `check(label, cond)` these files defined.

    Accepts the optional third `detail` argument test_export_convention.py
    used, so one runner serves all ten without their bodies changing.
    """

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []
        self.known_failures: dict[str, tuple[str, bool]] = {}

    def __call__(self, label: str, cond, detail: str = "", *,
                 known_failure: str | None = None, strict: bool = True) -> None:
        """`known_failure` is the reason a check is expected to fail: its case
        is then an expected failure, which fails the run if it passes when
        `strict`."""
        ok = bool(cond)
        print(("PASS  " if ok else "FAIL  ") + label)
        self.results.append((label, ok, detail))
        if known_failure is not None:
            self.known_failures[label] = (known_failure, strict)

    @property
    def failures(self) -> list[str]:
        """Kept because a few files print or branch on this themselves."""
        return [lbl for lbl, ok, _ in self.results if not ok]


def pytest_cases(runner: CheckRunner):
    """
    Build a parametrized test function from everything `runner` recorded.

    Assign the result to a module-level name beginning with `test_`, as the
    LAST statement in the file — the parameters are read at decoration time,
    so every check must already have run.
    """
    params = [
        pytest.param(ok, detail, id=label, marks=[pytest.mark.xfail(
            reason=runner.known_failures[label][0],
            strict=runner.known_failures[label][1])]
            if label in runner.known_failures else [])
        for label, ok, detail in runner.results
    ]

    @pytest.mark.parametrize("ok,detail", params)
    def test_check(ok, detail):
        assert ok, detail or "check failed"

    if not params:
        # A file that recorded nothing is a file whose body silently did not
        # run — exactly the invisibility this module exists to remove, so it
        # must fail rather than report a tidy zero.
        def test_check():                                   # noqa: F811
            raise AssertionError(
                "no checks were recorded — the module body did not run")

    return test_check
