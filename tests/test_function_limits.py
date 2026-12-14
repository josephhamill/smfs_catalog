# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
A guardrail on the code, not on its results: no function of the app grows past
the limits in tests/size_limits.py, so the code stays short enough to read and
change.  Functions that are over a limit are listed with the number they are
allowed, in tests/function_limit_exceptions.json; they may shrink but not grow.

When this fails, split the function it names.  If it is right as it is, raise
its number in the list by hand, so the choice shows in the pull request.
"""
import size_limits as limits


def test_every_function_is_within_its_limits():
    found = limits.problems(limits.package_functions(), limits.read_exceptions())
    assert not found, "\n" + "\n".join(found)


# ── the guardrail itself works ───────────────────────────────────────────────

def _function(body_lines=1, args="a"):
    body = "\n".join(f"        x{i} = {i}" for i in range(body_lines))
    return limits.functions_in(
        f"class Window:\n    def draw({args}):\n{body}\n", "some_window.py")


NAME = "some_window.py:Window.draw"


def test_a_short_function_passes_and_a_long_one_is_named():
    assert limits.problems(_function(49), {}) == []
    (message,) = limits.problems(_function(50), {})
    assert message == f"{NAME} has 51 lines; at most 50 allowed"


def test_a_sixth_argument_is_refused():
    assert limits.problems(_function(args="self, a, b, c, d"), {}) == []
    (message,) = limits.problems(_function(args="self, a, b, c, *d, **e"), {})
    assert "6 arguments" in message


def test_branches_and_nesting_are_counted():
    source = (
        "def f(a, b, c):\n"
        "    for i in a:\n"                         # 1 branch, depth 1
        "        if b and c or i:\n"                # 1 + 2 more operands, depth 2
        "            while i:\n"                    # 1, depth 3
        "                try:\n"                    # depth 4
        "                    with c:\n"             # depth 5
        "                        i = 1 if b else 2\n"        # 1
        "                except ValueError:\n"      # 1
        "                    i = [j for j in a]\n"  # 1
    )
    numbers = limits.functions_in(source, "m.py")["m.py:f"]
    assert (numbers["branches"], numbers["nesting"]) == (8, 5)


def test_a_listed_function_may_shrink_but_not_grow():
    allowed = {NAME: {"lines": 80}}
    assert limits.problems(_function(79), allowed) == []
    assert limits.problems(_function(60), allowed) == []
    (message,) = limits.problems(_function(80), allowed)
    assert message == f"{NAME} has 81 lines; at most 80 allowed"


def test_an_exception_covers_only_the_limit_it_names():
    (message,) = limits.problems(_function(args="a, b, c, d, e, f"), {NAME: {"lines": 80}})
    assert "6 arguments" in message


def test_an_exception_that_is_not_needed_is_reported():
    (message,) = limits.problems(_function(10), {NAME: {"lines": 80}})
    assert "take it off the list" in message
    (message,) = limits.problems({}, {NAME: {"lines": 80}})
    assert "does not exist" in message


def test_update_lowers_and_drops_but_never_raises_or_adds():
    assert limits.lowered(_function(69), {NAME: {"lines": 80}}) == {NAME: {"lines": 70}}
    assert limits.lowered(_function(99), {NAME: {"lines": 80}}) == {NAME: {"lines": 80}}
    assert limits.lowered(_function(10), {NAME: {"lines": 80}}) == {}
    assert limits.lowered({}, {NAME: {"lines": 80}}) == {}
    assert limits.lowered(_function(99), {}) == {}
