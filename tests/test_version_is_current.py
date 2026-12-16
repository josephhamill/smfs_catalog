# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
The app's version is never older than its newest release.

The version in smfs_catalog/__init__.py is written into every export, so that
whoever opens the export later can tell which code made the numbers.  It must
be at least the newest release tag (v1.2.3) in git, and equal to it on the
tagged commit itself.  Between releases it may run ahead: it names the release
being prepared.  The test on a tagged commit is skipped on any other commit.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT              # where git is asked; the package sits at its root
sys.path.insert(0, str(_ROOT))

from smfs_catalog import __version__ as PKG_VERSION      # noqa: E402

_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _parse(text: str) -> tuple[int, int, int]:
    parts = text.split(".")
    assert len(parts) == 3, f"not a three-part version: {text!r}"
    return tuple(int(p) for p in parts)          # type: ignore[return-value]


def _git(*args: str) -> str | None:
    """Run a git command in the repo; None when git or the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(_REPO), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _release_tags() -> list[tuple[tuple[int, int, int], str]]:
    listing = _git("tag", "--list", "v*")
    if listing is None:
        return []
    found = []
    for line in listing.splitlines():
        m = _TAG_RE.match(line.strip())
        if m:
            found.append((tuple(int(g) for g in m.groups()), line.strip()))
    return sorted(found)


@pytest.fixture(scope="module")
def declared() -> tuple[int, int, int]:
    return _parse(PKG_VERSION)


def test_declared_version_is_not_behind_the_newest_release_tag(declared):
    tags = _release_tags()
    if not tags:
        pytest.skip("no v* tags visible (shallow clone or no git) — nothing to compare")
    newest, name = tags[-1]
    assert declared >= newest, (
        f"the code declares {PKG_VERSION} but {name} has already been released. "
        f"__version__ is stamped into every export manifest, so exports would "
        f"claim a version older than the one people already have. Set "
        f"__version__ in smfs_catalog/__init__.py to at least "
        f"{'.'.join(map(str, newest))}.")


def test_a_tagged_commit_declares_exactly_its_own_tag(declared):
    """
    On a release commit the two must be identical — that is the moment the
    tag, the manifests and the frozen build's stamp are supposed to name one
    code state.  Off a tag this is silent, because running ahead is correct.
    """
    exact = _git("tag", "--points-at", "HEAD")
    if not exact:
        pytest.skip("HEAD is not a tagged release")
    here = [t for t in (_TAG_RE.match(l.strip()) for l in exact.splitlines()) if t]
    if not here:
        pytest.skip("HEAD carries no v* release tag")
    tagged = max(tuple(int(g) for g in m.groups()) for m in here)
    assert declared == tagged, (
        f"HEAD is tagged v{'.'.join(map(str, tagged))} but the code declares "
        f"{PKG_VERSION}. Build this commit and every manifest it writes names "
        f"the wrong release.")
