#!/usr/bin/env python
# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
Make a test catalog with the code checked out here.

    python make_test_catalog.py

Run from the repo root, on any branch.  The catalog is built by this checkout's
own code, uncommitted changes included, from the curves listed in
scripts/test_catalog_curves.csv, with the parameter sets read from the live
catalog, which is opened read-only.  It is written to
~/.local/share/smfs_catalog/test.db, replacing the previous one, and the line
that opens it is printed at the end.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import build_catalog                                         # noqa: E402


def main():
    code = build_catalog.main(["--force"])
    print("\nOpen it with:\n    python run_dashboard.py %s"
          % build_catalog._default_out(None))
    return code


if __name__ == "__main__":
    sys.exit(main())
