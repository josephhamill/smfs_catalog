# Copyright (C) 2026 Joseph Hamill
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version. See the LICENSE file in the
# repository root, or <https://www.gnu.org/licenses/>.

"""
CacheContext carries what the analysis needs to read and store its cached
values: the catalog, the code version, the file, the open connection and the
parameter set.  It cannot change on the way.
"""
import dataclasses

import pytest

from smfs_catalog.curve_analysis import CacheContext


def test_cache_context_keeps_the_given_values():
    marker = object()
    ctx = CacheContext("x.db", "v1", 7, marker, param_set="ps")
    assert (ctx.db_path, ctx.code_ver, ctx.file_id, ctx.conn, ctx.param_set) == (
        "x.db", "v1", 7, marker, "ps")


def test_cache_context_is_frozen_and_needs_no_parameter_set():
    ctx = CacheContext("x.db", "v1", 7, None)
    assert ctx.param_set is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.file_id = 8
