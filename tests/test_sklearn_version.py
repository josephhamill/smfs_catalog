"""The PCA window's exports and its clustering name the scikit-learn version
that computed them.

provenance.sklearn_version() gives the installed version, or "unknown" when
scikit-learn is missing or carries no version.  Any other failure is raised,
not hidden behind "unknown".
"""

import sys
import types

import pytest

from smfs_catalog import provenance


def test_returns_installed_sklearn_version():
    import sklearn
    assert provenance.sklearn_version() == str(sklearn.__version__)


def test_unknown_when_sklearn_not_importable(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)  # import -> ImportError
    assert provenance.sklearn_version() == "unknown"


def test_unknown_when_sklearn_has_no_version(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    assert provenance.sklearn_version() == "unknown"


def test_other_exceptions_propagate(monkeypatch):
    class Broken(types.ModuleType):
        @property
        def __version__(self):
            raise RuntimeError("boom")

    monkeypatch.setitem(sys.modules, "sklearn", Broken("sklearn"))
    with pytest.raises(RuntimeError):
        provenance.sklearn_version()
