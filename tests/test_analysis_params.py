"""
The analysis parameters form one set: the set shown on screen is the set every
computation uses.

What is checked:
(a) Each parameter is declared once, and that declaration gives its name, its
    default value, and how it is saved and read back.
(b) A stored profile that holds only the outer ROI threshold gives the inner
    threshold the same value, and the inner threshold is never above the
    outer one.
(c) A new catalog starts with the declared ROI threshold defaults.
(d) A parameter set never changes in place, and changing any parameter gives
    a new revision, so the app can tell that the set has changed.
(e) Two tests read the app's source code instead of running it:
    test_retired_parameter_access_paths_cannot_return checks that the retired
    ways of reading a parameter appear nowhere in the app, and
    test_numerical_core_does_not_load_parameters_from_storage checks that the
    filtering, detection and fitting code never reads parameters from the
    catalog itself.  They guard the rule that no parameter is hidden: a
    computation uses the one parameter set shown on screen, never a value
    fetched some other way.
"""

from dataclasses import fields
from pathlib import Path

from smfs_catalog.analysis_params import (
    ANALYSIS_PARAM_DEFAULTS,
    ANALYSIS_PARAM_KEYS,
    AnalysisParams,
)
from smfs_catalog import db as _db


def test_one_declaration_drives_keys_defaults_and_serialization():
    declared = {item.name for item in fields(AnalysisParams)}
    params = AnalysisParams()
    assert declared == set(ANALYSIS_PARAM_KEYS)
    assert declared == set(ANALYSIS_PARAM_DEFAULTS)
    assert declared == set(params.as_dict())
    assert AnalysisParams.from_mapping({}).as_dict() == params.as_dict()


def test_legacy_outer_threshold_still_seeds_missing_inner_threshold():
    params = AnalysisParams.from_mapping({"roi_threshold_nm_per_nm": 3.5})
    assert params.roi_threshold_nm_per_nm == 3.5
    assert params.roi_inner_threshold_nm_per_nm == 3.5


def test_inner_roi_threshold_cannot_exceed_outer_threshold():
    params = AnalysisParams.from_mapping({
        "roi_threshold_nm_per_nm": 3.5,
        "roi_inner_threshold_nm_per_nm": 8.0,
    })
    assert params.roi_inner_threshold_nm_per_nm == 3.5


def test_new_profile_materializes_declared_safe_roi_defaults(tmp_path):
    db_path = str(tmp_path / "catalog.db")
    _db.initialise(db_path)

    params = _db.load_analysis_params(db_path)

    assert params.roi_threshold_nm_per_nm == AnalysisParams().roi_threshold_nm_per_nm
    assert (
        params.roi_inner_threshold_nm_per_nm
        == AnalysisParams().roi_inner_threshold_nm_per_nm
    )


def test_snapshot_is_immutable_and_revision_changes_with_any_field():
    params = AnalysisParams()
    for item in fields(params):
        old = getattr(params, item.name)
        changed = params.with_update(item.name, old + 1)
        assert changed.revision != params.revision, item.name
        assert getattr(params, item.name) == old


def test_retired_parameter_access_paths_cannot_return():
    root = Path(__file__).resolve().parent.parent / "smfs_catalog"
    retired = ("load_param_set", "get_param(", "set_param(", "read_event_params", "_pipeline_params")
    offenders = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in retired:
            if token in text:
                offenders.append(f"{path.name}: {token}")
    assert not offenders, "retired parameter path returned: " + ", ".join(offenders)


def test_numerical_core_does_not_load_parameters_from_storage():
    root = Path(__file__).resolve().parent.parent / "smfs_catalog"
    numerical_core = ("signal_processing.py", "roi_detection.py", "roi_events.py")
    for name in numerical_core:
        text = (root / name).read_text(encoding="utf-8")
        assert "load_analysis_params" not in text, name
        assert "experimentalist_profiles" not in text, name
