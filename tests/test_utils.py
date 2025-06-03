import pytest
from slice_finder.utils import validate_manifest_against_schema, get_project_root
from slice_finder.data_structures import SLICE_READY_JSON_SCHEMA # Use the actual schema

# Minimal valid manifest structure based on SLICE_READY_JSON_SCHEMA required fields
VALID_MANIFEST_MINIMAL = {
    "slice_id": "S-test",
    "parent": None,
    "samples_train": [1],
    "samples_validation": [2],
    "hyper": {"lr": 0.01, "epochs": 10},
    "schema_version": 4,
    "manifest_version": 1
    # cluster_stats is optional, emitted_at_frame_id is optional
}

INVALID_MANIFEST_MISSING_SLICE_ID = {
    "parent": None, "samples_train": [1], "samples_validation": [2],
    "hyper": {"lr": 0.01, "epochs": 10}, "schema_version": 4, "manifest_version": 1
}

INVALID_MANIFEST_BAD_HYPER = {
    "slice_id": "S-test", "parent": None, "samples_train": [1], "samples_validation": [2],
    "hyper": {"lr": 0.01}, "schema_version": 4, "manifest_version": 1 # Missing epochs
}

def test_validate_manifest_valid():
    # Using the basic check in utils.py for now
    assert validate_manifest_against_schema(VALID_MANIFEST_MINIMAL, SLICE_READY_JSON_SCHEMA) is True

def test_validate_manifest_missing_key():
    assert validate_manifest_against_schema(INVALID_MANIFEST_MISSING_SLICE_ID, SLICE_READY_JSON_SCHEMA) is False

def test_validate_manifest_bad_hyper_structure():
    assert validate_manifest_against_schema(INVALID_MANIFEST_BAD_HYPER, SLICE_READY_JSON_SCHEMA) is False

def test_get_project_root():
    # This test is a bit environment-dependent but should work if tests are run from project root
    # or if pythonpath is set correctly.
    root_path = get_project_root()
    assert isinstance(root_path, str)
    # A more robust check might involve checking for the presence of a known file/dir like 'pytest.ini' or 'slice_finder'
    import os
    assert os.path.exists(os.path.join(root_path, "pytest.ini"))
    assert os.path.isdir(os.path.join(root_path, "slice_finder"))

# To make this test more robust if jsonschema was integrated:
# from jsonschema import validate
# def test_validate_manifest_with_jsonschema_valid():
#     try:
#         validate(instance=VALID_MANIFEST_MINIMAL, schema=SLICE_READY_JSON_SCHEMA)
#     except Exception as e:
#         pytest.fail(f"Schema validation failed for a valid manifest: {e}")
#
# def test_validate_manifest_with_jsonschema_invalid_key():
#     with pytest.raises(Exception): # jsonschema.exceptions.ValidationError
#         validate(instance=INVALID_MANIFEST_MISSING_SLICE_ID, schema=SLICE_READY_JSON_SCHEMA) 