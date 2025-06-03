import pytest
import numpy as np
from dataclasses import asdict
import json

from slice_finder.data_structures import (
    CentroidInfo,
    SliceManifestHyperparameters,
    SliceManifestClusterStats,
    SliceManifest,
    RawFrame,
    RawEvent,
    SLICE_READY_JSON_SCHEMA
)
# from jsonschema import validate # Would use this for proper schema validation

def test_centroid_info_creation():
    centroid = CentroidInfo(
        id="C-1",
        vec=np.array([0.1, 0.2, 0.3]),
        count=10,
        last_seen_frame_id=100,
        purity=0.95
    )
    assert centroid.id == "C-1"
    assert np.array_equal(centroid.vec, np.array([0.1, 0.2, 0.3]))
    assert centroid.count == 10
    assert centroid.last_seen_frame_id == 100
    assert centroid.purity == 0.95

def test_slice_manifest_creation_defaults():
    manifest = SliceManifest(slice_id="S-test")
    assert manifest.slice_id == "S-test"
    assert manifest.parent is None
    assert manifest.samples_train == []
    assert manifest.samples_validation == []
    assert isinstance(manifest.hyper, SliceManifestHyperparameters)
    assert manifest.hyper.lr == 1e-4
    assert manifest.schema_version == 4
    assert manifest.manifest_version == 1
    assert manifest.cluster_stats is None

def test_slice_manifest_creation_custom():
    hyper_params = SliceManifestHyperparameters(lr=0.005, epochs=50)
    cluster_stats_data = SliceManifestClusterStats(count=100, purity=0.99, centroid_first_10=[0.1]*10)
    manifest = SliceManifest(
        slice_id="S-custom",
        parent="S-parent",
        samples_train=[1, 2, 3],
        samples_validation=[4, 5],
        hyper=hyper_params,
        schema_version=5,
        cluster_stats=cluster_stats_data,
        emitted_at_frame_id=12345,
        manifest_version=2
    )
    assert manifest.slice_id == "S-custom"
    assert manifest.parent == "S-parent"
    assert manifest.samples_train == [1, 2, 3]
    assert manifest.hyper.lr == 0.005
    assert manifest.cluster_stats.count == 100
    assert manifest.manifest_version == 2

def test_slice_manifest_serialization():
    manifest = SliceManifest(slice_id="S-serial")
    manifest_dict = asdict(manifest)
    assert manifest_dict["slice_id"] == "S-serial"
    assert manifest_dict["hyper"]["lr"] == 1e-4 # Check nested dataclass

    try:
        json_str = json.dumps(manifest_dict)
        assert manifest.slice_id in json_str
    except TypeError:
        pytest.fail("SliceManifest asdict() result should be JSON serializable")

def test_raw_frame_creation():
    frame = RawFrame(
        frame_id=1,
        image_png=b"dummy_png_bytes",
        timestamp=123.456,
        event_metadata={"key": "value"}
    )
    assert frame.frame_id == 1
    assert frame.image_png == b"dummy_png_bytes"
    assert frame.event_metadata["key"] == "value"

def test_raw_event_creation():
    event = RawEvent(
        frame_id=1,
        event="key_press_A",
        window_id="window1"
    )
    assert event.frame_id == 1
    assert event.event == "key_press_A"

# Basic schema validation test (conceptual, real validation would use jsonschema)
# This test primarily ensures the schema constant exists and has a basic structure
def test_slice_ready_json_schema_exists():
    assert isinstance(SLICE_READY_JSON_SCHEMA, dict)
    assert "type" in SLICE_READY_JSON_SCHEMA
    assert SLICE_READY_JSON_SCHEMA["type"] == "object"
    assert "properties" in SLICE_READY_JSON_SCHEMA
    assert "slice_id" in SLICE_READY_JSON_SCHEMA["properties"]

# If jsonschema were used:
# def test_manifest_conforms_to_schema():
#     manifest = SliceManifest(
#         slice_id="S-valid",
#         parent=None,
#         samples_train=[1,2,3],
#         samples_validation=[4,5,6],
#         hyper=SliceManifestHyperparameters(),
#         schema_version=4,
#         cluster_stats=SliceManifestClusterStats(count=6, purity=1.0),
#         emitted_at_frame_id=100,
#         manifest_version=1
#     )
#     manifest_dict = asdict(manifest)
#     try:
#         validate(instance=manifest_dict, schema=SLICE_READY_JSON_SCHEMA)
#     except Exception as e:
#         pytest.fail(f"Manifest validation failed: {e}") 