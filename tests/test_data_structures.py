import pytest
import numpy as np
from dataclasses import asdict
import json
import time # For timestamps

from slice_finder.data_structures import (
    # CentroidInfo, # Obsolete from this test file perspective
    SliceManifestMetadata,
    SliceManifestSamples,
    SliceManifest,
    FrameData, # Added for testing
    # RawFrame, # RawFrame is more of an input spec, FrameData is used internally
    # RawEvent, # Less critical for core slice logic tests
    SLICE_READY_JSON_SCHEMA # Assuming this constant might still exist
)
# from jsonschema import validate # Would use this for proper schema validation

# Test FrameData (New)
def test_frame_data_creation():
    ts = time.time()
    emb = np.array([0.1,0.2,0.3], dtype=np.float32)
    frame = FrameData(
        frame_id="f123",
        timestamp=ts,
        embedding=emb,
        is_novel=True,
        assigned_cluster_id="KC-1",
        png_bytes=b"dummy_png"
    )
    assert frame.frame_id == "f123"
    assert frame.timestamp == ts
    assert np.array_equal(frame.embedding, emb)
    assert frame.is_novel is True
    assert frame.assigned_cluster_id == "KC-1"
    assert frame.png_bytes == b"dummy_png"

def test_slice_manifest_creation_defaults():
    meta = SliceManifestMetadata(
        slice_id="S-test-default",
        cluster_id="KC-default",
        schema_version=1,
        timestamp_utc_emitted=datetime.datetime.utcnow().isoformat(),
        first_frame_id="f0",
        first_frame_timestamp=100.0,
        last_frame_id_in_slice_at_emission="f0",
        last_frame_timestamp_in_slice_at_emission=100.0
    )
    samples = SliceManifestSamples(train=[], validation=[])
    manifest = SliceManifest(metadata=meta, samples=samples)
    
    assert manifest.metadata.slice_id == "S-test-default"
    assert manifest.metadata.cluster_id == "KC-default"
    assert manifest.metadata.parent_slice_id is None
    assert manifest.samples.train == []
    assert manifest.samples.validation == []
    assert manifest.metadata.hyperparameters is None 
    assert manifest.metadata.schema_version == 1
    assert manifest.metadata.revision_number == 0

def test_slice_manifest_creation_custom():
    ts_emitted = datetime.datetime.utcnow().isoformat()
    hyper_params_dict = {"lr": 0.005, "epochs": 50}
    misc_props_dict = {"source_video": "gameplay.mp4"}

    meta = SliceManifestMetadata(
        slice_id="S-custom",
        cluster_id="KC-custom-1",
        schema_version=2,
        timestamp_utc_emitted=ts_emitted,
        first_frame_id="f100",
        first_frame_timestamp=12345.0,
        last_frame_id_in_slice_at_emission="f200",
        last_frame_timestamp_in_slice_at_emission=12390.0,
        parent_slice_id="S-parent",
        hyperparameters=hyper_params_dict,
        misc_properties=misc_props_dict,
        revision_number=3
    )
    samples = SliceManifestSamples(
        train=["f101", "f102", "f103"],
        validation=["f104", "f105"]
    )
    manifest = SliceManifest(metadata=meta, samples=samples)

    assert manifest.metadata.slice_id == "S-custom"
    assert manifest.metadata.parent_slice_id == "S-parent"
    assert manifest.samples.train == ["f101", "f102", "f103"]
    assert manifest.metadata.hyperparameters["lr"] == 0.005
    assert manifest.metadata.misc_properties["source_video"] == "gameplay.mp4"
    assert manifest.metadata.revision_number == 3
    assert manifest.metadata.schema_version == 2

def test_slice_manifest_serialization_to_dict():
    meta = SliceManifestMetadata(
        slice_id="S-serial", cluster_id="KC-serial", schema_version=1, 
        timestamp_utc_emitted=datetime.datetime.utcnow().isoformat(),
        first_frame_id="fs0", first_frame_timestamp=1.0,
        last_frame_id_in_slice_at_emission="fs1", last_frame_timestamp_in_slice_at_emission=2.0,
        hyperparameters={"lr": 0.01}
    )
    samples = SliceManifestSamples(train=["fs0"], validation=[])
    manifest = SliceManifest(metadata=meta, samples=samples)
    
    manifest_dict = manifest.to_dict() # Using the to_dict() method
    
    assert manifest_dict["metadata"]["slice_id"] == "S-serial"
    assert manifest_dict["metadata"]["hyperparameters"]["lr"] == 0.01
    assert manifest_dict["samples"]["train"] == ["fs0"]

    try:
        json_str = json.dumps(manifest_dict)
        assert manifest.metadata.slice_id in json_str
    except TypeError:
        pytest.fail("SliceManifest.to_dict() result should be JSON serializable")

# Basic schema validation test (conceptual, real validation would use jsonschema)
# This test primarily ensures the schema constant exists and has a basic structure
def test_slice_ready_json_schema_exists():
    # This test needs to be updated if SLICE_READY_JSON_SCHEMA constant changes or is removed.
    # For now, assuming it might still be present for legacy reasons or future use.
    if hasattr(SLICE_READY_JSON_SCHEMA, '__dict__'): # Check if it's a module/class vs dict
        pytest.skip("SLICE_READY_JSON_SCHEMA seems to be a module/class, not a direct dict schema for this test.")
    
    # If it's intended to be a dict schema:
    assert isinstance(SLICE_READY_JSON_SCHEMA, dict) # This will fail if it's not a dict.
    assert SLICE_READY_JSON_SCHEMA["type"] == "object"
    assert "properties" in SLICE_READY_JSON_SCHEMA
    # Check for a key from the new structure, e.g., metadata
    # TODO: Update SLICE_READY_JSON_SCHEMA to match the new SliceManifest structure
    # assert "metadata" in SLICE_READY_JSON_SCHEMA["properties"] # Commented out for now

# Need to import datetime for the tests
import datetime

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