import numpy as np
from typing import List, Optional, Dict, Any # Changed from list to List etc for older python compatibility if needed
from dataclasses import dataclass, field, asdict
import datetime # Added for timestamps in metadata

# FrameData definition (based on test usage)
@dataclass
class FrameData:
    frame_id: str
    timestamp: float
    embedding: np.ndarray
    is_novel: bool
    assigned_cluster_id: str
    png_bytes: Optional[bytes] = None # Made optional as per some test setups

# Section 8: Data Structures
@dataclass
class CentroidInfo: # Renamed from Centroid to avoid conflict if a Centroid class also holds vector directly
    id: str          # e.g. "S-12b5" (slice_id) or "C-0" (cluster_id)
    vec: np.ndarray  # (256,) embedding vector - this might be stored in memory-mapped array mostly
    count: int
    last_seen_frame_id: int
    purity: float    # 0…1
    # schema_version: int # This is more for the manifest, but could be tracked per slice
    # creation_frame_id: int # Useful for tracking age
    # samples: deque # Or list of frame_ids belonging to this cluster

    # The document mentions: "All centroids stored in a lightweight SQLite DB plus a memory-mapped NumPy array for vectors."
    # This class is a Python representation. Actual storage would be managed by a different component.

# Section 3.2: Output Manifest Structure (for slice.ready)
@dataclass
class SliceManifestHyperparameters:
    lr: float = 1e-4
    epochs: int = 3
    # Add other relevant hyperparameters as needed

@dataclass
class SliceManifestClusterStats:
    count: int
    purity: float
    centroid_first_10: Optional[List[float]] = None # For debugging, as in example

# New SliceManifestMetadata (based on test_data_structures.py and common needs)
@dataclass
class SliceManifestMetadata:
    slice_id: str
    cluster_id: str # From which KMeans cluster ID this slice originated
    schema_version: int
    timestamp_utc_emitted: str # ISO format string
    first_frame_id: str
    first_frame_timestamp: float
    last_frame_id_in_slice_at_emission: str
    last_frame_timestamp_in_slice_at_emission: float
    parent_slice_id: Optional[str] = None
    hyperparameters: Optional[SliceManifestHyperparameters] = None
    misc_properties: Optional[Dict[str, Any]] = None
    revision_number: int = 0
    # Potentially add 'cluster_stats' here if it's considered pure metadata
    # For now, cluster_stats from original SliceManifest can be moved if it makes sense
    # or kept separate in the final manifest if it's more than just metadata (e.g. large/dynamic)

# New SliceManifestSamples (based on test_data_structures.py)
@dataclass
class SliceManifestSamples:
    train: List[str] = field(default_factory=list) # List of frame_ids
    validation: List[str] = field(default_factory=list) # List of frame_ids
    # Could also include full FrameData objects or just IDs/timestamps

@dataclass
class SliceManifest:
    metadata: SliceManifestMetadata
    samples: SliceManifestSamples
    # cluster_stats could be part of metadata or at this level, depending on final view.
    # Keeping cluster_stats at this level for now, similar to original structure,
    # but it can be moved into metadata if desired.
    cluster_stats: Optional[SliceManifestClusterStats] = None 

    def to_dict(self) -> Dict[str, Any]:
        # Custom to_dict to handle nested dataclasses and potential numpy arrays if any
        # For basic dataclasses, asdict works well. This is more for explicit control.
        return {
            "metadata": asdict(self.metadata),
            "samples": asdict(self.samples),
            "cluster_stats": asdict(self.cluster_stats) if self.cluster_stats else None
        }

    # F-8: Must validate manifest keys against a supplied Schema (JSON Schema or CBOR-based dictionary).
    # A validation method or a separate validator class would use this structure.
    # For now, the structure itself serves as a basic schema.

# Example JSON schema for slice.ready (can be used with jsonschema library)
# This would typically be in a separate schema.json file or defined here for use by a validator.
SLICE_READY_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "slice_id": {"type": "string"},
        "parent": {"type": ["string", "null"]},
        "samples_train": {"type": "array", "items": {"type": "integer"}},
        "samples_validation": {"type": "array", "items": {"type": "integer"}},
        "hyper": {
            "type": "object",
            "properties": {
                "lr": {"type": "number"},
                "epochs": {"type": "integer"}
            },
            "required": ["lr", "epochs"]
        },
        "schema_version": {"type": "integer"},
        "cluster_stats": {
            "type": ["object", "null"],
            "properties": {
                "count": {"type": "integer"},
                "purity": {"type": "number", "minimum": 0, "maximum": 1},
                "centroid_first_10": {"type": ["array", "null"], "items": {"type": "number"}}
            }
        },
        "emitted_at_frame_id": {"type": ["integer", "null"]},
        "manifest_version": {"type": "integer", "minimum": 1}
    },
    "required": ["slice_id", "parent", "samples_train", "samples_validation", "hyper", "schema_version", "manifest_version"]
}

# Section 3.1: Input frame structure (frames.raw)
@dataclass
class RawFrame:
    frame_id: int
    image_png: bytes # Or could be PIL Image, or path to image
    timestamp: float
    # Optional event metadata could be part of this or a separate stream
    event_metadata: Optional[Dict[str, Any]] = None 

# Section 3.1: Input event structure (events.raw)
@dataclass
class RawEvent:
    frame_id: int # Correlates with a frame
    event: str    # e.g., "key_A"
    window_id: Optional[Any] = None # Or str, int depending on source
    # Other event details

if __name__ == '__main__':
    # Example usage of SliceManifest
    # Create example metadata and samples
    example_meta = SliceManifestMetadata(
        slice_id="S-abcd",
        cluster_id="KC-1",
        schema_version=4,
        timestamp_utc_emitted=datetime.datetime.utcnow().isoformat(),
        first_frame_id="f101",
        first_frame_timestamp=1700000000.0,
        last_frame_id_in_slice_at_emission="f305",
        last_frame_timestamp_in_slice_at_emission=1700000100.0,
        hyperparameters=SliceManifestHyperparameters(lr=0.0005, epochs=5)
    )
    example_samples = SliceManifestSamples(
        train=["f101", "f203", "f305"],
        validation=["f401", "f502"]
    )
    example_manifest = SliceManifest(
        metadata=example_meta,
        samples=example_samples,
        cluster_stats=SliceManifestClusterStats(count=5, purity=0.98)
    )
    import json
    print("Example SliceManifest:")
    # Dataclasses can be easily converted to dicts for JSON serialization
    # For a proper json.dump(s), you might need a custom encoder for np.ndarray if it were in here.
    # Or use asdict from dataclasses module.
    from dataclasses import asdict # Ensure asdict is imported
    print(json.dumps(example_manifest.to_dict(), indent=4))

    # Example RawFrame
    dummy_png_bytes = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2\x21\xbc\x33\x00\x00\x00\x00IEND\xaeB`\x82'
    example_frame = RawFrame(
        frame_id=12345,
        image_png=dummy_png_bytes, # Replace with actual PNG bytes
        timestamp=1718122321.08
    )
    print("\nExample RawFrame:")
    print(example_frame)
    print(f"Frame ID: {example_frame.frame_id}, PNG length: {len(example_frame.image_png)}, Timestamp: {example_frame.timestamp}") 