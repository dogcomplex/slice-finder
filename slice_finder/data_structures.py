import numpy as np
from typing import List, Optional, Dict, Any # Changed from list to List etc for older python compatibility if needed
from dataclasses import dataclass, field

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

@dataclass
class SliceManifest:
    slice_id: str # e.g., "S-12b5"
    parent: Optional[str] = None
    samples_train: List[int] = field(default_factory=list)
    samples_validation: List[int] = field(default_factory=list)
    hyper: SliceManifestHyperparameters = field(default_factory=SliceManifestHyperparameters)
    schema_version: int = 4 # Default from document
    cluster_stats: Optional[SliceManifestClusterStats] = None
    emitted_at_frame_id: Optional[int] = None
    manifest_version: int = 1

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
    example_manifest = SliceManifest(
        slice_id="S-abcd",
        parent=None,
        samples_train=[101, 203, 305],
        samples_validation=[401, 502],
        hyper=SliceManifestHyperparameters(lr=0.0005, epochs=5),
        schema_version=4,
        cluster_stats=SliceManifestClusterStats(count=5, purity=0.98),
        emitted_at_frame_id=1000,
        manifest_version=1
    )
    import json
    print("Example SliceManifest:")
    # Dataclasses can be easily converted to dicts for JSON serialization
    # For a proper json.dump(s), you might need a custom encoder for np.ndarray if it were in here.
    # Or use asdict from dataclasses module.
    from dataclasses import asdict
    print(json.dumps(asdict(example_manifest), indent=4))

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