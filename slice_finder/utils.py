import json
# import jsonschema # Would be imported if formal JSON schema validation is added

# Placeholder for SLICE_READY_JSON_SCHEMA if not in data_structures.py
# from .data_structures import SLICE_READY_JSON_SCHEMA 

def validate_manifest_against_schema(manifest_data: dict, schema: dict) -> bool:
    """
    Validates a manifest dictionary against a given JSON schema.
    Args:
        manifest_data (dict): The manifest data to validate.
        schema (dict): The JSON schema to validate against.
    Returns:
        bool: True if valid, False otherwise.
    """
    try:
        # This is where you would use a library like jsonschema
        # from jsonschema import validate
        # validate(instance=manifest_data, schema=schema)
        # print("Manifest validation successful (jsonschema not strictly enforced in this placeholder).")
        
        # Basic manual check for required keys as a fallback for this example
        # This is NOT a substitute for proper schema validation.
        required_top_level = ["slice_id", "parent", "samples_train", "samples_validation", "hyper", "schema_version", "manifest_version"]
        for key in required_top_level:
            if key not in manifest_data:
                print(f"Validate Manifest: Missing required top-level key: {key}")
                return False
        if not isinstance(manifest_data["hyper"], dict) or not all(k in manifest_data["hyper"] for k in ["lr", "epochs"]):
            print(f"Validate Manifest: Missing required keys in 'hyper': lr, epochs")
            return False
        # Add more checks as needed if not using jsonschema
        return True
    except Exception as e: # Catches jsonschema.ValidationError or others
        print(f"Manifest validation failed: {e}")
        return False

def get_project_root() -> str:
    """Return the absolute path to the project root."""
    from pathlib import Path
    # Assuming this utils.py is in slice_finder/, so root is one level up.
    return str(Path(__file__).parent.parent.resolve())

# Example usage:
if __name__ == '__main__':
    # Example manifest (should match structure in SliceLifecycleManager or data_structures.SliceManifest)
    # For this test, ensure SLICE_READY_JSON_SCHEMA is accessible or define a simple one here.
    # from data_structures import SLICE_READY_JSON_SCHEMA # If schema is in data_structures.py
    # Dummy schema for testing if the import is tricky in standalone run:
    SLICE_READY_JSON_SCHEMA = {
        "type": "object",
        "properties": {"slice_id": {"type": "string"}, "hyper": {"type": "object"}},
        "required": ["slice_id", "hyper"]
    }


    valid_manifest = {
        "slice_id": "S-test", "parent": None, "samples_train": [1], "samples_validation": [2],
        "hyper": {"lr": 0.01, "epochs": 10}, "schema_version": 1, "manifest_version": 1
    }
    invalid_manifest_missing_key = {"parent": None, "hyper": {"lr": 0.01, "epochs": 10}}
    invalid_manifest_bad_hyper = {
        "slice_id": "S-test", "parent": None, "samples_train": [1], "samples_validation": [2],
        "hyper": {"lr": 0.01}, "schema_version": 1, "manifest_version": 1 # Missing epochs
    }

    print(f"Validating manifest (basic check): {validate_manifest_against_schema(valid_manifest, SLICE_READY_JSON_SCHEMA)}") # Expected True
    print(f"Validating invalid manifest (missing key - basic check): {validate_manifest_against_schema(invalid_manifest_missing_key, SLICE_READY_JSON_SCHEMA)}") # Expected False
    print(f"Validating invalid manifest (bad hyper - basic check): {validate_manifest_against_schema(invalid_manifest_bad_hyper, SLICE_READY_JSON_SCHEMA)}") # Expected False

    print(f"Project root: {get_project_root()}") 