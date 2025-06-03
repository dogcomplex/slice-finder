import os
import urllib.request

# Configuration
MODEL_DIR = "models" # Relative to where the script is run, assumes it's in project root.
# If you place this script inside slice_finder/, change MODEL_DIR to "."

# Using Xenova's ONNX conversion of the google model as it directly provides the ONNX file.
MODEL_URL = "https://huggingface.co/Xenova/siglip-base-patch16-384/resolve/main/onnx/model.onnx"
MODEL_NAME = "siglip_base.onnx"

# Using the preprocessor_config.json from Xenova, should be compatible.
PREPROCESS_URL = "https://huggingface.co/Xenova/siglip-base-patch16-384/resolve/main/preprocessor_config.json"
PREPROCESS_NAME = "siglip_preprocess.json"

def download_file(url, dest_path):
    """Downloads a file from a URL to a destination path."""
    try:
        print(f"Downloading {url} to {dest_path}...")
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        # It's good to provide user-agent, some servers might block default python agent
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        
        with urllib.request.urlopen(request) as response, open(dest_path, 'wb') as out_file:
            data = response.read() # Read entire content
            out_file.write(data)
        print(f"Successfully downloaded {os.path.basename(dest_path)}.")
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(dest_path): # Clean up partial download
            os.remove(dest_path)
        raise

if __name__ == "__main__":
    print("--- Starting Model Download (using Xenova ONNX version) ---")
    
    model_dest_path = os.path.join(MODEL_DIR, MODEL_NAME)
    preprocess_dest_path = os.path.join(MODEL_DIR, PREPROCESS_NAME)

    # Create model directory if it doesn't exist
    # This is also handled in download_file, but good to have it explicitly for the directory itself
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"Created directory: {MODEL_DIR}")

    # Download the ONNX model
    if not os.path.exists(model_dest_path):
        download_file(MODEL_URL, model_dest_path)
    else:
        print(f"Model {MODEL_NAME} already exists at {model_dest_path}. Skipping download.")

    # Download the preprocessing JSON
    if not os.path.exists(preprocess_dest_path):
        download_file(PREPROCESS_URL, preprocess_dest_path)
    else:
        print(f"Preprocessing file {PREPROCESS_NAME} already exists at {preprocess_dest_path}. Skipping download.")

    print("--- Model Download Complete ---")
    print(f"Please ensure the following files are in the '{MODEL_DIR}' directory:")
    print(f"1. {MODEL_NAME} (from Xenova/siglip-base-patch16-384)")
    print(f"2. {PREPROCESS_NAME} (preprocessor_config.json from Xenova/siglip-base-patch16-384)")
    print("\nTo test the VisionEncoder directly (after activating your venv and installing dependencies):")
    print("Run: python slice_finder/vision_encoder.py") 