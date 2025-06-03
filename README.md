# Slice-Finder

Slice-Finder is an online, streaming component that watches a fire-hose of visual data (screenshots, video frames, or cropped regions) plus optional event metadata and discovers coherent "slices." A slice is a subset of frames that share near-identical visual structure or behaviour.

For each slice, Slice-Finder emits a machine-readable manifest that downstream modules can use to spawn and train specialised models or rule–based surrogates.

## Project Structure

```
slice-finder/
├── Dockerfile
├── README.md
├── config.yaml
├── requirements.txt
├── helpers/
│   ├── __init__.py
│   ├── capture_pyboy.py
│   ├── capture_win.py
│   └── encoder_service/
│       ├── __init__.py
│       └── app.py
├── models/ (contains ONNX model files, e.g., siglip_base.onnx)
├── output/
│   └── slices/ (default output for slice manifests)
│   └── test_slices/ (output for slice manifests during tests)
├── slice_finder/
│   ├── __init__.py
│   ├── clustering.py
│   ├── data_structures.py
│   ├── main.py
│   ├── novelty_filter.py
│   ├── slice_lifecycle_manager.py
│   ├── utils.py
│   └── vision_encoder.py
└── tests/
    ├── __init__.py
    ├── test_capture_pyboy.py
    ├── test_capture_win.py
    ├── test_clustering.py
    ├── test_data_structures.py
    ├── test_encoder_service.py
    ├── test_novelty_filter.py
    ├── test_slice_lifecycle_manager.py
    ├── test_utils.py
    └── test_vision_encoder.py
```

## Installation

1.  **Clone the repository (if applicable)**

2.  **Create a Python virtual environment:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies:**
    The project uses `onnxruntime-gpu` compiled for CUDA 12.x. You need to add an extra index URL for pip.
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/python/simple/
    ```

4.  **Download ONNX Model:**
    Place your ONNX vision model (e.g., `siglip_base.onnx` as specified in `config.yaml`) into the `models/` directory.
    If you don't have a specific model, you might need to find a pre-trained SigLIP model or use a placeholder for initial tests.

## Usage

Slice-Finder processes frames from a ZMQ stream and can use either an in-process vision encoder or an external one via HTTP.

### 1. Frame Capture Helper Scripts

These scripts capture frames and publish them over a ZMQ PUB socket.

*   **Windows Screen Capture (`capture_win.py`):**
    Captures a specific window by title.
    ```bash
    python helpers/capture_win.py --title "Your Window Title" --outpipe tcp://127.0.0.1:5555 --fps 30
    ```
    Optional arguments:
    *   `--list_windows`: Lists available window titles.
    *   `--force_res WIDTHxHEIGHT`: Resizes frames to a specific resolution (e.g., `800x600`).
    *   `--monitor_num N`: Capture a specific monitor instead of a window.

*   **PyBoy Emulator Capture (`capture_pyboy.py`):**
    Captures frames from a PyBoy emulator instance.
    ```bash
    python helpers/capture_pyboy.py --rom_path "path/to/your/rom.gb" --outpipe tcp://127.0.0.1:5556 --fps 60
    ```
    Optional arguments:
    *   `--resize_to WIDTHxHEIGHT`: Resizes frames (e.g., `160x144`).
    *   `--pyboy_kwargs '{"key": "value"}'`: JSON string for PyBoy initialization options.
    *   `--frame_skip N`: Process every N+1 frame.

### 2. Vision Encoder Service (Optional)

If you prefer to run the vision encoder as a separate service (e.g., on a different GPU):

1.  **Start the encoder service:**
    ```bash
    # Ensure your ONNX model (e.g., siglip_base.onnx) is in the ./models directory
    # or provide the full path via ONNX_MODEL_PATH environment variable.
    # Default model path is read from helpers/encoder_service/app.py (can be configured)
    python helpers/encoder_service/app.py 
    # or using uvicorn directly for more options:
    # uvicorn helpers.encoder_service.app:app --host 0.0.0.0 --port 9000
    ```
    The service will be available at `http://localhost:9000` by default.
    You can configure the model path via the `ONNX_MODEL_PATH` environment variable or by modifying `encoder_service/app.py` settings.

### 3. Running Slice-Finder (`main.py`)

*   **With In-Process ONNX Encoder:**
    ```bash
    python slice_finder/main.py --stream tcp://127.0.0.1:5555 --encoder models/siglip_base.onnx
    ```
    (Replace `tcp://127.0.0.1:5555` with the ZMQ stream from your chosen capture script, and `models/siglip_base.onnx` with your model path.)

*   **With External Encoder Service:**
    ```bash
    python slice_finder/main.py --stream tcp://127.0.0.1:5555 --embed_endpoint http://localhost:9000/embed
    ```

*   **Using a Custom Configuration:**
    ```bash
    python slice_finder/main.py --config path/to/your_custom_config.yaml --stream tcp://127.0.0.1:5555 --encoder models/siglip_base.onnx
    ```
    Slice manifests will be saved to `output/slices/` by default (configurable).

## Running Tests

Ensure you have installed development dependencies, including `pytest` and `httpx` (which are in `requirements.txt`).

From the project root directory:
```bash
pytest
```
This will discover and run all tests in the `tests/` directory.

## Docker

(Instructions for building and running with Docker will be updated once the Dockerfile is finalized.)

### Building the Docker Image

```bash
docker build -t slice-finder .
```

### Running with Docker (GPU required for default ONNX model)

*   **Using in-process encoder:**
    Ensure your ONNX model is accessible to the Docker container, for example by mounting a local models directory.
    ```bash
    # Assuming your model is in ./models on the host
    docker run --gpus all -v ./models:/app/models -v ./output/slices:/app/output/slices -it slice-finder \
           --stream tcp://<host_ip_or_capture_container_name>:5555 \
           --encoder /app/models/siglip_base.onnx
    ```
    Note: For the `--stream` argument when running Slice-Finder in Docker, you'll need to use the appropriate IP address or Docker network alias if the ZMQ publisher (capture script) is running on the host or in another container.

*   **Using an external encoder service:**
    If the encoder service is running (e.g., on the host or another container accessible via network):
    ```bash
    docker run --gpus all -v ./output/slices:/app/output/slices -it slice-finder \
           --stream tcp://<host_ip_or_capture_container_name>:5555 \
           --embed_endpoint http://<host_ip_or_encoder_container_name>:9000/embed
    ```

## Configuration

Key parameters can be configured in `config.yaml` or overridden via command-line arguments when running `slice_finder/main.py`.

Refer to `config.yaml` for default values related to:
*   Novelty thresholds (`tau_new_lsh`, `tau_new_faiss`)
*   Clustering parameters (`merge_threshold`, `purity_threshold`, `min_cluster_size_initial`, `min_cluster_size_mature`)
*   Model paths (`onnx_model_path_default`)
*   Stream addresses
*   Logging intervals

## Future Extensions

*   Audio spectrogram embeddings as an additional modality.
*   Active-learning feedback loop: request "hard" frames from downstream experts.
*   Hot-swap different vision encoders depending on available hardware. 