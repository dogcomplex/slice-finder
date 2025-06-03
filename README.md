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

## Understanding Slice-Finder's Internals & Tuning

Slice-Finder processes visual data to identify and manifest "slices" – coherent, recurring visual scenes. Here's a breakdown of its operation and how to tune its behavior via `config.yaml`.

### Processing Pipeline

1.  **Frame Capture (`helpers/capture_pyboy.py` or other sources):**
    *   Sends raw game frames (images) to the main processing loop.

2.  **Embedding (`slice_finder/main.py` with `VisionEncoder`):**
    *   Each frame image is converted by a vision model (e.g., SigLIP ONNX) into an "embedding" – a numerical vector representing its visual content. Similar-looking frames will have mathematically close embeddings.

3.  **Novelty Filtering & Clustering Loop (`slice_finder/main.py`):**
    *   For each new frame's embedding:
        *   **A) Novelty Check (`NoveltyFilter`):**
            *   **Goal:** Determine if the current frame is visually new or similar to already known scenes.
            *   **Mechanism:**
                1.  The frame's embedding is converted into a MinHash signature (a compact, probabilistic summary).
                2.  MinHashLSH (Locality Sensitive Hashing) is used as a fast first-pass filter to find *candidate* known scene types (represented by `KC-` cluster centroids) whose MinHashes are somewhat similar to the current frame's MinHash. This similarity is governed by `novelty_filter_lsh_candidate_similarity_threshold`.
                3.  A more precise Jaccard distance (1 minus Jaccard similarity) is calculated between the frame's MinHash and the MinHashes of these LSH candidates.
                4.  The frame is **NOVEL** if this minimum Jaccard distance is greater than `novelty_threshold`. Otherwise, it's **NOT NOVEL**.
        *   **B) Clustering (`Clustering` module with `MiniBatchKMeans`):**
            *   **Goal:** Group frame embeddings into a fixed number (`kmeans_n_clusters`) of clusters, each representing a distinct visual pattern.
            *   **Mechanism:** The raw embedding (not the MinHash) is assigned to the closest `MiniBatchKMeans` cluster (identified by a `KC-` ID like `KC-0`, `KC-49`) based on Euclidean distance. The centroid of this winning `KC-` cluster is then updated.
            *   If a `KC-` centroid shifts significantly, the `NoveltyFilter` is informed so it can update its representation of that scene type.

4.  **Slice Lifecycle Management (`SliceLifecycleManager` - SLM):**
    *   **Goal:** Identify when a `KC-` cluster has seen enough examples to be considered a stable, meaningful "slice" and then emit a manifest for it.
    *   **Mechanism:** Tracks how many frames are assigned to each `KC-` cluster. When this count reaches `min_slice_size`, a manifest for a new Slice (with an `S-` ID like `S-0`) is generated. This `S-` ID corresponds to the matured `KC-` cluster.

5.  **Visualization (`helpers/visualize_feed.py`):**
    *   Displays frames overlaid with debug information: novelty status, closest LSH match, assigned KMeans cluster, and slice candidate details.

### Key Terms & IDs

*   **`KC-x` (e.g., `KC-0`, `KC-49`):**
    *   A "KMeans Cluster ID." Represents one of the `k` clusters maintained by the `MiniBatchKMeans` algorithm. Each `KC-` attempts to group visually similar raw embeddings.
*   **`S-x` (e.g., `S-0`, `S-48`):**
    *   A "Slice ID." Generated by the `SliceLifecycleManager` when a `KC-` cluster has accumulated `min_slice_size` samples and is considered "mature." This is the ID that appears in emitted slice manifests.
*   **Relationship `KC-x` to `S-x`:** An `S-x` slice is a "graduated" `KC-y` cluster.
*   **`NearestLSH` / `NearestCluster` (in visualizer/logs):**
    *   The `KC-` ID that the `NoveltyFilter` found to be most similar to the current frame (via MinHash Jaccard comparison) from the candidates provided by LSH. `None` if the frame is novel or LSH found no candidates.
*   **`Dist` (Novelty Distance):**
    *   The MinHash Jaccard distance (1 - similarity) between the current frame's MinHash and the MinHash of the `NearestLSH`/`NearestCluster`. A lower distance means higher similarity.
*   **`Novel=True/False`:**
    *   The final decision from `NoveltyFilter`. `True` if `Dist > novelty_threshold` (from `config.yaml`).

### Tuning Key `config.yaml` Parameters

Effective tuning requires balancing how LSH finds candidates and how the final novelty decision is made.

1.  **`novelty_filter_lsh_candidate_similarity_threshold`** (e.g., `0.2`):
    *   **What it is:** A MinHash Jaccard *similarity* threshold (0.0 to 1.0).
    *   **Purpose:** Controls the strictness of the LSH first-pass filter. LSH will only return known `KC-` clusters whose MinHashes have at least this similarity to the current frame's MinHash.
    *   **Tuning:**
        *   **Start LOW (e.g., 0.1 - 0.25).** The goal is to ensure LSH usually returns *some* candidates, especially for frames that are not truly unique. Check logs for `LSH query for candidates returned: [...]`. If this list is often empty after initial clusters form, this threshold is likely too high, and LSH is being too restrictive.
        *   If too many (e.g., dozens of) candidates are always returned, making the Jaccard stage slow, you *could* cautiously increase this. But it's usually better to ensure LSH finds potential matches and let `novelty_threshold` do the finer filtering.

2.  **`novelty_threshold`** (e.g., `0.35`):
    *   **What it is:** The final MinHash Jaccard *distance* threshold (0.0 to 1.0) for declaring novelty (this is your main τ\_new).
    *   **Purpose:** After LSH provides candidates, this threshold is used. If the smallest distance found to any candidate is `> novelty_threshold`, the frame is `Novel=True`.
    *   **Tuning (once LSH is returning candidates reliably):**
        *   **To make the system *less sensitive* to novelty (more things NON-NOVEL):** *Increase* this value (e.g., from `0.35` to `0.4` or `0.45`). This means items can be more dissimilar (higher distance) and still be considered known. Useful if stable scenes are still sometimes marked `Novel=True`.
        *   **To make the system *more sensitive* to novelty (more things NOVEL):** *Decrease* this value (e.g., from `0.35` to `0.3` or `0.25`). This means items must be very similar (low distance) to be considered known.

3.  **`novelty_filter_num_perm`** (e.g., `128`):
    *   Number of permutations for MinHash. `128` is a common default. Higher values (e.g., `256`) provide more accurate Jaccard estimates but are computationally more expensive. Lower values are faster but less accurate. Generally, `128` is a good balance to start.

4.  **`kmeans_n_clusters`** (e.g., `50`):
    *   The number of distinct visual categories (`KC-` IDs) that `MiniBatchKMeans` will try to maintain.
    *   If you see very different scenes being grouped into the same `KC-` ID, you might need to increase this. If many `KC-` IDs seem to represent extremely similar (almost identical) scenes, you might have too many, or `novelty_threshold` might be too sensitive (creating too many "novel" points that then seed new, very similar KMeans clusters).

5.  **`min_slice_size`** (e.g., `10` for testing, `2000` for "prod"):
    *   How many frames must be assigned to a `KC-` cluster before its corresponding `S-` slice manifest is emitted. Keep low for quick testing of the manifest pipeline.

**General Tuning Workflow:**
1. Set `novelty_filter_lsh_candidate_similarity_threshold` low enough that LSH consistently returns candidates for non-unique scenes.
2. Adjust `novelty_threshold` to achieve the desired sensitivity for novelty decisions based on observed distances.
3. Observe the `KC-` cluster assignments. If they are not granular enough or too fragmented, consider adjusting `kmeans_n_clusters`.

This iterative process, guided by logs and the `visualize_feed.py` output, will help you zero in on effective parameters for your specific data stream. 