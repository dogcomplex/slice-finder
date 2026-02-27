# Slice-Finder

Slice-Finder is an online, streaming component that watches a fire-hose of visual data (screenshots, video frames, or cropped regions) and discovers coherent "slices." A slice is a subset of frames that share near-identical visual structure or behaviour. For each slice, Slice-Finder emits a machine-readable manifest that downstream modules can use.

## Key Features

*   **Real-time Visual Processing**: Ingests a stream of images.
*   **Image Embeddings**: Generates numerical representations (embeddings) of frames using ONNX (SigLIP by default).
*   **Novelty Detection**: Identifies visually new or significantly changed frames using MinHashLSH.
*   **Clustering**: Groups similar novel frames into clusters using MiniBatchKMeans.
*   **Slice Manifest Generation**: Emits JSON manifests for stable visual clusters (slices).
*   **Checkpointing**: Periodically saves application state to resume after interruptions.
*   **Configurable Pipeline**: Behavior is controlled via `config.yaml`.
*   **Helper Utilities**: Includes scripts for frame capture (PyBoy, Windows screen capture) and a debug visualizer.

## Project Structure

```
slice-finder/
├── Dockerfile
├── README.md
├── config.yaml
├── requirements.txt
├── setup_windows.bat  # (To be added)
├── helpers/
│   ├── __init__.py
│   ├── capture_pyboy.py
│   ├── capture_win.py
│   ├── download_model.py
│   └── encoder_service/
│       └── ...
├── models/ 
│   └── siglip_base.onnx (downloaded by helper script)
│   └── siglip_preprocess.json (downloaded by helper script)
├── output/
│   ├── slices/ (default output for slice manifests)
│   ├── tuning_summaries/ (output for performance/tuning logs)
│   └── test_slices/ (output for slice manifests during tests)
├── slice_finder/
│   └── ... (core application modules)
└── tests/
    └── ... (pytest tests)
```

## Installation

These instructions are for a local setup on Windows (without WSL).

### Prerequisites
*   **Python**: Python 3.9 or newer recommended. [Download Python](https://www.python.org/downloads/). Ensure Python and Pip are added to your PATH.
*   **Git**: For cloning the repository. [Download Git](https://git-scm.com/downloads/).
*   **CUDA (for GPU support)**: If you intend to use GPU acceleration for the ONNX model (recommended for performance), ensure you have a compatible NVIDIA GPU, CUDA Toolkit, and cuDNN installed. The default `onnxruntime-gpu` in `requirements.txt` is built for CUDA 12.x.

### Setup Steps

1.  **Clone the Repository:**
    Open Command Prompt (CMD) or PowerShell and navigate to where you want to store the project.
    ```bash
    git clone <repository_url>
    cd slice-finder
    ```
    (Replace `<repository_url>` with the actual URL of this repository.)

2.  **Create and Activate a Python Virtual Environment:**
    This keeps project dependencies isolated.
    ```bash
    python -m venv .venv
    ```
    To activate the virtual environment in your current CMD session:
    ```bash
    .venv\Scripts\activate.bat
    ```
    Your command prompt should now be prefixed with `(.venv)`. You'll need to activate it each time you open a new terminal for this project.

3.  **Install Dependencies:**
    Ensure your virtual environment is active.
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/python/simple/
    ```
    This installs all necessary Python packages, including `onnxruntime-gpu` with CUDA 12.x support. If you don't have a compatible GPU or CUDA setup, you might consider changing `onnxruntime-gpu` to `onnxruntime` in `requirements.txt` for CPU-only operation (this will be significantly slower).

4.  **Download the Default ONNX Model:**
    The project uses a SigLIP model by default. A helper script is provided to download it.
    ```bash
    python helpers/download_model.py
    ```
    This will download `siglip_base.onnx` and `siglip_preprocess.json` into the `models/` directory.

Alternatively, you can use the `setup_windows.bat` script (see next section) to automate steps 2-4.

## Automated Setup (Windows Batch Script)

A `setup_windows.bat` script is provided to automate the creation of the virtual environment, installation of dependencies, and model download.

1.  Ensure you have cloned the repository and are in the `slice-finder` root directory.
2.  Run the script:
    ```bash
    setup_windows.bat
    ```
3.  After the script completes, you will still need to manually activate the virtual environment in your terminal session to run the application:
    ```bash
    .\.venv\Scripts\activate
    ```

## Quick Start: Running Slice-Finder (Example with PyBoy)

This example demonstrates a typical workflow using the PyBoy helper to capture frames from a Game Boy ROM (e.g., Pokemon Red).

**Prerequisites for this example:**
*   Ensure you have completed the Installation steps.
*   You will need a Game Boy ROM file (e.g., `PokemonRed.gb`). Place it in the project's root directory or provide the correct path. **Note: ROM files are not provided with this project and must be acquired legally.**

**Open three separate Command Prompt (CMD) terminals, each activated with the virtual environment (`.\.venv\Scripts\activate.bat`).**

**Terminal 1: Start the Frame Capture (PyBoy)**
```bash
python helpers/capture_pyboy.py --rom_path PokemonRed.gb
```
*   This script will start the PyBoy emulator (headless by default) and begin publishing captured frames to a ZMQ address (default: `tcp://127.0.0.1:15556`, configurable in `config.yaml`).
*   You should see log messages indicating it's running.

**Terminal 2: Start Slice-Finder Main Application**
```bash
python slice_finder/main.py
```
*   This starts the core Slice-Finder application. It will:
    *   Load configuration from `config.yaml` by default.
    *   Connect to the ZMQ stream from the capture script.
    *   Process frames: generate embeddings, perform novelty detection and clustering.
    *   Save slice manifests to `output/slices/` (by default).
    *   Publish debug information to another ZMQ address (default: `tcp://127.0.0.1:15558`).
*   You will see extensive logging about frame processing, novelty checks, clustering, and potentially slice manifest emissions.

**Terminal 3: Start the Debug Visualizer**
```bash
python helpers/visualize_feed.py
```
*   This script subscribes to the debug ZMQ stream from `slice_finder/main.py` (default URL is `tcp://127.0.0.1:15558`, matching `config.yaml`).
*   It will display a window showing the captured frames overlaid with debug information:
    *   Novelty status (Novel/Not Novel)
    *   Closest LSH match (if any) and its distance
    *   Assigned KMeans cluster ID
    *   Current slice candidate ID and its sample count
    *   Indication if a manifest was emitted for the current frame.

This setup allows you to observe Slice-Finder processing a live visual stream.

## Advanced Usage & Configuration

*   **Configuration (`config.yaml`):** Most aspects of Slice-Finder's behavior are controlled by `config.yaml`. This includes model paths, ZMQ addresses, novelty thresholds, clustering parameters, checkpointing settings, and logging levels. Refer to the comments within the file and the "Understanding Slice-Finder's Internals & Tuning" section for details.
*   **Alternative Frame Sources:**
    *   `helpers/capture_win.py`: Captures a specific window on your Windows desktop.
    *   You can create your own ZMQ publisher to feed frames from any source.
*   **External Vision Encoder Service:** For offloading embedding generation (e.g., to a different machine or GPU), you can run `helpers/encoder_service/app.py` and configure `slice_finder/main.py` to use it via the `embed_endpoint` setting in `config.yaml`.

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
*   Novelty thresholds (e.g., `novelty_threshold`, `novelty_filter_lsh_candidate_similarity_threshold`)
*   Clustering parameters (e.g., `kmeans_n_clusters`, `kmeans_centroid_update_threshold`)
*   Slice Lifecycle parameters (e.g., `min_slice_size`)
*   Model paths (`encoder_path`)
*   Stream addresses (`stream_address`, `debug_viz_pub_url`)
*   Logging and Checkpointing (`logging_level`, `checkpoint_interval`, `checkpoint_path`)

## Checkpointing and Recovery

Slice-Finder supports checkpointing to save its state periodically and recover from interruptions. This allows the application to resume processing without starting from scratch.

### How Checkpointing Works

*   **Configuration (`config.yaml`)**:
    *   `checkpoint_interval`: (Integer, seconds) Specifies how often the application state should be saved. For example, if set to `60`, a checkpoint will be saved approximately every 60 seconds of processing time. If set to `0` or less, checkpointing is disabled.
    *   `checkpoint_path`: (String) Defines the file path where the checkpoint will be saved (e.g., `"checkpoints/slice_finder_state.pkl"`). The directory will be created if it doesn't exist.

*   **Loading Checkpoints (`slice_finder/main.py`)**:
    *   When `main_loop` in `slice_finder/main.py` starts, it automatically calls the `load_checkpoint` function.
    *   This function checks if a checkpoint file exists at the `checkpoint_path`.
    *   If a valid checkpoint is found (matching the current `CHECKPOINT_VERSION` in `main.py`), it re-initializes the core modules (`VisionEncoder`, `NoveltyFilter`, `Clustering`, `SliceLifecycleManager`) and then loads their saved states. It also restores the overall `processed_frame_count`.
    *   Log messages will indicate if a checkpoint is being loaded and from what frame count it's resuming (e.g., `INFO - __main__ - main - Checkpoint successfully loaded from ... Resuming from frame X.`).
    *   If no checkpoint is found, or if it's invalid (e.g., version mismatch, unpickling error), the application starts fresh.

*   **Saving Checkpoints (`slice_finder/main.py`)**:
    *   During the `main_loop`, after processing each frame, the system checks if `checkpoint_interval` seconds have passed since the last checkpoint was saved.
    *   If the interval has elapsed and valid module instances exist, the `save_checkpoint` function is called.
    *   This function gathers the current state from `NoveltyFilter`, `Clustering`, `SliceLifecycleManager`, and the current `processed_frame_count`.
    *   This collected state is then [pickled](https://docs.python.org/3/library/pickle.html) and saved to the `checkpoint_path`.
    *   Log messages will indicate when a checkpoint is being saved (e.g., `INFO - __main__ - main - Checkpoint successfully saved to ...`).

*   **State Saved**:
    The checkpoint includes the state of:
    *   `NoveltyFilter`: Parameters, random projections, known cluster MinHashes, expanded centroids, and the LSH index state.
    *   `Clustering`: Parameters, KMeans model state (centroids, etc.), and the internal buffer of embeddings.
    *   `SliceLifecycleManager`: Active slice candidates, emitted manifest log, and internal counters.
    *   `Application State`: The overall `processed_frame_count` and a `checkpoint_version` number.

### Manual Testing of Checkpointing

1.  **Configure Checkpointing**:
    *   Open `config.yaml`.
    *   Set `checkpoint_interval` to a short duration for testing (e.g., `10` or `20` seconds).
    *   Ensure `checkpoint_path` (e.g., `"checkpoints/slice_finder_state.pkl"`) points to a writable location. Create the parent directory (e.g., `checkpoints/`) if it doesn't exist.

2.  **Initial Run**:
    *   Start your frame source (e.g., `python helpers/capture_pyboy.py ...`).
    *   Run `python slice_finder/main.py`.
    *   Let it run for a period longer than your `checkpoint_interval`.
    *   Observe log output for messages indicating a checkpoint has been saved.

3.  **Stop and Observe File**:
    *   Stop `slice_finder/main.py` (Ctrl+C).
    *   Verify that the checkpoint file (e.g., `checkpoints/slice_finder_state.pkl`) has been created.

4.  **Restart and Verify Loading**:
    *   If you stopped the frame source, restart it.
    *   Run `python slice_finder/main.py` again *without deleting the checkpoint file*.
    *   Observe the initial log messages. You should see logs indicating that the checkpoint is being loaded and that the application is resuming from a specific frame count.

5.  **Verify Continued Operation**:
    *   The application should continue processing frames from where it left off.
    *   New checkpoints should continue to be saved at the configured interval.

### Automated Testing of Checkpointing (Pytest)

The checkpointing `get_state()` and `load_state()` logic for individual modules is covered by automated tests:

*   `tests/test_novelty_filter.py::test_novelty_filter_checkpointing`
*   `tests/test_clustering.py::test_clustering_checkpointing`
*   `tests/test_slice_lifecycle_manager.py::test_slm_checkpointing`

These tests typically:
1.  Initialize a module instance and populate it with data.
2.  Retrieve its state using `get_state()`.
3.  Create a new instance of the module.
4.  Load the saved state into the new instance using `load_state()`.
5.  Assert that the new instance's internal parameters, data structures, and behavior are consistent with the original state.

These tests ensure the core components can be correctly serialized and deserialized.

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