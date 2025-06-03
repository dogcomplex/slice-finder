Module #1 – Slice-Finder
A self-contained requirements & design document (v1.0)

1 | Objective
Slice-Finder is an online, streaming component that watches a fire-hose of visual data (screenshots, video frames, or cropped regions) plus optional event metadata and discovers coherent “slices.” A slice is a subset of frames that share near-identical visual structure or behaviour (e.g., a game HUD, a specific dialog box, a map region).
For each slice, Slice-Finder emits a machine-readable manifest that downstream modules can use to spawn and train specialised models or rule–based surrogates.

Target audience: A developer building an autonomous system that must — without human labels — segment raw visual streams into learnable chunks.

2 | Key Concepts
Term	Meaning
Frame	One RGB image (e.g., 800 × 600) captured at time t.
Embedding	A fixed-length feature vector representing a frame.
Cluster	A set of embeddings deemed visually similar.
Slice	A stable cluster that is large enough and internally pure enough to warrant its own specialist model.
Manifest	JSON message describing: slice ID, parent slice (if any), list of example frame IDs, and recommended training hyper-parameters.

3 | Interfaces
3.1 Inputs
Channel	Type	Example Payload
frames.raw (required)	Binary or JSON	{ frame_id: 87432, image_png: <bytes>, timestamp: 1718122321.08 }
events.raw (optional)	JSON	{ frame_id: 87432, event: "key_A", window_id: 123 }

3.2 Outputs
Channel	Type	Example Payload
slice.ready	JSON	{ "slice_id":"S-12b5", "parent":null, "samples":[121,501,…], "hyper":{ "lr":1e-4, "epochs":3 }, "schema_version":4 }
slice.log	JSON	Stats & a base-64 mosaic for debugging.

4 | Functional Requirements
ID	Requirement
F-1	Must ingest frames in real-time (≥ 30 fps) and produce slice membership decisions within 200 ms.
F-2	Must operate incrementally; restarting the process must not require re-clustering historical data.
F-3	Create a new slice whenever the incoming frame’s novelty score exceeds configurable threshold τ_new.
F-4	Merge two existing slices if their centroid similarity exceeds threshold τ_merge over N_merge consecutive frames.
F-5	Emit a slice.ready manifest once a slice reaches a minimum size M_min (default 2 000 frames) and internal purity ≥ P_min (default 95 %).
F-6	Provide balanced train/validation split (60 / 40 ) in the manifest’s samples list.
F-7	Re-emit a manifest (“revision”) if the slice’s membership changes by more than δ % after merge/split.
F-8	Must validate manifest keys against a supplied Schema (JSON Schema or CBOR-based dictionary).
F-9	Must tolerate corrupt or dropped frames and continue clustering.

5 | Non-Functional Requirements
Category	Target
Latency	≤ 200 ms from frame arrival to slice decision.
Throughput	≥ 60 fps at 800 × 600 on commodity desktop CPU + GPU.
Memory	≤ 4 GiB RAM for embeddings & centroids (configurable).
Scalability	Support up to 10 000 active slices.
Portability	Linux & Windows; pure Python or Rust implementation preferred.
Determinism	Identical inputs with identical seeds ⇒ identical slice IDs.
Security	Ignore frames > 8 K × 8 K; cap centroids; NaN/Inf guards.

6 | Algorithmic Design
pgsql
Copy
Edit
frame RGB
   │
   ├─► 1.  Vision Encoder  → 256-D embedding
   │
   ├─► 2.  Novelty Filter (LSH or IVFPQ)
   │        • If distance > τ_new → TEMP bucket
   │        • Else → nearest cluster C
   │
   ├─► 3.  Online Mini-Batch k-means / HDBSCAN
   │        • Update centroid of C
   │        • Maintain cluster counts & purity
   │
   └─► 4.  Slice Lifecycle Manager
            • New cluster > M_min & purity > P_min → emit slice.ready
            • Cluster idle > T_idle → mark for merge/prune
            • Similarity(C_i, C_j) > τ_merge → merge
7 | Implementation Options
Component	Option A (Fast MVP)	Option B (Higher Quality)
Vision encoder	ONNX SigLIP-Base (GPU 8-bit)	MobileViT / EfficientNet pre-quantised on CPU
Novelty filter	datasketch LSH (Python)	faiss.IndexIVFPQ (GPU)
Clustering	sklearn.MiniBatchKMeans (Python)	hdbscan incremental + centroid cache
Data bus	Python asyncio.Queue	Redis Streams or NATS
Language	Pure Python 3.11	Rust + tokio, Python bindings for NumPy

8 | Data Structures
python
Copy
Edit
class Centroid:
    id: str          # e.g. "S-12b5"
    vec: np.ndarray  # (256,)
    count: int
    last_seen: int   # frame_id
    purity: float    # 0…1
    schema_version: int
All centroids stored in a lightweight SQLite DB plus a memory-mapped NumPy array for vectors.

9 | Testing Matrix
Test	Procedure	Pass Criterion
Unit	Feed synthetic dataset with 3 ground-truth clusters.	Adjusted Rand Index ≥ 0.95.
Stress	Replay 1 h video at 60 fps; restart midway.	No duplicate slice IDs; latency ≤200 ms.
Drift	Insert visually new region (e.g., color-shift).	New slice created; old purity unchanged.
Merge	Feed two almost-identical clusters.	Automatically merge; manifest revised.

10 | Deployment & Ops
Docker container with GPU base image.

Command-line flags for thresholds, buffer sizes, encoder path.

Prometheus endpoint /metrics (latency, fps, slice-count).

Log mosaics saved to logs/slice_finder/ every 1 000 frames.

Checkpoint centroids & slice registry to disk every 10 s for crash recovery.

11 | Deliverables
slice_finder/ source directory (Python or Rust).

Dockerfile ready for docker build ..

config.yaml with default thresholds.

Unit-test suite (pytest or cargo test).

README covering installation, CLI examples:

bash
Copy
Edit
# build & run (GPU required for Option A embedding)
docker build -t slice-finder .
docker run --gpus all -v /frames:/input -it slice-finder \
       --stream /input --encoder siglip_base.onnx
Sample logs: slice.log and one slice.ready manifest.

12 | Future Extensions
Audio spectrogram embeddings as an additional modality.

Active-learning feedback loop: request “hard” frames from downstream experts.

Hot-swap different vision encoders depending on available hardware.

End of Document





You said:
To answer in Addendum:
- would it be best to host the vision encoder locally in script, or via a localhost port from another application geared to this (LM Studio / Ollama, on an OpenAI api).  Keep in mind we probably need to train the same model?
- what's the best way to extract frames from an arbitrary windows application for this program?  Can we include it as a helper script?  Add option to force extracted frames to a particular scale (in case the window resizes).
- alternatively, or additionally, we might want a one-off script to just extract frames from the pokemon pyboy emulator.  Some of this might constitute a separate expert


ChatGPT said:
Addendum — practical set-ups & helper utilities
A. Hosting the vision-encoder
Option	How it works	Pros	Cons	When to prefer
A-1 In-process ONNX (default in requirements)	Load siglip_base.onnx (or your own fine-tuned checkpoint) with onnxruntime-gpu inside the Slice-Finder process.	• Zero IPC latency (≈1 µs)
• GPU memory rented once
• Training & inference share weights easily (just reload after fine-tune).	• Slice-Finder restarts when you hot-swap encoder
• Embedding work competes with clustering on same Python GIL (if using pure-Python).	Single 5090 workstation; you control model fine-tune cycle.
A-2 Local HTTP micro-service (LM Studio / Ollama / custom FastAPI)	Encoder runs in a sibling process and exposes POST /embed. Slice-Finder sends JPEG/PNG; gets 256-D vector.	• Hot-swap encoder weights without stopping Slice-Finder
• Can run on second GPU (e.g., your 3090 eGPU)
• Language-agnostic client.	• 0.1-0.3 ms overhead per call
• Must keep request queue full to hit GPU throughput target
• You still need training interface (fine-tune cycle).	Multi-GPU boxes OR you want to reuse the same encoder for unrelated apps on the PC.
A-3 OpenAI / cloud endpoint	Call OpenAI’s embeddings or a hosted Clip-as-a-Service.	• Zero local setup
• Scales elastically	• Privacy/latency; cost; no weight fine-tune.	Only quick prototyping or non-private data.

Recommendation:
Begin with A-1 (in-process ONNX) for tight latency and local fine-tuning.
If the 5090’s VRAM fills or you wish to dedicate the eGPU to embeddings, refactor to A-2 (simple FastAPI server) and point Slice-Finder’s --embed_endpoint http://localhost:9000/embed.

B. Frame-capture helpers (Windows)
B-1 Generic desktop capture
Library: mss + Pillow (pure Python) or DXGI Desktop Duplication API via pywin32.

Steps:

Window detection: enum top-level windows, filter by title/EXE via pywin32 or psutil.

Bounding-box tracking: call GetClientRect every 200 ms to handle window moves.

Capture: mss.grab(rect) at target FPS → PNG bytes.

Scaling (optional): Pillow.Image.resize((target_w,target_h), Image.BICUBIC) if --force_res 800x600.

Provide a small CLI util:

bash
Copy
Edit
python capture_win.py --title "VBA-M" --fps 60 --outpipe tcp://127.0.0.1:5555 --force_res 800x600
B-2 GPU-friendly capture (optional)
Use OBS WebSocket or NVIDIA ShadowPlay SDK to get direct GPU frames with near-zero overhead; pipe to Slice-Finder via shared memory.

C. One-off Pokémon-specific capture (PyBoy)
PyBoy already exposes numpy frames:

python
Copy
Edit
from pyboy import PyBoy
pyboy = PyBoy("PokemonRed.gb", window_type="headless")
while not pyboy.tick():
    frame = pyboy.botsupport_manager().screen().screen_ndarray()  # (144,160,3)
    sender.send_pyobj({"frame_id": i, "rgb": frame})
Packaging suggestion:

bash
Copy
Edit
/helpers
   capture_win.py     # generic screen capture
   capture_pyboy.py   # ROM-specific helper
   encoder_service/   # FastAPI embedding micro-service (optional)
Each helper can be treated as an autonomous utility expert later: once Slice-Finder proves stable you can auto-wrap the grabbers in LoRA or surrogate form, so the system can swap capture back-ends without code edits.

Quick start recipe (all local)
bash
Copy
Edit
# run frame grabber (generic window)
python helpers/capture_win.py --title "PyBoy" --fps 60 \
       --force_res 800x600 --outpipe zmq://127.0.0.1:5555

# run Slice-Finder with in-process ONNX
python slice_finder/main.py --stream zmq://127.0.0.1:5555 \
       --encoder models/siglip_base.onnx
Later, to split workloads:

bash
Copy
Edit
# start GPU-2 embedding server
python encoder_service/app.py --model siglip_tuned.onnx --port 9000

# Slice-Finder now uses HTTP endpoint, not local ONNX
python slice_finder/main.py --stream zmq://127.0.0.1:5555 \
       --embed_endpoint http://localhost:9000/embed
This keeps the requirements self-contained, with clear upgrade paths whether you capture an arbitrary desktop window, a specific emulator, or migrate embeddings to a separate local service.