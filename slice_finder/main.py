import onnxruntime
print(f"ONNX Runtime version: {onnxruntime.__version__} imported successfully in main.py")
print(f"Available ONNX Runtime providers: {onnxruntime.get_available_providers()}")

import sys # For sys.exit
import logging
import time
import numpy as np
from PIL import Image
import io
import zmq
import json # Added for logging manifest content
from vision_encoder import VisionEncoder

import argparse
import asyncio # Keep for potential future async data bus, though current ZMQ is sync
import yaml
import datetime # Added for timestamps in summary
import os # Added for creating output directory
import pickle # Added for checkpointing

from novelty_filter import NoveltyFilter
from clustering import Clustering
from slice_lifecycle_manager import SliceLifecycleManager

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(name)s - %(module)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants for Alerters
LSH_MISS_STREAK_THRESHOLD = 100  # Frames
NOVELTY_RATE_WINDOW_SIZE = 500  # Frames
EXTREME_NOVELTY_HIGH_THRESHOLD = 0.75 # 75%
EXTREME_NOVELTY_LOW_THRESHOLD = 0.01  # 1%
INITIAL_WARMUP_FRAMES = 200 # Frames to wait before certain alerts become active

CHECKPOINT_VERSION = 1 # Increment if checkpoint structure changes significantly

def decode_image_from_payload(png_bytes: bytes) -> np.ndarray | None:
    """Decodes PNG bytes into a NumPy HWC array."""
    try:
        pil_image = Image.open(io.BytesIO(png_bytes))
        pil_image_rgb = pil_image.convert("RGB")
        frame_hwc = np.array(pil_image_rgb)
        return frame_hwc
    except Exception as e:
        logger.error(f"Error decoding image: {e}")
        return None

def initialize_tuning_stats(config):
    return {
        "run_metadata": {
            "start_time_utc": datetime.datetime.utcnow().isoformat() + "Z",
            "end_time_utc": None,
            "total_duration_seconds": None,
            "config_file_path": config.get("config_file_path", "N/A"), # Store path if available
            "relevant_config_params": {
                "novelty_threshold": config['novelty_threshold'],
                "novelty_filter_lsh_candidate_similarity_threshold": config.get('novelty_filter_lsh_candidate_similarity_threshold', 0.5),
                "novelty_filter_num_perm": config.get('novelty_filter_num_perm', 128),
                "kmeans_n_clusters": config['kmeans_n_clusters'],
                "min_slice_size": config['min_slice_size'],
                "kmeans_partial_fit_batch_size": config['kmeans_partial_fit_batch_size'],
                "kmeans_centroid_update_threshold": config['kmeans_centroid_update_threshold'],
                "stream_address": config.get('stream_address'),
                "debug_viz_pub_url": config.get('debug_viz_pub_url'),
            }
        },
        "overall_stats": {
            "total_frames_processed": 0,
            "novel_frames_count": 0,
            "novel_frames_percentage": 0.0,
            "slices_emitted_count": 0,
            "errors_decoding_image": 0,
            "errors_no_image_data": 0,
        },
        "novelty_filter_performance": {
            "lsh_queries_count": 0,
            "lsh_total_candidates_returned": 0, # Sum of candidates
            "lsh_queries_with_zero_candidates": 0,
            "lsh_avg_candidates_per_query": 0.0,
            "lsh_zero_candidate_query_percentage": 0.0,
            "jaccard_distances_novel": [],
            "jaccard_distances_non_novel": [],
        },
        "clustering_performance": {
            "kmeans_buffer_count": 0,
            "kmeans_assigned_count": 0,
            "kmeans_error_shape_count": 0,
            "kmeans_error_fit_count": 0,
            "active_kmeans_cluster_ids": set(), # Store unique KC IDs that got assignments
            "kmeans_centroid_updates_to_novelty_filter": 0,
        },
        "slice_lifecycle_summary": {
            "emitted_slices_details": [] # List of dicts for each slice
        },
        "alerter_triggered_counts": {
            "lsh_miss_streak": 0,
            "extreme_novelty_high_rate": 0,
            "extreme_novelty_low_rate": 0
        }
    }

def finalize_tuning_stats(stats, config):
    stats["run_metadata"]["end_time_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
    start_time = datetime.datetime.fromisoformat(stats["run_metadata"]["start_time_utc"][:-1])
    end_time = datetime.datetime.fromisoformat(stats["run_metadata"]["end_time_utc"][:-1])
    stats["run_metadata"]["total_duration_seconds"] = (end_time - start_time).total_seconds()

    if stats["overall_stats"]["total_frames_processed"] > 0:
        stats["overall_stats"]["novel_frames_percentage"] = (
            stats["overall_stats"]["novel_frames_count"] / stats["overall_stats"]["total_frames_processed"]
        ) * 100

    if stats["novelty_filter_performance"]["lsh_queries_count"] > 0:
        stats["novelty_filter_performance"]["lsh_avg_candidates_per_query"] = (
            stats["novelty_filter_performance"]["lsh_total_candidates_returned"] /
            stats["novelty_filter_performance"]["lsh_queries_count"]
        )
        stats["novelty_filter_performance"]["lsh_zero_candidate_query_percentage"] = (
            stats["novelty_filter_performance"]["lsh_queries_with_zero_candidates"] /
            stats["novelty_filter_performance"]["lsh_queries_count"]
        ) * 100

    for dist_type in ["jaccard_distances_novel", "jaccard_distances_non_novel"]:
        distances = stats["novelty_filter_performance"][dist_type]
        if distances:
            arr = np.array(distances)
            stats["novelty_filter_performance"][f"{dist_type}_stats"] = {
                "min": float(np.min(arr)) if arr.size > 0 else None,
                "max": float(np.max(arr)) if arr.size > 0 else None,
                "avg": float(np.mean(arr)) if arr.size > 0 else None,
                "p50": float(np.percentile(arr, 50)) if arr.size > 0 else None,
                "p90": float(np.percentile(arr, 90)) if arr.size > 0 else None,
                "count": len(arr)
            }
        else:
             stats["novelty_filter_performance"][f"{dist_type}_stats"] = {
                "min": None, "max": None, "avg": None, "p50": None, "p90": None, "count": 0
            }
    # Remove raw distance lists after processing to keep summary smaller if desired
    # Or keep them if detailed analysis is needed. For now, let's keep them.
    # del stats["novelty_filter_performance"]["jaccard_distances_novel"]
    # del stats["novelty_filter_performance"]["jaccard_distances_non_novel"]
    
    stats["clustering_performance"]["active_kmeans_cluster_ids"] = list(stats["clustering_performance"]["active_kmeans_cluster_ids"])


    output_dir = config.get("tuning_summary_output_dir", "output/tuning_summaries")
    os.makedirs(output_dir, exist_ok=True)
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"tuning_summary_{timestamp_str}.json")
    
    try:
        with open(filepath, 'w') as f:
            json.dump(stats, f, indent=4)
        logger.info(f"Tuning summary saved to: {filepath}")
    except Exception as e:
        logger.error(f"Failed to save tuning summary: {e}")

def save_checkpoint(filepath: str, vision_encoder, novelty_filter, clustering_module, slice_lifecycle_manager, app_frame_count: int):
    """Saves the state of all relevant modules to a checkpoint file."""
    if not filepath:
        logger.warning("Checkpoint filepath not configured. Skipping save.")
        return
    
    try:
        logger.info(f"Attempting to save checkpoint to {filepath}...")
        state = {
            'checkpoint_version': CHECKPOINT_VERSION,
            'app_state': {
                'processed_frame_count': app_frame_count,
            },
            # VisionEncoder state saving can be added if it becomes stateful
            # 'vision_encoder_state': vision_encoder.get_state() if hasattr(vision_encoder, 'get_state') else None,
            'novelty_filter_state': novelty_filter.get_state(),
            'clustering_module_state': clustering_module.get_state(),
            'slice_lifecycle_manager_state': slice_lifecycle_manager.get_state()
        }
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        logger.info(f"Checkpoint successfully saved to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save checkpoint to {filepath}: {e}", exc_info=True)

def load_checkpoint(filepath: str, config: dict):
    """Loads the state from a checkpoint file. Returns loaded modules and app state, or None if failed."""
    if not filepath or not os.path.exists(filepath):
        logger.info(f"Checkpoint file not found at {filepath} or path not configured. Starting fresh.")
        return None

    try:
        logger.info(f"Attempting to load checkpoint from {filepath}...")
        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        if state.get('checkpoint_version') != CHECKPOINT_VERSION:
            logger.warning(f"Checkpoint version mismatch! Expected {CHECKPOINT_VERSION}, found {state.get('checkpoint_version')}. Attempting to load anyway, but might fail or be inconsistent.")

        app_state = state.get('app_state', {'processed_frame_count': 0})
        
        # Initialize modules first (some might be needed by others during load_state)
        # VisionEncoder (re-init, load state if it were stateful)
        loaded_vision_encoder = VisionEncoder(
            model_path=config['encoder_path'],
            embedding_dim=config['embedding_dim'],
            preprocess_json_path=config['preprocess_json_path']
        )
        # if 'vision_encoder_state' in state and hasattr(loaded_vision_encoder, 'load_state'):
        # loaded_vision_encoder.load_state(state['vision_encoder_state'])
        logger.info("VisionEncoder re-initialized (state loading not implemented for VE in this version).")

        # NoveltyFilter
        loaded_novelty_filter = NoveltyFilter(
            novelty_threshold=config['novelty_threshold'], # Initial params from config
            embedding_dim=config['embedding_dim'],
            num_perm=config.get('novelty_filter_num_perm', 128),
            lsh_candidate_similarity_threshold=config.get('novelty_filter_lsh_candidate_similarity_threshold', 0.5)
        )
        loaded_novelty_filter.load_state(state['novelty_filter_state'])
        logger.info("NoveltyFilter state loaded.")

        # Clustering (depends on NoveltyFilter instance)
        loaded_clustering_module = Clustering(
            novelty_filter=loaded_novelty_filter, # Pass the loaded NF instance
            embedding_dim=config['embedding_dim'],
            kmeans_n_clusters=config['kmeans_n_clusters'],
            kmeans_batch_size=config['kmeans_partial_fit_batch_size'],
            centroid_update_threshold=config['kmeans_centroid_update_threshold'],
            random_state=config.get('random_state', 0) # Ensure random_state is available
        )
        loaded_clustering_module.load_state(state['clustering_module_state'], novelty_filter_instance=loaded_novelty_filter)
        logger.info("Clustering module state loaded.")

        # SliceLifecycleManager
        loaded_slice_lifecycle_manager = SliceLifecycleManager(config=config) # Initialized with current config
        loaded_slice_lifecycle_manager.load_state(state['slice_lifecycle_manager_state']) # Overrides with stored state
        logger.info("SliceLifecycleManager state loaded.")
        
        logger.info(f"Checkpoint successfully loaded from {filepath}. Resuming from frame {app_state.get('processed_frame_count', 0)}.")
        return {
            'vision_encoder': loaded_vision_encoder,
            'novelty_filter': loaded_novelty_filter,
            'clustering_module': loaded_clustering_module,
            'slice_lifecycle_manager': loaded_slice_lifecycle_manager,
            'app_frame_count': app_state.get('processed_frame_count', 0)
        }
    except Exception as e:
        logger.error(f"Failed to load checkpoint from {filepath}: {e}. Starting fresh.", exc_info=True)
        return None

def main_loop(config):
    context = None
    frame_subscriber = None
    debug_viz_publisher = None
    slice_lifecycle_manager = None
    processed_frame_count = 0

    tuning_stats = initialize_tuning_stats(config)
    
    lsh_miss_streak_count = 0
    recent_novelty_flags = []
    last_checkpoint_time = time.time()
    checkpoint_data = None

    try: # Outer try block starts here
        context = zmq.Context()
        
        checkpoint_path = config.get('checkpoint_path')
        if checkpoint_path:
            logger.info(f"Attempting to load checkpoint from: {checkpoint_path}")
            checkpoint_data = load_checkpoint(checkpoint_path, config)

        if checkpoint_data:
            logger.info("Resuming from checkpoint.")
            vision_encoder = checkpoint_data['vision_encoder']
            novelty_filter = checkpoint_data['novelty_filter']
            clustering_module = checkpoint_data['clustering_module']
            slice_lifecycle_manager = checkpoint_data['slice_lifecycle_manager'] # Ensure this is assigned here
            processed_frame_count = checkpoint_data['app_frame_count']
            tuning_stats["overall_stats"]["total_frames_processed"] = processed_frame_count
        else:
            logger.info("No checkpoint loaded or failed to load. Initializing modules from scratch.")
            processed_frame_count = 0
            logger.info("Initializing Vision Encoder...")
            try:
                vision_encoder = VisionEncoder(
                    model_path=config['encoder_path'],
                    embedding_dim=config['embedding_dim'],
                    preprocess_json_path=config['preprocess_json_path']
                )
                logger.info(f"Vision Encoder initialized successfully with model: {config['encoder_path']}")
            except FileNotFoundError as e:
                logger.error(f"Failed to initialize VisionEncoder: {e}. Ensure model and preprocess files exist.")
                logger.error("Please run scripts/download_model.py if you haven't already.")
                return 
            except Exception as e:
                logger.error(f"An unexpected error occurred during VisionEncoder initialization: {e}", exc_info=True)
                return

            logger.info("Initializing Novelty Filter...")
            try:
                novelty_filter = NoveltyFilter(
                    novelty_threshold=config['novelty_threshold'],
                    embedding_dim=config['embedding_dim'],
                    num_perm=config.get('novelty_filter_num_perm', 128),
                    lsh_candidate_similarity_threshold=config.get('novelty_filter_lsh_candidate_similarity_threshold', 0.5)
                )
                logger.info("Novelty Filter initialized successfully.")
            except Exception as e:
                logger.error(f"An unexpected error occurred during NoveltyFilter initialization: {e}", exc_info=True)
                return

            logger.info("Initializing Clustering module...")
            try:
                clustering_module = Clustering(
                    novelty_filter=novelty_filter,
                    embedding_dim=config['embedding_dim'],
                    kmeans_n_clusters=config['kmeans_n_clusters'],
                    kmeans_batch_size=config['kmeans_partial_fit_batch_size'],
                    centroid_update_threshold=config['kmeans_centroid_update_threshold'],
                    random_state=0 
                )
                logger.info("Clustering module initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Clustering module: {e}")
                return

            logger.info("Initializing Slice Lifecycle Manager...")
            try:
                slice_lifecycle_manager = SliceLifecycleManager(config=config) # Ensure this is assigned here
                logger.info("Slice Lifecycle Manager initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Slice Lifecycle Manager: {e}", exc_info=True)
                return

        # Setup ZMQ subscriber for incoming frames (must be after context is initialized)
        frame_source_url = config.get('stream_address', 'tcp://127.0.0.1:15556')
        frame_subscriber = context.socket(zmq.SUB)
        logger.info(f"Connecting to frame source at {frame_source_url}...")
        frame_subscriber.connect(frame_source_url)
        frame_subscriber.subscribe("")  
        logger.info(f"Successfully connected to frame source at {frame_source_url}. Waiting for frames...")

        # Setup ZMQ publisher for debug visualization
        debug_viz_pub_url = config.get('debug_viz_pub_url')
        if debug_viz_pub_url:
            debug_viz_publisher = context.socket(zmq.PUB)
            debug_viz_publisher.bind(debug_viz_pub_url)
            logger.info(f"Debug visualization publisher bound to {debug_viz_pub_url}")
        else:
            logger.warning("`debug_viz_pub_url` not found in config. Debug visualization stream will be disabled.")

        # last_log_time was initialized before try, or re-init here if needed
        # Re-initialize last_log_time here as it's part of the loop state that might not be set if try fails early
        last_log_time = time.time()
        
        while True:
            manifest_emitted_this_frame_flag = False
            frame_id = "N/A_pre_recv"
            try:
                frame_payload = frame_subscriber.recv_pyobj(flags=zmq.NOBLOCK) 
                tuning_stats["overall_stats"]["total_frames_processed"] += 1
                
                frame_id = frame_payload.get("frame_id", "N/A")
                png_bytes = frame_payload.get("image_png")
                timestamp = frame_payload.get("timestamp", time.time())

                logger.debug(f"Received frame_id: {frame_id} at {timestamp}")

                if not png_bytes:
                    logger.warning(f"Frame {frame_id} has no image_png data. Skipping.")
                    tuning_stats["overall_stats"]["errors_no_image_data"] += 1
                    continue

                image_hwc = decode_image_from_payload(png_bytes)
                if image_hwc is None:
                    logger.warning(f"Failed to decode image for frame {frame_id}. Skipping.")
                    tuning_stats["overall_stats"]["errors_decoding_image"] += 1
                    continue
                
                logger.debug(f"Frame {frame_id} decoded to HWC shape: {image_hwc.shape}")
                embedding = vision_encoder.embed(image_hwc)
                logger.info(f"Frame {frame_id}: Generated embedding of shape {embedding.shape}")

                novelty_results = novelty_filter.check_novelty(embedding)
                is_novel = novelty_results['is_novel']
                nearest_novelty_cluster_id = novelty_results['nearest_known_cluster_id']
                frame_distance = novelty_results['min_jaccard_distance_to_known']
                lsh_candidates_list = novelty_results['lsh_candidate_keys']
                
                tuning_stats["novelty_filter_performance"]["lsh_queries_count"] += 1
                if lsh_candidates_list is not None:
                    tuning_stats["novelty_filter_performance"]["lsh_total_candidates_returned"] += len(lsh_candidates_list)
                    if not lsh_candidates_list:
                        tuning_stats["novelty_filter_performance"]["lsh_queries_with_zero_candidates"] += 1
                        lsh_miss_streak_count += 1
                    else:
                        lsh_miss_streak_count = 0
                else:
                    logger.warning(f"Frame {frame_id}: LSH candidates list was None from NoveltyFilter.")
                    tuning_stats["novelty_filter_performance"]["lsh_queries_with_zero_candidates"] += 1
                    lsh_miss_streak_count += 1

                if is_novel and frame_distance is not None:
                    tuning_stats["novelty_filter_performance"]["jaccard_distances_novel"].append(frame_distance)
                elif not is_novel and frame_distance is not None:
                    tuning_stats["novelty_filter_performance"]["jaccard_distances_non_novel"].append(frame_distance)

                log_msg_novelty = f"Frame {frame_id}: Novelty Check: Novel={is_novel}"
                if not is_novel and nearest_novelty_cluster_id:
                    log_msg_novelty += f", NearestLSHMatch={nearest_novelty_cluster_id}, Dist={frame_distance:.4f}"
                elif is_novel and frame_distance is not None:
                     log_msg_novelty += f", MinDistToKnown={frame_distance:.4f}"
                logger.info(log_msg_novelty)
                if lsh_candidates_list is not None:
                    logger.debug(f"Frame {frame_id}: LSH query for candidates returned: {lsh_candidates_list} (count: {len(lsh_candidates_list)})")

                if processed_frame_count > INITIAL_WARMUP_FRAMES and lsh_miss_streak_count >= LSH_MISS_STREAK_THRESHOLD:
                    logger.warning(f"ALERT: LSH has returned 0 candidates for {lsh_miss_streak_count} consecutive queries. "
                                   f"Consider lowering `novelty_filter_lsh_candidate_similarity_threshold` (current: {config.get('novelty_filter_lsh_candidate_similarity_threshold')}).")
                    tuning_stats["alerter_triggered_counts"]["lsh_miss_streak"] += 1
                    lsh_miss_streak_count = 0

                recent_novelty_flags.append(is_novel)
                if len(recent_novelty_flags) > NOVELTY_RATE_WINDOW_SIZE:
                    recent_novelty_flags.pop(0)
                
                if processed_frame_count > INITIAL_WARMUP_FRAMES and len(recent_novelty_flags) == NOVELTY_RATE_WINDOW_SIZE:
                    current_novelty_rate = sum(recent_novelty_flags) / NOVELTY_RATE_WINDOW_SIZE
                    if current_novelty_rate >= EXTREME_NOVELTY_HIGH_THRESHOLD:
                        logger.warning(f"ALERT: Novelty rate in the last {NOVELTY_RATE_WINDOW_SIZE} frames is {current_novelty_rate:.2%}, which is >= {EXTREME_NOVELTY_HIGH_THRESHOLD:.0%}. "
                                       f"`novelty_threshold` (current: {config['novelty_threshold']}) might be too low or major sustained scene changes occurring.")
                        tuning_stats["alerter_triggered_counts"]["extreme_novelty_high_rate"] += 1
                        recent_novelty_flags = []
                    elif current_novelty_rate <= EXTREME_NOVELTY_LOW_THRESHOLD:
                        logger.warning(f"ALERT: Novelty rate in the last {NOVELTY_RATE_WINDOW_SIZE} frames is {current_novelty_rate:.2%}, which is <= {EXTREME_NOVELTY_LOW_THRESHOLD:.0%}. "
                                       f"`novelty_threshold` (current: {config['novelty_threshold']}) might be too high.")
                        tuning_stats["alerter_triggered_counts"]["extreme_novelty_low_rate"] += 1
                        recent_novelty_flags = []

                if is_novel:
                    tuning_stats["overall_stats"]["novel_frames_count"] += 1
                
                cluster_results = clustering_module.process_embedding(embedding, frame_id)
                assigned_kc_id = cluster_results['assigned_cluster_id']
                assigned_kc_centroid = cluster_results['assigned_cluster_centroid']
                assigned_kc_idx = cluster_results['assigned_cluster_idx']
                centroid_updated_in_nf = cluster_results.get('was_centroid_updated_in_novelty_filter', False)

                if centroid_updated_in_nf:
                     tuning_stats["clustering_performance"]["kmeans_centroid_updates_to_novelty_filter"] += 1

                slice_candidate_id_for_debug = None
                slice_candidate_sample_count_for_debug = None
                
                if assigned_kc_id is not None and not assigned_kc_id.startswith("KC_ERROR_"):
                    if assigned_kc_id == "KC_BUFFERING":
                        logger.debug(f"Frame {frame_id}: Clustering module is buffering initial embeddings.")
                        tuning_stats["clustering_performance"]["kmeans_buffer_count"] += 1
                    else:
                        tuning_stats["clustering_performance"]["kmeans_assigned_count"] += 1
                        tuning_stats["clustering_performance"]["active_kmeans_cluster_ids"].add(assigned_kc_id)
                        logger.info(f"Frame {frame_id}: Clustering: Embedding assigned to KMeans cluster {assigned_kc_id} (idx {assigned_kc_idx}).")
                        
                        # Ensure slice_lifecycle_manager is initialized before use
                        if slice_lifecycle_manager is None:
                            logger.error("SliceLifecycleManager not initialized before use in main loop. This should not happen.")
                        else:
                            slice_lifecycle_manager.process_frame_info(
                                frame_id=frame_id,
                                timestamp=timestamp,
                                embedding=embedding,
                                assigned_kmeans_cluster_id=assigned_kc_id,
                                is_novel_vs_kmeans=is_novel, 
                                distance_to_nearest_kmeans_centroid=frame_distance 
                            )
                            candidate_data = slice_lifecycle_manager.active_slice_candidates.get(assigned_kc_id)
                            if candidate_data:
                                slice_candidate_id_for_debug = candidate_data['unique_slice_id']
                                slice_candidate_sample_count_for_debug = candidate_data['current_sample_count']

                            newly_ready_manifests = slice_lifecycle_manager.get_ready_manifests()
                            if newly_ready_manifests:
                                manifest_emitted_this_frame_flag = True
                                for manifest in newly_ready_manifests:
                                    tuning_stats["overall_stats"]["slices_emitted_count"] += 1
                                    slice_detail = {
                                        "slice_id": manifest.get('slice_id'),
                                        "emitted_at_frame_id": frame_id,
                                        "emitted_at_processed_frame_count": processed_frame_count,
                                        "kmeans_cluster_id_origin": manifest.get('slice_metadata', {}).get('kmeans_cluster_id'),
                                        "total_samples_in_slice": manifest.get('slice_metadata', {}).get('total_samples_in_slice_at_emission')
                                    }
                                    tuning_stats["slice_lifecycle_summary"]["emitted_slices_details"].append(slice_detail)
                                    
                                    logger.info(f"\n{'*' * 20} SLICE READY! {'*' * 20}")
                                    logger.info(f"Manifest for Slice ID: {manifest['slice_id']}")
                                    if manifest.get('slice_metadata'):
                                        logger.info(f"  Total samples in manifest: {manifest['slice_metadata'].get('total_samples_in_slice_at_emission', 'N/A')}")
                                        logger.info(f"  KMeans Cluster ID: {manifest['slice_metadata'].get('kmeans_cluster_id', 'N/A')}")
                                    logger.info(f"{'*' * 55}\n")
                                    logger.debug(f"Manifest content for {manifest['slice_id']}: {json.dumps(manifest, indent=2)}")
                elif assigned_kc_id == "KC_ERROR_SHAPE":
                    tuning_stats["clustering_performance"]["kmeans_error_shape_count"] += 1
                    logger.error(f"Frame {frame_id}: Clustering module returned: {assigned_kc_id}. No SLM processing.")
                elif assigned_kc_id == "KC_ERROR_FIT":
                    tuning_stats["clustering_performance"]["kmeans_error_fit_count"] += 1
                    logger.error(f"Frame {frame_id}: Clustering module returned: {assigned_kc_id}. No SLM processing.")
                else: 
                     logger.error(f"Frame {frame_id}: Clustering module returned an unexpected ID: {assigned_kc_id}. No SLM processing.")

                if debug_viz_publisher and png_bytes:
                    debug_payload = {
                        "frame_id": frame_id,
                        "png_bytes": png_bytes,
                        "timestamp": timestamp,
                        "is_novel": is_novel,
                        "lsh_nearest_cluster_id": nearest_novelty_cluster_id,
                        "lsh_frame_distance": frame_distance,
                        "lsh_candidates_count": len(lsh_candidates_list) if lsh_candidates_list is not None else 0,
                        "assigned_kmeans_cluster_id": assigned_kc_id,
                        "slice_candidate_id": slice_candidate_id_for_debug,
                        "slice_candidate_sample_count": slice_candidate_sample_count_for_debug,
                        "manifest_emitted_this_frame": manifest_emitted_this_frame_flag,
                        "processed_frame_count": processed_frame_count
                    }
                    debug_viz_publisher.send_pyobj(debug_payload)

                processed_frame_count += 1

                checkpoint_interval = config.get('checkpoint_interval', 0)
                if checkpoint_interval > 0 and (time.time() - last_checkpoint_time > checkpoint_interval):
                    if vision_encoder and novelty_filter and clustering_module and slice_lifecycle_manager:
                        save_checkpoint(
                            config.get('checkpoint_path'),
                            vision_encoder, 
                            novelty_filter, 
                            clustering_module, 
                            slice_lifecycle_manager,
                            processed_frame_count
                        )
                        last_checkpoint_time = time.time()
                    else:
                        logger.warning("Skipping checkpoint save because one or more core modules are not initialized.")

            except zmq.Again:
                current_time = time.time()
                if current_time - last_log_time > 10:
                    logger.info(f"Still alive. Processed {processed_frame_count} frames so far. Waiting for new frames...")
                    last_log_time = current_time
                time.sleep(0.01) 
                continue 
            except Exception as e:
                logger.error(f"Error in main processing loop for frame {frame_id}: {e}", exc_info=True)
                time.sleep(1)
                continue

    except KeyboardInterrupt:
        logger.info("Slice-Finder shutting down due to KeyboardInterrupt...")
    except Exception as e:
        logger.error(f"Critical error in Slice-Finder: {e}", exc_info=True)
    finally:
        logger.info("Cleaning up resources...")
        if frame_subscriber:
            frame_subscriber.close()
            logger.info("Frame subscriber closed.")
        if debug_viz_publisher:
            debug_viz_publisher.close()
            logger.info("Debug visualization publisher closed.")
        if slice_lifecycle_manager: 
            slice_lifecycle_manager.log_emitted_manifest_summary()
        if context:
            context.term()
            logger.info("ZMQ context terminated.")
        logger.info(f"Total frames processed in this session: {processed_frame_count}")
        logger.info("Slice-Finder stopped.")

    logger.info("Finalizing and saving tuning summary...")
    finalize_tuning_stats(tuning_stats, config)
    logger.info("Shutdown complete.")

def main():
    parser = argparse.ArgumentParser(description="Slice-Finder: Real-time visual slice discovery.")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to configuration file.')
    parser.add_argument('--stream', type=str, help='Input stream URI (e.g., tcp://127.0.0.1:15556). Overrides config.')
    parser.add_argument('--encoder', type=str, help='Path to ONNX encoder model. Overrides config.')

    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {args.config}")
    except FileNotFoundError:
        logger.error(f"Configuration file {args.config} not found. Exiting.")
        sys.exit(1)
    except yaml.YAMLError as e:
        logger.error(f"Error parsing configuration file {args.config}: {e}. Exiting.")
        sys.exit(1)

    if args.stream:
        config['stream_address'] = args.stream
        logger.info(f"Overriding stream_address with CLI arg: {args.stream}")
    if args.encoder:
        config['encoder_path'] = args.encoder
        logger.info(f"Overriding encoder_path with CLI arg: {args.encoder}")
    
    required_keys = ['encoder_path', 'embedding_dim', 'preprocess_json_path', 'stream_address',
                     'kmeans_n_clusters', 'kmeans_partial_fit_batch_size', 'min_slice_size',
                     'debug_viz_pub_url'] # Added debug_viz_pub_url to required keys
    missing_keys = [key for key in required_keys if key not in config or config[key] is None] # Check for None too
    if missing_keys:
        logger.error(f"Missing or unset essential configuration keys: {missing_keys}. Please check your config file or CLI args. Exiting.")
        sys.exit(1)

    logger.info(f"Starting Slice-Finder with effective config: {config}")
    main_loop(config)

if __name__ == '__main__':
    main() 