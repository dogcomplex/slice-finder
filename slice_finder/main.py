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

from novelty_filter import NoveltyFilter
from clustering import Clustering # Placeholder
from slice_lifecycle_manager import SliceLifecycleManager # Added
# from data_structures import FrameInfo # Placeholder, if needed -- COMMENTING THIS OUT

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(name)s - %(module)s - %(message)s')
logger = logging.getLogger(__name__) # Use a specific logger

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

def main_loop(config):
    context = zmq.Context()
    frame_subscriber = None
    debug_viz_publisher = None # Added for visualization
    slice_lifecycle_manager = None # Initialize to None for finally block check
    processed_frame_count = 0 

    try:
        # Initialize Vision Encoder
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

        # Initialize Novelty Filter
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

        # Initialize Clustering module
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

        # Initialize Slice Lifecycle Manager
        logger.info("Initializing Slice Lifecycle Manager...")
        try:
            slice_lifecycle_manager = SliceLifecycleManager(config=config)
            logger.info("Slice Lifecycle Manager initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Slice Lifecycle Manager: {e}", exc_info=True)
            return

        # Setup ZMQ subscriber for incoming frames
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

        last_log_time = time.time()
        manifest_emitted_this_frame_flag = False # Flag to track manifest emission for debug payload

        while True:
            manifest_emitted_this_frame_flag = False # Reset for each frame
            frame_id = "N/A_pre_recv" # Initialize frame_id for logging in case of recv error
            try:
                frame_payload = frame_subscriber.recv_pyobj(flags=zmq.NOBLOCK) 
                
                frame_id = frame_payload.get("frame_id", "N/A")
                png_bytes = frame_payload.get("image_png")
                timestamp = frame_payload.get("timestamp", time.time())

                logger.debug(f"Received frame_id: {frame_id} at {timestamp}")

                if not png_bytes:
                    logger.warning(f"Frame {frame_id} has no image_png data. Skipping.")
                    continue

                image_hwc = decode_image_from_payload(png_bytes)
                if image_hwc is None:
                    logger.warning(f"Failed to decode image for frame {frame_id}. Skipping.")
                    continue
                
                logger.debug(f"Frame {frame_id} decoded to HWC shape: {image_hwc.shape}")

                embedding = vision_encoder.embed(image_hwc)
                logger.info(f"Frame {frame_id}: Generated embedding of shape {embedding.shape}")

                is_novel, nearest_novelty_cluster_id, frame_distance = novelty_filter.check_novelty(embedding)
                log_msg_novelty = f"Frame {frame_id}: Novelty Check: Novel={is_novel}"
                if not is_novel and nearest_novelty_cluster_id:
                    log_msg_novelty += f", NearestCluster={nearest_novelty_cluster_id}, Distance={frame_distance:.4f}"
                elif is_novel and frame_distance is not None:
                    log_msg_novelty += f", MinDistanceToKnown={frame_distance:.4f} (but still novel)"
                elif is_novel: # Should ideally not happen if novelty_filter always returns a distance
                    log_msg_novelty += " (novelty check details unavailable)"
                logger.info(log_msg_novelty)

                assigned_kc_id, assigned_kc_centroid, assigned_kc_idx = clustering_module.process_embedding(embedding, frame_id)
                
                slice_candidate_id_for_debug = None
                slice_candidate_sample_count_for_debug = None
                
                if assigned_kc_id not in ["KC_BUFFERING", "KC_ERROR_SHAPE", "KC_ERROR_FIT"] and assigned_kc_id is not None:
                    logger.info(f"Frame {frame_id}: Clustering: Embedding assigned to KMeans cluster {assigned_kc_id} (idx {assigned_kc_idx}). Centroid[:3]: {assigned_kc_centroid[:3] if assigned_kc_centroid is not None else 'N/A'}...")
                    
                    slice_lifecycle_manager.process_frame_info(
                        frame_id=frame_id,
                        timestamp=timestamp, 
                        embedding=embedding,
                        assigned_kmeans_cluster_id=assigned_kc_id,
                        is_novel_vs_kmeans=is_novel, 
                        distance_to_nearest_kmeans_centroid=frame_distance 
                    )

                    # Get SLM info for debug payload
                    candidate_data = slice_lifecycle_manager.active_slice_candidates.get(assigned_kc_id)
                    if candidate_data:
                        slice_candidate_id_for_debug = candidate_data['unique_slice_id']
                        slice_candidate_sample_count_for_debug = candidate_data['current_sample_count']

                    newly_ready_manifests = slice_lifecycle_manager.get_ready_manifests()
                    if newly_ready_manifests:
                        manifest_emitted_this_frame_flag = True
                        for manifest in newly_ready_manifests:
                            logger.info(f"\n{'*' * 20} SLICE READY! {'*' * 20}")
                            logger.info(f"Manifest for Slice ID: {manifest['slice_id']}")
                            if manifest.get('slice_metadata'): 
                                logger.info(f"  Total samples in manifest: {manifest['slice_metadata'].get('total_samples_in_slice_at_emission', 'N/A')}")
                                logger.info(f"  KMeans Cluster ID: {manifest['slice_metadata'].get('kmeans_cluster_id', 'N/A')}")
                            logger.info(f"{'*' * 55}\n")
                            logger.debug(f"Manifest content for {manifest['slice_id']}: {json.dumps(manifest, indent=2)}")
                            # TODO: Publish manifest via ZMQ publisher on config['slice_info_pub_url'] (if not already done by SLM)
                elif assigned_kc_id == "KC_BUFFERING":
                    logger.debug(f"Frame {frame_id}: Clustering module is buffering initial embeddings.")
                else: # Errors from clustering
                    logger.error(f"Frame {frame_id}: Clustering module returned: {assigned_kc_id}. No SLM processing.")

                # Publish debug visualization payload
                if debug_viz_publisher and png_bytes:
                    debug_payload = {
                        "frame_id": frame_id,
                        "image_png": png_bytes, # Send PNG bytes directly
                        "timestamp": timestamp,
                        "is_novel": is_novel,
                        "novelty_distance": frame_distance if frame_distance is not None else -1.0,
                        "nearest_novelty_cluster_id": nearest_novelty_cluster_id,
                        "assigned_kmeans_cluster_id": assigned_kc_id,
                        "slice_candidate_id": slice_candidate_id_for_debug,
                        "slice_candidate_sample_count": slice_candidate_sample_count_for_debug,
                        "slice_candidate_min_size": slice_lifecycle_manager.m_min if slice_lifecycle_manager else -1,
                        "manifest_emitted_this_frame": manifest_emitted_this_frame_flag
                    }
                    debug_viz_publisher.send_pyobj(debug_payload)

                processed_frame_count += 1

            except zmq.Again:
                current_time = time.time()
                if current_time - last_log_time > 10: # Log a heartbeat every 10 seconds if no frames
                    logger.info(f"Still alive. Processed {processed_frame_count} frames so far. Waiting for new frames...")
                    last_log_time = current_time
                time.sleep(0.01) 
                continue 
            except Exception as e:
                logger.error(f"Error in main processing loop for frame {frame_id}: {e}", exc_info=True)
                time.sleep(1) 

    except KeyboardInterrupt:
        logger.info("Slice-Finder shutting down due to KeyboardInterrupt...")
    except Exception as e:
        logger.error(f"Critical error in Slice-Finder: {e}", exc_info=True)
    finally:
        logger.info("Cleaning up resources...")
        if frame_subscriber:
            frame_subscriber.close()
            logger.info("Frame subscriber closed.")
        if debug_viz_publisher: # Added cleanup
            debug_viz_publisher.close()
            logger.info("Debug visualization publisher closed.")
        if slice_lifecycle_manager: 
            slice_lifecycle_manager.log_emitted_manifest_summary() # Added call
        if context:
            context.term()
            logger.info("ZMQ context terminated.")
        logger.info(f"Total frames processed in this session: {processed_frame_count}")
        logger.info("Slice-Finder stopped.")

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