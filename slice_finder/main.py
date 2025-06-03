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

def decode_image_from_payload(png_bytes: bytes) -> np.ndarray | None:
    """Decodes PNG bytes into a NumPy HWC array."""
    try:
        pil_image = Image.open(io.BytesIO(png_bytes))
        pil_image_rgb = pil_image.convert("RGB")
        frame_hwc = np.array(pil_image_rgb)
        return frame_hwc
    except Exception as e:
        logging.error(f"Error decoding image: {e}")
        return None

def main_loop(config):
    context = zmq.Context()
    frame_subscriber = None
    slice_lifecycle_manager = None # Initialize to None for finally block check
    processed_frame_count = 0 

    try:
        # Initialize Vision Encoder
        logging.info("Initializing Vision Encoder...")
        try:
            vision_encoder = VisionEncoder(
                model_path=config['encoder_path'],
                embedding_dim=config['embedding_dim'],
                preprocess_json_path=config['preprocess_json_path']
            )
            logging.info(f"Vision Encoder initialized successfully with model: {config['encoder_path']}")
        except FileNotFoundError as e:
            logging.error(f"Failed to initialize VisionEncoder: {e}. Ensure model and preprocess files exist.")
            logging.error("Please run scripts/download_model.py if you haven't already.")
            return 
        except Exception as e:
            logging.error(f"An unexpected error occurred during VisionEncoder initialization: {e}", exc_info=True)
            return

        # Initialize Novelty Filter
        logging.info("Initializing Novelty Filter...")
        try:
            novelty_filter = NoveltyFilter(
                novelty_threshold=config['novelty_threshold'],
                embedding_dim=config['embedding_dim'],
                num_perm=config.get('novelty_filter_num_perm', 128) 
            )
            logging.info("Novelty Filter initialized successfully.")
        except Exception as e:
            logging.error(f"An unexpected error occurred during NoveltyFilter initialization: {e}", exc_info=True)
            return

        # Initialize Clustering module
        logging.info("Initializing Clustering module...")
        try:
            clustering_module = Clustering(
                novelty_filter=novelty_filter,
                embedding_dim=config['embedding_dim'],
                kmeans_n_clusters=config['kmeans_n_clusters'],
                kmeans_batch_size=config['kmeans_partial_fit_batch_size'],
                centroid_update_threshold=config['kmeans_centroid_update_threshold'],
                random_state=0 
            )
            logging.info("Clustering module initialized successfully.")
        except Exception as e:
            logging.error(f"Failed to initialize Clustering module: {e}")
            return

        # Initialize Slice Lifecycle Manager
        logging.info("Initializing Slice Lifecycle Manager...")
        try:
            slice_lifecycle_manager = SliceLifecycleManager(config=config)
            logging.info("Slice Lifecycle Manager initialized successfully.")
        except Exception as e:
            logging.error(f"Failed to initialize Slice Lifecycle Manager: {e}", exc_info=True)
            return

        # Setup ZMQ subscriber for incoming frames
        frame_source_url = config.get('stream_address', 'tcp://127.0.0.1:15556')
        frame_subscriber = context.socket(zmq.SUB)
        logging.info(f"Connecting to frame source at {frame_source_url}...")
        frame_subscriber.connect(frame_source_url)
        frame_subscriber.subscribe("")  
        logging.info(f"Successfully connected to frame source at {frame_source_url}. Waiting for frames...")

        last_log_time = time.time()

        while True:
            try:
                frame_payload = frame_subscriber.recv_pyobj(flags=zmq.NOBLOCK) 
                
                frame_id = frame_payload.get("frame_id", "N/A")
                png_bytes = frame_payload.get("image_png")
                timestamp = frame_payload.get("timestamp", time.time())

                logging.debug(f"Received frame_id: {frame_id} at {timestamp}")

                if not png_bytes:
                    logging.warning(f"Frame {frame_id} has no image_png data. Skipping.")
                    continue

                image_hwc = decode_image_from_payload(png_bytes)
                if image_hwc is None:
                    logging.warning(f"Failed to decode image for frame {frame_id}. Skipping.")
                    continue
                
                logging.debug(f"Frame {frame_id} decoded to HWC shape: {image_hwc.shape}")

                embedding = vision_encoder.embed(image_hwc)
                logging.info(f"Frame {frame_id}: Generated embedding of shape {embedding.shape}")

                is_novel, nearest_cluster_id, frame_distance = novelty_filter.check_novelty(embedding)
                log_msg_novelty = f"Frame {frame_id}: Novelty Check: Novel={is_novel}"
                if not is_novel and nearest_cluster_id:
                    log_msg_novelty += f", NearestCluster={nearest_cluster_id}, Distance={frame_distance:.4f}"
                elif is_novel and frame_distance is not None:
                    log_msg_novelty += f", MinDistanceToKnown={frame_distance:.4f} (but still novel)"
                elif is_novel:
                    log_msg_novelty += " (no known clusters or error in novelty check)"
                logging.info(log_msg_novelty)

                assigned_kc_id, assigned_kc_centroid, assigned_kc_idx = clustering_module.process_embedding(embedding, frame_id)
                
                if assigned_kc_id == "KC_BUFFERING":
                    logging.debug(f"Frame {frame_id}: Clustering module is buffering initial embeddings. Waiting for model to be fit.")
                elif assigned_kc_id == "KC_ERROR_SHAPE" or assigned_kc_id == "KC_ERROR_FIT":
                    logging.error(f"Frame {frame_id}: Clustering module returned an error: {assigned_kc_id}. Skipping further processing for this frame.")
                else:
                    logging.info(f"Frame {frame_id}: Clustering: Embedding assigned to KMeans cluster {assigned_kc_id} (idx {assigned_kc_idx}). Centroid[:3]: {assigned_kc_centroid[:3] if assigned_kc_centroid is not None else 'N/A'}...")

                slice_lifecycle_manager.process_frame_info(
                    frame_id=frame_id,
                    timestamp=timestamp, 
                    embedding=embedding,
                    assigned_kmeans_cluster_id=assigned_kc_id,
                    is_novel_vs_kmeans=is_novel, 
                    distance_to_nearest_kmeans_centroid=frame_distance
                )

                newly_ready_manifests = slice_lifecycle_manager.get_ready_manifests()
                if newly_ready_manifests:
                    for manifest in newly_ready_manifests:
                        logger.info(f"\n{'*' * 20} SLICE READY! {'*' * 20}")
                        logger.info(f"Manifest for Slice ID: {manifest['slice_id']}")
                        if manifest.get('slice_metadata'): # Check if slice_metadata exists
                            logger.info(f"  Total samples in manifest: {manifest['slice_metadata'].get('total_samples_in_slice_at_emission', 'N/A')}")
                            logger.info(f"  KMeans Cluster ID: {manifest['slice_metadata'].get('kmeans_cluster_id', 'N/A')}")
                        logger.info(f"{'*' * 55}\n")
                        logger.debug(f"Manifest content for {manifest['slice_id']}: {json.dumps(manifest, indent=2)}")

                processed_frame_count += 1

            except zmq.Again:
                current_time = time.time()
                if current_time - last_log_time > 10:
                    logging.info(f"Still alive. Processed {processed_frame_count} frames so far. Waiting for new frames...")
                    last_log_time = current_time
                time.sleep(0.01) 
                continue 
            except Exception as e:
                logging.error(f"Error in main processing loop for frame {frame_id}: {e}", exc_info=True)
                time.sleep(1) 

    except KeyboardInterrupt:
        logging.info("Slice-Finder shutting down due to KeyboardInterrupt...")
    except Exception as e:
        logging.error(f"Critical error in Slice-Finder: {e}", exc_info=True)
    finally:
        logging.info("Cleaning up resources...")
        if frame_subscriber:
            frame_subscriber.close()
            logging.info("Frame subscriber closed.")
        if slice_lifecycle_manager: 
            slice_lifecycle_manager.log_emitted_manifest_summary() # Added call
        if context:
            context.term()
            logging.info("ZMQ context terminated.")
        logging.info(f"Total frames processed in this session: {processed_frame_count}")
        logging.info("Slice-Finder stopped.")

def main():
    parser = argparse.ArgumentParser(description="Slice-Finder: Real-time visual slice discovery.")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to configuration file.')
    parser.add_argument('--stream', type=str, help='Input stream URI (e.g., tcp://127.0.0.1:15556). Overrides config.')
    parser.add_argument('--encoder', type=str, help='Path to ONNX encoder model. Overrides config.')

    args = parser.parse_args()

    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        logging.info(f"Loaded configuration from {args.config}")
    except FileNotFoundError:
        logging.error(f"Configuration file {args.config} not found. Exiting.")
        sys.exit(1)
    except yaml.YAMLError as e:
        logging.error(f"Error parsing configuration file {args.config}: {e}. Exiting.")
        sys.exit(1)

    if args.stream:
        config['stream_address'] = args.stream
        logging.info(f"Overriding stream_address with CLI arg: {args.stream}")
    if args.encoder:
        config['encoder_path'] = args.encoder
        logging.info(f"Overriding encoder_path with CLI arg: {args.encoder}")
    
    required_keys = ['encoder_path', 'embedding_dim', 'preprocess_json_path', 'stream_address',
                     'kmeans_n_clusters', 'kmeans_partial_fit_batch_size', 'min_slice_size'] # Added some more essential keys
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        logging.error(f"Missing essential configuration keys: {missing_keys}. Please check your config file or CLI args. Exiting.")
        sys.exit(1)

    logging.info(f"Starting Slice-Finder with effective config: {config}")
    main_loop(config)

if __name__ == '__main__':
    main() 