import zmq
import cv2
import numpy as np
from PIL import Image
import io
import argparse
import json
import time

DEFAULT_VIZ_SUB_URL = "tcp://127.0.0.1:15558"

def decode_image_from_png_bytes(png_bytes: bytes) -> np.ndarray | None:
    """Decodes PNG bytes into a BGR NumPy array for OpenCV."""
    try:
        pil_image = Image.open(io.BytesIO(png_bytes))
        pil_image_rgb = pil_image.convert("RGB")
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(np.array(pil_image_rgb), cv2.COLOR_RGB2BGR)
        return frame_bgr
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def main(viz_sub_url: str):
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    
    print(f"Connecting to Slice-Finder visualization stream at {viz_sub_url}...")
    try:
        subscriber.connect(viz_sub_url)
    except zmq.ZMQError as e:
        print(f"Failed to connect to ZMQ socket at {viz_sub_url}: {e}")
        print("Please ensure Slice-Finder (main.py) is running and publishing to this address.")
        return

    subscriber.subscribe("")  # Subscribe to all messages
    print("Successfully connected. Waiting for visualization data...")

    cv2.namedWindow("Slice-Finder Visualizer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Slice-Finder Visualizer", 800, 700) # Adjusted for more text

    last_frame_time = time.time()
    frames_received = 0
    fps = 0

    try:
        while True:
            try:
                payload = subscriber.recv_pyobj(flags=zmq.NOBLOCK)
                frames_received += 1

                current_time = time.time()
                if current_time - last_frame_time >= 1.0:
                    fps = frames_received / (current_time - last_frame_time)
                    last_frame_time = current_time
                    frames_received = 0
                
                frame_id = payload.get("frame_id", "N/A")
                png_bytes = payload.get("image_png")
                
                is_novel = payload.get("is_novel", False)
                novelty_dist = payload.get("novelty_distance", -1.0)
                nearest_novelty_cid = payload.get("nearest_novelty_cluster_id", "N/A")
                assigned_km_cid = payload.get("assigned_kmeans_cluster_id", "N/A")
                
                slice_cand_id = payload.get("slice_candidate_id", "N/A")
                slice_cand_count = payload.get("slice_candidate_sample_count", 0)
                slice_cand_min_size = payload.get("slice_candidate_min_size", 0)
                manifest_emitted = payload.get("manifest_emitted_this_frame", False)

                if png_bytes:
                    image_bgr = decode_image_from_png_bytes(png_bytes)
                    if image_bgr is not None:
                        display_image = image_bgr.copy()
                        
                        # Scale image for display if too small (e.g., PyBoy's 144x160)
                        h, w = display_image.shape[:2]
                        scale_factor = 3
                        if h < 200 or w < 200: # if a small image
                            display_image = cv2.resize(display_image, (w * scale_factor, h * scale_factor), interpolation=cv2.INTER_NEAREST)

                        # --- Text Overlay ---
                        y_offset = 20
                        font_scale = 0.6
                        font_thickness = 1
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        text_color = (255, 255, 255) # White
                        bg_color = (0,0,0) # Black background for text
                        
                        def draw_text_with_bg(img, text, pos, f_scale, f_thick, txt_clr, bg_clr):
                            (text_width, text_height), _ = cv2.getTextSize(text, font, f_scale, f_thick)
                            cv2.rectangle(img, (pos[0] - 2, pos[1] - text_height - 2), (pos[0] + text_width + 2, pos[1] + 2), bg_clr, -1)
                            cv2.putText(img, text, pos, font, f_scale, txt_clr, f_thick, cv2.LINE_AA)
                            return text_height + 5 # return height for next line

                        y_offset += draw_text_with_bg(display_image, f"Frame: {frame_id} (FPS: {fps:.1f})", (10, y_offset), font_scale, font_thickness, text_color, bg_color)
                        
                        novelty_status_text = f"Novelty: {'YES' if is_novel else 'NO'}"
                        novelty_status_color = (0, 255, 0) if not is_novel else (0, 0, 255) # Green if not novel, Red if novel
                        y_offset += draw_text_with_bg(display_image, novelty_status_text, (10, y_offset), font_scale, font_thickness, novelty_status_color, bg_color)
                        y_offset += draw_text_with_bg(display_image, f"  Dist: {novelty_dist:.4f}, NearLSH: {nearest_novelty_cid}", (10, y_offset), font_scale, font_thickness, text_color, bg_color)

                        y_offset += draw_text_with_bg(display_image, f"KMeans Cluster: {assigned_km_cid}", (10, y_offset), font_scale, font_thickness, text_color, bg_color)
                        
                        if slice_cand_id != "N/A" and slice_cand_id is not None:
                            y_offset += draw_text_with_bg(display_image, f"Slice Candidate: {slice_cand_id}", (10, y_offset), font_scale, font_thickness, text_color, bg_color)
                            y_offset += draw_text_with_bg(display_image, f"  Samples: {slice_cand_count}/{slice_cand_min_size}", (10, y_offset), font_scale, font_thickness, text_color, bg_color)
                        
                        if manifest_emitted:
                            manifest_text = "MANIFEST EMITTED!"
                            (text_width, text_height), _ = cv2.getTextSize(manifest_text, font, 1.0, 2)
                            text_x = display_image.shape[1] - text_width - 10
                            text_y = display_image.shape[0] - 10 
                            draw_text_with_bg(display_image, manifest_text, (text_x, text_y), 1.0, 2, (0,255,255), (0,0,200))


                        cv2.imshow("Slice-Finder Visualizer", display_image)
                    else:
                        print(f"Frame {frame_id}: Failed to decode image for display.")
                else:
                    print(f"Frame {frame_id}: No image_png data in payload.")
            
            except zmq.Again: # No message received yet
                time.sleep(0.001) # Short sleep to prevent busy-waiting and allow window events
                pass


            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quitting visualizer...")
                break
            elif key == ord('p'): # Pause/Resume (simple toggle)
                print("Paused. Press 'p' again to resume.")
                while True:
                    key_pause = cv2.waitKey(0) & 0xFF
                    if key_pause == ord('p'):
                        print("Resumed.")
                        break
                    if key_pause == ord('q'):
                        print("Quitting visualizer from paused state...")
                        cv2.destroyAllWindows()
                        subscriber.close()
                        context.term()
                        return
    
    except KeyboardInterrupt:
        print("Visualizer shutting down due to KeyboardInterrupt...")
    finally:
        print("Cleaning up visualizer resources...")
        cv2.destroyAllWindows()
        subscriber.close()
        context.term()
        print("Visualizer stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slice-Finder Real-time Visualizer.")
    parser.add_argument(
        "--viz_sub_url", 
        type=str, 
        default=DEFAULT_VIZ_SUB_URL, 
        help=f"ZMQ SUB URL to connect to for visualization data. Default: {DEFAULT_VIZ_SUB_URL}"
    )
    args = parser.parse_args()
    main(args.viz_sub_url) 