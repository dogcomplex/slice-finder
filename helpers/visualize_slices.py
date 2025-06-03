import zmq
import cv2
import numpy as np
import io
from PIL import Image
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

FRAME_PUB_URL = "tcp://127.0.0.1:15556"
# Placeholder for the ZMQ URL where slice_finder/main.py will publish slice info
SLICE_INFO_PUB_URL = "tcp://127.0.0.1:15557" # Example port, can be configured

WINDOW_NAME = "Slice Visualizer"

def main():
    context = zmq.Context()
    frame_subscriber = None
    slice_info_subscriber = None

    try:
        # Socket to receive frames from capture_pyboy.py
        frame_subscriber = context.socket(zmq.SUB)
        frame_subscriber.connect(FRAME_PUB_URL)
        frame_subscriber.subscribe("") # Subscribe to all frame messages
        logging.info(f"Connected to frame publisher at {FRAME_PUB_URL}")

        # Socket to receive slice information (placeholder for now)
        slice_info_subscriber = context.socket(zmq.SUB)
        # slice_info_subscriber.connect(SLICE_INFO_PUB_URL) # Uncomment when slice_finder publishes
        # slice_info_subscriber.subscribe("") # Subscribe to all slice messages
        # logging.info(f"Attempting to connect to slice info publisher at {SLICE_INFO_PUB_URL}")
        # For now, we'll simulate not being connected to slice_info to avoid blocking if it doesn't exist
        logging.warning(f"Slice info subscriber to {SLICE_INFO_PUB_URL} is currently a placeholder and not connecting.")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 640, 576) # Default PyBoy screen is 160x144, so 4x scale

        # Poller to handle messages from multiple sockets without blocking
        poller = zmq.Poller()
        poller.register(frame_subscriber, zmq.POLLIN)
        # poller.register(slice_info_subscriber, zmq.POLLIN) # Uncomment when slice_finder publishes

        current_slice_info = "No Slice Info Yet"
        last_frame_display_time = time.time()
        target_fps = 30 # Target display FPS for the visualizer window
        delay_per_frame = 1.0 / target_fps

        print(f"Listening for frames on {FRAME_PUB_URL}...")
        print(f"(Slice info from {SLICE_INFO_PUB_URL} is currently a placeholder)")
        print("Press 'q' in the window to quit.")

        while True:
            # Poll for messages with a timeout (e.g., 100ms)
            # This allows the loop to continue and check for key presses even if no new ZMQ messages
            socks = dict(poller.poll(timeout=100))

            if frame_subscriber in socks and socks[frame_subscriber] == zmq.POLLIN:
                frame_payload = frame_subscriber.recv_pyobj()
                frame_id = frame_payload.get("frame_id", "N/A")
                png_bytes = frame_payload.get("image_png")

                if png_bytes:
                    try:
                        pil_image = Image.open(io.BytesIO(png_bytes))
                        pil_image_rgb = pil_image.convert("RGB")
                        frame_bgr = np.array(pil_image_rgb)
                        # Convert RGB to BGR for OpenCV
                        frame_bgr = frame_bgr[:, :, ::-1].copy()

                        # --- Placeholder for slice information overlay ---
                        # For now, just display the last known slice info
                        cv2.putText(frame_bgr, f"Frame: {frame_id}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(frame_bgr, f"Slice: {current_slice_info}", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        # --------------------------------------------------

                        cv2.imshow(WINDOW_NAME, frame_bgr)
                        last_frame_display_time = time.time()

                    except Exception as e:
                        logging.error(f"Error processing frame {frame_id}: {e}")
            
            # Placeholder for processing slice info messages
            # if slice_info_subscriber in socks and socks[slice_info_subscriber] == zmq.POLLIN:
            #     slice_payload = slice_info_subscriber.recv_pyobj()
            #     # Example: { "frame_id": 123, "slice_id": "S-abc", "type": "update" }
            #     # This part needs to be designed based on what slice_finder will publish.
            #     fid = slice_payload.get("frame_id") 
            #     sid = slice_payload.get("slice_id")
            #     current_slice_info = f"{sid} (for frame ~{fid})"
            #     logging.info(f"Received slice update: {current_slice_info}")

            # Limit display FPS, allows window to be responsive to quit key
            # and prevents holding the GIL too much if ZMQ messages are very fast.
            time_since_last_display = time.time() - last_frame_display_time
            if time_since_last_display < delay_per_frame:
                sleep_duration = delay_per_frame - time_since_last_display
                # cv2.waitKey expects int in ms
                key = cv2.waitKey(max(1, int(sleep_duration * 1000)))
            else:
                key = cv2.waitKey(1) # Minimal wait to keep window responsive

            if key & 0xFF == ord('q'):
                logging.info("'q' pressed, exiting visualizer.")
                break

    except KeyboardInterrupt:
        logging.info("Visualizer stopped by user (Ctrl+C).")
    except Exception as e:
        logging.error(f"An unexpected error occurred in the visualizer: {e}", exc_info=True)
    finally:
        if frame_subscriber:
            frame_subscriber.close()
        if slice_info_subscriber:
            slice_info_subscriber.close()
        if context:
            context.term()
        cv2.destroyAllWindows()
        logging.info("Visualizer resources closed.")

if __name__ == "__main__":
    main()