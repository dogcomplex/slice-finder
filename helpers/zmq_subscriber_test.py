import zmq
import logging
from PIL import Image # Restored for potential display
import io # Restored for potential display

print("ZMQ Subscriber Test script starting (object mode)...")

# import 간단한_이미지_뷰어 # Placeholder for a simple image viewer if you want to see frames
# from PIL import Image # If you want to use Pillow to open/show
# import io

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_subscriber(zmq_sub_url="tcp://127.0.0.1:15556"): # Port is 15556
    print(f"run_subscriber function called with URL: {zmq_sub_url}")
    context = zmq.Context()
    print("ZMQ context created.")
    subscriber = context.socket(zmq.SUB)
    print("ZMQ SUB socket created.")
    
    # It's good practice for subscriber to try connecting for a bit if publisher isn't up yet
    # However, simple connect should work if publisher is started first or has a delay after bind.
    subscriber.connect(zmq_sub_url)
    subscriber.subscribe("")  # Subscribe to all messages

    logging.info(f"ZMQ SUB socket connected to {zmq_sub_url}")
    print(f"Listening for Python objects from {zmq_sub_url}...")
    print("Press Ctrl+C to stop.")

    frame_count = 0
    try:
        while True:
            payload = subscriber.recv_pyobj() # Restored
            frame_count += 1
            frame_id = payload.get("frame_id", "N/A")
            timestamp = payload.get("timestamp", "N/A")
            dims = payload.get("frame_dimensions", "N/A")
            image_bytes_len = len(payload.get("image_png", b""))

            print(f"Received frame object {frame_id} (Total: {frame_count}) | Timestamp: {timestamp} | Dimensions: {dims} | PNG Size: {image_bytes_len} bytes")

            # Optional: Display the image (requires a library like Pillow and a display environment)
            # if frame_count % 10 == 0: # Display every 10th frame to avoid too many windows
            #     try:
            #         image = Image.open(io.BytesIO(payload['image_png']))
            #         image.show() 
            #     except Exception as e:
            #         logging.error(f"Error displaying image: {e}")

    except KeyboardInterrupt:
        logging.info("Subscriber stopped by user.")
    except Exception as e:
        logging.error(f"Error in subscriber loop: {e}", exc_info=True)
    finally:
        subscriber.close()
        context.term()
        logging.info("ZMQ subscriber resources closed.")

if __name__ == "__main__":
    run_subscriber()