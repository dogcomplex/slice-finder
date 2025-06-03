import argparse
import time
import json
from pyboy import PyBoy
import zmq
from PIL import Image
import io
import logging
import sys # For sys.exit
import numpy as np

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PyBoyFramePublisher:
    def __init__(self, rom_path, zmq_pub_url, target_fps=60, pyboy_kwargs_str=None, frame_skip=0, resize_to_str=None, init_state_path=None, show_gui=False):
        self.rom_path = rom_path
        self.zmq_pub_url = zmq_pub_url
        logging.info(f"PyBoyFramePublisher using ZMQ URL: {self.zmq_pub_url}")
        self.target_fps = target_fps
        self.pyboy_kwargs = self._parse_pyboy_kwargs(pyboy_kwargs_str)
        self.frame_skip = frame_skip
        self.resize_to = self._parse_resize_to(resize_to_str)
        self.init_state_path = init_state_path
        self.show_gui = show_gui
        
        self.pyboy = None
        self.context = None
        self.sender = None
        self.frame_count_processed = 0 # Frames actually processed and sent
        self.frame_count_skipped = 0 # Frames skipped due to frame_skip

        self._initialize_pyboy()
        self._initialize_zmq()

    def _parse_pyboy_kwargs(self, kwargs_str):
        if kwargs_str:
            try:
                return json.loads(kwargs_str)
            except json.JSONDecodeError as e:
                logging.warning(f"Invalid JSON for pyboy_kwargs: {kwargs_str}. Error: {e}. Using default PyBoy init.")
                return {}
        return {}

    def _parse_resize_to(self, resize_str):
        if resize_str:
            try:
                w, h = map(int, resize_str.lower().split('x'))
                return (w, h)
            except ValueError:
                logging.warning(f"Invalid resize format: {resize_str}. Expected WxH (e.g., 160x144). No resizing will be applied.")
        return None

    def _initialize_pyboy(self):
        try:
            window_mode = 'SDL2' if self.show_gui else 'null'
            logging.info(f"Initializing PyBoy with window mode: {window_mode}")
            # Using PyBoy 2.x API (version 2.6.0 detected)
            merged_kwargs = {
                'window': window_mode, # Use determined window mode
                **self.pyboy_kwargs
            }
            self.pyboy = PyBoy(self.rom_path, **merged_kwargs)
            logging.info(f"PyBoy initialized with ROM: {self.rom_path}, kwargs: {merged_kwargs}")

            if self.init_state_path:
                try:
                    with open(self.init_state_path, "rb") as f:
                        self.pyboy.load_state(f)
                    logging.info(f"Loaded initial state from: {self.init_state_path}")
                except FileNotFoundError:
                    logging.error(f"Initial state file not found: {self.init_state_path}. Starting ROM without loading state.")
                except Exception as e:
                    logging.error(f"Failed to load initial state from {self.init_state_path}: {e}. Starting ROM without loading state.")

        except Exception as e:
            logging.error(f"Failed to initialize PyBoy with ROM {self.rom_path}: {e}")
            raise

    def _initialize_zmq(self):
        self.context = zmq.Context()
        self.sender = self.context.socket(zmq.PUB)
        # Add a short delay before binding, similar to the minimal publisher test success
        time.sleep(0.5) 
        try:
            self.sender.bind(self.zmq_pub_url)
            logging.info(f"ZMQ PUB socket bound to {self.zmq_pub_url}")
        except zmq.error.ZMQError as e:
            logging.error(f"Could not bind ZMQ PUB socket to {self.zmq_pub_url}: {e}")
            raise

    def run(self):
        if not self.pyboy or not self.sender:
            logging.error("PyBoy or ZMQ sender not initialized. Cannot run.")
            return

        internal_frame_counter = 0
        delay_per_frame = 1.0 / self.target_fps if self.target_fps > 0 else 0
        logging.info("PyBoyFramePublisher run loop starting...")
        try:
            # Loop while PyBoy is ticking (game is running)
            while self.pyboy.tick():
                loop_start_time = time.time()

                if internal_frame_counter % (self.frame_skip + 1) == 0:
                    # Using the PyBoy 2.x method for screen capture
                    try:
                        frame_np = self.pyboy.screen.ndarray
                    except AttributeError as e:
                        logging.error(f"Failed to get screen via self.pyboy.screen.ndarray: {e}. This is unexpected for PyBoy 2.x.")
                        break # Exit loop if we can't get frames
                    
                    original_dims = frame_np.shape # (H, W, C)

                    try:
                        img = Image.fromarray(frame_np, 'RGB')
                        
                        if self.resize_to:
                            img = img.resize(self.resize_to, Image.Resampling.LANCZOS)
                            current_dims = (self.resize_to[1], self.resize_to[0], 3) # H, W, C for numpy-like shape
                        else:
                            current_dims = original_dims

                        img_byte_arr = io.BytesIO()
                        img.save(img_byte_arr, format='PNG')
                        img_bytes = img_byte_arr.getvalue()
                        
                        payload = {
                            "frame_id": self.frame_count_processed,
                            "image_png": img_bytes,
                            "timestamp": time.time(),
                            "source_type": "pyboy",
                            "frame_dimensions": current_dims
                        }
                        logging.info(f"Attempting to send_pyobj for frame_id: {self.frame_count_processed} (Payload size: {len(str(payload))} approx chars, PNG size: {len(img_bytes)} bytes)")
                        self.sender.send_pyobj(payload) # Restored
                        logging.info(f"Successfully sent_pyobj for frame_id: {self.frame_count_processed}") 
                        self.frame_count_processed += 1
                    except Exception as e:
                        logging.error(f"Error processing or sending frame {self.frame_count_processed} with send_pyobj: {e}", exc_info=True) # Added exc_info=True
                else:
                    self.frame_count_skipped +=1
                
                internal_frame_counter += 1

                if delay_per_frame > 0:
                    loop_time = time.time() - loop_start_time
                    sleep_duration = delay_per_frame - loop_time
                    if sleep_duration > 0:
                        time.sleep(sleep_duration)
        except Exception as e:
            logging.error(f"Error in PyBoyFramePublisher run loop: {e}", exc_info=True)
        finally:
            self.close()

    def close(self):
        logging.info("Closing PyBoyFramePublisher resources.")
        if self.pyboy:
            self.pyboy.stop()
            self.pyboy = None
        if self.sender:
            # Ensure the linger is set to 0 so the socket closes immediately and doesn't block.
            # This is important if there are pending messages that haven't been sent due to HWM or other issues.
            try:
                if not self.sender.closed:
                    self.sender.close(linger=0) 
            except Exception as e:
                logging.error(f"Error closing ZMQ sender: {e}")
            self.sender = None
        if self.context:
            try:
                if not self.context.closed:
                     self.context.term()
            except Exception as e:
                logging.error(f"Error terminating ZMQ context: {e}")
            self.context = None
        logging.info(f"Frames processed: {self.frame_count_processed}, Frames skipped: {self.frame_count_skipped}")

def main():
    parser = argparse.ArgumentParser(description="PyBoy frame capture utility for Slice-Finder.")
    parser.add_argument("--rom_path", type=str, required=True, help="Path to the Game Boy ROM file.")
    # Defaulting to the working port 15556
    parser.add_argument("--zmq_pub_url", type=str, default="tcp://127.0.0.1:15556", help="ZMQ PUB socket URL (e.g., tcp://127.0.0.1:15556 or ipc:///tmp/pyboy_frames).")
    parser.add_argument("--fps", type=int, default=10, help="Target frames per second for publishing. PyBoy runs at 60 FPS; this can be used with frame_skip or for timed sending.")
    parser.add_argument("--pyboy_kwargs", type=str, default=None, help="JSON string for PyBoy init kwargs. Example: '{\"sound\": false, \"scale\": 2}'. Default window_type is headless.")
    parser.add_argument("--frame_skip", type=int, default=0, help="Number of frames to skip between captures (0 means process every frame).")
    parser.add_argument("--resize_to", type=str, default=None, help="Target resolution WxH (e.g., 160x144). If not set, uses original.")
    parser.add_argument("--init_state_path", type=str, default=None, help="Path to an initial .state file to load after PyBoy initialization.")
    parser.add_argument("--gui", action='store_true', help="Show the PyBoy game window (uses SDL2).")
    
    args = parser.parse_args()
    # Ensure the ZMQ URL from args is also updated if it was the old default
    if "5556" in args.zmq_pub_url and "15556" not in args.zmq_pub_url:
        args.zmq_pub_url = args.zmq_pub_url.replace("5556", "15556")
        logging.warning(f"Old ZMQ port 5556 detected in args, changed to 15556. Final URL: {args.zmq_pub_url}")

    publisher = None
    try:
        publisher = PyBoyFramePublisher(
            rom_path=args.rom_path, 
            zmq_pub_url=args.zmq_pub_url, 
            target_fps=args.fps, 
            pyboy_kwargs_str=args.pyboy_kwargs, 
            frame_skip=args.frame_skip, 
            resize_to_str=args.resize_to, 
            init_state_path=args.init_state_path,
            show_gui=args.gui
        )
        publisher.run()
    except ImportError as e:
        err_msg = f"ImportError: {e}. PyBoy might not be installed. Please install it with 'pip install pyboy'."
        logging.error(err_msg)
        print(err_msg, file=sys.stderr) 
        sys.exit(1)
    except Exception as e:
        err_msg = f"An critical error occurred in main: {e}"
        logging.error(err_msg, exc_info=True) # Added exc_info=True
        print(err_msg, file=sys.stderr)
        sys.exit(1)
    finally: 
        if publisher:
            # publisher.close() # close() is now called within run()'s finally block or if run() completes
            pass # run() method handles its own cleanup robustly.

if __name__ == "__main__":
    main() 