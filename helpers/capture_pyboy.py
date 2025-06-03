import time
import zmq
import argparse
from pyboy import PyBoy
import numpy as np
from PIL import Image
import io
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

DEFAULT_ROM_PATH = "roms/pokemon_red.gb"
DEFAULT_FRAME_PUB_URL = "tcp://*:15556"
TARGET_FPS_DEFAULT = 30

def main(rom_path: str, frame_pub_url: str, headless: bool, init_state_path: str | None, target_fps: float):
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    try:
        publisher.bind(frame_pub_url)
        logging.info(f"Frame publisher bound to {frame_pub_url}")
    except zmq.ZMQError as e:
        logging.error(f"Failed to bind ZMQ publisher to {frame_pub_url}: {e}")
        logging.error("Ensure the port is not already in use.")
        return

    pyboy_kwargs = {
        'window': "null" if headless else "SDL2", 
        'scale': 3,
        'debug': False,
        'sound': False
    }
    pyboy = PyBoy(rom_path, **pyboy_kwargs)
    # For GUI, set_emulation_speed(1) is normal. For headless, speed 0 is max.
    pyboy.set_emulation_speed(1 if not headless else 0)

    if init_state_path:
        try:
            with open(init_state_path, "rb") as f:
                pyboy.load_state(f)
            logging.info(f"Loaded initial state from: {init_state_path}")
        except FileNotFoundError:
            logging.warning(f"Initial state file not found: {init_state_path}. Starting ROM without loading state.")
        except Exception as e:
            logging.error(f"Failed to load initial state from {init_state_path}: {e}. Starting ROM without loading state.")

    frame_id_counter = 0
    last_frame_sent_time = time.monotonic()
    frame_interval = 1.0 / target_fps if target_fps > 0 else 0

    logging.info("PyBoy initialized. Starting frame capture loop...")
    if not headless:
        logging.info("PyBoy window is active. Game inputs enabled. Sending frames continuously.")
        logging.info(f"  Target FPS for sending: ~{target_fps}.")
        logging.info("  Use window's close button, or Ctrl+C in console to quit.")
    else:
        logging.info(f"Running in headless mode. Target FPS for sending: ~{target_fps}.")

    try:
        while True:
            current_monotonic_time = time.monotonic()
            
            # tick() processes events and advances emulator. Returns False if quit.
            if not pyboy.tick(): 
                logging.info("Emulator quit (tick() returned False). Shutting down.")
                break

            # Determine if we should send a frame based on FPS limiting
            if frame_interval == 0 or (current_monotonic_time - last_frame_sent_time >= frame_interval):
                # Time to send a frame
                last_frame_sent_time = current_monotonic_time 
                frame_id_counter += 1
                game_frame_np = None
                try:
                    # Common for PyBoy 1.x with numpy support
                    game_frame_np = pyboy.screen.ndarray 
                except AttributeError:
                    logging.warning("pyboy.screen.ndarray not found. This PyBoy version might be very old or configured differently.")
                    # Add other fallbacks if necessary, e.g. pyboy.screen_image() then convert PIL to numpy
                    # For now, we'll skip frame if primary method fails.
                    pass # Allow loop to continue, will try next tick
                except Exception as e:
                    logging.error(f"Error capturing frame via pyboy.screen.ndarray: {e}. Skipping frame.")
                    pass # Allow loop to continue
                
                if game_frame_np is not None:
                    try:
                        pil_image = Image.fromarray(game_frame_np)
                        img_byte_arr = io.BytesIO()
                        pil_image.save(img_byte_arr, format='PNG')
                        png_bytes = img_byte_arr.getvalue()

                        payload = {
                            "frame_id": frame_id_counter,
                            "image_png": png_bytes,
                            "timestamp": time.time()
                        }
                        publisher.send_pyobj(payload)
                        logging.debug(f"Sent frame {frame_id_counter}")
                        if headless and frame_id_counter % 300 == 0:
                            logging.info(f"Headless: Sent {frame_id_counter} frames.")
                    except Exception as e:
                        logging.error(f"Error processing or sending frame {frame_id_counter}: {e}")
                else:
                    if not headless: # Only log missing frame data frequently if in GUI to avoid spamming headless
                        logging.debug("Frame data was None after capture attempt.")
            
            # If not headless (GUI mode), and not enough time passed for FPS limit, 
            # we still want the game to feel responsive if user is playing.
            # The tick() already happened. A small sleep prevents 100% CPU if game is static.
            if not headless:
                 # If FPS is high (low interval), this sleep is minimal. If FPS is low, this prevents busy wait.
                sleep_for_gui_responsiveness = 0.001 
                time.sleep(sleep_for_gui_responsiveness) 
            elif headless and frame_interval > 0:
                # Headless mode with FPS target: sleep if we are ahead of schedule for next send
                time_to_next_frame = last_frame_sent_time + frame_interval - time.monotonic()
                if time_to_next_frame > 0.001: 
                    time.sleep(time_to_next_frame)
            # If headless and frame_interval is 0 (max speed), no sleep.

    except KeyboardInterrupt:
        logging.info("Capture script shutting down (KeyboardInterrupt)...")
    except Exception as e:
        logging.error(f"Error in capture loop: {e}", exc_info=True)
    finally:
        logging.info("Cleaning up capture resources...")
        pyboy.stop()
        publisher.close()
        context.term()
        logging.info("Capture script stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyBoy Frame Capture for Slice-Finder.")
    parser.add_argument("--rom_path", type=str, default=DEFAULT_ROM_PATH, help=f"Path to the Game Boy ROM file. Default: {DEFAULT_ROM_PATH}")
    parser.add_version = '1.1'
    parser.add_argument("--frame_pub_url", type=str, default=DEFAULT_FRAME_PUB_URL, help=f"ZMQ PUB URL for frames. Default: {DEFAULT_FRAME_PUB_URL}")
    parser.add_argument("--headless", action="store_true", help="Run PyBoy in headless mode. Default is GUI.")
    parser.add_argument("--fps", type=float, default=TARGET_FPS_DEFAULT, help=f"Target FPS for sending frames. 0 for max speed. Default: {TARGET_FPS_DEFAULT}")
    parser.add_argument("--init_state_path", type=str, default=None, help="Path to an initial .state file to load after PyBoy initialization.")

    args = parser.parse_args()
    
    main(args.rom_path, args.frame_pub_url, args.headless, args.init_state_path, args.fps)
