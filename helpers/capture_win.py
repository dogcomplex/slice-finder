import argparse
import time
import mss
import mss.tools
from PIL import Image
import psutil # To find window by title (alternative to pywin32 for basic cases)
import pywin32 # For more robust window handling if needed, e.g. GetClientRect
import win32gui # For GetClientRect
import zmq # Or any other IPC/networking library (e.g., redis, nats)

def get_window_rect(window_title):
    """Gets the bounding box of a window by its title."""
    try:
        hwnd = win32gui.FindWindow(None, window_title)
        if hwnd:
            rect = win32gui.GetClientRect(hwnd)
            left, top, right, bottom = win32gui.ClientToScreen(hwnd, (rect[0], rect[1]))[0], \
                                     win32gui.ClientToScreen(hwnd, (rect[0], rect[1]))[1], \
                                     win32gui.ClientToScreen(hwnd, (rect[2], rect[3]))[0], \
                                     win32gui.ClientToScreen(hwnd, (rect[2], rect[3]))[1]
            # Adjust for window chrome if GetClientRect is used; GetWindowRect might be simpler
            # For now, assume ClientToScreen gives screen coordinates directly usable by mss
            # Note: This might need refinement depending on how GetClientRect and ClientToScreen interact
            # with window borders and title bars. For a simple client area, it might be okay.
            # A more robust way for the whole window including chrome:
            # if hwnd:
            #    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            #    return {"left": left, "top": top, "width": right - left, "height": bottom - top}

            # Using GetWindowRect for the entire window, including title bar and borders
            app_rect = win32gui.GetWindowRect(hwnd)
            return {"left": app_rect[0], "top": app_rect[1], "width": app_rect[2] - app_rect[0], "height": app_rect[3] - app_rect[1]}

    except Exception as e:
        print(f"Error getting window rect for title '{window_title}': {e}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Windows screen capture utility for Slice-Finder.")
    parser.add_argument("--title", type=str, required=True, help="Title of the window to capture.")
    parser.add_argument("--fps", type=int, default=30, help="Target frames per second.")
    parser.add_argument("--outpipe", type=str, required=True, help="Output pipe URI (e.g., tcp://127.0.0.1:5555 or zmq://127.0.0.1:5555).")
    parser.add_argument("--force_res", type=str, default=None, help="Force resize to WxH (e.g., 800x600).")
    # Not using --pid as per original document, but could be an alternative to --title
    # parser.add_argument("--pid", type=int, help="PID of the process to capture (finds main window).")

    args = parser.parse_args()

    target_resolution = None
    if args.force_res:
        try:
            w, h = map(int, args.force_res.split('x'))
            target_resolution = (w, h)
        except ValueError:
            print(f"Invalid resolution format: {args.force_res}. Use WxH (e.g., 800x600).")
            return

    # Initialize ZMQ publisher
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    
    # Check if outpipe starts with zmq:// and remove it for bind
    bind_address = args.outpipe
    if bind_address.startswith("zmq://"):
        bind_address = bind_address[len("zmq://"):]
    elif bind_address.startswith("tcp://"): # mss example used tcp, so accommodate
         bind_address = args.outpipe # ZMQ can bind to tcp://

    try:
        socket.bind(bind_address)
        print(f"Capture stream publishing on {args.outpipe} (bound to {bind_address})")
    except zmq.error.ZMQError as e:
        print(f"Could not bind ZMQ PUB socket to {bind_address}: {e}")
        print("Please ensure the address is valid and the port is not in use.")
        return

    frame_id = 0
    delay = 1.0 / args.fps

    with mss.mss() as sct:
        while True:
            start_time = time.time()

            capture_rect = get_window_rect(args.title)
            if not capture_rect:
                print(f"Window with title '{args.title}' not found. Retrying...")
                time.sleep(1)
                continue
            
            # Grab data
            sct_img = sct.grab(capture_rect)

            # Create an Image
            img = Image.frombytes("RGB", (sct_img.width, sct_img.height), sct_img.rgb)

            if target_resolution:
                img = img.resize(target_resolution, Image.Resampling.BICUBIC)
            
            # Convert to PNG bytes (or desired format)
            # For simplicity, sending as PNG bytes. Could also send raw RGB and dimensions.
            import io
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='PNG')
            img_bytes = img_byte_arr.getvalue()

            payload = {
                "frame_id": frame_id,
                "image_png": img_bytes, # Sending as bytes
                "timestamp": time.time()
            }
            
            # For ZMQ, need to send topic and then data for PUB/SUB
            # Using "frames.raw" as the topic, as per Slice-Finder input spec
            socket.send_multipart([b"frames.raw", zmq.utils.jsonapi.dumps(payload)])
            
            # print(f"Sent frame {frame_id} ({img.width}x{img.height})") # Debug
            frame_id += 1

            elapsed_time = time.time() - start_time
            sleep_duration = delay - elapsed_time
            if sleep_duration > 0:
                time.sleep(sleep_duration)

if __name__ == "__main__":
    main() 