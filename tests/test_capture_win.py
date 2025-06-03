import pytest
from unittest.mock import patch, MagicMock
import argparse

# Attempt to import the script's main function or relevant parts
try:
    from helpers.capture_win import main as capture_win_main, get_window_handle, capture_and_send
    # If main directly calls capture_and_send, we might not need to import capture_and_send separately for main test.
except ImportError as e:
    print(f"capture_win import error: {e}")
    capture_win_main = None
    get_window_handle = None
    capture_and_send = None

pytestmark = pytest.mark.skipif(capture_win_main is None, reason="helpers.capture_win components not available or dependencies missing (e.g., mss, Pillow, pywin32, zmq)")

@pytest.fixture
def mock_dependencies_capture_win():
    with patch('helpers.capture_win.mss.mss') as mock_mss_constructor, \
         patch('helpers.capture_win.Image') as mock_pil_image, \
         patch('helpers.capture_win.zmq.Context') as mock_zmq_context, \
         patch('helpers.capture_win.win32gui') as mock_win32gui, \
         patch('helpers.capture_win.win32process') as mock_win32process, \
         patch('helpers.capture_win.psutil') as mock_psutil, \
         patch('time.sleep') as mock_sleep: # To speed up loops
        
        # Mock ZMQ context and socket
        mock_socket = MagicMock()
        mock_zmq_context.return_value.socket.return_value = mock_socket

        # Mock MSS
        mock_sct_instance = MagicMock()
        mock_sct_instance.grab.return_value = MagicMock() # Grab returns a mock that can be .rgb, .size
        mock_sct_instance.grab.return_value.rgb = b'rgb_bytes'
        mock_sct_instance.grab.return_value.size = (800,600)
        mock_mss_constructor.return_value.__enter__.return_value = mock_sct_instance # For context manager

        # Mock PIL Image
        mock_pil_img_instance = MagicMock()
        mock_pil_img_instance.resize.return_value = mock_pil_img_instance
        mock_pil_img_instance.tobytes.return_value = b'fake_png_bytes'
        mock_pil_image.frombytes.return_value = mock_pil_img_instance
        # Use actual Pillow constants if available, otherwise mock them.
        try:
            from PIL import Image as PILImageReal
            mock_pil_image.BICUBIC = PILImageReal.BICUBIC
            mock_pil_image.Resampling.BICUBIC = PILImageReal.Resampling.BICUBIC
        except ImportError:
            mock_pil_image.BICUBIC = 'dummy_bicubic_flag' 
            mock_pil_image.Resampling = MagicMock()
            mock_pil_image.Resampling.BICUBIC = 'dummy_bicubic_flag'

        # Mock win32gui for window finding
        mock_win32gui.EnumWindows.side_effect = lambda callback, extra: callback(12345, extra) # Simulate one window
        mock_win32gui.GetWindowText.return_value = "Test Window Title"
        mock_win32gui.GetClassName.return_value = "TestWindowClass"
        mock_win32gui.GetClientRect.return_value = (0, 0, 800, 600) # left, top, right, bottom

        yield {
            'mss': mock_mss_constructor,
            'Image': mock_pil_image,
            'zmq_socket': mock_socket,
            'win32gui': mock_win32gui,
            'psutil': mock_psutil,
            'sleep': mock_sleep
        }

def test_capture_win_arg_parsing():
    # Test with minimal args
    with patch('argparse.ArgumentParser.parse_args') as mock_parse_args:
        mock_parse_args.return_value = argparse.Namespace(
            title="Test Window", fps=30, outpipe="tcp://127.0.0.1:5555", 
            force_res=None, list_windows=False, monitor=1, pid=None, exe_name=None
        )
        # This test focuses on parsing, not the main loop. 
        # We can call a part of main or main and expect it to try to use these args.
        # For now, just check if parse_args would have been called correctly if main was run.
        # A more direct test of main() is complex due to its infinite loop.
        # Instead, we can test capture_and_send with parsed args.
        args = mock_parse_args.return_value
        assert args.title == "Test Window"
        assert args.fps == 30
        assert args.outpipe == "tcp://127.0.0.1:5555"

@patch('helpers.capture_win.get_window_handle', return_value=12345) # Mock successful window find
def test_capture_and_send_loop_runs(mock_get_handle, mock_dependencies_capture_win):
    args = argparse.Namespace(
        title="Test Window", fps=1, outpipe="tcp://*:5556", 
        force_res="100x100", list_windows=False, monitor=1, pid=None, exe_name=None
    )
    # Limit the loop for testing using a side_effect on something inside the loop
    # Here, let's make sct.grab raise an exception after a few calls
    mock_sct = mock_dependencies_capture_win['mss'].return_value.__enter__.return_value
    call_count = 0
    def grab_side_effect(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count > 2:
            raise StopIteration # Custom exception to break the loop
        grab_result = MagicMock()
        grab_result.rgb = b'bytes' 
        grab_result.size = (800,600)
        return grab_result

    mock_sct.grab.side_effect = grab_side_effect

    with pytest.raises(StopIteration): # Expect our custom exception
        capture_and_send(args, mock_dependencies_capture_win['zmq_socket'])

    assert call_count > 1 # Ensure it ran at least once before stopping
    mock_get_handle.assert_called_with(args.title, args.exe_name, args.pid)
    # Check if images were processed and sent
    mock_pil_img_instance = mock_dependencies_capture_win['Image'].frombytes.return_value
    mock_pil_img_instance.resize.assert_called_with((100,100), mock_dependencies_capture_win['Image'].Resampling.BICUBIC)
    # mock_pil_img_instance.save.assert_called() # .save(io.BytesIO...)
    mock_dependencies_capture_win['zmq_socket'].send_pyobj.assert_called()
    # Check number of calls based on loop limit
    assert mock_dependencies_capture_win['zmq_socket'].send_pyobj.call_count == 2


def test_get_window_handle_by_title(mock_dependencies_capture_win):
    mock_win32gui = mock_dependencies_capture_win['win32gui']
    hwnd = get_window_handle(title_substring="Test Window", exe_name=None, pid=None)
    assert hwnd == 12345
    mock_win32gui.EnumWindows.assert_called_once()
    mock_win32gui.GetWindowText.assert_called_with(12345)

def test_get_window_handle_not_found(mock_dependencies_capture_win):
    mock_win32gui = mock_dependencies_capture_win['win32gui']
    mock_win32gui.GetWindowText.return_value = "Other Window"
    hwnd = get_window_handle(title_substring="NonExistent", exe_name=None, pid=None)
    assert hwnd is None

# Test the main function execution path (very high level)
@patch('helpers.capture_win.argparse.ArgumentParser.parse_args')
@patch('helpers.capture_win.capture_and_send') # Mock the core loop function
@patch('helpers.capture_win.get_window_handle')
@patch('helpers.capture_win.win32gui.EnumWindows') # For list_windows
def test_capture_win_main_list_windows(mock_enum_windows, mock_get_handle, mock_capture_send, mock_parse_args, mock_dependencies_capture_win):
    mock_parse_args.return_value = argparse.Namespace(
        title=None, fps=30, outpipe="tcp://127.0.0.1:5555", 
        force_res=None, list_windows=True, monitor=1, pid=None, exe_name=None
    )
    # Mock EnumWindows to call the callback once for list_windows
    def enum_windows_side_effect(callback, extra_arg):
        callback(12345, extra_arg)
        return None
    mock_dependencies_capture_win['win32gui'].EnumWindows.side_effect = enum_windows_side_effect
    mock_dependencies_capture_win['win32gui'].GetWindowText.return_value = "Listable Window"

    capture_win_main() # Call the main function
    
    mock_dependencies_capture_win['win32gui'].EnumWindows.assert_called_once()
    mock_capture_send.assert_not_called() # Should not start capture if list_windows is True

@patch('helpers.capture_win.argparse.ArgumentParser.parse_args')
@patch('helpers.capture_win.capture_and_send')
@patch('helpers.capture_win.get_window_handle', return_value=None) # Window not found
def test_capture_win_main_window_not_found(mock_get_handle, mock_capture_send, mock_parse_args, mock_dependencies_capture_win):
    mock_parse_args.return_value = argparse.Namespace(
        title="FindMe", fps=30, outpipe="tcp://127.0.0.1:5555", 
        force_res=None, list_windows=False, monitor=1, pid=None, exe_name=None
    )
    with pytest.raises(SystemExit): # Expect sys.exit when window not found
        capture_win_main()
    mock_get_handle.assert_called_with("FindMe", None, None)
    mock_capture_send.assert_not_called() 