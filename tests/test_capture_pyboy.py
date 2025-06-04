import pytest
from unittest.mock import patch, MagicMock, call
import argparse
import numpy as np
import zmq
import io
from PIL import Image

from helpers.capture_pyboy import main as capture_pyboy_main

pytestmark = pytest.mark.skipif(capture_pyboy_main is None, reason="helpers.capture_pyboy components not available or dependencies missing (e.g., pyboy, Pillow, zmq)")

@pytest.fixture
def mock_dependencies_for_main():
    with patch('helpers.capture_pyboy.PyBoy') as mock_pyboy_constructor, \
         patch('helpers.capture_pyboy.Image') as mock_pil_image, \
         patch('helpers.capture_pyboy.zmq.Context') as mock_zmq_context, \
         patch('helpers.capture_pyboy.io.BytesIO') as mock_bytes_io, \
         patch('helpers.capture_pyboy.time.sleep') as mock_sleep, \
         patch('helpers.capture_pyboy.logging') as mock_logging:

        mock_socket_instance = MagicMock()
        mock_zmq_context_instance = MagicMock()
        mock_zmq_context_instance.socket.return_value = mock_socket_instance
        mock_zmq_context.return_value = mock_zmq_context_instance

        mock_pyboy_instance = MagicMock()
        mock_screen = MagicMock()
        tick_effects = [True, True, True, False] 
        mock_pyboy_instance.tick.side_effect = tick_effects
        mock_screen.ndarray = np.zeros((144, 160, 3), dtype=np.uint8)
        mock_pyboy_instance.screen = mock_screen
        mock_pyboy_constructor.return_value = mock_pyboy_instance

        mock_pil_img_instance = MagicMock()
        mock_pil_img_instance.save.return_value = None
        mock_pil_image.fromarray.return_value = mock_pil_img_instance

        mock_bytes_io_instance = MagicMock()
        mock_bytes_io_instance.getvalue.return_value = b'fake_pyboy_png_bytes'
        mock_bytes_io.return_value = mock_bytes_io_instance

        yield {
            'PyBoy_constructor': mock_pyboy_constructor,
            'Image_module': mock_pil_image,
            'zmq_context_constructor': mock_zmq_context,
            'zmq_socket_instance': mock_socket_instance,
            'BytesIO_constructor': mock_bytes_io,
            'sleep_func': mock_sleep,
            'pyboy_instance': mock_pyboy_instance,
            'logging_module': mock_logging
        }

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main_execution_flow(mock_parse_args, mock_dependencies_for_main):
    mock_parse_args.return_value = argparse.Namespace(
        rom_path="test.gb",
        fps=0,
        frame_pub_url="tcp://127.0.0.1:5557",
        headless=True,
        init_state_path=None
    )
    
    capture_pyboy_main(
        rom_path=mock_parse_args.return_value.rom_path,
        frame_pub_url=mock_parse_args.return_value.frame_pub_url,
        headless=mock_parse_args.return_value.headless,
        init_state_path=mock_parse_args.return_value.init_state_path,
        target_fps=mock_parse_args.return_value.fps
    )

    mock_dependencies_for_main['PyBoy_constructor'].assert_called_once_with(
        "test.gb", window="null", scale=3, debug=False, sound=False
    )
    mock_dependencies_for_main['zmq_context_constructor'].assert_called_once()
    mock_dependencies_for_main['zmq_socket_instance'].bind.assert_called_once_with("tcp://127.0.0.1:5557")
    
    assert mock_dependencies_for_main['pyboy_instance'].tick.call_count == 4

    assert mock_dependencies_for_main['zmq_socket_instance'].send_pyobj.call_count == 3
    sent_payload = mock_dependencies_for_main['zmq_socket_instance'].send_pyobj.call_args_list[0][0][0]
    assert sent_payload['frame_id'] == 1
    assert sent_payload['image_png'] == b'fake_pyboy_png_bytes'

    mock_dependencies_for_main['pyboy_instance'].stop.assert_called_once()
    mock_dependencies_for_main['zmq_socket_instance'].close.assert_called_once()
    mock_dependencies_for_main['zmq_context_constructor'].return_value.term.assert_called_once()

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
@patch('helpers.capture_pyboy.PyBoy', side_effect=ImportError("Mocked PyBoy not installed"))
def test_capture_pyboy_pyboy_not_installed(mock_pyboy_import_error, mock_parse_args, capsys):
    pytest.skip("Test logic needs review due to PyBoy import at module level in helpers.capture_pyboy")

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main_args_passing(mock_parse_args, mock_dependencies_for_main):
    mock_args = argparse.Namespace(
        rom_path="specific_rom.gb",
        frame_pub_url="tcp://*:9999",
        headless=False,
        init_state_path="mystate.state",
        fps=15
    )
    mock_parse_args.return_value = mock_args
    
    with patch('builtins.open', new_callable=MagicMock) as mock_open_file:
        mock_file_handle = MagicMock()
        mock_open_file.return_value.__enter__.return_value = mock_file_handle

        capture_pyboy_main(
            rom_path=mock_args.rom_path,
            frame_pub_url=mock_args.frame_pub_url,
            headless=mock_args.headless,
            init_state_path=mock_args.init_state_path,
            target_fps=mock_args.fps
        )
    
    mock_dependencies_for_main['PyBoy_constructor'].assert_called_once_with(
        "specific_rom.gb", window="SDL2", scale=3, debug=False, sound=False
    )
    mock_dependencies_for_main['zmq_socket_instance'].bind.assert_called_once_with("tcp://*:9999")
    mock_dependencies_for_main['pyboy_instance'].load_state.assert_called_once()
    mock_dependencies_for_main['pyboy_instance'].set_emulation_speed.assert_called_with(1)

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
@patch('builtins.open', new_callable=MagicMock)
def test_capture_pyboy_main_state_loading(mock_open_file, mock_parse_args, mock_dependencies_for_main):
    mock_args = argparse.Namespace(
        rom_path="test.gb", frame_pub_url="tcp://*:1234", headless=True, 
        init_state_path="path/to/game.state", target_fps=30
    )
    mock_parse_args.return_value = mock_args
    mock_file_handle = MagicMock()
    mock_open_file.return_value.__enter__.return_value = mock_file_handle

    capture_pyboy_main(**vars(mock_args))

    mock_open_file.assert_called_once_with("path/to/game.state", "rb")
    mock_dependencies_for_main['pyboy_instance'].load_state.assert_called_once_with(mock_file_handle)

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main_state_loading_file_not_found(mock_parse_args, mock_dependencies_for_main):
    mock_args = argparse.Namespace(
        rom_path="test.gb", frame_pub_url="tcp://*:1234", headless=True, 
        init_state_path="non_existent.state", target_fps=30
    )
    mock_parse_args.return_value = mock_args
    
    with patch('builtins.open', side_effect=FileNotFoundError) as mock_open_raising_error:
        capture_pyboy_main(**vars(mock_args))
        mock_dependencies_for_main['pyboy_instance'].load_state.assert_not_called()
        mock_dependencies_for_main['logging_module'].warning.assert_any_call(
            "Initial state file not found: non_existent.state. Starting ROM without loading state."
        ) 