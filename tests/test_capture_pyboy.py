import pytest
from unittest.mock import patch, MagicMock, call
import argparse
import numpy as np
import zmq
import io
from PIL import Image

from helpers.capture_pyboy import PyBoyFramePublisher, main as capture_pyboy_main

pytestmark = pytest.mark.skipif(capture_pyboy_main is None, reason="helpers.capture_pyboy components not available or dependencies missing (e.g., pyboy, Pillow, zmq)")

@pytest.fixture
def mock_dependencies_capture_pyboy():
    with patch('helpers.capture_pyboy.PyBoy') as mock_pyboy_constructor, \
         patch('helpers.capture_pyboy.Image') as mock_pil_image, \
         patch('helpers.capture_pyboy.zmq.Context') as mock_zmq_context, \
         patch('helpers.capture_pyboy.io.BytesIO') as mock_bytes_io, \
         patch('time.sleep') as mock_sleep:

        mock_socket = MagicMock()
        mock_zmq_context.return_value.socket.return_value = mock_socket

        mock_pyboy_instance = MagicMock()
        mock_screen_manager = MagicMock()
        mock_screen = MagicMock()
        tick_count = 0
        def tick_side_effect():
            nonlocal tick_count
            tick_count += 1
            if tick_count > 3:
                return True
            return False
        mock_pyboy_instance.tick.side_effect = tick_side_effect
        mock_screen.screen_ndarray.return_value = np.zeros((144, 160, 3), dtype=np.uint8)
        mock_screen_manager.screen.return_value = mock_screen
        mock_pyboy_instance.botsupport_manager.return_value = mock_screen_manager
        mock_pyboy_constructor.return_value = mock_pyboy_instance

        mock_pil_img_instance = MagicMock()
        mock_pil_img_instance.save.return_value = None
        mock_pil_image.fromarray.return_value = mock_pil_img_instance

        mock_bytes_io_instance = MagicMock()
        mock_bytes_io_instance.getvalue.return_value = b'fake_pyboy_png_bytes'
        mock_bytes_io.return_value = mock_bytes_io_instance

        yield {
            'PyBoy': mock_pyboy_constructor,
            'Image': mock_pil_image,
            'zmq_socket': mock_socket,
            'BytesIO': mock_bytes_io,
            'sleep': mock_sleep,
            'pyboy_instance': mock_pyboy_instance
        }

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main_loop(mock_parse_args, mock_dependencies_capture_pyboy):
    mock_parse_args.return_value = argparse.Namespace(
        rom_path="test.gb",
        fps=60,
        zmq_pub_url="tcp://127.0.0.1:5557",
        pyboy_kwargs=None,
        frame_skip=0,
        resize_to=None
    )
    with patch('helpers.capture_pyboy.PyBoyFramePublisher') as MockPublisher:
        mock_publisher_instance = MockPublisher.return_value
        mock_publisher_instance.run.return_value = None

        try:
            capture_pyboy_main()
        except SystemExit as e:
            if e.code == 1:
                pytest.fail(f"capture_pyboy_main exited with error code {e.code}")

        MockPublisher.assert_called_once_with(
            rom_path="test.gb",
            zmq_pub_url="tcp://127.0.0.1:5557",
            target_fps=60,
            pyboy_kwargs_str=None,
            frame_skip=0,
            resize_to_str=None
        )
        mock_publisher_instance.run.assert_called_once()
        mock_publisher_instance.close.assert_called_once()

@patch('helpers.capture_pyboy.argparse.ArgumentParser.parse_args')
@patch('helpers.capture_pyboy.PyBoy', side_effect=ImportError("Mocked PyBoy not installed"))
def test_capture_pyboy_pyboy_not_installed(mock_pyboy_import_error, mock_parse_args, capsys):
    mock_parse_args.return_value = argparse.Namespace(
        rom_path="test.gb",
        zmq_pub_url="tcp://127.0.0.1:5557",
        fps=60,
        pyboy_kwargs=None,
        frame_skip=0,
        resize_to=None
    )
    with pytest.raises(SystemExit) as e:
        capture_pyboy_main()
    assert e.value.code == 1
    captured = capsys.readouterr()
    assert "ImportError: Mocked PyBoy not installed. PyBoy might not be installed." in captured.err

@pytest.fixture
def mock_pyboy_instance():
    """Fixture to create a mock PyBoy instance."""
    pyboy_mock = MagicMock()
    pyboy_mock.botsupport_manager.return_value.screen.return_value.screen_ndarray.return_value = np.zeros((144, 160, 3), dtype=np.uint8)
    # Simulate game running for a few ticks then stopping
    pyboy_mock.tick.side_effect = [False, False, False, True] 
    return pyboy_mock

@pytest.fixture
def mock_zmq_socket():
    """Fixture to create a mock ZMQ PUB socket."""
    socket_mock = MagicMock()
    return socket_mock

@pytest.fixture
def mock_zmq_context(mock_zmq_socket):
    """Fixture to create a mock ZMQ context that returns the mock_zmq_socket."""
    context_mock = MagicMock()
    context_mock.socket.return_value = mock_zmq_socket # This will be our sender
    return context_mock

@patch('helpers.capture_pyboy.zmq.Context')
@patch('helpers.capture_pyboy.PyBoy')
def test_pyboy_frame_publisher_initialization(MockPyBoy, mock_zmq_context):
    mock_pyboy_instance = MagicMock()
    MockPyBoy.return_value = mock_pyboy_instance
    mock_socket = MagicMock()
    mock_zmq_context.return_value.socket.return_value = mock_socket

    publisher = PyBoyFramePublisher(
        rom_path="dummy.gb",
        zmq_pub_url="tcp://127.0.0.1:5555",
        target_fps=60,
        pyboy_kwargs_str=None,
        frame_skip=0,
        resize_to_str=None
    )
    assert publisher.rom_path == "dummy.gb"
    assert publisher.zmq_pub_url == "tcp://127.0.0.1:5555"
    MockPyBoy.assert_called_once_with("dummy.gb", window_type="headless")
    mock_zmq_context.return_value.socket.assert_called_once_with(zmq.PUB)
    mock_socket.bind.assert_called_once_with("tcp://127.0.0.1:5555")
    publisher.close()
    mock_socket.close.assert_called_once()
    mock_zmq_context.return_value.term.assert_called_once()

@patch('helpers.capture_pyboy.zmq.Context')
@patch('helpers.capture_pyboy.Image')
@patch('helpers.capture_pyboy.PyBoy')
@patch('helpers.capture_pyboy.io.BytesIO')
def test_pyboy_frame_publisher_with_resize(MockBytesIO, MockPyBoy, MockImage, mock_zmq_context):
    mock_pyboy_instance = MagicMock()
    MockPyBoy.return_value = mock_pyboy_instance
    mock_socket = MagicMock()
    mock_zmq_context.return_value.socket.return_value = mock_socket

    mock_pil_image_instance = MagicMock()
    MockImage.fromarray.return_value = mock_pil_image_instance
    mock_pil_image_instance.resize.return_value = mock_pil_image_instance

    mock_bytes_io_instance = MagicMock()
    MockBytesIO.return_value = mock_bytes_io_instance
    mock_bytes_io_instance.getvalue.return_value = b"resized_bytes_from_save"

    publisher = PyBoyFramePublisher(
        rom_path="dummy.gb",
        zmq_pub_url="tcp://127.0.0.1:5555",
        target_fps=60,
        pyboy_kwargs_str=None,
        frame_skip=0,
        resize_to_str="100x90"
    )
    assert publisher.resize_to == (100, 90)
    MockPyBoy.assert_called_once_with("dummy.gb", window_type="headless")

    mock_screen_ndarray = np.zeros((144, 160, 3), dtype=np.uint8)
    mock_pyboy_instance.botsupport_manager().screen().screen_ndarray.return_value = mock_screen_ndarray
    mock_pyboy_instance.tick.side_effect = [False, True]

    publisher.run()

    MockImage.fromarray.assert_called_once_with(mock_screen_ndarray, 'RGB')
    mock_pil_image_instance.resize.assert_called_once_with((100, 90), MockImage.Resampling.LANCZOS)
    
    MockBytesIO.assert_called_once_with()
    mock_pil_image_instance.save.assert_called_once_with(mock_bytes_io_instance, format='PNG')
    mock_bytes_io_instance.getvalue.assert_called_once_with()

    mock_socket.send_pyobj.assert_called_once()
    args_call, _ = mock_socket.send_pyobj.call_args
    sent_obj = args_call[0]
    assert sent_obj['image_png'] == b"resized_bytes_from_save"
    assert 'frame_dimensions' in sent_obj
    assert sent_obj['frame_dimensions'] == (90, 100, 3)

    publisher.close()

@patch('helpers.capture_pyboy.PyBoyFramePublisher')
@patch('argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main(mock_parse_args, MockPyBoyFramePublisher):
    mock_args = argparse.Namespace(
        rom_path="test.gb",
        zmq_pub_url="tcp://*:12345",
        pyboy_kwargs='{"speed": 2}',
        frame_skip=5,
        resize_to="320x240",
        fps=30
    )
    mock_parse_args.return_value = mock_args
    
    mock_publisher_instance = MockPyBoyFramePublisher.return_value
    
    capture_pyboy_main()
    
    MockPyBoyFramePublisher.assert_called_once_with(
        rom_path="test.gb",
        zmq_pub_url="tcp://*:12345",
        pyboy_kwargs_str='{"speed": 2}',
        frame_skip=5,
        resize_to_str="320x240",
        target_fps=30
    )
    mock_publisher_instance.run.assert_called_once()

@patch('helpers.capture_pyboy.PyBoyFramePublisher')
@patch('argparse.ArgumentParser.parse_args')
def test_capture_pyboy_main_pyboy_kwargs_none(mock_parse_args, MockPyBoyFramePublisher):
    mock_args = argparse.Namespace(
        rom_path="test.gb",
        zmq_pub_url="tcp://*:12345",
        pyboy_kwargs=None, 
        frame_skip=0,
        resize_to=None,
        fps=30
    )
    mock_parse_args.return_value = mock_args
    
    capture_pyboy_main()
    
    MockPyBoyFramePublisher.assert_called_once_with(
        rom_path="test.gb",
        zmq_pub_url="tcp://*:12345",
        pyboy_kwargs_str=None,
        frame_skip=0,
        resize_to_str=None,
        target_fps=30
    )

def test_pyboy_kwargs_parsing():
    with patch('helpers.capture_pyboy.zmq.Context'), patch('helpers.capture_pyboy.PyBoy'):
        publisher = PyBoyFramePublisher("dummy.gb", "tcp://localhost:5555", pyboy_kwargs_str='{"sound": false, "scale": 2}')
        assert publisher.pyboy_kwargs == {"sound": False, "scale": 2}

        publisher_invalid_json = PyBoyFramePublisher("dummy.gb", "tcp://localhost:5555", pyboy_kwargs_str='not_json')
        assert publisher_invalid_json.pyboy_kwargs == {} 

        publisher_none = PyBoyFramePublisher("dummy.gb", "tcp://localhost:5555", pyboy_kwargs_str=None)
        assert publisher_none.pyboy_kwargs == {}

@patch('helpers.capture_pyboy.zmq.Context')
def test_pyboy_initialization_failure(mock_zmq_context_constructor):
    with patch('helpers.capture_pyboy.PyBoy', side_effect=Exception("PyBoy init failed")):
        with pytest.raises(Exception, match="PyBoy init failed"):
            PyBoyFramePublisher(
                rom_path="invalid_rom.gb", 
                zmq_pub_url="tcp://localhost:1234",
                target_fps=30
            )

@patch('argparse.ArgumentParser.parse_args')
@patch('helpers.capture_pyboy.PyBoyFramePublisher', side_effect=Exception("Failed to init publisher"))
def test_capture_pyboy_main_publisher_init_error(mock_publisher_constructor, mock_parse_args, capsys):
    mock_parse_args.return_value = argparse.Namespace(
        rom_path="test.gb",
        zmq_pub_url="tcp://*:12345",
        fps=30,
        pyboy_kwargs=None,
        frame_skip=0,
        resize_to=None
    )
    with pytest.raises(SystemExit) as e:
        capture_pyboy_main()
    assert e.value.code == 1
    captured = capsys.readouterr()
    assert "An critical error occurred: Failed to init publisher" in captured.err 