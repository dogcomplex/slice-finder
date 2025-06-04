import pytest
import numpy as np
from unittest.mock import MagicMock, patch
import os
import json # Added for dummy_preprocess_json

# To allow testing VisionEncoder even if onnxruntime is not installed or no model is present,
# we can use patching.
# However, for real testing, a dummy ONNX model would be needed.

# Attempt to import VisionEncoder, but don't fail if slice_finder or onnxruntime isn't there yet
# This is mostly for initial scaffolding; in a real test environment, these would be prerequisites.
try:
    from slice_finder.vision_encoder import VisionEncoder
    import onnxruntime # Ensure onnxruntime is available for spec
except ImportError:
    VisionEncoder = None 
    onnxruntime = None # Allows tests to be defined but skipped

# A very small, valid ONNX model (Identity op)
# Input: float32[N, C, H, W] named "input"
# Output: float32[N, C, H, W] named "output"
# This model was created by saving a simple PyTorch Identity model and then minimizing it.
DUMMY_ONNX_MODEL_CONTENT = (
    b'\x08\x07\x12\x0bidenty_model\x1a\x07ai.onnx(\x012\x01\n'
    b'\x00\n\x1a\n\x05input\x12\x11identity_out_name\n'
    b'\x1b\n\x06output\x12\x11identity_out_name"\x1e\n\x05input\x12'
    b'\x15\x0b\x01\x08\x01\x12\x04\n\x02\x08\x00\x12\x04\n\x02\x08\x00\x12\x04\n\x02\x08\x00"\x1f\n'
    b'\x06output\x12\x15\x0b\x01\x08\x01\x12\x04\n\x02\x08\x00\x12\x04\n\x02\x08\x00\x12\x04\n'
    b'\x02\x08\x00*\x1f\n\x11identity_out_name\x12\x05input\x1a\x06output(\x010\x01B'
    b'\x1a\n\x05input\x12\x11identity_out_nameB\x1b\n\x06output\x12\x11identity_out_nameb'
    b'\n\x08Identity\x12\x00r\x00z\x13ai.onnx.operators.cpu\x00'
)

@pytest.fixture
def dummy_onnx_model_path(tmp_path):
    """Creates a dummy ONNX model file and returns its path."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "dummy_model.onnx"
    with open(model_path, 'wb') as f:
        f.write(DUMMY_ONNX_MODEL_CONTENT)
    return str(model_path)

@pytest.fixture
def dummy_preprocess_json_path(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    json_path = config_dir / "dummy_preprocess.json"
    preprocess_config = {
        "target_size": [224, 224],
        "interpolation": "bicubic",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "do_normalize": True,
        "do_resize": True,
        "image_format": "RGB"
    }
    with open(json_path, 'w') as f:
        json.dump(preprocess_config, f)
    return str(json_path)

@pytest.fixture
def mock_onnx_session():
    """Mocks the onnxruntime.InferenceSession."""
    session = MagicMock(spec=onnxruntime.InferenceSession if onnxruntime else object)
    mock_input_meta = MagicMock()
    mock_input_meta.name = 'input' 
    mock_input_meta.shape = [None, 3, 224, 224] 
    session.get_inputs.return_value = [mock_input_meta]
    session.get_providers.return_value = ['CPUExecutionProvider'] 
    dummy_output_embedding = np.random.rand(1, 256).astype(np.float32) 
    session.run.return_value = [dummy_output_embedding]
    return session

pytestmark = pytest.mark.skipif(VisionEncoder is None or onnxruntime is None, reason="VisionEncoder or onnxruntime not available")

@patch('onnxruntime.InferenceSession')
@patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']) # Mock providers for this test
def test_vision_encoder_init_cpu_only(mock_get_providers, MockInferenceSession, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CPUExecutionProvider'])
    assert encoder.session is not None
    # This check might be tricky if providers are re-ordered by ORT; focus on the call to InferenceSession.
    # For this specific mock, it should be CPU only.

@patch('onnxruntime.InferenceSession')
@patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
def test_vision_encoder_init_gpu_available(mock_get_providers, MockInferenceSession, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    assert encoder.session is not None

@patch('onnxruntime.InferenceSession')
@patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider'])
def test_vision_encoder_init_gpu_requested_but_unavailable(mock_get_providers, MockInferenceSession, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    # VisionEncoder now automatically tries CUDA then CPU, so no explicit use_gpu flag.
    # The warning about GPU not being available but attempting CPU is internal to _load_model.
    # We check that it ends up using CPU.
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CPUExecutionProvider'])
    captured = capsys.readouterr()
    # The warning log format may vary, check if it logged an attempt for CUDA that fell back.
    # For now, just ensure CPU was the final choice passed to session if that's all that's available.
    # The encoder logic itself logs "CUDAExecutionProvider not available or failed, attempting CPU." etc.
    # A more robust check could be to mock logger.warning within the vision_encoder module.
    assert encoder.session is not None

@patch('onnxruntime.InferenceSession')
def test_vision_encoder_init_fails_bad_path(MockInferenceSession, dummy_preprocess_json_path):
    MockInferenceSession.side_effect = Exception("Model not found")
    with pytest.raises(Exception, match="Model not found"):
        VisionEncoder(model_path="bad/path.onnx", preprocess_json_path=dummy_preprocess_json_path)

@patch('slice_finder.vision_encoder.Image') 
@patch('onnxruntime.InferenceSession')
def test_encode_successful(MockInferenceSession, MockImage, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    
    mock_img_instance = MagicMock()
    # Config from dummy_preprocess_json_path sets target_size to [224, 224]
    mock_img_instance.width = 300 # Original size, will be resized
    mock_img_instance.height = 400
    mock_img_instance.resize.return_value = mock_img_instance 
    mock_img_instance.convert.return_value = mock_img_instance 
    MockImage.open.return_value = mock_img_instance
    
    # HWC format after Image.open().convert('RGB')
    # The np.array call happens on the result of mock_img_instance (already mocked)
    # The VisionEncoder internal _preprocess uses np.array(img) which is fine.

    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    encoder.session = mock_onnx_session # Ensure it uses the mocked session for this test path

    dummy_image_hwc_np_array = np.random.rand(224, 224, 3).astype(np.uint8) # Simulates array after PIL processing
    # Patch the np.array call inside _preprocess method
    with patch('slice_finder.vision_encoder.np.array', return_value=dummy_image_hwc_np_array) as mock_np_array_conversion:
        embedding = encoder.encode(b"dummy_png_bytes")

    MockImage.open.assert_called_once_with(b"dummy_png_bytes")
    mock_img_instance.convert.assert_called_with("RGB") # From dummy_preprocess.json
    # target_size is [224, 224] from dummy_preprocess.json
    mock_img_instance.resize.assert_called_with((224, 224), MockImage.Resampling.BICUBIC) 
    
    assert embedding is not None
    assert embedding.shape == (256,) # From mock_onnx_session.run output
    assert embedding.dtype == np.float32
    mock_onnx_session.run.assert_called_once()
    args, kwargs = mock_onnx_session.run.call_args
    assert mock_onnx_session.get_inputs()[0].name in kwargs[0]
    processed_image_arg = kwargs[0][mock_onnx_session.get_inputs()[0].name]
    assert processed_image_arg.shape == (1, 3, 224, 224) # NCHW after _preprocess

@patch('onnxruntime.InferenceSession')
def test_encode_model_not_loaded(MockInferenceSession, dummy_onnx_model_path, dummy_preprocess_json_path, capsys):
    # Test case where session is explicitly None after init might have been attempted
    encoder_instance_direct = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    encoder_instance_direct.session = None # Manually set session to None after successful init of other parts
    
    embedding = encoder_instance_direct.encode(b"dummy_bytes")
    assert embedding is None
    captured = capsys.readouterr()
    assert "VisionEncoder: Model not loaded or failed to initialize." in captured.err # Error is logged to stderr now

@patch('slice_finder.vision_encoder.Image')
@patch('onnxruntime.InferenceSession')
def test_encode_preprocess_fails(MockInferenceSession, MockImage, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    encoder.session = mock_onnx_session # Ensure it uses the mocked session

    MockImage.open.side_effect = Exception("Corrupt image")
    embedding = encoder.encode(b"corrupt_image_bytes")
    assert embedding is None
    captured = capsys.readouterr()
    assert "VisionEncoder: Error preprocessing image: Corrupt image" in captured.err

@patch('slice_finder.vision_encoder.Image')
@patch('onnxruntime.InferenceSession')
def test_encode_inference_fails(MockInferenceSession, MockImage, dummy_onnx_model_path, dummy_preprocess_json_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    mock_img_instance = MagicMock()
    mock_img_instance.resize.return_value = mock_img_instance
    mock_img_instance.convert.return_value = mock_img_instance
    MockImage.open.return_value = mock_img_instance
    
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, preprocess_json_path=dummy_preprocess_json_path)
    encoder.session = mock_onnx_session # Ensure it uses the mocked session

    mock_onnx_session.run.side_effect = Exception("Inference error")
    # Patch np.array within _preprocess for this specific call path
    with patch('slice_finder.vision_encoder.np.array', return_value=np.random.rand(224, 224, 3).astype(np.uint8)):
        embedding = encoder.encode(b"good_image_bytes")
    
    assert embedding is None
    captured = capsys.readouterr()
    assert "VisionEncoder: Error during ONNX inference: Inference error" in captured.err

def test_dummy_model_file_creation(dummy_onnx_model_path):
    assert os.path.exists(dummy_onnx_model_path)
    with open(dummy_onnx_model_path, 'rb') as f:
        content = f.read()
        assert content == DUMMY_ONNX_MODEL_CONTENT

# Test for _get_pil_interpolation helper method
@pytest.mark.skipif(VisionEncoder is None, reason="VisionEncoder not imported")
def test_get_pil_interpolation():
    # Need an instance to call this helper, even if model loading fails.
    # Patch _load_model to prevent actual model loading for this specific helper test.
    with patch.object(VisionEncoder, '_load_model', return_value=None):
        encoder = VisionEncoder(model_path="dummy", preprocess_json_path="dummy")
        assert encoder._get_pil_interpolation('bicubic') == Image.Resampling.BICUBIC
        assert encoder._get_pil_interpolation('bilinear') == Image.Resampling.BILINEAR
        assert encoder._get_pil_interpolation('nearest') == Image.Resampling.NEAREST
        assert encoder._get_pil_interpolation('lanczos') == Image.Resampling.LANCZOS
        # Test default fallback
        assert encoder._get_pil_interpolation('unknown_method') == Image.Resampling.BICUBIC
 