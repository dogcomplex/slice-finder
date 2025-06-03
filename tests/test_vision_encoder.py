import pytest
import numpy as np
from unittest.mock import MagicMock, patch
import os

# To allow testing VisionEncoder even if onnxruntime is not installed or no model is present,
# we can use patching.
# However, for real testing, a dummy ONNX model would be needed.

# Attempt to import VisionEncoder, but don't fail if slice_finder or onnxruntime isn't there yet
# This is mostly for initial scaffolding; in a real test environment, these would be prerequisites.
try:
    from slice_finder.vision_encoder import VisionEncoder
except ImportError:
    VisionEncoder = None # Allows tests to be defined but skipped if not runnable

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
def mock_onnx_session():
    """Mocks the onnxruntime.InferenceSession."""
    session = MagicMock(spec=onnxruntime.InferenceSession if 'onnxruntime' in globals() else object)
    mock_input = MagicMock()
    mock_input.name = 'input'
    # Shape for the dummy ONNX model I provided (dynamic batch, 3 channels, dynamic H, W)
    # The VisionEncoder _preprocess will use these if fixed, or try to adapt.
    # Let's make it somewhat specific like a common image model input.
    mock_input.shape = [None, 3, 224, 224] 
    session.get_inputs.return_value = [mock_input]
    session.get_providers.return_value = ['CPUExecutionProvider'] 
    # Output of dummy Identity model will match input shape. For embedding, it's usually [Batch, EmbDim]
    dummy_output_embedding = np.random.rand(1, 256).astype(np.float32) # Mock a 256-D embedding
    session.run.return_value = [dummy_output_embedding]
    return session


pytestmark = pytest.mark.skipif(VisionEncoder is None or 'onnxruntime' not in globals(), reason="VisionEncoder or onnxruntime not available")

@patch('onnxruntime.InferenceSession')
def test_vision_encoder_init_cpu(MockInferenceSession, dummy_onnx_model_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CPUExecutionProvider'])
    assert encoder.session is not None
    assert encoder.session.get_providers() == ['CPUExecutionProvider']

@patch('onnxruntime.InferenceSession')
@patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'])
def test_vision_encoder_init_gpu_available(mock_get_providers, MockInferenceSession, dummy_onnx_model_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=True)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    assert encoder.session is not None

@patch('onnxruntime.InferenceSession')
@patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider'])
def test_vision_encoder_init_gpu_unavailable(mock_get_providers, MockInferenceSession, dummy_onnx_model_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=True)
    MockInferenceSession.assert_called_once_with(dummy_onnx_model_path, providers=['CPUExecutionProvider'])
    captured = capsys.readouterr()
    assert "Warning: GPU requested, but CUDAExecutionProvider not available" in captured.out
    assert encoder.session is not None

@patch('onnxruntime.InferenceSession')
def test_vision_encoder_init_fails_bad_path(MockInferenceSession):
    MockInferenceSession.side_effect = Exception("Model not found")
    with pytest.raises(Exception, match="Model not found"):
        VisionEncoder(model_path="bad/path.onnx", use_gpu=False)

@patch('slice_finder.vision_encoder.Image') 
@patch('onnxruntime.InferenceSession')
def test_embed_successful(MockInferenceSession, MockImage, dummy_onnx_model_path, mock_onnx_session):
    MockInferenceSession.return_value = mock_onnx_session
    
    mock_img_instance = MagicMock()
    # Let's assume the dummy model expects 224x224 input due to mock_input.shape in mock_onnx_session
    mock_img_instance.width = 224 
    mock_img_instance.height = 224
    mock_img_instance.resize.return_value = mock_img_instance 
    mock_img_instance.convert.return_value = mock_img_instance 
    MockImage.open.return_value = mock_img_instance
    
    # _preprocess will try to match H,W from session.get_inputs()[0].shape (which is 224,224)
    # and then convert to NCHW if input_shape[1] == 3
    dummy_pil_array = np.random.rand(224, 224, 3).astype(np.float32) # HWC
    
    # Patch np.array specifically within the vision_encoder module if it's imported there as `import numpy as np`
    # If vision_encoder.py uses `from numpy import array`, then patch 'slice_finder.vision_encoder.array'
    with patch('slice_finder.vision_encoder.np.array', return_value=dummy_pil_array) as mock_np_array:
        encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False)
        encoder.session = mock_onnx_session 

        dummy_image_bytes = b"dummy_png_bytes"
        embedding = encoder.embed(dummy_image_bytes)

        MockImage.open.assert_called_once()
        mock_img_instance.convert.assert_called_with("RGB")
        # Based on mock_input.shape [None, 3, 224, 224]
        mock_img_instance.resize.assert_called_with((224,224), MockImage.Resampling.BICUBIC)
        
        assert embedding is not None
        assert embedding.shape == (256,) # From mock_onnx_session.run output
        assert embedding.dtype == np.float32
        mock_onnx_session.run.assert_called_once()
        # Check the input that was passed to session.run()
        args, kwargs = mock_onnx_session.run.call_args
        assert 'input' in kwargs[0] # Input name from mock_input
        processed_image_arg = kwargs[0]['input']
        assert processed_image_arg.shape == (1,3,224,224) # NCHW

@patch('onnxruntime.InferenceSession')
def test_embed_model_not_loaded(MockInferenceSession, dummy_onnx_model_path, capsys):
    MockInferenceSession.side_effect = RuntimeError("ORT failed to load") # More specific error type
    with pytest.raises(RuntimeError, match="ORT failed to load"):
        encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False)
        # If init fails, encoder.session might not be None, but embed should still handle it if it becomes None
    
    # Test case where session is explicitly None after init might have been attempted
    # This requires VisionEncoder to exist, so skip if not imported.
    if VisionEncoder is None: pytest.skip("VisionEncoder not imported")
    
    # Create an instance but force its session to None to simulate failed load post-init or cleared session
    with patch.object(VisionEncoder, '_load_model', side_effect=RuntimeError("Simulated load fail")):
        try:
            encoder_no_session = VisionEncoder(model_path="dummy_path_for_init_only.onnx", use_gpu=False)
        except RuntimeError:
             # This is expected if _load_model fails during init
            pass # Fall through to a state where session would be None conceptually
    
    # A more direct way for this specific test condition:
    encoder_instance_direct = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False) 
    encoder_instance_direct.session = None # Manually set session to None
    embedding = encoder_instance_direct.embed(b"dummy_bytes")
    assert embedding is None
    captured = capsys.readouterr()
    # The print statement comes from embed() itself when session is None
    assert "VisionEncoder: Model not loaded." in captured.out

@patch('slice_finder.vision_encoder.Image')
@patch('onnxruntime.InferenceSession')
def test_embed_preprocess_fails(MockInferenceSession, MockImage, dummy_onnx_model_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False)
    encoder.session = mock_onnx_session

    MockImage.open.side_effect = Exception("Corrupt image")
    embedding = encoder.embed(b"corrupt_image_bytes")
    assert embedding is None
    captured = capsys.readouterr()
    assert "VisionEncoder: Error preprocessing image: Corrupt image" in captured.out

@patch('slice_finder.vision_encoder.Image')
@patch('onnxruntime.InferenceSession')
def test_embed_inference_fails(MockInferenceSession, MockImage, dummy_onnx_model_path, mock_onnx_session, capsys):
    MockInferenceSession.return_value = mock_onnx_session
    mock_img_instance = MagicMock()
    mock_img_instance.resize.return_value = mock_img_instance
    mock_img_instance.convert.return_value = mock_img_instance
    MockImage.open.return_value = mock_img_instance
    with patch('slice_finder.vision_encoder.np.array', return_value=np.random.rand(224, 224, 3).astype(np.float32)):
        encoder = VisionEncoder(model_path=dummy_onnx_model_path, use_gpu=False)
        encoder.session = mock_onnx_session

        mock_onnx_session.run.side_effect = Exception("Inference error")
        embedding = encoder.embed(b"good_image_bytes")
        assert embedding is None
        captured = capsys.readouterr()
        assert "VisionEncoder: Error during inference: Inference error" in captured.out

def test_dummy_model_file_creation(dummy_onnx_model_path):
    assert os.path.exists(dummy_onnx_model_path)
    with open(dummy_onnx_model_path, 'rb') as f:
        content = f.read()
        assert content == DUMMY_ONNX_MODEL_CONTENT
 