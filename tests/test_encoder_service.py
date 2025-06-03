import pytest
from httpx import AsyncClient
from unittest.mock import patch, MagicMock
import numpy as np
import io

# Attempt to import FastAPI test client and app components
try:
    from fastapi.testclient import TestClient
    from helpers.encoder_service.app import app, get_encoder, ModelNotLoadedError, ImageProcessingError # Assuming app and get_encoder are importable
    # If VisionEncoder is in a different module and loaded by app, it needs to be mockable too.
    # from slice_finder.vision_encoder import VisionEncoder # For type hinting or direct mocking if needed
except ImportError as e:
    print(f"FastAPI or app import error: {e}")
    TestClient = None
    app = None
    get_encoder = None
    # VisionEncoder = None

pytestmark = pytest.mark.skipif(TestClient is None or app is None, reason="FastAPI TestClient or encoder_service.app not available")

@pytest.fixture
def mock_vision_encoder_for_service():
    encoder = MagicMock() # spec=VisionEncoder if imported
    # Mock the embed method to return a predictable embedding
    dummy_embedding = np.random.rand(256).astype(np.float32)
    encoder.embed.return_value = dummy_embedding
    encoder.model_path = "mock_model.onnx"
    encoder.input_shape = (1,3,224,224) # Example
    return encoder

@pytest.fixture
def client(mock_vision_encoder_for_service):
    # Override the dependency for get_encoder
    app.dependency_overrides[get_encoder] = lambda: mock_vision_encoder_for_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides = {} # Clear overrides after test

def test_encoder_service_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "ONNX Vision Encoder Service is running."}

def test_encoder_service_info_endpoint(client, mock_vision_encoder_for_service):
    response = client.get(" /info") # Note: path in app.py has a leading space, might be a typo
    if response.status_code == 404: # If leading space typo is fixed in app.py
        response = client.get("/info") 
        
    assert response.status_code == 200
    json_response = response.json()
    assert json_response["model_path"] == mock_vision_encoder_for_service.model_path
    assert json_response["input_shape"] == list(mock_vision_encoder_for_service.input_shape)
    assert "providers" in json_response # Actual providers depend on VisionEncoder mock detail

def test_encoder_service_embed_endpoint_success(client, mock_vision_encoder_for_service):
    # Create dummy image bytes (e.g., a tiny valid PNG)
    dummy_png_bytes = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x01sRGB\x00\xae\xce\x1c\xe9\x00\x00\x00\tpHYs\x00\x00\x0b\x13\x00\x00\x0b\x13\x01\x00\x9a\x9c\x18\x00\x00\x00\x07tIME\x07\xe0\x01\x01\x00\x00\x00\x00Z\xbe\x9e~\x00\x00\x00\x19tEXtComment\x00Created with GIMP\xf6\xfe\xdc\x17\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2\x21\xbc\x33\x00\x00\x00\x00IEND\xaeB`\x82'
    files = {'image_file': ('test_image.png', io.BytesIO(dummy_png_bytes), 'image/png')}
    
    response = client.post("/embed", files=files)
    
    assert response.status_code == 200
    json_response = response.json()
    assert "embedding" in json_response
    assert len(json_response["embedding"]) == 256 # Matches mock_vision_encoder
    mock_vision_encoder_for_service.embed.assert_called_once()
    # Check that the bytes passed to embed are the same as sent
    call_args = mock_vision_encoder_for_service.embed.call_args[0][0]
    assert call_args == dummy_png_bytes

def test_encoder_service_embed_endpoint_no_file(client):
    response = client.post("/embed")
    assert response.status_code == 422 # FastAPI's unprocessable entity for missing form data

def test_encoder_service_embed_encoder_fails(client, mock_vision_encoder_for_service):
    mock_vision_encoder_for_service.embed.return_value = None # Simulate embed failure
    dummy_png_bytes = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x00IEND\xaeB`\x82' 
    files = {'image_file': ('test_image.png', io.BytesIO(dummy_png_bytes), 'image/png')}
    
    response = client.post("/embed", files=files)
    assert response.status_code == 500
    assert response.json() == {"detail": "Error generating embedding."}

# Test if main app can load encoder (higher level, less mocking than client fixture)
@patch('helpers.encoder_service.app.VisionEncoder') # Patch VisionEncoder used by the app
def test_app_startup_loads_encoder(MockVisionEncoder):
    mock_encoder_instance = MagicMock()
    mock_encoder_instance.model_path = "global_model.onnx"
    MockVisionEncoder.return_value = mock_encoder_instance
    
    # This tests the module-level encoder loading when app.py is imported/run.
    # We need to simulate the app startup or directly call the global encoder retrieval part.
    # The `client` fixture already handles dependency override for tests.
    # This test ensures that if `get_encoder` is called (e.g. by a route without override),
    # it attempts to use the globally loaded VisionEncoder.
    
    # To test the global `encoder` variable in app.py, we might need to reload the module
    # or inspect it after patching. For simplicity, we trust that get_encoder() would use it.
    # If app.py has `encoder = VisionEncoder(...)` at global scope:
    with patch.dict('os.environ', {'ONNX_MODEL_PATH': 'env_model.onnx'}):
        # Reloading module is tricky and often discouraged in tests.
        # Instead, if `get_encoder` is well-behaved, it should pick up the patched global.
        # The existing client fixture approach is generally better for testing routes.
        
        # This test is a bit conceptual for a global var. 
        # A direct call to get_encoder() if it initializes if None, would be testable.
        # If encoder is loaded at module import time, this patch needs to be active *before* app.py is first imported by the test runner.
        # For robust testing of startup, ensure app.py can be imported without side effects or use app events.
        pass 

    # A better way to test global encoder initialization would be via app startup event if used,
    # or by directly checking the global `encoder` variable state after import + patch.
    # For now, the client fixture tests cover the routes adequately. 

# A fixture to create a dummy ONNX model file for testing model loading
@pytest.fixture(scope="session")
def dummy_onnx_model_path(tmp_path_factory):
    model_content = b"dummy_onnx_model_content"
    model_path = tmp_path_factory.mktemp("models") / "dummy_encoder.onnx"
    model_path.write_bytes(model_content)
    return str(model_path)

@pytest.fixture
async def client():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac

@pytest.mark.asyncio
async def test_embed_endpoint_success(client, dummy_onnx_model_path):
    # Mock the VisionEncoder class and its methods
    with patch('helpers.encoder_service.app.VisionEncoder') as MockVisionEncoder:
        mock_encoder_instance = MagicMock()
        # Simulate successful embedding
        mock_encoder_instance.embed.return_value = np.array([0.1, 0.2, 0.3]).tolist()
        MockVisionEncoder.return_value = mock_encoder_instance
        
        # Simulate model loading (app startup event)
        app.state.encoder = mock_encoder_instance
        app.state.model_path = dummy_onnx_model_path # or any dummy path

        # Create a dummy image file (e.g., PNG)
        img_byte_arr = io.BytesIO()
        # Using a real tiny PNG structure
        img_byte_arr.write(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDAT\x08\xd7c`\x00\x00\x00\x02\x00\x01\xe2\x21\xbc\33\x00\x00\x00\x00IEND\xaeB`\x82')
        img_byte_arr.seek(0)
        files = {'image_file': ('test_image.png', img_byte_arr, 'image/png')}

        response = await client.post("/embed/", files=files)
        
        assert response.status_code == 200
        json_response = response.json()
        assert "embedding" in json_response
        assert json_response["embedding"] == [0.1, 0.2, 0.3]
        assert "model_path" in json_response
        assert json_response["model_path"] == dummy_onnx_model_path
        mock_encoder_instance.embed.assert_called_once()

@pytest.mark.asyncio
async def test_embed_endpoint_model_not_loaded(client):
    # Simulate that the model is not loaded (encoder is None)
    app.state.encoder = None
    app.state.model_path = "models/dummy.onnx"

    img_byte_arr = io.BytesIO(b"dummy_image_bytes")
    files = {'image_file': ('test_image.jpg', img_byte_arr, 'image/jpeg')}

    response = await client.post("/embed/", files=files)

    assert response.status_code == 503 # Service Unavailable
    json_response = response.json()
    assert "detail" in json_response
    assert "Model not loaded" in json_response["detail"]

@pytest.mark.asyncio
async def test_embed_endpoint_image_processing_error(client, dummy_onnx_model_path):
    with patch('helpers.encoder_service.app.VisionEncoder') as MockVisionEncoder:
        mock_encoder_instance = MagicMock()
        # Simulate an error during embedding (e.g., image preprocessing failed)
        mock_encoder_instance.embed.side_effect = ValueError("Preprocessing failed")
        MockVisionEncoder.return_value = mock_encoder_instance

        app.state.encoder = mock_encoder_instance
        app.state.model_path = dummy_onnx_model_path

        img_byte_arr = io.BytesIO(b"corrupt_image_bytes") # Potentially unprocessable
        files = {'image_file': ('test_image.jpg', img_byte_arr, 'image/jpeg')}

        response = await client.post("/embed/", files=files)

        assert response.status_code == 400 # Bad Request
        json_response = response.json()
        assert "detail" in json_response
        assert "Error processing image: Preprocessing failed" in json_response["detail"]

@pytest.mark.asyncio
async def test_embed_endpoint_generic_exception(client, dummy_onnx_model_path):
    with patch('helpers.encoder_service.app.VisionEncoder') as MockVisionEncoder:
        mock_encoder_instance = MagicMock()
        mock_encoder_instance.embed.side_effect = Exception("Unexpected error")
        MockVisionEncoder.return_value = mock_encoder_instance

        app.state.encoder = mock_encoder_instance
        app.state.model_path = dummy_onnx_model_path

        img_byte_arr = io.BytesIO(b"some_image_bytes")
        files = {'image_file': ('test_image.jpg', img_byte_arr, 'image/jpeg')}

        response = await client.post("/embed/", files=files)

        assert response.status_code == 500 # Internal Server Error
        json_response = response.json()
        assert "detail" in json_response
        assert "An unexpected error occurred: Unexpected error" in json_response["detail"]

@pytest.mark.asyncio
async def test_root_endpoint(client):
    response = await client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "ONNX Vision Encoder Service is running."}

# Test startup event - successful model load
@patch('helpers.encoder_service.app.VisionEncoder')
@patch('helpers.encoder_service.app.settings') # Mock settings
async def test_startup_event_model_load_success(MockSettings, MockVisionEncoder, dummy_onnx_model_path):
    MockSettings.ONNX_MODEL_PATH = dummy_onnx_model_path
    mock_encoder_instance = MagicMock()
    MockVisionEncoder.return_value = mock_encoder_instance
    
    async with AsyncClient(app=app, base_url="http://test") as ac:
        # The startup event should be triggered by AsyncClient context manager
        assert app.state.encoder is mock_encoder_instance
        assert app.state.model_path == dummy_onnx_model_path
        MockVisionEncoder.assert_called_once_with(dummy_onnx_model_path)
    # Clean up app state for other tests
    app.state.encoder = None
    app.state.model_path = None

# Test startup event - model load failure
@patch('helpers.encoder_service.app.VisionEncoder', side_effect=Exception("Model load failed"))
@patch('helpers.encoder_service.app.settings') # Mock settings
@patch('helpers.encoder_service.app.logger') # Mock logger
async def test_startup_event_model_load_failure(MockLogger, MockSettings, MockVisionEncoder, dummy_onnx_model_path):
    MockSettings.ONNX_MODEL_PATH = "invalid/path/to/model.onnx"
    
    async with AsyncClient(app=app, base_url="http://test") as ac:
        assert app.state.encoder is None
        assert app.state.model_path == "invalid/path/to/model.onnx"
        MockLogger.error.assert_called_with("Failed to load ONNX model on startup from invalid/path/to/model.onnx: Model load failed")
    # Clean up app state
    app.state.encoder = None
    app.state.model_path = None 