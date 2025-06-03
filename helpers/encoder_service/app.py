import argparse
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import onnxruntime
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Global variable for ONNX session and model path
onnx_session = None
model_path_g = "models/siglip_base.onnx" # Default, will be overridden

def load_model(model_path: str):
    global onnx_session, model_path_g
    try:
        # TODO: Add GPU provider options if onnxruntime-gpu is used.
        # providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if onnxruntime.get_device() == 'GPU' else ['CPUExecutionProvider']
        # Consider making providers configurable or auto-detected.
        onnx_session = onnxruntime.InferenceSession(model_path) #, providers=providers)
        model_path_g = model_path
        print(f"ONNX model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading ONNX model from {model_path}: {e}")
        onnx_session = None

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocesses the input image (PNG/JPEG bytes) to the format expected by SigLIP.
    This is a placeholder and needs to be adapted to the specific SigLIP model's requirements.
    Typically: decode, resize, normalize, and CHW format.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Example preprocessing for a hypothetical SigLIP model:
        # target_size = (224, 224) # Or whatever the model expects
        # image = image.resize(target_size, Image.Resampling.BICUBIC)
        # img_np = np.array(image).astype(np.float32)
        # img_np = img_np / 255.0 # Normalize to 0-1
        # # (H, W, C) to (C, H, W)
        # img_np = np.transpose(img_np, (2, 0, 1))
        # # Add batch dimension: (1, C, H, W)
        # img_np = np.expand_dims(img_np, axis=0)
        
        # Placeholder: Assuming the model takes a (1, 256, 256, 3) FP32 input for example
        # This MUST be replaced with actual SigLIP preprocessing steps.
        # For now, let's resize to a fixed size and keep it HWC, common for some ONNX models.
        image = image.resize((256, 256), Image.Resampling.BICUBIC)
        img_np = np.array(image).astype(np.float32)
        img_np = np.expand_dims(img_np, axis=0) # Add batch dimension -> (1, H, W, C)
        return img_np
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise ValueError("Invalid image data or preprocessing failed")

@app.post("/embed")
async def embed_image(file: UploadFile = File(...)):
    global onnx_session
    if onnx_session is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded. Service unavailable."})

    try:
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        
        input_name = onnx_session.get_inputs()[0].name
        # Assuming the model has one output, the embedding vector
        # output_name = onnx_session.get_outputs()[0].name 
        # Some models might have multiple outputs, e.g. [embedding, logit_scale]
        # For SigLIP, it's often just the image embedding.
        
        # Run inference
        # result = onnx_session.run([output_name], {input_name: processed_image})
        # embedding = result[0].flatten().tolist() # Flatten and convert to list

        # Placeholder: a dummy embedding if actual inference is not set up
        # Actual SigLIP models output embeddings of size like 256, 384, 768 etc.
        # This needs to match the model.
        # For example, if SigLIP-Base outputs 256-D embeddings:
        # embedding = np.random.rand(1, 256).astype(np.float32)
        
        # Corrected inference call:
        result = onnx_session.run(None, {input_name: processed_image})
        # Assuming the first output is the embedding. This might need adjustment.
        embedding = result[0].flatten().tolist()

        if not isinstance(embedding, list) or not all(isinstance(x, (int, float)) for x in embedding):
            raise ValueError("Embedding generation failed or returned non-numeric data")
            
        #The spec says 256-D, ensure this matches the actual model output.
        # if len(embedding) != 256:
        #     print(f"Warning: Embedding dimension is {len(embedding)}, expected 256.")

        return {"embedding": embedding}
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"error": str(ve)})
    except Exception as e:
        print(f"Error during embedding: {e}")
        return JSONResponse(status_code=500, content={"error": "Internal server error during embedding.", "details": str(e)})

@app.get("/health")
async def health_check():
    if onnx_session is not None:
        return {"status": "OK", "model_path": model_path_g}
    else:
        return JSONResponse(status_code=503, content={"status": "Service Unavailable", "error": "Model not loaded"})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FastAPI ONNX Embedding Microservice")
    parser.add_argument("--model", type=str, default="models/siglip_base.onnx", help="Path to the ONNX model file.")
    parser.add_argument("--port", type=int, default=9000, help="Port to run the service on.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind the service to.")
    args = parser.parse_args()

    load_model(args.model) # Load model at startup

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port) 