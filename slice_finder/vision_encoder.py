import onnxruntime
import numpy as np
from PIL import Image
import io
import json
import os

class VisionEncoder:
    def __init__(self, model_path: str, embedding_dim: int, preprocess_json_path: str):
        self.model_path = model_path
        self.embedding_dim = embedding_dim
        self.preprocess_json_path = preprocess_json_path

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"ONNX model not found at {self.model_path}.")
        if not os.path.exists(self.preprocess_json_path):
            raise FileNotFoundError(f"Preprocessing JSON not found at {self.preprocess_json_path}.")

        # Attempt to initialize with CUDAExecutionProvider, then CPUExecutionProvider as fallback
        preferred_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        print(f"Attempting to initialize ONNXRuntime session with providers: {preferred_providers}...")
        
        try:
            self.session = onnxruntime.InferenceSession(model_path, providers=preferred_providers)
            current_providers = self.session.get_providers()
            print(f"Successfully initialized session with providers: {current_providers}")
            if 'CUDAExecutionProvider' not in current_providers:
                print("Warning: CUDAExecutionProvider was requested but is not available. Falling back to CPU.")
            elif 'CPUExecutionProvider' in current_providers and 'CUDAExecutionProvider' in current_providers and current_providers.index('CUDAExecutionProvider') > current_providers.index('CPUExecutionProvider'):
                print("Warning: ONNXRuntime session initialized with CPUExecutionProvider despite CUDAExecutionProvider being available and listed first. This might indicate an issue or a different provider order preference by ONNXRuntime.")
        except Exception as e:
            print(f"Error initializing ONNXRuntime session with {preferred_providers}. Attempting CPU only. Error: {e}")
            try:
                self.session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
                print(f"Successfully initialized session with CPUExecutionProvider only after previous error.")
            except Exception as e_cpu:
                print(f"Error initializing ONNXRuntime session even with CPUExecutionProvider: {e_cpu}")
                raise e_cpu
        
        with open(self.preprocess_json_path, 'r') as f:
            preprocess_info = json.load(f)

        # Robustly parse input height and width
        self.input_height = 384  # Default
        self.input_width = 384   # Default

        size_config = preprocess_info.get("size")
        image_size_config = preprocess_info.get("image_size") # Common alternative key

        if isinstance(size_config, dict):
            if "height" in size_config and "width" in size_config:
                self.input_height = int(size_config["height"])
                self.input_width = int(size_config["width"])
            # Sometimes it's {"shortest_edge": N}, assuming square for now if so
            elif "shortest_edge" in size_config:
                val = int(size_config["shortest_edge"])
                self.input_height = val
                self.input_width = val
        elif isinstance(size_config, (list, tuple)) and len(size_config) == 2:
            # Assuming [height, width] or (height, width)
            self.input_height = int(size_config[0])
            self.input_width = int(size_config[1])
        elif isinstance(image_size_config, int):
             # If "image_size": N (square)
            self.input_height = image_size_config
            self.input_width = image_size_config
        elif isinstance(image_size_config, (list, tuple)) and len(image_size_config) == 2:
            self.input_height = int(image_size_config[0])
            self.input_width = int(image_size_config[1])
        elif isinstance(image_size_config, dict):
            if "height" in image_size_config and "width" in image_size_config:
                self.input_height = int(image_size_config["height"])
                self.input_width = int(image_size_config["width"])
            elif "shortest_edge" in image_size_config:
                val = int(image_size_config["shortest_edge"])
                self.input_height = val
                self.input_width = val
        else:
            print(f"Warning: Could not determine input size from 'size' or 'image_size' keys in preprocess_info. Defaulting to {self.input_height}x{self.input_width}.")
            print(f"Found preprocess_info.get('size'): {size_config}")
            print(f"Found preprocess_info.get('image_size'): {image_size_config}")

        self.mean = np.array(preprocess_info["image_mean"]).astype(np.float32) # Often "image_mean"
        self.std = np.array(preprocess_info["image_std"]).astype(np.float32)   # Often "image_std"

        # Determine interpolation method
        # Transformers often uses "resample" with an integer (e.g., 2 for BICUBIC, 3 for BILINEAR)
        resample_val = preprocess_info.get("resample")
        if resample_val == 2 or preprocess_info.get("interpolation", "").upper() == "BICUBIC":
            self.interpolation = Image.Resampling.BICUBIC
        elif resample_val == 3 or preprocess_info.get("interpolation", "").upper() == "BILINEAR":
            self.interpolation = Image.Resampling.BILINEAR
        elif resample_val == 0 or preprocess_info.get("interpolation", "").upper() == "NEAREST":
            self.interpolation = Image.Resampling.NEAREST
        # Add other PIL resample mappings if needed, e.g., LANCZOS
        else:
            print(f"Warning: Unknown resample value '{resample_val}' or interpolation string. Defaulting to BICUBIC.")
            self.interpolation = Image.Resampling.BICUBIC

        # For Xenova/siglip-base-patch16-384, ONNXRuntime expects 'pixel_values' as per error
        self.input_name = "pixel_values"
        
        # Log the actual input names from the model for debugging/confirmation
        actual_model_inputs = self.session.get_inputs()
        print(f"Model expects {len(actual_model_inputs)} input(s).")
        for i, model_input in enumerate(actual_model_inputs):
            print(f"  Input {i}: Name='{model_input.name}', Shape={model_input.shape}, Type={model_input.type}")
        if self.input_name not in [inp.name for inp in actual_model_inputs]:
            print(f"Warning: Hardcoded input_name '{self.input_name}' is not in the model's actual input names. This might lead to errors.")
            print(f"Consider using one of: {[inp.name for inp in actual_model_inputs]}")

        print(f"VisionEncoder initialized with model: {model_path}")
        print(f"Using input tensor name: '{self.input_name}'") # Log the input name being used
        print(f"Using preprocessing parameters from: {preprocess_json_path}")
        print(f"Input size set to: {self.input_height}x{self.input_width}, Mean: {self.mean.tolist()}, Std: {self.std.tolist()}, Interpolation: {self.interpolation}")
        print(f"Expected embedding dimension: {embedding_dim}")


    def _preprocess_image(self, image_data_hwc: np.ndarray) -> np.ndarray:
        """
        Preprocesses the input image (HWC numpy array).
        - Converts to PIL Image.
        - Resizes to model's expected input dimensions (384x384).
        - Converts to float32 array and scales to [0,1].
        - Normalizes using mean and std.
        - Transposes to NCHW.
        """
        if not isinstance(image_data_hwc, np.ndarray):
            raise TypeError(f"Input image_data must be a NumPy array, got {type(image_data_hwc)}")
        if image_data_hwc.ndim != 3 or image_data_hwc.shape[2] != 3:
            raise ValueError(f"Input image_data must be HWC format (height, width, 3 channels), got shape {image_data_hwc.shape}")

        image = Image.fromarray(image_data_hwc.astype(np.uint8))
        
        # Resize
        if image.size != (self.input_width, self.input_height):
            image = image.resize((self.input_width, self.input_height), resample=self.interpolation)
        
        # To numpy array and scale to [0,1]
        arr = np.array(image).astype(np.float32) / 255.0
        
        # Normalize
        arr = (arr - self.mean) / self.std
        
        # Transpose HWC to CHW and add batch dimension (NCHW)
        arr = arr.transpose(2, 0, 1)
        return np.expand_dims(arr, axis=0)


    def embed(self, image_data_hwc: np.ndarray) -> np.ndarray:
        """
        Generates an embedding for the input image data.
        image_data_hwc: A NumPy HWC array representing the image.
        """
        preprocessed_image_nchw = self._preprocess_image(image_data_hwc)
        
        dummy_input_ids = np.array([[0]], dtype=np.int64) # Shape (1, 1)
        
        input_feed = {
            self.input_name: preprocessed_image_nchw, # self.input_name is "pixel_values"
            "input_ids": dummy_input_ids
        }
        
        result = self.session.run(None, input_feed)
        
        output_names = [output.name for output in self.session.get_outputs()]
        print(f"Model produced {len(result)} output(s):")
        for i, name in enumerate(output_names):
            print(f"  Output {i}: Name='{name}', Shape={result[i].shape}, Type={result[i].dtype}")

        embedding = None
        selected_embedding_name = None

        if "image_embeds" in output_names:
            selected_embedding_name = "image_embeds"
            print(f"Found '{selected_embedding_name}' in outputs. Using it.")
            embedding = result[output_names.index(selected_embedding_name)]
        elif "vision_model_output" in output_names:
            selected_embedding_name = "vision_model_output"
            print(f"Found '{selected_embedding_name}' in outputs. Using it.")
            embedding = result[output_names.index(selected_embedding_name)]
        elif "pooler_output" in output_names:
            selected_embedding_name = "pooler_output"
            print(f"Found '{selected_embedding_name}' in outputs. Using it.")
            embedding = result[output_names.index(selected_embedding_name)]
        elif len(result) == 1:
            selected_embedding_name = output_names[0]
            print(f"Only one output found ('{selected_embedding_name}'). Using it as embedding.")
            embedding = result[0]
        elif len(result) > 1:
            print(f"Multiple outputs and no preferred name match. Looking for a suitable embedding tensor...")
            candidates_matching_dim = []
            candidate_names = []
            for i, res_tensor in enumerate(result):
                if len(res_tensor.shape) == 2 and res_tensor.shape[1] == self.embedding_dim:
                    candidates_matching_dim.append(res_tensor)
                    candidate_names.append(output_names[i])
            
            if candidates_matching_dim:
                embedding = candidates_matching_dim[0]
                selected_embedding_name = candidate_names[0]
                print(f"Found an output ('{selected_embedding_name}') with shape matching configured embedding_dim: {embedding.shape}")
            else:
                if len(result[0].shape) == 2: # Default to first 2D output if no other heuristic matches
                    embedding = result[0]
                    selected_embedding_name = output_names[0]
                    print(f"Warning: Multiple outputs, no exact match for name or dim. Using first 2D output ('{selected_embedding_name}'): {result[0].shape}")
                else:
                    raise RuntimeError(f"Could not determine the correct image embedding output from model outputs: {output_names}. First output ('{output_names[0]}') shape: {result[0].shape}")
        else:
            raise RuntimeError(f"Could not determine the correct image embedding output from model outputs: {output_names}. Result has {len(result)} items.")

        if embedding is None:
             raise RuntimeError(f"Embedding extraction failed after checking all outputs. Selected name: {selected_embedding_name}")

        # Check if the chosen embedding's dimension matches the configured one.
        # Since we agreed to use 768-D, this warning should not appear if config is also 768.
        if embedding.shape[1] != self.embedding_dim:
            print(f"Warning: Selected embedding's dimension {embedding.shape[1]} (from output '{selected_embedding_name}') does not match configured self.embedding_dim {self.embedding_dim}.")
            # No longer adjusting, just warning. The configuration should match the model's output.
            # If adjustment is needed, it implies a mismatch between config and model reality.
        
        return embedding.flatten()

if __name__ == '__main__':
    # Create dummy files for testing if they don't exist
    dummy_model_path = "models/siglip_base.onnx"
    dummy_preprocess_path = "models/siglip_preprocess.json"

    # Ensure models directory and dummy files exist for the test if not already downloaded
    os.makedirs("models", exist_ok=True)
    # (The actual test below relies on the real downloaded files, 
    #  but these checks prevent FileNotFoundError if run before download_model.py for some reason)
    if not os.path.exists(dummy_model_path):
        print(f"Warning: Dummy model path {dummy_model_path} not found. Test relies on actual downloaded model.")
    if not os.path.exists(dummy_preprocess_path):
        print(f"Warning: Dummy preprocess path {dummy_preprocess_path} not found. Test relies on actual downloaded model.")

    print("\n--- VisionEncoder Test ---")
    try:
        # Update expected embedding_dim to 768
        encoder = VisionEncoder(
            model_path=dummy_model_path,
            embedding_dim=768, # CHANGED from 256 to 768
            preprocess_json_path=dummy_preprocess_path
        )
        
        print("VisionEncoder instance created successfully.")

        # Create a dummy image (e.g., 600x800 RGB, will be resized)
        print("Creating dummy image 1...")
        dummy_image_hwc = np.random.randint(0, 256, (600, 800, 3), dtype=np.uint8)
        
        print("Calling encoder.embed() for dummy image 1...")
        embedding_vector = encoder.embed(dummy_image_hwc)
        print(f"Generated embedding shape: {embedding_vector.shape}")
        print(f"Embedding vector (first 5 values): {embedding_vector[:5]}")

        # Test with an image already at target size
        print("Creating dummy image 2 (target size)...")
        dummy_image_target_size_hwc = np.random.randint(0, 256, (384, 384, 3), dtype=np.uint8)
        print("Calling encoder.embed() for dummy image 2...")
        embedding_vector_target = encoder.embed(dummy_image_target_size_hwc)
        print(f"Generated embedding shape (target size input): {embedding_vector_target.shape}")
        print(f"Embedding vector (target size input, first 5 values): {embedding_vector_target[:5]}")
        
        print("--- VisionEncoder Test Completed Successfully ---")

    except FileNotFoundError as fnf_error:
        print(f"ERROR - FileNotFoundError: {fnf_error}")
        print("Please ensure 'models/siglip_base.onnx' and 'models/siglip_preprocess.json' have been downloaded.")
    except onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException as ort_error:
        print(f"ERROR - ONNXRuntime Exception: {ort_error}")
    except Exception as e:
        print(f"AN UNEXPECTED ERROR OCCURRED DURING VisionEncoder TEST: {e}")
        print(f"Type of error: {type(e)}")
        import traceback
        traceback.print_exc() # Print full traceback for unexpected errors 