# test_onnx_import.py
import sys # For platform check

try:
    import onnxruntime
    print(f"ONNX Runtime version: {onnxruntime.__version__}")
    print(f"Available ONNX Runtime providers: {onnxruntime.get_available_providers()}")
    print(f"System platform: {sys.platform}")
    print(f"Python executable: {sys.executable}")

    # Test CPU provider
    print("\nAttempting to test CPUExecutionProvider...")
    cpu_provider_ok = False
    try:
        # This will fail to load the model but tests if the provider can be initialized
        onnxruntime.InferenceSession("non_existent_model.onnx", providers=['CPUExecutionProvider'])
    except onnxruntime.capi.onnxruntime_pybind11_state.NoSuchFile as e:
        print(f"CPUExecutionProvider: Successfully initialized and attempted model load (failed as expected with NoSuchFile): {e}")
        cpu_provider_ok = True
    except Exception as e:
        print(f"CPUExecutionProvider: Error during initialization or model load attempt: {e} (Type: {type(e)})")
    print(f"CPU Provider Test Result: {'OK' if cpu_provider_ok else 'FAIL'}")

    # Test CUDA provider explicitly if 'CUDAExecutionProvider' is listed
    cuda_provider_ok = False
    if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
        print("\nAttempting to test CUDAExecutionProvider...")
        try:
            # This will fail to load the model but tests if the provider can be initialized
            onnxruntime.InferenceSession("non_existent_model.onnx", providers=['CUDAExecutionProvider'])
        except onnxruntime.capi.onnxruntime_pybind11_state.NoSuchFile as e:
            print(f"CUDAExecutionProvider: Successfully initialized and attempted model load (failed as expected with NoSuchFile): {e}")
            cuda_provider_ok = True
        except Exception as e:
            print(f"CUDAExecutionProvider: Error during initialization or model load attempt: {e} (Type: {type(e)})")
        print(f"CUDA Provider Test Result: {'OK' if cuda_provider_ok else 'FAIL'}")
    else:
        print("\nCUDAExecutionProvider not in available providers list. Skipping CUDA test.")

except ImportError as e:
    print(f"Failed to import ONNX Runtime: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e} (Type: {type(e)})")
