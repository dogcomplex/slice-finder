#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

# --- Configuration ---
# Determine the correct home directory
if [ -n "$SUDO_USER" ]; then
    USER_HOME=$(getent passwd "$SUDO_USER" | cut -d: -f6)
else
    USER_HOME="${HOME}"
fi

# Path to the directory where you extracted the cuDNN archive
# IMPORTANT: Update this if your extracted directory name is different!
CUDNN_EXTRACTED_DIR="${USER_HOME}/cudnn-linux-x86_64-9.10.1.4_cuda12-archive"

# Path to your CUDA Toolkit installation in WSL
CUDA_TOOLKIT_BIN_DIR="/usr/local/cuda-12.0/bin" # For nvcc, already in PATH
TARGET_CUDA_LIB_DIR="/usr/local/cuda-12.0/lib64" # Exists and in LD_LIBRARY_PATH
TARGET_CUDA_INCLUDE_DIR="/usr/include" # Adjusted based on find results for cuda.h

# --- Sanity Checks ---
if [ ! -d "${CUDNN_EXTRACTED_DIR}" ]; then
    echo "Error: cuDNN extracted directory not found: ${CUDNN_EXTRACTED_DIR}"
    echo "Please download and extract the cuDNN archive (e.g., cudnn-linux-x86_64-9.10.1.4_cuda12-archive.tar.xz) into your home directory first."
    exit 1
fi

if [ ! -d "${CUDNN_EXTRACTED_DIR}/lib" ]; then
    echo "Error: 'lib' subdirectory not found in ${CUDNN_EXTRACTED_DIR}"
    exit 1
fi

if [ ! -d "${CUDNN_EXTRACTED_DIR}/include" ]; then
    echo "Error: 'include' subdirectory not found in ${CUDNN_EXTRACTED_DIR}"
    exit 1
fi

if [ ! -d "${TARGET_CUDA_LIB_DIR}" ]; then
    echo "Error: CUDA lib directory not found: ${TARGET_CUDA_LIB_DIR}"
    echo "Please ensure CUDA Toolkit 12.0 libraries are correctly placed."
    exit 1
fi

if [ ! -d "${TARGET_CUDA_INCLUDE_DIR}" ]; then # This directory should always exist
    echo "Error: System include directory not found: ${TARGET_CUDA_INCLUDE_DIR}"
    echo "This is highly unusual. Please check your WSL/Linux installation."
    exit 1
fi

echo "--- Starting cuDNN Setup for WSL ---"
echo "Using cuDNN from: ${CUDNN_EXTRACTED_DIR}"
echo "Targeting CUDA libs at: ${TARGET_CUDA_LIB_DIR}"
echo "Targeting CUDA includes at: ${TARGET_CUDA_INCLUDE_DIR}"

# --- Copy Library Files ---
echo "Copying cuDNN library files to ${TARGET_CUDA_LIB_DIR}..."
# Copy all specific versioned .so files (e.g., libcudnn_*.so.9.10.1)
# Using find to handle potential variations and ensure we only copy files
find "${CUDNN_EXTRACTED_DIR}/lib" -maxdepth 1 -type f -name 'libcudnn*.so.9.10.1' -exec cp {} "${TARGET_CUDA_LIB_DIR}/" \;
echo "Library files copied."

# --- Create Symlinks ---
echo "Creating symlinks in ${TARGET_CUDA_LIB_DIR}..."
cd "${TARGET_CUDA_LIB_DIR}"

# Create the .so.9 links from .so.9.10.1
# Example: libcudnn.so.9 -> libcudnn.so.9.10.1
echo "Creating *.so.9 symlinks..."
for file_abs_path in ${TARGET_CUDA_LIB_DIR}/libcudnn*.so.9.10.1; do
    if [ -f "$file_abs_path" ]; then
        file_basename=$(basename "$file_abs_path")
        link_name_v9="${file_basename%.so.9.10.1}.so.9"
        echo "  Linking ${link_name_v9} -> ${file_basename}"
        ln -sf "$file_basename" "$link_name_v9"
    else
        echo "Warning: No files matching libcudnn*.so.9.10.1 found for .so.9 symlinking."
        break # Avoid issues if no files found
    fi
done

# Create the .so links from .so.9
# Example: libcudnn.so -> libcudnn.so.9
echo "Creating *.so symlinks..."
for file_v9_abs_path in ${TARGET_CUDA_LIB_DIR}/libcudnn*.so.9; do
    if [ -L "$file_v9_abs_path" ]; then # Check if it's a symlink (it should be)
        file_v9_basename=$(basename "$file_v9_abs_path")
        link_name_bare="${file_v9_basename%.so.9}.so"
        echo "  Linking ${link_name_bare} -> ${file_v9_basename}"
        ln -sf "$file_v9_basename" "$link_name_bare"
    else
        echo "Warning: No symlinks matching libcudnn*.so.9 found for .so symlinking (or not a symlink)."
        # This might happen if the .so.9 links were not created correctly
    fi
done
echo "Symlinks created."

# --- Copy Header Files ---
echo "Copying cuDNN header files to ${TARGET_CUDA_INCLUDE_DIR}..."
# Using find to handle potential variations and ensure we only copy files
find "${CUDNN_EXTRACTED_DIR}/include" -maxdepth 1 -type f -name 'cudnn*.h' -exec cp {} "${TARGET_CUDA_INCLUDE_DIR}/" \;
echo "Header files copied."

# --- Update Linker Cache ---
echo "Updating dynamic linker cache..."
ldconfig
echo "Linker cache updated."

# --- Final Instructions ---
echo ""
echo "--- cuDNN Setup Complete ---"
echo "LD_LIBRARY_PATH should already include ${TARGET_CUDA_LIB_DIR} based on your 'env' output."
echo "If not, ensure 'export LD_LIBRARY_PATH=${TARGET_CUDA_LIB_DIR}:\$LD_LIBRARY_PATH' is in your ~/.bashrc and run 'source ~/.bashrc'."
echo "You should now be able to run Python scripts requiring cuDNN 9 in your WSL environment."
echo "Try running: python slice_finder/vision_encoder.py (from your project directory, with venv activated)"

cd - > /dev/null # Go back to original directory silently 