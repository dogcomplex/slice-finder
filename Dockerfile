# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Create directories for models and output
RUN mkdir -p /app/models /app/output/slices /app/output/test_slices

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
# Use the extra index URL for onnxruntime-gpu-cuda12
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/python/simple/

# Copy the rest of the application code into the container at /app
COPY . .

# Make port 80 available to the world outside this container (if encoder_service is run directly)
# And port 9000 for the default encoder service FastAPI app
EXPOSE 80
EXPOSE 9000

# Define environment variables (can be overridden at runtime)
ENV PYTHONUNBUFFERED 1
# Example: ENV ONNX_MODEL_PATH /app/models/siglip_base.onnx (if encoder_service is default CMD)

# Default command to run when the container starts.
# This provides a hint on how to run the main application.
# Users will typically override this with their specific command.
CMD ["python", "slice_finder/main.py", "--help"] 