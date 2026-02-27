@echo off
REM Slice-Finder Project Setup Script for Windows

echo ################################################################################
echo # Slice-Finder Windows Setup                                                   #
echo ################################################################################
echo.
echo This script will attempt to:
REM echo   1. Check for Python.
REM (A more robust Python check is complex in pure batch and often not foolproof.
REM  Users should ensure Python 3.9+ is installed and in PATH as per README.)
echo   1. Create a Python virtual environment in a folder named '.venv'.
Echo   2. Install required Python packages from 'requirements.txt' into the .venv.
REM    (This includes onnxruntime-gpu, ensure CUDA is set up if GPU is intended).
Echo   3. Download the default ONNX model using 'helpers/download_model.py'.
echo.
echo Please ensure you have Python 3.9+ and Git installed and available in your PATH.
Echo If you intend to use GPU features, ensure your NVIDIA drivers and CUDA Toolkit
Echo (matching the onnxruntime-gpu version, typically CUDA 12.x) are installed.
echo.
echo IMPORTANT: This script should be run from the root directory of the cloned
Echo            Slice-Finder project.
echo.
pause
echo.

REM Check if already in a venv, just in case, though unlikely for a setup script.
IF DEFINED VIRTUAL_ENV (
    echo Already in a virtual environment (%VIRTUAL_ENV%).
    echo Please deactivate it first if you want this script to create a new one.
    echo Exiting.
    goto :eof
)

REM Step 1: Create Virtual Environment
echo --- Step 1: Creating Python virtual environment (.venv) --- 
python -m venv .venv
IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create virtual environment. 
    echo Please ensure Python 3.9+ is installed and accessible via the 'python' command.
    goto :error_exit
)
SET VENV_PYTHON_EXE=%CD%\.venv\Scripts\python.exe
SET VENV_PIP_EXE=%CD%\.venv\Scripts\pip.exe
echo Virtual environment .venv created successfully.
echo.

REM Step 2: Install requirements
echo --- Step 2: Installing dependencies from requirements.txt --- 
REM Check if .venv/Scripts/pip.exe exists
IF NOT EXIST "%VENV_PIP_EXE%" (
    echo ERROR: Could not find pip in the virtual environment: %VENV_PIP_EXE%
    echo Setup cannot continue.
    goto :error_exit
)

echo Using pip from: %VENV_PIP_EXE%
"%VENV_PIP_EXE%" install --upgrade pip
"%VENV_PIP_EXE%" install -r requirements.txt --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/python/simple/
IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install requirements.
    echo Please check your internet connection and ensure requirements.txt is valid.
    echo If this was due to onnxruntime-gpu, ensure your system meets CUDA requirements or consider switching to CPU-only 'onnxruntime' in requirements.txt.
    goto :error_exit
)
echo Dependencies installed successfully.
echo.

REM Step 3: Download ONNX Model
echo --- Step 3: Downloading default ONNX model --- 
IF NOT EXIST "%VENV_PYTHON_EXE%" (
    echo ERROR: Could not find python in the virtual environment: %VENV_PYTHON_EXE%
    echo Model download cannot continue.
    goto :error_exit
)

echo Using python from: %VENV_PYTHON_EXE%
"%VENV_PYTHON_EXE%" helpers/download_model.py
IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to download the model using helpers/download_model.py.
    echo Please check your internet connection or try running the script manually after activating the venv.
    goto :error_exit
)
echo Model downloaded successfully (or already present).
echo.

echo ################################################################################
echo # Setup Complete!                                                              #
echo ################################################################################
echo.
echo To run the Slice-Finder application:
Echo   1. Open a new Command Prompt (or use this one).
Echo   2. Navigate to the project directory (if not already there): cd %CD%
Echo   3. Activate the virtual environment by running:
Echo      .venv\Scripts\activate.bat
Echo   4. Follow the "Quick Start" guide in README.md to run the components.
echo.
goto :eof

:error_exit
echo.
echo ################################################################################
echo # Setup Failed. Please check the error messages above.                         #
echo ################################################################################
echo.
pause

:eof 