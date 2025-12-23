# Remote FaceSwap & RVC App

This application allows you to perform GPU-intensive Face Swapping and Voice Conversion on a remote server while using the output as a local virtual webcam and microphone.

## Prerequisites

### Server (The Powerful PC)
*   **NVIDIA GPU** with CUDA drivers installed.
*   **Python 3.10+**
*   **C++ Build Tools** (for compiling `insightface` components if wheels are missing).

### Client (The Laptop/Weak PC)
*   **Python 3.10+**
*   **OBS Studio** (optional, but recommended for Virtual Camera) or `Unity Capture`.
    *   *Note*: The Python `pyvirtualcam` library works best with OBS Virtual Camera (Windows) or v4l2loopback (Linux).
*   **VB-Cable** (Virtual Audio Cable) for piping audio output to other apps (Discord/Zoom).

## Installation

1.  **Clone/Copy the repository**.

2.  **Server Setup**:
    ```bash
    cd server
    pip install -r requirements.txt
    ```
    *   *Note*: You may need to install `onnxruntime-gpu` and `insightface` manually depending on your CUDA version.
    *   Download your Face Swap ONNX model (e.g., `hyperswap.onnx` or `inswapper_128.onnx`) and place it in `models/hyperswap.onnx`.

3.  **Client Setup**:
    ```bash
    cd client
    pip install -r requirements.txt
    ```
    *   Ensure OBS Virtual Camera is installed and **not active** (the script will send data to it, but sometimes you need to "Start" it in OBS first depending on the driver).

## Usage

1.  **Start the Server**:
    ```bash
    python server/main.py
    ```
    The server will listen on `0.0.0.0:8080`.

2.  **Start the Client**:
    ```bash
    python client/app.py
    ```
    *   Configure the generic settings if needed in `common/config.py` (e.g. Server IP if not localhost).
    *   Enter the Server IP (if I added an input field, otherwise edit Config).
    *   Click **Connect**.

## Configuration
Edit `common/config.py` to change ports, resolution, or model paths.
