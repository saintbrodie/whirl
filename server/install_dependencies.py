"""Install Whirl dependencies into the active project virtual environment."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def installed(distribution):
    try:
        version(distribution)
    except PackageNotFoundError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("cuda", "cpu", "transport"),
        default="cpu" if sys.platform == "darwin" else "cuda",
    )
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Run the installer from the project virtual environment.")
    if args.backend == "cuda" and sys.platform not in {"win32", "linux"}:
        parser.error("Use --backend cpu or --backend transport on this platform.")

    pip("install", "-r", str(Path(__file__).with_name("requirements.txt")))
    if args.backend == "transport":
        return

    gpu = args.backend == "cuda"
    opposite = "onnxruntime" if gpu else "onnxruntime-gpu"
    runtime = "onnxruntime-gpu" if gpu else "onnxruntime"
    if installed(opposite):
        # Both distributions write into the same onnxruntime package directory.
        pip("uninstall", "-y", opposite, runtime)

    if gpu:
        packages = ["onnxruntime-gpu==1.23.2"]
        if not os.getenv("WHIRL_CUDA_LIBRARY_DIR"):
            packages = [
                "onnxruntime-gpu[cuda,cudnn]==1.23.2",
                "nvidia-cublas-cu12~=12.0",
            ]
        # InsightFace 2.0 declares the CPU wheel by name. Install the rest of
        # its core requirements explicitly alongside the GPU implementation.
        pip("install", *packages, "onnx>=1.13", "tqdm", "requests", "scipy", "scikit-image")
        pip("install", "--no-deps", "insightface==2.0")
        subprocess.run([sys.executable, "-m", "server.inference"], check=True)
    else:
        pip("install", "insightface==2.0")


if __name__ == "__main__":
    main()
