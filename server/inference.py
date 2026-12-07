"""Select and verify the ONNX Runtime provider used by the face models."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import os
from pathlib import Path

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
_cuda_library_handles = []


def _windows_library_paths(directory):
    if directory:
        return [Path(directory)]
    nvidia = find_spec("nvidia")
    if nvidia is None:
        return []
    packages = ("cublas", "cuda_nvrtc", "cuda_runtime", "cudnn", "cufft", "curand", "nvjitlink")
    return [
        path
        for location in nvidia.submodule_search_locations or ()
        for package in packages
        if (path := Path(location) / package / "bin").is_dir()
    ]


@lru_cache(maxsize=1)
def providers():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install Whirl with a CUDA or CPU face inference backend.") from exc

    try:
        version("onnxruntime-gpu")
    except PackageNotFoundError:
        return (CPU,)

    directory = os.getenv("WHIRL_CUDA_LIBRARY_DIR")
    try:
        if os.name == "nt":
            paths = _windows_library_paths(directory)
            _cuda_library_handles.extend(os.add_dll_directory(str(path)) for path in paths)
            # cuDNN loads some backend engine DLLs lazily during convolution.
            os.environ["PATH"] = os.pathsep.join([*map(str, paths), os.environ["PATH"]])
        ort.preload_dlls(directory=directory or "")
    except (AttributeError, OSError) as exc:
        raise RuntimeError("Could not preload CUDA libraries. Re-run the CUDA installer.") from exc
    if CUDA not in ort.get_available_providers():
        raise RuntimeError("CUDA is unavailable. Re-run the Whirl CUDA installer to repair ONNX Runtime.")
    return CUDA, CPU


def verify_session(session, expected_provider, label):
    if session.get_providers()[0] != expected_provider:
        details = "Check the inference installation."
        if expected_provider == CUDA:
            details = "Check the CUDA runtime, NVIDIA driver, and available GPU memory."
        raise RuntimeError(f"{label} could not initialize with {expected_provider}. {details}")
    session.disable_fallback()


def check_cuda():
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper

    if providers()[0] != CUDA:
        raise RuntimeError("The CUDA installer did not install the GPU ONNX Runtime.")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "kernel"], ["output"])],
        "whirl_cuda_check",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 5, 5])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 3, 3])],
        [helper.make_tensor("kernel", TensorProto.FLOAT, [1, 1, 3, 3], [1.0] * 9)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    session = ort.InferenceSession(model.SerializeToString(), providers=list(providers()))
    verify_session(session, CUDA, "CUDA preflight")
    binding = session.io_binding()
    cuda_input = ort.OrtValue.ortvalue_from_numpy(np.ones((1, 1, 5, 5), dtype=np.float32), "cuda", 0)
    binding.bind_ortvalue_input("input", cuda_input)
    binding.bind_output("output", "cuda")
    session.run_with_iobinding(binding)
    np.testing.assert_allclose(binding.copy_outputs_to_cpu()[0], np.full((1, 1, 3, 3), 9.0))
    print("CUDA and cuDNN inference verified.")


if __name__ == "__main__":
    check_cuda()
