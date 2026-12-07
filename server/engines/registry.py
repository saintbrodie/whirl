from __future__ import annotations

from pathlib import Path
from threading import Lock

from .base import FaceSwapEngine, PassthroughEngine
from .onnx import INSwapperEngine, InsightFaceRuntime, OnnxModelSpec, TwoInputOnnxEngine


MODEL_SPECS = {
    "hyperswap_1a_256": OnnxModelSpec(
        name="hyperswap_1a_256",
        label="HyperSwap 1a 256",
        family="hyperswap",
        filename="hyperswap_1a_256.onnx",
        license="ResearchRAIL-MS",
        input_size=256,
        mean=0.5,
        std=0.5,
        source_embedding="normed",
    ),
    "hyperswap_1b_256": OnnxModelSpec(
        name="hyperswap_1b_256",
        label="HyperSwap 1b 256",
        family="hyperswap",
        filename="hyperswap_1b_256.onnx",
        license="ResearchRAIL-MS",
        input_size=256,
        mean=0.5,
        std=0.5,
        source_embedding="normed",
    ),
    "hyperswap_1c_256": OnnxModelSpec(
        name="hyperswap_1c_256",
        label="HyperSwap 1c 256",
        family="hyperswap",
        filename="hyperswap_1c_256.onnx",
        license="ResearchRAIL-MS",
        input_size=256,
        mean=0.5,
        std=0.5,
        source_embedding="normed",
    ),
    "alphaface_256": OnnxModelSpec(
        name="alphaface_256",
        label="AlphaFace 256",
        family="alphaface",
        filename="alphaface_256.onnx",
        license="See upstream terms",
        input_size=256,
        mean=0.0,
        std=1.0,
        source_embedding="raw",
    ),
}


class EngineRegistry:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._engines: dict[str, FaceSwapEngine] = {"passthrough": PassthroughEngine()}
        self._runtime: InsightFaceRuntime | None = None
        self._lock = Lock()

    def _get_runtime(self) -> InsightFaceRuntime:
        if self._runtime is None:
            self._runtime = InsightFaceRuntime()
        return self._runtime

    def names(self) -> list[str]:
        return ["passthrough", "inswapper_128", *MODEL_SPECS.keys()]

    def describe(self) -> list[dict[str, object]]:
        result: list[dict[str, object]] = [
            {"name": "passthrough", "label": "Passthrough", "family": "none", "available": True}
        ]
        inswapper = self.models_dir / "inswapper_128.onnx"
        result.append(
            {
                "name": "inswapper_128",
                "label": "INSwapper 128",
                "family": "inswapper",
                "license": "See InsightFace terms",
                "available": inswapper.exists(),
                "path": str(inswapper),
            }
        )
        for spec in MODEL_SPECS.values():
            path = self.models_dir / spec.filename
            result.append(
                {
                    "name": spec.name,
                    "label": spec.label,
                    "family": spec.family,
                    "license": spec.license,
                    "available": path.exists(),
                    "path": str(path),
                    "input_size": spec.input_size,
                }
            )
        return result

    def get(self, name: str) -> FaceSwapEngine:
        if name in self._engines:
            return self._engines[name]
        if name not in self.names():
            raise KeyError(f"Unknown engine: {name}")

        with self._lock:
            if name in self._engines:
                return self._engines[name]
            runtime = self._get_runtime()
            if name == "inswapper_128":
                engine: FaceSwapEngine = INSwapperEngine(
                    self.models_dir / "inswapper_128.onnx", runtime
                )
            else:
                spec = MODEL_SPECS[name]
                engine = TwoInputOnnxEngine(
                    spec, self.models_dir / spec.filename, runtime
                )
            self._engines[name] = engine
            return engine
