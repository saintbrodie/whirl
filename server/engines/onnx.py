from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import EngineInfo, FaceSwapEngine


@dataclass(frozen=True)
class OnnxModelSpec:
    name: str
    label: str
    family: str
    filename: str
    license: str
    input_size: int
    mean: float
    std: float
    source_embedding: str


class InsightFaceRuntime:
    def __init__(self, providers: list[str] | None = None) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError("insightface is required for face detection and recognition") from exc

        self.providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.analyser = FaceAnalysis(name="buffalo_l", providers=self.providers)
        self.analyser.prepare(ctx_id=0, det_size=(640, 640))

    def largest_face(self, image: np.ndarray):
        faces = self.analyser.get(image)
        if not faces:
            return None
        return max(
            faces,
            key=lambda face: max(0.0, float(face.bbox[2] - face.bbox[0]))
            * max(0.0, float(face.bbox[3] - face.bbox[1])),
        )


class INSwapperEngine(FaceSwapEngine):
    def __init__(self, model_path: Path, runtime: InsightFaceRuntime) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        try:
            import insightface
        except ImportError as exc:
            raise RuntimeError("insightface is required for INSwapper") from exc

        self.runtime = runtime
        self.swapper = insightface.model_zoo.get_model(
            str(model_path), providers=runtime.providers
        )
        self.info = EngineInfo(
            name="inswapper_128",
            label="INSwapper 128",
            family="inswapper",
            model_path=str(model_path),
            license="Non-Commercial",
            input_size=128,
        )

    def prepare_source(self, image: np.ndarray) -> Any:
        face = self.runtime.largest_face(image)
        if face is None:
            raise ValueError("No face detected in source image")
        return face

    def process(self, frame: np.ndarray, source: Any | None) -> np.ndarray:
        if source is None:
            return frame
        target = self.runtime.largest_face(frame)
        if target is None:
            return frame
        return self.swapper.get(frame, target, source, paste_back=True)


class TwoInputOnnxEngine(FaceSwapEngine):
    """FaceFusion-style two-input ONNX swapper (source embedding + target crop)."""

    def __init__(self, spec: OnnxModelSpec, model_path: Path, runtime: InsightFaceRuntime) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        try:
            import onnxruntime as ort
            from insightface.utils import face_align
        except ImportError as exc:
            raise RuntimeError("onnxruntime-gpu and insightface are required") from exc

        self.spec = spec
        self.runtime = runtime
        self.face_align = face_align
        self.session = ort.InferenceSession(
            str(model_path), providers=runtime.providers
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.info = EngineInfo(
            name=spec.name,
            label=spec.label,
            family=spec.family,
            model_path=str(model_path),
            license=spec.license,
            input_size=spec.input_size,
        )

    def prepare_source(self, image: np.ndarray) -> np.ndarray:
        face = self.runtime.largest_face(image)
        if face is None:
            raise ValueError("No face detected in source image")
        if self.spec.source_embedding == "normed":
            embedding = face.normed_embedding
        else:
            embedding = face.embedding
        return np.asarray(embedding, dtype=np.float32).reshape(1, -1)

    def process(self, frame: np.ndarray, source: np.ndarray | None) -> np.ndarray:
        if source is None:
            return frame
        target = self.runtime.largest_face(frame)
        if target is None:
            return frame

        crop, matrix = self.face_align.norm_crop2(
            frame, target.kps, self.spec.input_size
        )
        target_tensor = crop[:, :, ::-1].astype(np.float32) / 255.0
        target_tensor = (target_tensor - self.spec.mean) / self.spec.std
        target_tensor = np.expand_dims(target_tensor.transpose(2, 0, 1), axis=0)

        target_embedding = np.asarray(target.embedding, dtype=np.float32)
        target_embedding /= max(np.linalg.norm(target_embedding), 1e-8)
        source_embedding = source.astype(np.float32)

        # FaceFusion's default weight (0.5) resolves to no source/target blending.
        inputs: dict[str, np.ndarray] = {}
        for item in self.session.get_inputs():
            lower = item.name.lower()
            if "source" in lower or "embedding" in lower or "latent" in lower:
                inputs[item.name] = source_embedding
            elif "target" in lower or "image" in lower or "input" in lower:
                inputs[item.name] = target_tensor

        if len(inputs) != len(self.session.get_inputs()):
            ordered = self.session.get_inputs()
            inputs = {
                ordered[0].name: source_embedding,
                ordered[1].name: target_tensor,
            }

        prediction = self.session.run(self.output_names, inputs)[0][0]
        fake = prediction.transpose(1, 2, 0)
        if self.spec.family in {"hyperswap"}:
            fake = fake * self.spec.std + self.spec.mean
        fake = np.clip(fake, 0.0, 1.0)
        fake = (fake[:, :, ::-1] * 255.0).astype(np.uint8)
        return self._paste_back(frame, crop, fake, matrix)

    @staticmethod
    def _paste_back(
        frame: np.ndarray, original_crop: np.ndarray, fake: np.ndarray, matrix: np.ndarray
    ) -> np.ndarray:
        inverse = cv2.invertAffineTransform(matrix)
        height, width = frame.shape[:2]
        warped = cv2.warpAffine(fake, inverse, (width, height), borderValue=0.0)

        size = fake.shape[0]
        mask = np.full((size, size), 255, dtype=np.uint8)
        margin = max(size // 18, 4)
        mask[:margin, :] = 0
        mask[-margin:, :] = 0
        mask[:, :margin] = 0
        mask[:, -margin:] = 0
        blur = max(size // 16, 5)
        if blur % 2 == 0:
            blur += 1
        mask = cv2.GaussianBlur(mask, (blur, blur), 0)
        mask = cv2.warpAffine(mask, inverse, (width, height), borderValue=0.0)
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        return np.clip(
            warped.astype(np.float32) * alpha + frame.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)
