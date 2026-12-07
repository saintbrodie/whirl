from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..inference import CUDA, providers, verify_session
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


@dataclass
class TrackedTarget:
    """Minimum target geometry needed by the current swap engines."""

    kps: np.ndarray


class InsightFaceRuntime:
    def __init__(self) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError("insightface is required for face detection and recognition") from exc

        self.providers = list(providers())
        model_root = Path(os.getenv("WHIRL_INSIGHTFACE_ROOT", Path.home() / ".insightface"))
        pack = model_root / "models" / "buffalo_l"
        if not all((pack / name).is_file() for name in ("det_10g.onnx", "w600k_r50.onnx")):
            raise RuntimeError("Install the InsightFace buffalo_l pack before selecting a face engine. See MODEL_LICENSES.md.")
        self.det_size = max(160, int(os.getenv("WHIRL_DET_SIZE", "384")))
        self.detect_interval = max(1, int(os.getenv("WHIRL_DETECT_INTERVAL", "15")))
        self.analyser = FaceAnalysis(
            name="buffalo_l",
            root=str(model_root),
            allowed_modules=["detection", "recognition"],
            providers=self.providers,
        )
        for name in ("detection", "recognition"):
            model = self.analyser.models.get(name)
            if model is None:
                raise RuntimeError(f"InsightFace buffalo_l did not load its {name} model.")
            self.verify_session(model.session, name)
        self.analyser.prepare(
            ctx_id=0 if self.providers[0] == CUDA else -1,
            det_size=(self.det_size, self.det_size),
        )
        self.detector = getattr(self.analyser, "det_model", None)

    def verify_session(self, session, label: str) -> None:
        verify_session(session, self.providers[0], label)

    def largest_face(self, image: np.ndarray):
        """Full analysis path used for the source image, where an embedding is required."""
        faces = self.analyser.get(image)
        if not faces:
            return None
        return max(
            faces,
            key=lambda face: max(0.0, float(face.bbox[2] - face.bbox[0]))
            * max(0.0, float(face.bbox[3] - face.bbox[1])),
        )

    def _detect_target_geometry(self, image: np.ndarray) -> TrackedTarget | None:
        """Run only InsightFace's detector for live target refreshes.

        FaceAnalysis.get() also runs recognition on every detected target. The live swap path
        only needs five landmarks, so using the detector directly avoids that unnecessary work.
        """
        if self.detector is not None:
            try:
                bboxes, kpss = self.detector.detect(image, max_num=0, metric="default")
                if bboxes is not None and len(bboxes) and kpss is not None and len(kpss):
                    bboxes = np.asarray(bboxes)
                    widths = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0])
                    heights = np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])
                    index = int(np.argmax(widths * heights))
                    kps = np.asarray(kpss[index], dtype=np.float32).reshape(5, 2)
                    return TrackedTarget(kps=kps)
            except Exception:
                # Keep a compatibility fallback for InsightFace builds with a different
                # detector API; correctness is preferable to dropping the stream.
                pass

        face = self.largest_face(image)
        if face is None or getattr(face, "kps", None) is None:
            return None
        return TrackedTarget(kps=np.asarray(face.kps, dtype=np.float32).reshape(5, 2))

    def target_face(self, image: np.ndarray, state: dict[str, Any]) -> Any | None:
        """Track the five ArcFace landmarks between periodic detector-only refreshes."""

        tracker = state.setdefault("target_tracker", {})
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frames_since_detect = int(tracker.get("frames_since_detect", self.detect_interval))

        if tracker.get("prev_gray") is not None and tracker.get("kps") is not None:
            if frames_since_detect < self.detect_interval:
                tracked = self._track_target(gray, tracker, state)
                if tracked is not None:
                    return tracked

        return self._detect_target(image, gray, tracker, state)

    def _detect_target(
        self,
        image: np.ndarray,
        gray: np.ndarray,
        tracker: dict[str, Any],
        state: dict[str, Any],
    ) -> TrackedTarget | None:
        started = time.perf_counter()
        target = self._detect_target_geometry(image)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        diagnostics = state.setdefault("diagnostics", {})
        diagnostics["target_mode"] = "detect"
        diagnostics["detect_ms"] = round(elapsed_ms, 2)
        diagnostics["track_ms"] = 0.0
        diagnostics["detections"] = int(diagnostics.get("detections", 0)) + 1

        if target is None:
            tracker.clear()
            diagnostics["target_mode"] = "lost"
            return None

        kps = np.asarray(target.kps, dtype=np.float32).reshape(5, 2)
        tracker["kps"] = kps
        tracker["prev_gray"] = gray
        tracker["frames_since_detect"] = 0
        return target

    def _track_target(
        self,
        gray: np.ndarray,
        tracker: dict[str, Any],
        state: dict[str, Any],
    ) -> TrackedTarget | None:
        started = time.perf_counter()
        prev_gray = tracker["prev_gray"]
        prev_kps = np.asarray(tracker["kps"], dtype=np.float32).reshape(-1, 1, 2)
        lk_params = {
            "winSize": (31, 31),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        }

        next_kps, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, prev_kps, None, **lk_params
        )
        if next_kps is None or status is None:
            return None

        back_kps, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray, prev_gray, next_kps, None, **lk_params
        )
        if back_kps is None or back_status is None:
            return None

        forward_ok = status.reshape(-1).astype(bool)
        backward_ok = back_status.reshape(-1).astype(bool)
        fb_error = np.linalg.norm(
            back_kps.reshape(-1, 2) - prev_kps.reshape(-1, 2), axis=1
        )
        tracked = next_kps.reshape(-1, 2)
        height, width = gray.shape[:2]
        in_bounds = (
            (tracked[:, 0] >= 0)
            & (tracked[:, 0] < width)
            & (tracked[:, 1] >= 0)
            & (tracked[:, 1] < height)
        )
        eye_span = float(np.linalg.norm(tracked[0] - tracked[1]))
        valid = (
            bool(np.all(forward_ok & backward_ok & in_bounds & (fb_error < 3.0)))
            and 8.0 <= eye_span <= max(width, height) * 0.7
        )
        if not valid:
            return None

        tracker["kps"] = tracked.astype(np.float32)
        tracker["prev_gray"] = gray
        tracker["frames_since_detect"] = int(tracker.get("frames_since_detect", 0)) + 1

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        diagnostics = state.setdefault("diagnostics", {})
        diagnostics["target_mode"] = "track"
        diagnostics["track_ms"] = round(elapsed_ms, 2)
        diagnostics["detect_ms"] = 0.0
        diagnostics["tracks"] = int(diagnostics.get("tracks", 0)) + 1
        return TrackedTarget(kps=tracker["kps"])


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
        if self.swapper is None:
            raise ValueError("Could not load the INSwapper model.")
        runtime.verify_session(self.swapper.session, "INSwapper")
        self.info = EngineInfo(
            name="inswapper_128",
            label="INSwapper 128",
            family="inswapper",
            model_path=str(model_path),
            license="See InsightFace terms",
            input_size=128,
        )

    def prepare_source(self, image: np.ndarray) -> Any:
        face = self.runtime.largest_face(image)
        if face is None:
            raise ValueError("No face detected in source image")
        return face

    def process(
        self,
        frame: np.ndarray,
        source: Any | None,
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        if source is None:
            return frame
        state = state if state is not None else {}
        target = self.runtime.target_face(frame, state)
        if target is None:
            return frame

        started = time.perf_counter()
        result = self.swapper.get(frame, target, source, paste_back=True)
        state.setdefault("diagnostics", {})["swap_ms"] = round(
            (time.perf_counter() - started) * 1000.0, 2
        )
        return result


class TwoInputOnnxEngine(FaceSwapEngine):
    """FaceFusion-style two-input ONNX swapper (source embedding + target crop)."""

    def __init__(self, spec: OnnxModelSpec, model_path: Path, runtime: InsightFaceRuntime) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        try:
            import onnxruntime as ort
            from insightface.utils import face_align
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime and InsightFace are required") from exc

        self.spec = spec
        self.runtime = runtime
        self.face_align = face_align
        self.session = ort.InferenceSession(
            str(model_path), providers=runtime.providers
        )
        runtime.verify_session(self.session, spec.label)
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

    def process(
        self,
        frame: np.ndarray,
        source: np.ndarray | None,
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        if source is None:
            return frame
        state = state if state is not None else {}
        target = self.runtime.target_face(frame, state)
        if target is None:
            return frame

        crop, matrix = self.face_align.norm_crop2(
            frame, target.kps, self.spec.input_size
        )
        target_tensor = crop[:, :, ::-1].astype(np.float32) / 255.0
        target_tensor = (target_tensor - self.spec.mean) / self.spec.std
        target_tensor = np.expand_dims(target_tensor.transpose(2, 0, 1), axis=0)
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

        infer_started = time.perf_counter()
        prediction = self.session.run(self.output_names, inputs)[0][0]
        diagnostics = state.setdefault("diagnostics", {})
        diagnostics["swap_ms"] = round(
            (time.perf_counter() - infer_started) * 1000.0, 2
        )

        fake = prediction.transpose(1, 2, 0)
        if self.spec.family in {"hyperswap"}:
            fake = fake * self.spec.std + self.spec.mean
        fake = np.clip(fake, 0.0, 1.0)
        fake = (fake[:, :, ::-1] * 255.0).astype(np.uint8)

        composite_started = time.perf_counter()
        result = self._paste_back(frame, fake, matrix)
        diagnostics["composite_ms"] = round(
            (time.perf_counter() - composite_started) * 1000.0, 2
        )
        return result

    @staticmethod
    def _paste_back(frame: np.ndarray, fake: np.ndarray, matrix: np.ndarray) -> np.ndarray:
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
