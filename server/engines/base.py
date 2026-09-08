from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EngineInfo:
    name: str
    label: str
    family: str
    model_path: str | None = None
    license: str | None = None
    input_size: int | None = None


class FaceSwapEngine(ABC):
    info: EngineInfo

    @abstractmethod
    def prepare_source(self, image: np.ndarray) -> Any:
        raise NotImplementedError

    @abstractmethod
    def process(
        self,
        frame: np.ndarray,
        source: Any | None,
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        raise NotImplementedError


class PassthroughEngine(FaceSwapEngine):
    info = EngineInfo(name="passthrough", label="Passthrough", family="none")

    def prepare_source(self, image: np.ndarray) -> None:
        return None

    def process(
        self,
        frame: np.ndarray,
        source: Any | None,
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return frame
