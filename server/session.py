from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .engines.registry import EngineRegistry


@dataclass
class SessionMetrics:
    frames_in: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    last_process_ms: float = 0.0
    avg_process_ms: float = 0.0
    created_at: float = field(default_factory=time.time)
    _processed_at: deque[float] = field(default_factory=deque, repr=False)
    _fps_window_seconds: float = field(default=2.0, repr=False)

    def note_process(self, elapsed_ms: float) -> None:
        self.frames_processed += 1
        self.last_process_ms = elapsed_ms
        n = self.frames_processed
        self.avg_process_ms += (elapsed_ms - self.avg_process_ms) / n

        now = time.perf_counter()
        self._processed_at.append(now)
        self._trim_fps_window(now)

    def _trim_fps_window(self, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        cutoff = now - self._fps_window_seconds
        while self._processed_at and self._processed_at[0] < cutoff:
            self._processed_at.popleft()

    def processed_fps(self) -> float:
        self._trim_fps_window()
        if len(self._processed_at) < 2:
            return 0.0
        span = self._processed_at[-1] - self._processed_at[0]
        if span <= 0:
            return 0.0
        return (len(self._processed_at) - 1) / span


class WhirlSession:
    def __init__(self, registry: EngineRegistry) -> None:
        self.id = uuid.uuid4().hex
        self.registry = registry
        self.engine_name = "passthrough"
        self.source_image: np.ndarray | None = None
        self.prepared_source: Any | None = None
        self.process_state: dict[str, Any] = {}
        self.metrics = SessionMetrics()
        self.pc = None
        self._engine_lock = asyncio.Lock()

    async def set_engine(self, name: str) -> None:
        async with self._engine_lock:
            engine = await asyncio.to_thread(self.registry.get, name)
            prepared = None
            if self.source_image is not None:
                prepared = await asyncio.to_thread(engine.prepare_source, self.source_image)
            self.engine_name = name
            self.prepared_source = prepared
            self.process_state = {}

    async def set_source(self, image: np.ndarray) -> None:
        async with self._engine_lock:
            engine = await asyncio.to_thread(self.registry.get, self.engine_name)
            prepared = await asyncio.to_thread(engine.prepare_source, image)
            self.source_image = image
            self.prepared_source = prepared
            self.process_state = {}

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        engine = self.registry.get(self.engine_name)
        return engine.process(frame, self.prepared_source, self.process_state)

    def snapshot(self) -> dict[str, object]:
        diagnostics = self.process_state.get("diagnostics", {})
        return {
            "id": self.id,
            "engine": self.engine_name,
            "has_source": self.source_image is not None,
            "frames_in": self.metrics.frames_in,
            "frames_processed": self.metrics.frames_processed,
            "frames_dropped": self.metrics.frames_dropped,
            "process_ms": round(self.metrics.last_process_ms, 2),
            "avg_process_ms": round(self.metrics.avg_process_ms, 2),
            "processed_fps": round(self.metrics.processed_fps(), 1),
            "target_mode": diagnostics.get("target_mode", "—"),
            "detect_ms": diagnostics.get("detect_ms", 0.0),
            "track_ms": diagnostics.get("track_ms", 0.0),
            "swap_ms": diagnostics.get("swap_ms", 0.0),
            "composite_ms": diagnostics.get("composite_ms", 0.0),
        }


class SessionStore:
    def __init__(self, registry: EngineRegistry) -> None:
        self.registry = registry
        self._sessions: dict[str, WhirlSession] = {}

    def create(self) -> WhirlSession:
        session = WhirlSession(self.registry)
        self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> WhirlSession:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError(f"Unknown session: {session_id}") from exc

    async def delete(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session and session.pc:
            await session.pc.close()
