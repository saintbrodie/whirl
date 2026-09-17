from __future__ import annotations

import asyncio
import time

from aiortc import MediaStreamTrack
from av import VideoFrame

from .session import WhirlSession


async def _replace_queue_item(queue: asyncio.Queue, item) -> bool:
    dropped = False
    if queue.full():
        try:
            queue.get_nowait()
            dropped = True
        except asyncio.QueueEmpty:
            pass
    queue.put_nowait(item)
    return dropped


class LatestFrameTransformTrack(MediaStreamTrack):
    """Pull input continuously, process only the newest frame, never build latency."""

    kind = "video"

    def __init__(self, source: MediaStreamTrack, session: WhirlSession) -> None:
        super().__init__()
        self.source = source
        self.session = session
        self._incoming: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._outgoing: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._reader_task = asyncio.create_task(self._reader())
        self._worker_task = asyncio.create_task(self._worker())

    async def _reader(self) -> None:
        try:
            while True:
                frame = await self.source.recv()
                self.session.metrics.frames_in += 1
                if await _replace_queue_item(self._incoming, frame):
                    self.session.metrics.frames_dropped += 1
        except asyncio.CancelledError:
            raise
        except Exception:
            self.stop()

    async def _worker(self) -> None:
        try:
            while True:
                frame = await self._incoming.get()
                image = frame.to_ndarray(format="bgr24")
                start = time.perf_counter()
                processed = await asyncio.to_thread(self.session.process_frame, image)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                self.session.metrics.note_process(elapsed_ms)

                output = VideoFrame.from_ndarray(processed, format="bgr24")
                output.pts = frame.pts
                output.time_base = frame.time_base
                await _replace_queue_item(self._outgoing, output)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.stop()

    async def recv(self):
        return await self._outgoing.get()

    def stop(self) -> None:
        if not self._reader_task.done():
            self._reader_task.cancel()
        if not self._worker_task.done():
            self._worker_task.cancel()
        try:
            self.source.stop()
        except Exception:
            pass
        super().stop()


class AudioPassthroughTrack(MediaStreamTrack):
    """Return microphone audio unchanged to validate Whirl's audio WebRTC path."""

    kind = "audio"

    def __init__(self, source: MediaStreamTrack) -> None:
        super().__init__()
        self.source = source

    async def recv(self):
        return await self.source.recv()

    def stop(self) -> None:
        try:
            self.source.stop()
        except Exception:
            pass
        super().stop()
