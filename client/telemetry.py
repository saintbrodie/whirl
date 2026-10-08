"""Measure live video round-trip latency by tagging frames with a compact binary strip.

The strip is placed in the bottom-left corner, outside the face region. It is
removed from received frames before preview/virtual-camera output. Timing uses
the client's monotonic clock for both ends, so no clock synchronization is
needed. If a codec corrupts the strip, the sample is discarded.
"""
from collections import OrderedDict
from threading import Lock
from time import perf_counter
import zlib


class FrameProbe:
    CELL_WIDTH = 8
    STRIP_HEIGHT = 16
    BIT_COUNT = 32
    STRIP_WIDTH = CELL_WIDTH * BIT_COUNT
    SYNC = 0xA5

    def __init__(self):
        self._lock = Lock()
        self._next_id = 0
        self._sent = OrderedDict()

    def mark(self, frame):
        """Stamp a BGR frame in-place immediately before transmitting it."""
        height, width = frame.shape[:2]
        if width < self.STRIP_WIDTH or height <= self.STRIP_HEIGHT:
            return frame

        with self._lock:
            frame_id = self._next_id
            self._next_id = (frame_id + 1) & 0xFFFF
            self._sent[frame_id] = perf_counter()
            # Bounded even if the connection fails or no output arrives.
            while len(self._sent) > 512:
                self._sent.popitem(last=False)

        crc = zlib.crc32(frame_id.to_bytes(2, 'big')) & 0xFF
        marker = (self.SYNC << 24) | (frame_id << 8) | crc
        frame[-self.STRIP_HEIGHT:, :self.STRIP_WIDTH] = 16
        for bit in range(self.BIT_COUNT):
            value = 235 if (marker >> (31 - bit)) & 1 else 16
            x = bit * self.CELL_WIDTH
            frame[-self.STRIP_HEIGHT + 2:-2, x + 1:x + self.CELL_WIDTH - 1] = value
        return frame

    def read_and_hide(self, frame):
        """Return latency in milliseconds or None, and conceal the marker."""
        height, width = frame.shape[:2]
        if width < self.STRIP_WIDTH or height <= self.STRIP_HEIGHT:
            return None

        marker = 0
        for bit in range(self.BIT_COUNT):
            x = bit * self.CELL_WIDTH
            sample = frame[-self.STRIP_HEIGHT + 4:-4, x + 2:x + self.CELL_WIDTH - 2]
            marker = (marker << 1) | int(sample.mean() > 125)

        # Restore a narrow row from the adjacent image area for preview and
        # virtual camera. This avoids exposing an encoded timestamp to viewers.
        frame[-self.STRIP_HEIGHT:, :self.STRIP_WIDTH] = (
            frame[-self.STRIP_HEIGHT - 1:-self.STRIP_HEIGHT, :self.STRIP_WIDTH]
        )

        if (marker >> 24) != self.SYNC:
            return None
        frame_id = (marker >> 8) & 0xFFFF
        crc = zlib.crc32(frame_id.to_bytes(2, 'big')) & 0xFF
        if (marker & 0xFF) != crc:
            return None

        with self._lock:
            sent_at = self._sent.pop(frame_id, None)
        if sent_at is None:
            return None
        elapsed = (perf_counter() - sent_at) * 1000
        return elapsed if 0 <= elapsed < 10000 else None
