import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from client.telemetry import FrameProbe
from client.facefusion_backend import FaceFusionBackend


class ProbeTests(unittest.TestCase):
    def test_measures_round_trip_without_clock_sync(self):
        probe = FrameProbe()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        probe.mark(frame)
        self.assertGreater(frame[-8, 20].mean(), 0)
        duration = probe.read_and_hide(frame)
        self.assertIsNotNone(duration)
        self.assertGreaterEqual(duration, 0)
        self.assertLess(duration, 10000)
        self.assertTrue(np.all(frame[-16:, :256] == frame[-17, :256]))

    def test_corrupt_marker_does_not_generate_false_measurement(self):
        probe = FrameProbe()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        probe.mark(frame)
        frame[-8, 5:7] = 127
        # Complete destruction must fail sync/CRC validation.
        frame[-16:, :256] = 0
        self.assertIsNone(probe.read_and_hide(frame))

    def test_small_frame_is_ignored(self):
        probe = FrameProbe()
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        probe.mark(frame)
        self.assertIsNone(probe.read_and_hide(frame))

    def test_handles_multiple_in_flight_frames(self):
        probe = FrameProbe()
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        for frame in frames:
            probe.mark(frame)
        for frame in reversed(frames):
            self.assertIsNotNone(probe.read_and_hide(frame))


class APIResponse:
    def __init__(self, json_data=None, text="", status_code=200):
        self.json_data = json_data or {}
        self.text = text
        self.status_code = status_code

    def json(self):
        return self.json_data

    def raise_for_status(self):
        pass


class AdapterTests(unittest.TestCase):
    @patch("client.facefusion_backend.requests.Session")
    def test_session_upload_stream_refresh_and_cleanup(self, factory):
        session = Mock()
        session.headers = {}
        session.request.side_effect = [
            APIResponse({"access_token": "abc", "refresh_token": "r1"}),
            APIResponse({"asset_ids": ["asset-1"]}),
            APIResponse({}),
            APIResponse({}),
            APIResponse(text="answer-sdp"),
            APIResponse({"access_token": "def", "refresh_token": "r2"}),
            APIResponse({}),
            APIResponse({}),
        ]
        factory.return_value = session
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as source:
            source.write(b"mock-image")
            path = source.name
        try:
            backend = FaceFusionBackend("http://127.0.0.1:8000")
            backend.open(path, "hyperswap_1a_256")
            self.assertEqual(backend.offer("offer-sdp"), "answer-sdp")
            backend.refresh()
            self.assertEqual(session.headers["Authorization"], "Bearer def")
            backend.close()
            calls = session.request.call_args_list
            self.assertEqual(
                [(c.args[0], c.args[1].replace(backend.base_url, "")) for c in calls],
                [
                    ("POST", "/session"), ("POST", "/assets?type=source"),
                    ("PUT", "/state?action=select&type=source"),
                    ("PUT", "/state"), ("POST", "/stream"),
                    ("PUT", "/session"), ("DELETE", "/stream"),
                    ("DELETE", "/session"),
                ],
            )
            self.assertEqual(calls[3].kwargs["json"]["processors"], ["face_swapper"])
            self.assertEqual(calls[4].kwargs["data"], b"offer-sdp")
            session.close.assert_called_once()
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
