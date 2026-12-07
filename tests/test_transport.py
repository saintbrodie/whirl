import asyncio
import os
import unittest

import httpx
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

os.environ["WHIRL_STUN_URL"] = ""

from server.main import app


class TransportTest(unittest.IsolatedAsyncioTestCase):
    async def test_camera_and_microphone_round_trip(self):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        peer.addTrack(VideoStreamTrack())
        peer.addTrack(AudioStreamTrack())
        returned = {}
        peer.on("track", lambda track: returned.update({track.kind: track}))

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://whirl") as client:
            self.assertEqual((await client.get("/api/config")).json(), {"iceServers": []})
            models = (await client.get("/api/models")).json()["models"]
            self.assertTrue(any(model["name"] == "passthrough" and model["available"] for model in models))
            session = (await client.post("/api/sessions")).raise_for_status().json()
            url = f"/api/sessions/{session['id']}"
            try:
                await peer.setLocalDescription(await peer.createOffer())
                answer = await client.post(
                    f"{url}/offer",
                    json={"type": peer.localDescription.type, "sdp": peer.localDescription.sdp},
                )
                await peer.setRemoteDescription(RTCSessionDescription(**answer.raise_for_status().json()))
                self.assertEqual(set(returned), {"audio", "video"})
                video, audio = await asyncio.wait_for(
                    asyncio.gather(returned["video"].recv(), returned["audio"].recv()), timeout=15
                )
                self.assertGreater(video.width, 0)
                self.assertGreater(audio.samples, 0)
                stats = (await client.get(f"{url}/stats")).raise_for_status().json()
                self.assertGreater(stats["frames_processed"], 0)
            finally:
                (await client.delete(url)).raise_for_status()
            self.assertEqual((await client.get(f"{url}/stats")).status_code, 404)
