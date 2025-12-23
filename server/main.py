
import logging
import uuid
import asyncio
import json
import os
import sys

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from aiortc.contrib.media import MediaRelay

# Add project root to path to import common
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common.config import Config
from server.processors import VideoProcessor, AudioProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("server")

app = FastAPI()
relay = MediaRelay()

# Global processors (loaded on startup ideally, or lazy loaded)
video_processor = VideoProcessor()
audio_processor = AudioProcessor()

class VideoTransformTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, track):
        super().__init__()
        self.track = track

    async def recv(self):
        frame = await self.track.recv()
        
        # Convert to numpy
        img = frame.to_ndarray(format="bgr24")
        
        # Process
        processed_img = video_processor.process_frame(img)
        
        # Rebuild frame
        new_frame = frame.from_ndarray(processed_img, format="bgr24")
        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base
        return new_frame

class AudioTransformTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, track):
        super().__init__()
        self.track = track

    async def recv(self):
        frame = await self.track.recv()
        
        # Convert to numpy (layout='mono' or 'stereo' depending on track)
        # aiortc audio frames are typically pcm_s16 or fltp
        # simple pass-through for now in the track wrapper, usually 
        # complex audio processing needs buffering to accumulating enough samples for RVC
        
        return frame

@app.post("/offer")
async def offer(request: Request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc = RTCPeerConnection()
    # TODO: Manage pcs better (cleanup on close)
    
    @pc.on("iceconnectionstatechange")
    async def on_iceconnectionstatechange():
        logger.info(f"ICE connection state is {pc.iceConnectionState}")
        if pc.iceConnectionState == "failed":
            await pc.close()

    @pc.on("track")
    def on_track(track):
        logger.info(f"Track received: {track.kind}")
        if track.kind == "video":
            pc.addTrack(VideoTransformTrack(relay.subscribe(track)))
        elif track.kind == "audio":
            pc.addTrack(AudioTransformTrack(relay.subscribe(track)))

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
