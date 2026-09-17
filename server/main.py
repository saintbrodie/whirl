from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .engines.registry import EngineRegistry
from .rtc import AudioPassthroughTrack, LatestFrameTransformTrack
from .session import SessionStore
from .settings import settings


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"

registry = EngineRegistry(settings.models_dir)
sessions = SessionStore(registry)
app = FastAPI(title="Whirl", version="0.3.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/config")
async def config():
    return {"iceServers": settings.browser_ice_servers()}


@app.get("/api/models")
async def models():
    return {"models": registry.describe()}


@app.post("/api/sessions")
async def create_session():
    session = sessions.create()
    return {"id": session.id}


def _session_or_404(session_id: str):
    try:
        return sessions.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    await sessions.delete(session_id)
    return {"ok": True}


@app.put("/api/sessions/{session_id}/engine")
async def set_engine(session_id: str, request: Request):
    session = _session_or_404(session_id)
    body = await request.json()
    name = body.get("name")
    if not isinstance(name, str):
        raise HTTPException(status_code=400, detail="Missing engine name")
    try:
        await session.set_engine(name)
    except (KeyError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return session.snapshot()


@app.post("/api/sessions/{session_id}/source")
async def set_source(session_id: str, file: UploadFile = File(...)):
    session = _session_or_404(session_id)
    payload = await file.read()
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode source image")
    try:
        await session.set_source(image)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return session.snapshot()


@app.get("/api/sessions/{session_id}/stats")
async def stats(session_id: str):
    return _session_or_404(session_id).snapshot()


@app.post("/api/sessions/{session_id}/offer")
async def offer(session_id: str, request: Request):
    session = _session_or_404(session_id)
    params = await request.json()
    try:
        remote = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    except KeyError as exc:
        raise HTTPException(status_code=400, detail="Invalid SDP offer") from exc

    if session.pc:
        await session.pc.close()

    pc = RTCPeerConnection(configuration=settings.rtc_configuration())
    session.pc = pc

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            pc.addTrack(LatestFrameTransformTrack(track, session))
        elif track.kind == "audio":
            pc.addTrack(AudioPassthroughTrack(track))

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in {"failed", "closed"}:
            await pc.close()

    await pc.setRemoteDescription(remote)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


@app.on_event("shutdown")
async def shutdown():
    await asyncio.gather(
        *(sessions.delete(session_id) for session_id in list(sessions._sessions.keys())),
        return_exceptions=True,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.main:app", host=settings.host, port=settings.port, reload=False)
