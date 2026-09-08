<p align="center">
  <img src="web/assets/whirl-logo.svg" alt="Whirl" width="430" />
</p>

<p align="center">
  <strong>Remote realtime face swapping over WebRTC.</strong><br />
  Capture locally. Process on the GPU. Return the newest frame with as little latency as possible.
</p>

---

## What is Whirl?

Whirl is a browser-first remote face-swap webcam stack. The client machine captures its own camera, sends the video to a remote GPU server over WebRTC, processes the stream with a selectable face-swap engine, and sends the transformed video back over the same peer connection.

The goal is simple: let a lightweight laptop use a powerful GPU somewhere else without turning the experience into remote desktop or a high-latency video job.

```text
Remote browser                       GPU host

Camera
  │
  ▼
getUserMedia()
  │
  ├──────────── WebRTC ─────────────► latest-frame queue
  │                                      │
  │                                      ▼
  │                             detect / track face
  │                                      │
  │                                      ▼
  │                                 swap engine
  │                                      │
  │                                      ▼
  ◄──────────── WebRTC ───────────── processed frame
  │
  ▼
Browser preview
  │
  └──► future Whirl Camera companion → virtual webcam
```

## Why Whirl is different

Most webcam modes in face-swap applications assume the camera is physically attached to the GPU machine. Whirl moves camera ownership to the client instead: the browser uses `getUserMedia()` on the machine actually being used by the person on camera.

Whirl is also designed around **latency instead of throughput**. The server never intentionally builds a long processing backlog. Incoming video is drained into a capacity-1 queue; when inference falls behind, stale frames are discarded and the newest frame wins. Temporary FPS loss is preferable to showing video from several seconds ago.

For live video, Whirl also avoids full face analysis on every processed frame. A full InsightFace detection establishes the five ArcFace landmarks, then OpenCV pyramidal optical flow tracks those landmarks between periodic detector refreshes. Tracking state belongs to the individual Whirl session rather than the shared model instance.

## Current UI

The web client is a functional control surface rather than a separate demo. It includes:

- local camera selection
- source-face upload with preview
- face-swap engine selection
- local and processed video views
- connection state
- current and average processing time
- returned/rendered FPS
- rolling server processing FPS
- detector/tracker + swap timing breakdown
- processed-frame count
- stale-frame drop count

The interface uses Whirl's own visual language: the provided spiral/wordmark, `#864aa5` purple, warm off-white surfaces, serif typography, flat controls, and restrained one-pixel borders.

## Engines

The media transport and session layer are independent of the face-swap implementation. The current registry includes:

| Engine | Model size | Notes |
| --- | ---: | --- |
| `passthrough` | — | WebRTC and latency testing without inference |
| `inswapper_128` | 128×128 | InsightFace INSwapper |
| `hyperswap_1a_256` | 256×256 | HyperSwap 1a |
| `hyperswap_1b_256` | 256×256 | HyperSwap 1b |
| `hyperswap_1c_256` | 256×256 | HyperSwap 1c |
| `alphaface_256` | 256×256 | AlphaFace |

Model files are **not** stored in the repository. Place the corresponding ONNX files in `models/`; the Whirl UI reports missing models as unavailable instead of failing startup.

Model licenses differ. The current metadata marks HyperSwap as ResearchRAIL and AlphaFace / INSwapper as non-commercial. Verify the upstream license for any model before distributing or commercializing a deployment.

## Quick start

Whirl currently targets Python 3.10+ and a GPU host with a working NVIDIA/CUDA environment.

```bash
git clone https://github.com/saintbrodie/whirl.git
cd whirl
git checkout rewrite/webrtc-architecture

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r server/requirements.txt

python -m server.main
```

For a same-machine development test, open:

```text
http://localhost:8080
```

Start with the **Passthrough** engine. That verifies camera capture, signaling, WebRTC transport, and the return video path before introducing GPU inference.

## Remote-browser testing

Browsers require a secure context for camera access. `localhost` is the development exception; when Whirl is opened from another computer, serve it over HTTPS or place it behind an HTTPS reverse proxy.

For quick LAN development without configuring HTTPS, tunnel the Whirl web/API port over SSH from the client machine:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@GPU_HOST
```

Then open `http://localhost:8080` on the client. The browser sees a localhost origin and can capture that client's webcam, while the Whirl server continues running on the GPU machine.

The SSH tunnel carries the page/API/signaling traffic; WebRTC still establishes its media path normally.

For simple LAN testing, direct ICE connectivity may be enough. For real internet deployment, configure TURN as well.

```bash
WHIRL_HOST=0.0.0.0
WHIRL_PORT=8080
WHIRL_MODELS_DIR=./models
WHIRL_STUN_URL=stun:stun.l.google.com:19302

# Face tracking defaults
WHIRL_DET_SIZE=384
WHIRL_DETECT_INTERVAL=15

# Optional TURN
WHIRL_TURN_URL=turn:turn.example.com:3478
WHIRL_TURN_USERNAME=whirl
WHIRL_TURN_CREDENTIAL=change-me
```

`WHIRL_DET_SIZE` controls the square detector input size. `WHIRL_DETECT_INTERVAL` controls how many successfully tracked processed frames can pass before a full detector refresh. These are engineering tuning controls rather than normal UI settings.

A service such as coturn can provide TURN relay for clients that cannot establish a direct WebRTC path.

## Architecture

```text
server/
  engines/
    base.py       common engine interface
    onnx.py       detection/tracking + INSwapper + two-input ONNX adapters
    registry.py   available engine metadata and lazy loading

  main.py         FastAPI, signaling, API, static web serving
  rtc.py          capacity-1 latest-frame WebRTC transform
  session.py      per-user engine/source/tracking state and metrics
  settings.py     host, model path, STUN and TURN configuration

web/
  assets/
    whirl-logo.svg
    whirl-mark.svg
  index.html      Whirl control surface
  app.js          browser camera, WebRTC, FPS, source and engine controls
  styles.css      Whirl visual system

models/           local model files; gitignored
```

### Session flow

1. The browser creates a Whirl session.
2. The user chooses a camera, source face, and engine.
3. `getUserMedia()` captures the client camera at up to 720p30.
4. The browser offers that video track over WebRTC.
5. The GPU server continuously drains the incoming track.
6. Only the newest pending frame is retained for processing.
7. The first usable frame gets a full target-face detection.
8. The five target landmarks are tracked with optical flow between detector refreshes.
9. Inference runs away from the asyncio event loop.
10. The processed `VideoFrame` is returned through the same peer connection.
11. The browser renders the remote track and reports returned FPS alongside server metrics.

## Performance philosophy

Whirl should feel like a webcam, not a render queue.

That means the project prioritizes:

- **freshness over frame completeness** — drop old frames rather than accumulate latency
- **tracking between detections** — avoid re-running full face analysis when the target is already known
- **small face crops over whole-frame inference** where the model permits it
- **reusable model sessions** instead of loading per frame
- **pluggable engines** so quality/speed tradeoffs can be benchmarked without touching transport
- **measured latency and FPS** rather than relying on either number alone

The live UI now reports returned FPS, rolling server processing FPS, detector/tracker timing, swap timing, processing time, and stale-frame drops. WebRTC RTT, jitter, packet loss, and more complete end-to-end timing are planned next.

## Roadmap

- [x] Validate browser → GPU → browser between two physical machines
- [x] Validate INSwapper on the target NVIDIA host
- [x] Add face tracking and periodic detector refresh instead of full analysis on every processed frame
- [x] Add returned FPS + rolling server processing FPS telemetry
- [ ] Validate HyperSwap and AlphaFace on the target NVIDIA host
- [ ] Benchmark engines and create sensible Fast / Balanced / Quality presets
- [ ] Add WebRTC RTT, jitter, packet-loss, encode/decode, and end-to-end latency telemetry
- [ ] Add a production HTTPS + coturn deployment example
- [ ] Build the **Whirl Camera** companion client for local virtual-webcam output
- [ ] Add GPU worker/session scheduling without changing the client protocol

## Virtual camera direction

The browser can display the returned WebRTC stream, but a webpage cannot register that stream as a native OS camera device. The intended second client is a small Whirl companion application:

```text
Physical camera
      │
      ▼
Whirl client / browser
      │ WebRTC
      ▼
Remote GPU
      │ WebRTC
      ▼
Whirl Camera companion
      │
      ▼
Virtual webcam
      │
      ├── Zoom
      ├── Teams
      ├── Discord
      └── OBS
```

That layer stays separate from the server so Whirl remains useful as a browser-only remote processing system as well.

---

<p align="center">
  <img src="web/assets/whirl-mark.svg" alt="Whirl mark" width="96" />
</p>

<p align="center">
  <sub>Use face replacement responsibly and with the permission of people whose likenesses are involved.</sub>
</p>
