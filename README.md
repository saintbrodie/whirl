# Whirl

Whirl is a low-latency remote face-swap webcam stack. A lightweight client captures its own webcam in the browser, sends video to a GPU server over WebRTC, processes only the newest frame, and sends the transformed video back over the same peer connection.

This branch is a ground-up rewrite of the original prototype. The original history is preserved on `main`.

## Current milestone

Browser webcam → WebRTC → GPU server → pluggable face-swap engine → WebRTC → browser preview.

The next milestone is the optional local companion app that publishes the returned stream as a virtual webcam for Zoom, Teams, Discord, OBS, and similar applications.

## Why the architecture is different

The browser owns webcam capture (`getUserMedia()`), so Whirl captures the camera attached to the remote client rather than the camera attached to the GPU server.

The server deliberately does **not** build a frame backlog. Incoming video is continuously drained into a queue with capacity 1. If inference cannot keep up, old frames are discarded and the newest frame wins. This trades temporary FPS loss for stable latency.

## Engines

The transport layer is independent of the face-swap model. The initial registry supports:

- `passthrough` — networking/latency testing without inference
- `inswapper_128` — InsightFace INSwapper
- `hyperswap_1a_256`
- `hyperswap_1b_256`
- `hyperswap_1c_256`
- `alphaface_256`

Model files are **not** committed. Put ONNX files in `models/` using the filenames above. The UI marks missing models unavailable.

Model licenses differ. At the time this rewrite was made, FaceFusion identifies HyperSwap as ResearchRAIL, AlphaFace as non-commercial, and INSwapper as non-commercial. Check the upstream model license before distributing or commercializing a deployment.

## Quick start

Python 3.10+ and a working NVIDIA/CUDA environment are recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r server/requirements.txt
python -m server.main
```

Open `http://localhost:8080` on the same computer for a local test.

### Testing from another computer

Browsers require a secure context for webcam capture. When the browser is on another machine, serve Whirl over HTTPS (or place it behind an HTTPS reverse proxy). `localhost` is the development exception.

## Environment

```bash
WHIRL_HOST=0.0.0.0
WHIRL_PORT=8080
WHIRL_MODELS_DIR=./models
WHIRL_STUN_URL=stun:stun.l.google.com:19302

# Optional TURN for NAT/firewall traversal
WHIRL_TURN_URL=turn:turn.example.com:3478
WHIRL_TURN_USERNAME=whirl
WHIRL_TURN_CREDENTIAL=change-me
```

For LAN-only testing, STUN/TURN may not be necessary. For internet-facing deployments, run a TURN service such as coturn and use HTTPS.

## Repository layout

```text
server/
  engines/       model adapters + registry
  main.py        API, signaling, static web serving
  rtc.py         latest-frame WebRTC transform track
  session.py     per-user session and metrics
  settings.py    ICE/server configuration
web/
  index.html
  app.js
  styles.css
models/           local model files (gitignored)
```

## Latency metrics

The browser displays server-side processing time, average processing time, processed frames, and frames dropped before inference. These are intentionally simple first-pass metrics; WebRTC RTT/jitter/codec stats will be added next.

## Roadmap

1. Browser → GPU → browser at stable 720p30 with measurable latency.
2. Benchmark INSwapper, HyperSwap, and AlphaFace on the same hardware and choose sensible Fast/Balanced/Quality presets.
3. Add face tracking / detector refresh intervals to avoid full detection on every processed frame.
4. Add WebRTC stats (RTT, jitter, packet loss, encode/decode timing).
5. Add coturn + production HTTPS deployment example.
6. Add a small native companion client that receives the returned stream and exposes `Whirl Camera` as a local virtual webcam.
7. Add multi-GPU worker scheduling without changing the client protocol.

Use face replacement responsibly and with the permission of people whose likenesses are involved.
