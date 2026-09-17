<p align="center">
  <img src="web/assets/whirl-logo.svg" alt="Whirl" width="430" />
</p>

<p align="center">
  <strong>Remote realtime identity processing over WebRTC.</strong><br />
  Capture locally. Process remotely. Return the newest media with as little latency as possible.
</p>

---

## What is Whirl?

Whirl is a browser-first remote realtime media stack. Today it can capture a webcam on a lightweight client, send the video to a remote GPU, run a selectable face-swap engine, and return the processed stream over the same WebRTC connection.

Whirl now also has an optional **microphone passthrough** path. The passthrough does not change the voice yet; it exists to validate browser microphone capture, WebRTC audio transport, remote return audio, and playback before adding realtime voice conversion.

```text
Client browser                                  GPU host

Camera ──► getUserMedia() ── WebRTC ─────────► latest-frame video queue
                                                   │
                                                   ▼
                                           detect / track face
                                                   │
                                                   ▼
                                              swap engine
                                                   │
Camera ◄──────── processed WebRTC video ◄─────────┘

Microphone ─► getUserMedia() ─ WebRTC ─────────► audio passthrough
                                                   │
Speakers / headphones ◄── returned audio ◄────────┘
```

The next audio milestone is a pluggable realtime voice-conversion engine, with **MeanVC2** planned as the first backend to evaluate.

## Design goals

Whirl is built around **latency rather than throughput**.

- stale video frames are dropped instead of queued
- only the newest pending video frame is processed
- target landmarks are tracked between full detector refreshes
- model sessions are reused instead of reloaded per frame
- browser capture belongs to the client machine, not the GPU host
- face and voice backends remain replaceable behind stable transport/session layers
- performance is measured in the UI instead of guessed

The intended end state is a lightweight companion that exposes both **Whirl Camera** and **Whirl Microphone** as local virtual devices.

## Current UI

The browser control surface currently includes:

- local camera selection
- source-face upload with preview
- face-swap engine selection
- local and processed video previews
- optional microphone WebRTC passthrough
- connection state
- current and average processing time
- returned video FPS
- rolling server processing FPS
- detector/tracker + swap timing breakdown
- processed-frame count
- stale-frame drop count

The interface uses Whirl's own visual language: the provided spiral/wordmark, `#864aa5` purple, warm off-white surfaces, serif typography, flat controls, and restrained one-pixel borders.

## Face engines

| Engine | Model size | Notes |
| --- | ---: | --- |
| `passthrough` | — | WebRTC transport testing without inference |
| `inswapper_128` | 128×128 | InsightFace INSwapper |
| `hyperswap_1a_256` | 256×256 | HyperSwap 1a |
| `hyperswap_1b_256` | 256×256 | HyperSwap 1b |
| `hyperswap_1c_256` | 256×256 | HyperSwap 1c |
| `alphaface_256` | 256×256 | AlphaFace |

Model files are **not** stored in the repository. Put the corresponding ONNX files in `models/`:

```text
whirl/
├─ models/
│  ├─ inswapper_128.onnx
│  ├─ hyperswap_1a_256.onnx
│  ├─ hyperswap_1b_256.onnx
│  ├─ hyperswap_1c_256.onnx
│  └─ alphaface_256.onnx
├─ server/
└─ web/
```

Missing models appear unavailable in the UI instead of crashing startup.

Model licenses differ. The current metadata marks HyperSwap as ResearchRAIL and AlphaFace / INSwapper as non-commercial. Verify the upstream license for a model before distributing or commercializing a deployment.

## Quick start

Whirl currently targets Python 3.10+; **Python 3.11 is preferred** on the GPU host.

### Windows

Clone the branch, then use the included scripts:

```powershell
git clone https://github.com/saintbrodie/whirl.git
cd whirl
git checkout rewrite/webrtc-architecture

.\install.bat
.\start.bat
```

`install.bat` creates `.venv`, upgrades pip/setuptools/wheel, and installs `server/requirements.txt`. It prefers Python 3.11, then 3.10, then falls back to the available `python` command.

`start.bat` runs Whirl using the venv Python. If `.venv` is missing, it automatically runs the installer first.

PowerShell equivalents are also included:

```powershell
.\install.ps1
.\start.ps1
```

To rebuild the environment from scratch:

```powershell
.\install.ps1 -Force
```

### macOS / Linux

```bash
git clone https://github.com/saintbrodie/whirl.git
cd whirl
git checkout rewrite/webrtc-architecture

./install.sh
./start.sh
```

### Manual setup

The scripts are only convenience wrappers; manual setup still works:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r server/requirements.txt
python -m server.main
```

Whirl serves on:

```text
http://localhost:8080
```

## Recommended testing order

Start simple and add one variable at a time:

1. **Video / Passthrough** — verify browser camera → GPU host → browser return.
2. **Video / INSwapper** — verify source upload and GPU face replacement.
3. **Video performance** — note return FPS, server FPS, average process time, detector spikes, and dropped frames.
4. **Voice / Passthrough test** — use headphones, select `Passthrough test`, start a new session, and verify your microphone comes back over WebRTC.
5. **HyperSwap / AlphaFace** — benchmark additional face engines once the baseline is stable.
6. **MeanVC2** — planned first realtime voice-conversion backend after the audio transport baseline is validated.

The microphone passthrough deliberately disables browser echo cancellation, noise suppression, and automatic gain control so later voice-conversion tests receive a less-processed microphone signal. **Use headphones** during passthrough testing to avoid an acoustic feedback loop.

## Remote-browser testing without HTTPS

Browsers require a secure context for camera and microphone access. `localhost` is the development exception.

For quick LAN testing from another computer, tunnel Whirl's web/API port over SSH from the client:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@GPU_HOST
```

Then open:

```text
http://localhost:8080
```

The browser sees a localhost origin and captures the **client computer's** camera and microphone, while the Whirl server is actually running on the GPU machine.

The SSH tunnel carries the page/API/signaling traffic. WebRTC establishes the media connection separately.

For internet deployment, add HTTPS and TURN rather than relying on the development tunnel.

## Configuration

Whirl uses environment variables for deployment and engineering tuning:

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

`WHIRL_DET_SIZE` controls the square detector input size. `WHIRL_DETECT_INTERVAL` controls how many successfully tracked processed frames can pass before a full detector refresh. These are engineering controls, not normal user-facing knobs.

## Architecture

```text
server/
  engines/
    base.py       common face-engine interface
    onnx.py       detection/tracking + INSwapper + two-input ONNX adapters
    registry.py   model metadata and lazy loading

  main.py         FastAPI, signaling, API, static web serving
  rtc.py          latest-frame video transform + audio passthrough track
  session.py      per-user engine/source/tracking state and metrics
  settings.py     host, model path, STUN and TURN configuration

web/
  assets/
    whirl-logo.svg
    whirl-mark.svg
  index.html      Whirl control surface
  app.js          browser capture, WebRTC, FPS, source/engine/audio controls
  styles.css      Whirl visual system

models/           local model files; gitignored

install.bat       Windows one-command venv/dependency installer
start.bat         Windows launcher
install.ps1       PowerShell installer implementation
start.ps1         PowerShell launcher implementation
install.sh        macOS/Linux installer
start.sh          macOS/Linux launcher
```

### Video path

1. Browser creates a Whirl session.
2. Browser captures the client camera at up to 720p30.
3. Camera track is offered over WebRTC.
4. GPU server continuously drains the incoming video track.
5. Only the newest pending frame is retained for processing.
6. Initial/periodic frames get a full target-face detector refresh.
7. Five target landmarks are tracked with optical flow between refreshes.
8. Face inference runs away from the asyncio event loop.
9. Processed `VideoFrame` returns over the same peer connection.
10. Browser renders the remote track and reports return FPS alongside server metrics.

### Audio path — transport baseline

When `Voice → Passthrough test` is enabled before starting a session:

1. Browser captures mono microphone audio with a 48 kHz preference.
2. Browser sends the audio track alongside video over WebRTC.
3. Server returns the decoded audio frames unchanged.
4. Browser plays the returned audio through the client's normal output device.

This deliberately proves the transport before introducing a model, chunk buffering, reference audio, or A/V synchronization.

The planned voice layer will keep transport separate from the model backend:

```text
WebRTC audio track
       │
       ▼
VoiceEngine
  ├─ passthrough
  ├─ MeanVC2      planned first
  ├─ Conan        benchmark candidate
  ├─ X-VC         benchmark candidate
  └─ future engines
       │
       ▼
returned WebRTC audio
```

## Performance philosophy

Whirl should feel like a webcam, not a render queue.

That means the project prioritizes:

- **freshness over frame completeness**
- **tracking between detections**
- **small face crops over whole-frame inference** where the model permits it
- **reusable model sessions**
- **pluggable face and voice engines**
- **measured latency and FPS**
- **separate video and audio workers** once voice conversion is introduced

For voice, the equivalent rule will be to keep inference time safely below the audio block duration and to measure actual microphone-to-return latency rather than only model inference time.

## Roadmap

- [x] Browser → GPU → browser video between two physical machines
- [x] INSwapper on the target NVIDIA host
- [x] Latest-frame dropping
- [x] Target tracking between periodic detector refreshes
- [x] Returned FPS + rolling server processing FPS telemetry
- [x] One-command `.venv` install/start scripts for Windows and macOS/Linux
- [x] Optional WebRTC microphone passthrough transport
- [ ] Validate microphone passthrough on the Mac → Windows GPU path
- [ ] Add WebRTC RTT, jitter, packet-loss, encode/decode, and end-to-end latency telemetry
- [ ] Validate HyperSwap and AlphaFace on the target NVIDIA host
- [ ] Benchmark face engines and create sensible Fast / Balanced / Quality presets
- [ ] Add `VoiceEngine` registry + reference-audio API
- [ ] Integrate and benchmark **MeanVC2** realtime voice conversion
- [ ] Benchmark Conan / X-VC / other newer realtime VC engines against MeanVC2
- [ ] Measure and automatically compensate A/V offset when voice conversion adds delay
- [ ] Build the **Whirl Camera + Whirl Microphone** local companion
- [ ] Add production HTTPS + coturn example
- [ ] Add multi-GPU worker/session scheduling without changing the client protocol

## Virtual device direction

A webpage can display returned media, but it cannot register native OS camera or microphone devices. The intended companion layer is:

```text
Physical camera + microphone
          │
          ▼
      Whirl client
          │ WebRTC
          ▼
       Remote GPU
      ┌───────────┐
      │ face      │
      │ voice     │
      └───────────┘
          │ WebRTC
          ▼
    Whirl companion
      │         │
      ▼         ▼
Whirl Camera  Whirl Microphone
      │         │
      └────┬────┘
           ▼
 Zoom / Teams / Discord / OBS / Meet
```

---

<p align="center">
  <img src="web/assets/whirl-mark.svg" alt="Whirl mark" width="96" />
</p>

<p align="center">
  <sub>Use face and voice transformation responsibly and with appropriate permission.</sub>
</p>
