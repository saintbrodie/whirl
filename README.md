# Whirl: remote face swapping and virtual webcam

Whirl streams your local webcam to a remote GPU, applies a face swap, and
returns the processed video to a local preview and virtual webcam. You can
choose between two backends:

- **FaceFusion v4 (new):** Whirl is a client for FaceFusion's streaming API.
  It handles source-face upload, model selection, WebRTC setup, and session
  refresh. This is the recommended experimental backend.
- **Legacy Whirl:** The existing `server/main.py` FastAPI + InsightFace
  server remains available for side-by-side performance comparisons.

Voice conversion is **not** implemented yet. Legacy `AudioProcessor` is
a placeholder, and FaceFusion v4 currently returns/pass-through audio without
providing RVC.

## FaceFusion v4 quick start

### 1. Start the remote GPU server

Follow the [official FaceFusion installation guide](https://docs.facefusion.io/installation),
including the CUDA / ONNX Runtime setup appropriate for your GPU. Use the
[v4-beta release](https://github.com/facefusion/facefusion/tree/v4-beta)
for a pinned beta build:

```bash
git clone https://github.com/facefusion/facefusion.git
cd facefusion
git checkout v4-beta
# Complete the official installation before launching the API.
python facefusion.py api --api-host 127.0.0.1 --api-port 8000 --api-session-limit 1
```

For **remote** use, set `--api-host` to an address the client can reach, such
as the server's VPN address, and allow TCP 8000 and its WebRTC UDP traffic
through the appropriate firewall or VPN. If binding to `0.0.0.0`, keep the
API restricted to a trusted network. Protect the API with the
`FACEFUSION_API_KEY` environment variable. Do not expose an unauthenticated
FaceFusion API directly to the public internet.

**Networking limitation:** FaceFusion v4 currently does not include STUN,
TURN, or trickle ICE. Client and server must be directly reachable over the
selected network; a VPN with suitable routing is often the easiest approach.
Browser HTTPS requirements are not involved because Whirl is a desktop client.

### 2. Run the Whirl client

```bash
git clone https://github.com/saintbrodie/whirl.git
cd whirl
python -m pip install -r client/requirements.txt
python client/app.py
```

Install a supported virtual-camera backend, such as OBS Virtual Camera on
Windows or `v4l2loopback` on Linux. The preview remains usable without a
virtual camera.

In the Whirl interface:

1. Choose **FaceFusion v4**.
2. Enter the remote FaceFusion API URL, e.g. `http://192.168.1.50:8000`.
3. Choose a source image you have permission to use.
4. Pick a FaceFusion-supported swap model (HyperSwap 1A by default).
5. Enter `FACEFUSION_API_KEY` if configured on the server.
6. Click **Connect**. On success, the processed stream appears in the preview
   and in your system's virtual-camera device.

The source photo is uploaded once per connection. Closing a connection removes
the API session and its associated temporary assets. FaceFusion tokens are
automatically refreshed every seven minutes while streaming.

### 3. Read the diagnostics

- **Output FPS** is measured on decoded frames received by the client.
- **Video round trip (median / p95)** measures the time from a local video
  frame being marked to the same marked frame returning from FaceFusion.
  It includes local encode, network transport, remote inference, and return
  decode, but not physical camera exposure or downstream application display.
- The probe places a narrow, temporary marker in the bottom-left 16 pixels of
  outgoing frames. Whirl conceals it on return. If video re-encoding destroys
  the marker, the display reads `-- ms (no tag)` instead of inventing a value.
- Compare the same source, model, resolution and network in both backend modes
  when benchmarking them. End-to-end latency is often more important than FPS.

## Legacy backend

To run the original backend:

```bash
cd server
python -m pip install -r requirements.txt
cd ..
python server/main.py
```

Select **Legacy Whirl** in the client and enter
`http://<server-ip>:8080`. The legacy server requires an ONNX face-swap model
at the path configured in `common/config.py`; if no model is present it
passes frames through. The legacy code currently does not expose a source-face
upload endpoint, so selecting a source photo in the new client only works in
FaceFusion v4 mode. It is kept as a comparison baseline.

## Constraints and next steps

- This release is an **integration candidate**, not proof that v4 is faster.
  Validate the actual frame rate and round-trip latency on the target Windows
  GPU, especially over a WAN/VPN.
- WebRTC currently uses host-only ICE candidates, intentionally matching the
  FaceFusion v4 beta server. NAT traversal, TURN, recovery after disconnection,
  and fine-tuned frame buffering are future work.
- Virtual-camera support depends on the installed platform driver.
- RVC and lip/audio synchronization are future work.
- Do not assume all FaceFusion models have unrestricted commercial rights.
  Check the FaceFusion license and each individual model's license, including
  HyperSwap's ResearchRAIL terms. Use authorized/consensual faces.

## Development checks

```bash
python -m compileall -q client common server tests
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests cover frame-tag validation, in-flight latency tracking, and the
FaceFusion session/asset/state/stream HTTP flow with mocked responses. Live
GPU compatibility remains to be verified on a real server.

## License

Whirl’s code is available under the [MIT license](LICENSE). FaceFusion, virtual-camera backends, and model weights have their own terms. This checkout does not include the FaceFusion service, a virtual-camera driver, or model weights. See the [browser edition’s model notes](https://github.com/saintbrodie/whirl/blob/main/MODEL_LICENSES.md) for the InsightFace and HyperSwap terms.
