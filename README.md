<p align="center">
  <img src="web/assets/whirl-logo.svg" alt="Whirl" width="430" />
</p>

# Whirl

Whirl streams a browser’s webcam to another computer over WebRTC, applies a face swap on that computer, and returns the processed video to the browser. Live Studio shows the original and returned feeds side by side. This preview is for local development and testing on a trusted LAN.

The browser captures the webcam. The server keeps only the newest pending frame and tracks facial landmarks between detector refreshes. Live Studio reports the FPS of the returned stream, the server’s per-frame processing time, and the number of stale frames discarded by the server.

## Quick start

Use Python 3.11. Start with passthrough to check capture, signaling, and return video before installing face models.

### Windows with an NVIDIA GPU

Install a current NVIDIA driver and the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). In a checkout of this repository, run:

```powershell
.\install.bat
.\start.bat
```

The Windows installer uses ONNX Runtime GPU 1.23.2 with CUDA 12 and cuDNN 9. It installs the NVIDIA runtime libraries into `.venv` and runs a CUDA inference check. The initial download can take a while. For a transport-only install in a fresh checkout, use `.\install.bat -Backend transport`. For intentional CPU face inference, use `.\install.bat -Backend cpu`.

Open [Live Studio](http://localhost:8080/), allow camera access, select **Passthrough**, and start a session.

### macOS and Linux

```bash
./install.sh --backend transport
./start.sh
```

For face models, pass `--backend cpu` on macOS or `--backend cuda` on an NVIDIA Linux machine with a compatible driver. The browser can run on a different OS from the server. The reference GPU test used Windows.

### Repair or verify CUDA

Re-run `.\install.bat -Backend cuda` to repair a checkout that contains the conflicting CPU wheel. Both ONNX Runtime packages write into the same Python import path. The installer replaces that mixed installation and verifies an inference with CUDA input and output buffers.

```powershell
.\.venv\Scripts\python.exe -m server.inference
```

An optional `WHIRL_CUDA_LIBRARY_DIR` points to an existing CUDA 12 and cuDNN 9 runtime directory when you maintain those libraries yourself. Set it in the environment for both installation and launch. On Linux, configure the system library loader for that directory as needed. Face engines report an error if a model session cannot initialize with the selected provider. If CUDA reports an allocation failure, free GPU memory or use `CUDA_VISIBLE_DEVICES` to select an available GPU before running the check or launching Whirl.

## Enable face swapping

1. Review the [model terms and upstream sources](MODEL_LICENSES.md).
2. Install the InsightFace `buffalo_l` pack so that `det_10g.onnx` and `w600k_r50.onnx` are in `~/.insightface/models/buffalo_l/` on the server. Set `WHIRL_INSIGHTFACE_ROOT` to use a different InsightFace root.
3. Place the swap weights in `models/` on the server. Use `inswapper_128.onnx` or `hyperswap_1a_256.onnx` to reproduce the tested configurations. The full model table is in [MODEL_LICENSES.md](MODEL_LICENSES.md).
4. Reload Live Studio, select the engine, and choose a source portrait you have permission to use. Start a session.

The repository contains no model weights. The 128 and 256 in the model names describe face crop sizes. Browser capture can request up to 720p at 30 FPS.

## Test on a second computer

Browsers require a secure context to open cameras and microphones. On a trusted LAN, use an existing SSH connection to forward the page and signaling port to the client’s localhost:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@GPU_HOST
```

On the client, open `http://localhost:8080/` in your browser. The SSH tunnel carries HTTP signaling. The peers still need a usable WebRTC media path between the two machines. A trusted HTTPS reverse proxy is another way to serve the page.

Whirl’s HTTP listener defaults to `127.0.0.1:8080`. Set `WHIRL_HOST` explicitly if you need to bind the development server to a LAN address. The session API has no authentication. Keep this preview on a trusted network. `WHIRL_STUN_URL` configures STUN, and `WHIRL_TURN_URL`, `WHIRL_TURN_USERNAME`, and `WHIRL_TURN_CREDENTIAL` configure an optional relay. Use dedicated credentials when setting up TURN.

For microphone testing, put on headphones, choose **Voice → Passthrough test**, and start a new session. Audio returns over WebRTC without voice conversion. Echo cancellation, noise suppression, and automatic gain control are disabled for this test.

## What we’ve measured

In a two-computer LAN test, Live Studio showed **30.0 FPS** on the return in passthrough mode and **25.0 FPS** with HyperSwap 1a 256 on an RTX 5000 Ada. The HyperSwap screenshot showed **33.36 ms** average server processing per frame and **135** stale frames dropped after **637** processed frames. These are readings from individual runs. Server processing time excludes capture, encoding, network transport, decoding, and display.

![Whirl Live Studio showing the local webcam beside the HyperSwap return at 25 FPS](docs/images/whirl-hyperswap-lan.png)

*HyperSwap 1a 256 running on the RTX 5000 Ada and returning to a second computer over WebRTC.*

The browser preview returns video to Live Studio. The separate [desktop prototype](https://github.com/saintbrodie/whirl/tree/feature/facefusion-v4-webrtc) can send returned frames to an already installed virtual camera through `pyvirtualcam`.

## License

Whirl’s code is available under the [MIT license](LICENSE). See [model licenses](MODEL_LICENSES.md) for the weights.
