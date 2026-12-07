<p align="center">
  <img src="web/assets/whirl-logo.svg" alt="Whirl" width="430" />
</p>

# Whirl

Run live face swapping on a separate workstation and get the processed video back in your browser. Whirl sends your webcam over WebRTC, and Live Studio shows the original and returned feeds side by side. Choose a face model and a source portrait, or use passthrough to return the original feed.

Whirl keeps the newest pending frame so the return stays current when processing falls behind. Live Studio shows return FPS, server processing time, and stale frames dropped.

## Install Whirl

Use Python 3.11 on the computer running the server.

### Windows with an NVIDIA GPU

Install a current NVIDIA driver and the Visual C++ x64 runtime. [Microsoft runtime download](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

```powershell
.\install.bat
.\start.bat
```

The installer sets up CUDA 12 and cuDNN 9 in `.venv` and checks that the GPU can run inference. Use `.\install.bat -Backend cpu` for CPU face swapping or `.\install.bat -Backend transport` for passthrough only.

### macOS and Linux

Use `./install.sh --backend cpu` for CPU face swapping, or `./install.sh --backend cuda` on an NVIDIA Linux workstation. Use `./install.sh --backend transport` for passthrough only. Then run `./start.sh`.

Open `http://localhost:8080/`, allow camera access, choose your camera, and start a session. **Passthrough** works without model files.

## Download face models

1. Download [`buffalo_l.zip`](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip) and extract it on the server so `det_10g.onnx` and `w600k_r50.onnx` are in `~/.insightface/models/buffalo_l/`. Set `WHIRL_INSIGHTFACE_ROOT` if you keep the InsightFace models elsewhere.
2. Download a model from the table and put the `.onnx` file in Whirl’s `models/` directory on the server.
3. Reload Live Studio, select the model, and choose a source portrait you have permission to use. Start the session to see the face-swapped return.

| Model | Face crop | Download |
| --- | ---: | --- |
| INSwapper 128 | 128 × 128 | [`inswapper_128.onnx`](https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx) |
| HyperSwap 1a 256 | 256 × 256 | [`hyperswap_1a_256.onnx`](https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx) |
| HyperSwap 1b 256 | 256 × 256 | [`hyperswap_1b_256.onnx`](https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1b_256.onnx) |
| HyperSwap 1c 256 | 256 × 256 | [`hyperswap_1c_256.onnx`](https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1c_256.onnx) |
| AlphaFace 256 | 256 × 256 | [`alphaface_256.onnx`](https://github.com/facefusion/facefusion-assets/releases/download/models-3.9.0/alphaface_256.onnx) |

Browser capture requests up to 720p at 30 FPS. Review the terms for the models you use. [Model licenses](MODEL_LICENSES.md)

## Connect from another computer

Browsers require HTTPS or localhost to access a camera and microphone. On a trusted network, run this on the client to access Whirl over SSH:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@GPU_HOST
```

On the client, open `http://localhost:8080/` in your browser. The tunnel carries the page and signaling. WebRTC media needs a network path between the client and server. You can also serve Live Studio through a trusted HTTPS reverse proxy.

Whirl listens on `127.0.0.1:8080` by default. Set `WHIRL_HOST` to bind to a LAN address. The session API is unauthenticated, so keep it within your trusted network. Configure STUN with `WHIRL_STUN_URL` or a TURN relay with `WHIRL_TURN_URL`, `WHIRL_TURN_USERNAME`, and `WHIRL_TURN_CREDENTIAL`.

To send your microphone through the same connection, put on headphones, select **Voice → Passthrough test**, and start a new session. Whirl returns the microphone audio as captured, with browser echo cancellation, noise suppression, and automatic gain control disabled.

## LAN performance

On a two-computer LAN with an RTX 5000 Ada, Live Studio showed **30.0 FPS** with passthrough and **25.0 FPS** with HyperSwap 1a 256. The HyperSwap session averaged **33.36 ms** of server processing per frame, with **637** frames processed and **135** stale frames dropped at the time of the screenshot. Camera-to-preview latency also includes capture, encoding, network transit, decoding, and display.

![Whirl Live Studio showing the local webcam beside the HyperSwap return at 25 FPS](docs/images/whirl-hyperswap-lan.png)

*HyperSwap 1a 256 on the RTX 5000 Ada, with the result returned to a second computer over WebRTC.*

For virtual-camera output, the separate desktop client sends returned frames to an installed virtual-camera backend. [Whirl desktop client](https://github.com/saintbrodie/whirl/tree/feature/facefusion-v4-webrtc)

## Verify CUDA

On Windows, re-run `.\install.bat -Backend cuda` to repair a mixed CPU and GPU ONNX Runtime install. To check CUDA and cuDNN in the existing environment, run:

```powershell
.\.venv\Scripts\python.exe -m server.inference
```

Whirl reports an error if a GPU model cannot initialize on CUDA. If CUDA runs out of memory, free GPU memory or use `CUDA_VISIBLE_DEVICES` to select another GPU. If you manage CUDA 12 and cuDNN 9 libraries yourself, set `WHIRL_CUDA_LIBRARY_DIR` before installing and starting Whirl. On Linux, configure the system library loader for that directory as needed.

## License

Whirl’s code is available under the [MIT license](LICENSE). Model weights have separate [usage terms](MODEL_LICENSES.md).
