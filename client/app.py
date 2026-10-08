"""Whirl: local virtual webcam backed by legacy Whirl or FaceFusion v4.

Only the desktop UI touches Tk widgets. The asyncio loop handles WebRTC and
network calls, posting preview frames and status changes into thread-safe queues.
"""
import asyncio
from collections import deque
from concurrent.futures import TimeoutError as FutureTimeout
import logging
import os
import queue
import sys
import threading
from time import monotonic
from urllib.parse import urlsplit

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk
import pyvirtualcam
import requests
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
from tkinter import filedialog

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.config import Config
from client.facefusion_backend import FaceFusionBackend
from client.telemetry import FrameProbe

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("whirl")

V4_MODE = "FaceFusion v4"
LEGACY_MODE = "Legacy Whirl"
V4_DEFAULT_URL = "http://127.0.0.1:8000"
LEGACY_DEFAULT_URL = "http://127.0.0.1:8080"
MODELS = [
    "hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256",
    "inswapper_128", "inswapper_128_fp16", "ghost_3_256",
]


class CameraTrack(VideoStreamTrack):
    """Camera frames, with an optional timing marker for round-trip measurement."""

    def __init__(self, capture, probe):
        super().__init__()
        self.capture = capture
        self.probe = probe

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        ok, frame = await asyncio.to_thread(self.capture.read)
        if not ok:
            frame = np.zeros((Config.FRAME_HEIGHT, Config.FRAME_WIDTH, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (Config.FRAME_WIDTH, Config.FRAME_HEIGHT))
        self.probe.mark(frame)
        video = VideoFrame.from_ndarray(frame, format="bgr24")
        video.pts, video.time_base = pts, time_base
        return video


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Whirl | Remote Face Swap")
        self.geometry("1050x840")
        self.minsize(750, 650)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.preview_panel = ctk.CTkFrame(self)
        self.preview_panel.grid(row=0, column=0, padx=14, pady=(14, 7), sticky="nsew")
        self.preview_label = ctk.CTkLabel(self.preview_panel, text="Connect to begin preview")
        self.preview_label.pack(fill="both", expand=True, padx=8, pady=8)

        controls = ctk.CTkFrame(self)
        controls.grid(row=1, column=0, padx=14, pady=7, sticky="ew")
        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(controls, text="Backend").grid(row=0, column=0, padx=10, pady=7)
        self.mode_var = ctk.StringVar(value=V4_MODE)
        self.mode_box = ctk.CTkOptionMenu(
            controls, values=[V4_MODE, LEGACY_MODE],
            variable=self.mode_var, command=self.change_mode
        )
        self.mode_box.grid(row=0, column=1, padx=8, pady=7, sticky="ew")

        ctk.CTkLabel(controls, text="Server URL").grid(row=0, column=2, padx=10, pady=7)
        self.url_entry = ctk.CTkEntry(controls)
        self.url_entry.insert(0, V4_DEFAULT_URL)
        self.url_entry.grid(row=0, column=3, padx=8, pady=7, sticky="ew")

        ctk.CTkLabel(controls, text="Swap model").grid(row=1, column=0, padx=10, pady=7)
        self.model_var = ctk.StringVar(value=MODELS[0])
        self.model_box = ctk.CTkOptionMenu(
            controls, values=MODELS, variable=self.model_var
        )
        self.model_box.grid(row=1, column=1, padx=8, pady=7, sticky="ew")

        ctk.CTkLabel(controls, text="API key (optional)").grid(
            row=1, column=2, padx=10, pady=7
        )
        self.key_entry = ctk.CTkEntry(controls, show="*")
        self.key_entry.grid(row=1, column=3, padx=8, pady=7, sticky="ew")

        self.source_button = ctk.CTkButton(
            controls, text="Choose source face", command=self.choose_source
        )
        self.source_button.grid(row=2, column=0, padx=10, pady=7)
        self.source_label = ctk.CTkLabel(
            controls, text="No source image selected", anchor="w"
        )
        self.source_label.grid(
            row=2, column=1, columnspan=3, padx=10, pady=7, sticky="ew"
        )

        self.connect_button = ctk.CTkButton(
            controls, text="Connect", command=self.start_connection
        )
        self.connect_button.grid(row=3, column=0, padx=10, pady=9)
        self.disconnect_button = ctk.CTkButton(
            controls, text="Disconnect", command=self.start_disconnect,
            state="disabled"
        )
        self.disconnect_button.grid(row=3, column=1, padx=8, pady=9, sticky="w")
        self.status_label = ctk.CTkLabel(
            controls, text="Disconnected", anchor="w"
        )
        self.status_label.grid(
            row=3, column=2, columnspan=2, padx=10, pady=9, sticky="ew"
        )

        stats = ctk.CTkFrame(self)
        stats.grid(row=2, column=0, padx=14, pady=(7, 14), sticky="ew")
        stats.grid_columnconfigure((0, 1), weight=1)
        self.fps_label = ctk.CTkLabel(stats, text="Output FPS: --")
        self.fps_label.grid(row=0, column=0, padx=12, pady=10)
        self.latency_label = ctk.CTkLabel(
            stats, text="Video round trip: -- ms"
        )
        self.latency_label.grid(row=0, column=1, padx=12, pady=10)

        self.source_path = None
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            self.status_label.configure(text="Camera 0 unavailable")
        self.events = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.run_async_loop, daemon=True)
        self.thread.start()
        self.peer = None
        self.backend = None
        self.video_task = None
        self.refresh_task = None
        self.streaming = False
        self.connecting = False
        self.mode_in_use = None
        self.probe = FrameProbe()
        self.alive = True
        self.after(40, self.poll_ui)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def run_async_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def change_mode(self, selected):
        current = self.url_entry.get().strip()
        if current in (V4_DEFAULT_URL, LEGACY_DEFAULT_URL):
            self.url_entry.delete(0, "end")
            self.url_entry.insert(
                0, V4_DEFAULT_URL if selected == V4_MODE else LEGACY_DEFAULT_URL
            )
        enabled = "normal" if selected == V4_MODE else "disabled"
        self.model_box.configure(state=enabled)
        self.key_entry.configure(state=enabled)

    def choose_source(self):
        path = filedialog.askopenfilename(
            title="Choose a consenting subject's source face",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp")]
        )
        if path:
            self.source_path = path
            self.source_label.configure(text=os.path.basename(path))

    def emit(self, kind, value):
        self.events.put((kind, value))

    def start_connection(self):
        if self.connecting or self.streaming:
            return
        mode = self.mode_var.get()
        source = self.source_path
        if mode == V4_MODE and not source:
            self.status_label.configure(text="Choose a source image first")
            return
        if not self.capture.isOpened():
            self.status_label.configure(text="No webcam available")
            return
        url = self.url_entry.get().strip().rstrip("/")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            self.status_label.configure(text="Enter a valid server URL")
            return

        self.connecting = True
        self.connect_button.configure(state="disabled")
        self.mode_box.configure(state="disabled")
        self.disconnect_button.configure(state="disabled")
        self.status_label.configure(text="Connecting...")
        self.probe = FrameProbe()
        self.mode_in_use = mode

        task = asyncio.run_coroutine_threadsafe(
            self.connect(mode, url, self.key_entry.get(), source, self.model_var.get()),
            self.loop
        )
        task.add_done_callback(self.connection_finished)

    def connection_finished(self, future):
        try:
            future.result()
        except Exception as exc:
            logger.exception("Connection failed")
            self.emit("status", f"Connection failed: {exc}")
            asyncio.run_coroutine_threadsafe(self.disconnect(), self.loop)
        else:
            self.emit("connected", None)

    async def connect(self, mode, url, api_key, source, model):
        self.streaming = True
        if mode == V4_MODE:
            self.backend = FaceFusionBackend(url, api_key)
            self.emit("status", "Opening FaceFusion session...")
            await asyncio.to_thread(self.backend.open, source, model)

        self.peer = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=[])
        )
        camera = CameraTrack(self.capture, self.probe)
        if mode == V4_MODE:
            # FaceFusion requires distinct send and receive m-lines.
            self.peer.addTransceiver(camera, direction="sendonly")
            self.peer.addTransceiver("video", direction="recvonly")
        else:
            self.peer.addTrack(camera)

        @self.peer.on("track")
        def on_track(track):
            if track.kind == "video":
                self.video_task = asyncio.create_task(self.display_track(track))

        @self.peer.on("connectionstatechange")
        async def connection_changed():
            self.emit("status", "WebRTC: " + self.peer.connectionState)

        await self.peer.setLocalDescription(await self.peer.createOffer())
        # aiortc gathers host ICE candidates during setLocalDescription().
        offer_sdp = self.peer.localDescription.sdp
        self.emit("status", "Negotiating WebRTC...")

        if mode == V4_MODE:
            answer_sdp = await asyncio.to_thread(self.backend.offer, offer_sdp)
        else:
            def legacy_offer():
                response = requests.post(
                    url + "/offer",
                    json={"sdp": offer_sdp, "type": "offer"}, timeout=35
                )
                response.raise_for_status()
                return response.json()["sdp"]
            answer_sdp = await asyncio.to_thread(legacy_offer)

        await self.peer.setRemoteDescription(
            RTCSessionDescription(sdp=answer_sdp, type="answer")
        )
        if mode == V4_MODE:
            self.refresh_task = asyncio.create_task(self.refresh_session())

    async def refresh_session(self):
        while self.streaming and self.backend is not None:
            await asyncio.sleep(7 * 60)
            if self.streaming and self.backend is not None:
                try:
                    await asyncio.to_thread(self.backend.refresh)
                except Exception as exc:
                    self.emit("status", f"Session refresh failed: {exc}")
                    break

    async def display_track(self, track):
        camera = None
        received = deque(maxlen=120)
        latencies = deque(maxlen=120)
        last_report = 0.0
        try:
            try:
                camera = pyvirtualcam.Camera(
                    width=Config.FRAME_WIDTH, height=Config.FRAME_HEIGHT,
                    fps=Config.FPS, fmt=pyvirtualcam.PixelFormat.BGR
                )
                self.emit("status", "Virtual camera: " + camera.device)
            except Exception as exc:
                logger.warning("Virtual camera unavailable: %s", exc)
                self.emit("status", "Preview only (virtual camera unavailable)")

            while self.streaming:
                frame = await track.recv()
                img = frame.to_ndarray(format="bgr24")
                latency = self.probe.read_and_hide(img)
                if latency is not None:
                    latencies.append(latency)

                if camera is not None:
                    try:
                        camera.send(img)
                    except Exception as exc:
                        logger.warning("Virtual camera send failed: %s", exc)
                        camera.close()
                        camera = None
                        self.emit("status", "Preview only (virtual camera failed)")

                # Never backlog old preview frames.
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put_nowait(img)

                now = monotonic()
                received.append(now)
                if now - last_report >= 0.5:
                    fps = (
                        (len(received) - 1) / (received[-1] - received[0])
                        if len(received) > 1 and received[-1] > received[0]
                        else 0.0
                    )
                    ordered = sorted(latencies)
                    p50 = ordered[len(ordered) // 2] if ordered else None
                    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * .95))] if ordered else None
                    self.emit("stats", (fps, p50, p95))
                    last_report = now
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Video track stopped: %s", exc)
            self.emit("status", f"Video stopped: {exc}")
        finally:
            if camera is not None:
                camera.close()

    def poll_ui(self):
        if not self.alive:
            return
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status_label.configure(text=str(value)[:110])
            elif kind == "connected":
                self.connecting = False
                self.disconnect_button.configure(state="normal")
                self.status_label.configure(text="Connected (awaiting video)")
            elif kind == "disconnected":
                self.connecting = False
                self.connect_button.configure(state="normal")
                self.disconnect_button.configure(state="disabled")
                self.mode_box.configure(state="normal")
                self.status_label.configure(text="Disconnected")
            elif kind == "stats":
                fps, p50, p95 = value
                self.fps_label.configure(text=f"Output FPS: {fps:.1f}")
                if p50 is not None:
                    self.latency_label.configure(
                        text=f"Video round trip: {p50:.0f} ms median / {p95:.0f} ms p95"
                    )
                else:
                    self.latency_label.configure(text="Video round trip: -- ms (no tag)")
        try:
            frame = self.frames.get_nowait()
        except queue.Empty:
            frame = None
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            # Resize preview; the virtual camera still gets full resolution.
            preview_width = max(320, self.preview_panel.winfo_width() - 24)
            preview_height = max(200, self.preview_panel.winfo_height() - 24)
            image.thumbnail((preview_width, preview_height))
            picture = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=picture, text="")
            self.preview_label.image = picture
        self.after(40, self.poll_ui)

    def start_disconnect(self):
        self.disconnect_button.configure(state="disabled")
        self.emit("status", "Disconnecting...")
        asyncio.run_coroutine_threadsafe(self.disconnect(), self.loop)

    async def disconnect(self):
        self.streaming = False
        if self.refresh_task:
            self.refresh_task.cancel()
            self.refresh_task = None
        if self.video_task:
            self.video_task.cancel()
            self.video_task = None
        if self.peer:
            try:
                await self.peer.close()
            finally:
                self.peer = None
        if self.backend:
            backend, self.backend = self.backend, None
            await asyncio.to_thread(backend.close)
        self.emit("disconnected", None)

    def on_closing(self):
        self.alive = False
        try:
            future = asyncio.run_coroutine_threadsafe(self.disconnect(), self.loop)
            future.result(timeout=6)
        except (FutureTimeout, Exception):
            logger.warning("Shutdown cleanup did not finish")
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.capture.release()
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("Dark")
    App().mainloop()
