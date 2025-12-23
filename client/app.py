
import asyncio
import threading
import logging
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.contrib.media import MediaPlayer
import requests
import json
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("client")

class CameraTrack(VideoStreamTrack):
    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        
        ret, frame = self.cap.read()
        if not ret:
            # Send blank frame if camera fails
            frame = np.zeros((Config.FRAME_HEIGHT, Config.FRAME_WIDTH, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (Config.FRAME_WIDTH, Config.FRAME_HEIGHT))
            
        from av import VideoFrame
        new_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        new_frame.pts = pts
        new_frame.time_base = time_base
        return new_frame

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Hyperswap Client")
        self.geometry(f"{Config.FRAME_WIDTH + 50}x{Config.FRAME_HEIGHT + 200}")
        
        # UI Elements
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.pack(expand=True, fill="both")
        
        self.controls_frame = ctk.CTkFrame(self)
        self.controls_frame.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        
        self.connect_btn = ctk.CTkButton(self.controls_frame, text="Connect", command=self.start_connection)
        self.connect_btn.pack(side="left", padx=10)
        
        self.delay_slider = ctk.CTkSlider(self.controls_frame, from_=0, to=1000, command=self.update_delay)
        self.delay_slider.pack(side="left", padx=10, fill="x", expand=True)
        self.delay_label = ctk.CTkLabel(self.controls_frame, text="Delay: 0ms")
        self.delay_label.pack(side="left", padx=10)

        # State
        self.cap = cv2.VideoCapture(0)
        self.pc = None
        self.loop = asyncio.new_event_loop()
        self.running = True
        
        # Start async loop in thread
        self.thread = threading.Thread(target=self.run_async_loop, daemon=True)
        self.thread.start()

    def run_async_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def start_connection(self):
        asyncio.run_coroutine_threadsafe(self.connect(), self.loop)

    def update_delay(self, value):
        self.delay_label.configure(text=f"Delay: {int(value)}ms")
        # TODO: Implement delay buffer logic

    async def connect(self):
        self.pc = RTCPeerConnection()
        
        # Add local tracks
        self.pc.addTrack(CameraTrack(self.cap))
        
        @self.pc.on("track")
        def on_track(track):
            logger.info(f"Received track: {track.kind}")
            if track.kind == "video":
                asyncio.ensure_future(self.display_track(track))

        # Create Offer
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)
        
        # Send to Server
        payload = {
            "sdp": self.pc.localDescription.sdp,
            "type": self.pc.localDescription.type
        }
        
        try:
            response = requests.post(f"http://{Config.HOST}:{Config.PORT}/offer", json=payload)
            response.raise_for_status()
            answer = response.json()
            await self.pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
        except Exception as e:
            logger.error(f"Connection failed: {e}")

    async def display_track(self, track):
        # Initialize Virtual Camera
        # fmt = pyvirtualcam.PixelFormat.BGR
        # with pyvirtualcam.Camera(width=Config.FRAME_WIDTH, height=Config.FRAME_HEIGHT, fps=Config.FPS, fmt=fmt) as cam:
        # For now, we instantiate it outside or handle the context carefully.
        # Ideally, the user needs OBS Virtual Cam or Unity Capture installed.
        
        import pyvirtualcam
        
        try:
            with pyvirtualcam.Camera(width=Config.FRAME_WIDTH, height=Config.FRAME_HEIGHT, fps=Config.FPS, fmt=pyvirtualcam.PixelFormat.BGR) as cam:
                logger.info(f"Virtual Camera started: {cam.device}")
                
                while self.running:
                    try:
                        frame = await track.recv()
                        img = frame.to_ndarray(format="bgr24")
                        
                        # Send to Virtual Camera
                        cam.send(img)
                        cam.sleep_until_next_frame()
                        
                        # Convert to PIL for Tkinter
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img_pil = Image.fromarray(img_rgb)
                        img_tk = ImageTk.PhotoImage(img_pil)
                        
                        # Update UI (thread safe)
                        self.video_label.configure(image=img_tk)
                        self.video_label.image = img_tk  # Keep reference
                        
                    except Exception as e:
                        logger.error(f"Error processing frame: {e}")
                        break
        except Exception as e:
            logger.error(f"Could not start Virtual Camera: {e}")
            # Fallback to just UI display if Virtual Cam fails
            while self.running:
                try:
                    frame = await track.recv()
                    img = frame.to_ndarray(format="bgr24")
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)
                    img_tk = ImageTk.PhotoImage(img_pil)
                    self.video_label.configure(image=img_tk)
                    self.video_label.image = img_tk
                except Exception as e:
                    break

    def on_closing(self):
        self.running = False
        if self.cap:
            self.cap.release()
        if self.pc:
            asyncio.run_coroutine_threadsafe(self.pc.close(), self.loop)
        self.destroy()

if __name__ == "__main__":
    ctk.set_appearance_mode("Dark")
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
