import cv2
import numpy as np
import logging
import time
import os
import torch

try:
    import insightface
    from insightface.app import FaceAnalysis
except ImportError:
    insightface = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from common.config import Config

class VideoProcessor:
    def __init__(self):
        logger.info("Initializing VideoProcessor...")
        self.frame_count = 0
        self.face_analyser = None
        self.swapper = None
        
        if insightface:
            try:
                # Initialize Face Analysis (Face Detection)
                # providers=['CUDAExecutionProvider'] if GPU else ['CPUExecutionProvider']
                self.face_analyser = FaceAnalysis(name='buffalo_l')
                self.face_analyser.prepare(ctx_id=0, det_size=(640, 640))
                
                # Load Swapper Model
                model_path = Config.FACE_SWAP_MODEL_PATH
                if os.path.exists(model_path):
                    self.swapper = insightface.model_zoo.get_model(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
                else:
                    logger.warning(f"Face Swap model not found at {model_path}. Swapping will be disabled.")
            except Exception as e:
                logger.error(f"Failed to initialize models: {e}")
        else:
            logger.warning("InsightFace not installed. Video processing will be disabled.")

        # Dummy face for testing if no source selected yet
        self.source_face = None

    def set_source_face(self, face_image: np.ndarray):
        """
        Extract embedding from source image
        """
        if self.face_analyser:
            faces = self.face_analyser.get(face_image)
            if faces:
                self.source_face = faces[0]
                logger.info("Source face set successfully.")
            else:
                logger.error("No face detected in source image.")

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Input: BGR numpy array
        Output: BGR numpy array (swapped)
        """
        if not self.swapper or not self.face_analyser:
            # Fallback: Just return frame (maybe add text)
            # cv2.putText(frame, "No Model", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame

        try:
            # 1. Detect faces in target frame
            faces = self.face_analyser.get(frame)
            
            # 2. Swap (if source face is set)
            if self.source_face:
                for face in faces:
                    frame = self.swapper.get(frame, face, self.source_face, paste_back=True)
            else:
                 # If no source face, maybe simply draw boxes?
                 for face in faces:
                     bbox = face.bbox.astype(int)
                     cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
        except Exception as e:
            logger.error(f"Inference error: {e}")
            
        return frame

class AudioProcessor:
    def __init__(self):
        logger.info("Initializing AudioProcessor (RVC)...")
        # RVC requires intricate setup (Hubert, FAISS, Net). 
        # For now, we set up the structure.
        self.rvc_model = None
        
    def process_audio(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Input: float32/int16 numpy array
        Output: float32/int16 numpy array (converted)
        """
        # Placeholder for RVC inference
        # If we had a model loaded:
        # return self.rvc_model.infer(audio_data, seed=...)
        return audio_data
