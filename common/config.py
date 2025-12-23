
class Config:
    HOST = "0.0.0.0"
    PORT = 8080
    
    # Video
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    FPS = 30
    
    # Audio
    SAMPLE_RATE = 16000
    CHANNELS = 1
    
    # Paths (can be relative or Absolute)
    # Start with dummy paths
    FACE_SWAP_MODEL_PATH = "models/hyperswap.onnx"
    RVC_MODEL_PATH = "models/rvc_model.pth"
    RVC_INDEX_PATH = "models/rvc_index.index"
