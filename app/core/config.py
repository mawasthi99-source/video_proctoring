from decouple import config
import os

class Settings:
    HOST: str = config("HOST", default="0.0.0.0")
    PORT: int = config("PORT", default=8000, cast=int)
    DEBUG: bool = config("DEBUG", default=False, cast=bool)

    # File paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    TEMP_DIR = os.path.join(BASE_DIR, "temp")
    REPORTS_DIR = os.path.join(BASE_DIR, "reports")
    CONFIG_DIR = os.path.join(BASE_DIR, "config")

    # File size limits
    MAX_IMAGE_SIZE: int = 10 * 1024 * 1024  # 10MB
    MAX_VIDEO_SIZE: int = 500 * 1024 * 1024  # 500MB

    # Image validation settings
    MIN_FACE_SIZE_RATIO: float = 0.1  # 10% of image dimensions
    MAX_FACE_WIDTH_HEIGHT_RATIO: float = 2.0
    MIN_FACE_WIDTH_HEIGHT_RATIO: float = 0.5

    # Video analysis settings
    FRAME_RATE: int = 2  # Analyze 2 frames per second for better detection
    EYES_CLOSED_THRESHOLD: float = 0.3  # EAR threshold for closed eyes
    EYES_CLOSED_DURATION_THRESHOLD: float = 2.0  # seconds
    GAZE_OFF_CENTER_THRESHOLD: float = 0.03  # More sensitive gaze detection - lowered from 0.15
    GAZE_OFF_CENTER_DURATION_THRESHOLD: float = 2.0  # Reduced duration threshold

    # Error weights config file
    ERROR_WEIGHTS_FILE = os.path.join(CONFIG_DIR, "error_weights.json")
    ERROR_FLAGS_FILE = os.path.join(CONFIG_DIR, "error_flags.csv")

    # Maximum genuinity score
    MAX_GENUINITY_SCORE: float = 10.0

settings = Settings()

# Create directories if they don't exist
for directory in [settings.UPLOAD_DIR, settings.TEMP_DIR, settings.REPORTS_DIR, settings.CONFIG_DIR]:
    os.makedirs(directory, exist_ok=True)