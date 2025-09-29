import logging
import os
from datetime import datetime

def setup_logging():
    # Get the project root directory (3 levels up from this file)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    log_dir = os.path.join(project_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    log_filename = f"proctoring_{datetime.now().strftime('%Y%m%d')}.log"
    log_filepath = os.path.join(log_dir, log_filename)

    # Clear any existing handlers to avoid duplicates
    logging.getLogger().handlers.clear()

    logging.basicConfig(
        level=logging.INFO,  # Set to INFO to reduce debug noise
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filepath),
            logging.StreamHandler()
        ]
    )

    # Silence all noisy third-party loggers completely
    logging.getLogger('multipart.multipart').setLevel(logging.ERROR)
    logging.getLogger('urllib3.connectionpool').setLevel(logging.ERROR)
    logging.getLogger('urllib3').setLevel(logging.ERROR)
    logging.getLogger('requests').setLevel(logging.ERROR)
    logging.getLogger('PIL').setLevel(logging.ERROR)
    logging.getLogger('ultralytics').setLevel(logging.ERROR)
    logging.getLogger('uvicorn').setLevel(logging.WARNING)
    logging.getLogger('uvicorn.access').setLevel(logging.ERROR)

    # Keep only essential app loggers at INFO level
    logging.getLogger('app.api.routes.video_router').setLevel(logging.INFO)
    logging.getLogger('app.api.routes.image_router').setLevel(logging.INFO)
    logging.getLogger('app.services.video_analyzer').setLevel(logging.INFO)
    logging.getLogger('app.services.penalty_calculator').setLevel(logging.INFO)
    logging.getLogger('app.services.report_generator').setLevel(logging.INFO)

    # Print confirmation
    print(f"✓ Logging enabled - Log file: {log_filepath}")

    # Test log to confirm it's working
    logger = logging.getLogger("setup_logging")
    logger.info("Logging system initialized successfully")