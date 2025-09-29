import cv2
import numpy as np
import face_recognition
import mediapipe as mp
from PIL import Image
import logging
from typing import Tuple, List, Optional

from app.models.schemas import ImageValidationResult
from app.core.config import settings

logger = logging.getLogger(__name__)

class ImageValidator:
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def validate_image(self, image_path: str) -> ImageValidationResult:
        try:
            # Load and validate image
            image = cv2.imread(image_path)
            if image is None:
                return ImageValidationResult(
                    is_valid=False,
                    errors=["Poor image quality (can't decode/enhance)"],
                    face_count=0,
                    face_size_ratio=None,
                    image_quality="poor",
                    message="Unable to decode image"
                )

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]

            # Check image quality
            quality = self._assess_image_quality(image)
            if quality == "poor":
                return ImageValidationResult(
                    is_valid=False,
                    errors=["Poor image quality (can't decode/enhance)"],
                    face_count=0,
                    face_size_ratio=None,
                    image_quality=quality,
                    message="Image quality too poor for analysis"
                )

            # Detect faces using MediaPipe
            results = self.face_detection.process(rgb_image)
            faces = []
            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    faces.append({
                        'x': int(bbox.xmin * width),
                        'y': int(bbox.ymin * height),
                        'w': int(bbox.width * width),
                        'h': int(bbox.height * height),
                        'confidence': detection.score[0]
                    })

            # Validate based on requirements
            errors = []
            face_count = len(faces)

            # Check for no person/face
            if face_count == 0:
                errors.extend(["No person visible", "No face detected"])

            # Check for multiple faces
            elif face_count > 1:
                errors.append("Multiple faces")

            # Validate single face if present
            elif face_count == 1:
                face = faces[0]
                face_errors = self._validate_single_face(face, width, height)
                errors.extend(face_errors)

            # Calculate face size ratio
            face_size_ratio = None
            if face_count == 1:
                face = faces[0]
                face_area = face['w'] * face['h']
                image_area = width * height
                face_size_ratio = face_area / image_area

            is_valid = len(errors) == 0
            message = "Image validation passed" if is_valid else f"Validation failed: {', '.join(errors)}"

            return ImageValidationResult(
                is_valid=is_valid,
                errors=errors,
                face_count=face_count,
                face_size_ratio=face_size_ratio,
                image_quality=quality,
                message=message
            )

        except Exception as e:
            logger.error(f"Error validating image {image_path}: {str(e)}")
            return ImageValidationResult(
                is_valid=False,
                errors=["Processing error"],
                face_count=0,
                face_size_ratio=None,
                image_quality="unknown",
                message=f"Error processing image: {str(e)}"
            )

    def _validate_single_face(self, face: dict, img_width: int, img_height: int) -> List[str]:
        errors = []

        x, y, w, h = face['x'], face['y'], face['w'], face['h']

        # Check if face is too close to edges (partial/cropped)
        border_threshold = 10  # pixels
        if (x <= border_threshold or y <= border_threshold or
            x + w >= img_width - border_threshold or y + h >= img_height - border_threshold):
            errors.append("Partial/cropped faces (too close to edges)")

        # Check face size
        face_area = w * h
        img_area = img_width * img_height
        face_ratio = face_area / img_area

        if face_ratio < settings.MIN_FACE_SIZE_RATIO:
            errors.append("Faces too small (< 10% of image dimensions)")

        # Check face proportions (width/height ratio)
        if w > 0 and h > 0:
            aspect_ratio = w / h
            if (aspect_ratio > settings.MAX_FACE_WIDTH_HEIGHT_RATIO or
                aspect_ratio < settings.MIN_FACE_WIDTH_HEIGHT_RATIO):
                errors.append("Distorted faces (unusual width/height ratio)")

        return errors

    def _assess_image_quality(self, image: np.ndarray) -> str:
        try:
            # Check if image is valid
            if image is None or image.size == 0:
                return "poor"

            # Convert to grayscale for quality analysis
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Calculate Laplacian variance (sharpness measure)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Calculate mean brightness
            mean_brightness = np.mean(gray)

            # Quality thresholds
            if laplacian_var < 50:  # Very blurry
                return "poor"
            elif mean_brightness < 30 or mean_brightness > 225:  # Too dark or too bright
                return "poor"
            elif laplacian_var < 100:
                return "fair"
            else:
                return "good"

        except Exception as e:
            logger.error(f"Error assessing image quality: {str(e)}")
            return "poor"

    def detect_multiple_people(self, image_path: str) -> bool:
        try:
            # Load image with face_recognition library for person detection
            image = face_recognition.load_image_file(image_path)
            face_locations = face_recognition.face_locations(image)
            return len(face_locations) > 1
        except Exception as e:
            logger.error(f"Error detecting multiple people: {str(e)}")
            return False