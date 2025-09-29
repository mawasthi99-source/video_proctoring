import cv2
import numpy as np
import mediapipe as mp
import face_recognition
import logging
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict
import librosa
import speech_recognition as sr
from pydub import AudioSegment
import tempfile
import os

from app.models.schemas import FrameAnalysis, ErrorInstance
from app.core.config import settings

logger = logging.getLogger(__name__)

class VideoAnalyzer:
    def __init__(self):
        # MediaPipe setup
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands

        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # YOLO model for object detection (mobile phone)
        try:
            import torch
            from ultralytics import YOLO
            import warnings
            warnings.filterwarnings("ignore", category=FutureWarning)

            logger.info("Attempting to load YOLO model...")

            # Comprehensive PyTorch 2.8+ compatibility fix
            safe_globals = [
                'ultralytics.nn.tasks.DetectionModel',
                'ultralytics.nn.tasks.SegmentationModel',
                'ultralytics.nn.tasks.ClassificationModel',
                'ultralytics.nn.tasks.PoseModel',
                'torch.nn.modules.container.Sequential',
                'torch.nn.modules.container.ModuleList',
                'torch.nn.modules.conv.Conv2d',
                'torch.nn.modules.batchnorm.BatchNorm2d',
                'torch.nn.modules.activation.SiLU',
                'torch.nn.modules.activation.ReLU',
                'torch.nn.modules.pooling.MaxPool2d',
                'torch.nn.modules.pooling.AdaptiveAvgPool2d',
                'torch.nn.modules.linear.Linear',
                'torch.nn.modules.upsampling.Upsample',
                'ultralytics.nn.modules.conv.Conv',
                'ultralytics.nn.modules.conv.DWConv',
                'ultralytics.nn.modules.conv.ConvTranspose',
                'ultralytics.nn.modules.block.C2f',
                'ultralytics.nn.modules.block.C3',
                'ultralytics.nn.modules.block.Bottleneck',
                'ultralytics.nn.modules.head.Detect',
                'ultralytics.nn.modules.head.Segment',
                'ultralytics.nn.modules.head.Classify',
                'ultralytics.nn.modules.head.Pose'
            ]

            # Add safe globals for PyTorch 2.8+
            for global_name in safe_globals:
                try:
                    parts = global_name.split('.')
                    module_path = '.'.join(parts[:-1])
                    exec(f"import {module_path}")
                    torch.serialization.add_safe_globals([global_name])
                    logger.debug(f"Added safe global: {global_name}")
                except Exception as e:
                    logger.debug(f"Could not add safe global {global_name}: {e}")

            # Alternative loading method for PyTorch 2.8+
            try:
                # First try the normal way
                self.yolo_model = YOLO('yolov8n.pt')
                logger.info("✅ YOLO model loaded successfully (normal method)")
            except Exception as first_error:
                logger.warning(f"Normal YOLO loading failed: {first_error}")

                # Try with weights_only=False (less secure but might work)
                try:
                    import torch
                    # Monkey patch torch.load temporarily
                    original_load = torch.load
                    torch.load = lambda *args, **kwargs: original_load(*args, **kwargs, weights_only=False)

                    self.yolo_model = YOLO('yolov8n.pt')
                    logger.info("✅ YOLO model loaded successfully (fallback method)")

                    # Restore original torch.load
                    torch.load = original_load

                except Exception as second_error:
                    logger.error(f"Fallback YOLO loading also failed: {second_error}")
                    self.yolo_model = None

            if self.yolo_model:
                logger.info(f"YOLO model ready: {len(self.yolo_model.names)} classes available")
                logger.info(f"Mobile phone class (67): {self.yolo_model.names.get(67, 'Not found')}")
            else:
                logger.error("❌ YOLO model could not be loaded - Mobile phone detection disabled")

        except Exception as e:
            logger.error(f"❌ Critical error loading YOLO model: {e}")
            self.yolo_model = None

        # Face recognition for person switching detection
        self.reference_face_encoding = None
        self.reference_samples = []  # Store multiple samples for better reference
        self.face_tolerance = 0.7  # Increased tolerance to reduce false positives
        self.min_reference_samples = 3  # Need multiple samples before establishing reference

    def analyze_video(self, video_path: str, penalty_calculator=None) -> Tuple[List[ErrorInstance], Dict[str, Dict[str, float]], float]:
        """
        Analyze video for proctoring violations.
        Returns: (detailed_errors, errors_summary, total_duration)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_duration = total_frames / fps

        # Process frames at specified intervals
        frame_interval = max(1, int(fps / settings.FRAME_RATE))

        detailed_errors = []
        error_states = defaultdict(list)  # Track continuous error periods

        frame_count = 0
        previous_face_encoding = None

        logger.info(f"Analyzing video: {video_path}, Duration: {total_duration:.2f}s, FPS: {fps}")

        # Extract and analyze audio for audio-based detections
        audio_analysis_results = self._analyze_audio(video_path, total_duration)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps
                analysis = self._analyze_frame(frame, timestamp, previous_face_encoding)

                # Add audio-based analysis results for this timestamp
                analysis = self._add_audio_analysis_to_frame(analysis, timestamp, audio_analysis_results)

                # Collect reference face samples from early frames for better person switching detection
                if analysis.face_detected and self.reference_face_encoding is None and frame_count <= 90:  # First 3 seconds
                    face_locations = face_recognition.face_locations(frame)
                    if face_locations:
                        face_encodings = face_recognition.face_encodings(frame, face_locations)
                        if face_encodings:
                            self.reference_samples.append(face_encodings[0])
                            # Collecting reference samples silently for cleaner logs

                            # Once we have enough samples, average them for better reference
                            if len(self.reference_samples) >= self.min_reference_samples:
                                import numpy as np
                                self.reference_face_encoding = np.mean(self.reference_samples, axis=0)
                                logger.info(f"✅ Established reference face encoding from {len(self.reference_samples)} samples")
                                previous_face_encoding = self.reference_face_encoding

                # Track error states
                self._update_error_states(analysis, timestamp, error_states)

            frame_count += 1

        cap.release()

        # Process error states to create detailed errors and summary
        detailed_errors = self._process_error_states(error_states, penalty_calculator)
        errors_summary = self._calculate_errors_summary(detailed_errors, total_duration)

        logger.info(f"Video analysis completed: {len(detailed_errors)} errors found after threshold filtering")

        return detailed_errors, errors_summary, total_duration

    def _analyze_frame(self, frame: np.ndarray, timestamp: float, previous_face_encoding: Optional[np.ndarray]) -> FrameAnalysis:
        """Analyze a single frame for various violations."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]

        # Initialize analysis result
        analysis = FrameAnalysis(
            timestamp=timestamp,
            person_count=0,
            face_detected=False,
            mobile_detected=False,
            eyes_closed=False,
            gaze_off_center=False,
            face_not_visible=False,
            looking_away=False,
            suspicious_movement=False,
            unusual_lighting=False,
            hands_not_visible=False,
            background_noise=False,
            writing_detected=False,
            audio_mismatch=False,
            lip_sync_mismatch=False,
            confidence_scores={}
        )

        # Person/Face detection
        face_results = self.face_detection.process(rgb_frame)
        if face_results.detections:
            analysis.person_count = len(face_results.detections)
            analysis.face_detected = True

        # Mobile phone detection using YOLO
        if self.yolo_model:
            try:
                results = self.yolo_model(frame, verbose=False)
                detection_found = False

                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        # Only log when phone is detected, not every object
                        for box in boxes:
                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])

                            # Mobile phone detection with multiple classes and lower threshold
                            # Class 67: cell phone, Class 76: keyboard, Class 77: mouse (can be phone-like)
                            phone_classes = [67, 76, 77]  # Expanded phone-like objects

                            if class_id in phone_classes and confidence > 0.25:  # Lower threshold
                                analysis.mobile_detected = True
                                analysis.confidence_scores['mobile_detection'] = confidence
                                logger.info(f"📱 MOBILE PHONE DETECTED! class_id={class_id}, confidence={confidence:.2f} at {timestamp:.2f}s")
                                detection_found = True
                                break

                            # Skip logging high-confidence non-phone objects for cleaner logs
                            pass

                # Skip logging when no phone detected for cleaner logs

            except Exception as e:
                logger.error(f"❌ YOLO detection failed at {timestamp:.2f}s: {e}")
        # YOLO model not available - skip debug log for cleaner output

        # Eye and gaze analysis using face mesh
        face_mesh_results = self.face_mesh.process(rgb_frame)
        if face_mesh_results.multi_face_landmarks:
            for face_landmarks in face_mesh_results.multi_face_landmarks:
                # Calculate Eye Aspect Ratio (EAR) for blink detection
                ear = self._calculate_eye_aspect_ratio(face_landmarks)
                analysis.eyes_closed = ear < settings.EYES_CLOSED_THRESHOLD
                analysis.confidence_scores['eye_aspect_ratio'] = ear

                # Calculate gaze direction
                gaze_score = self._calculate_gaze_direction(face_landmarks)
                analysis.gaze_off_center = gaze_score > settings.GAZE_OFF_CENTER_THRESHOLD
                analysis.confidence_scores['gaze_deviation'] = gaze_score

        # Person switching detection - only check if we have a good reference
        if analysis.face_detected and self.reference_face_encoding is not None:
            try:
                face_locations = face_recognition.face_locations(rgb_frame)
                if face_locations:
                    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                    if face_encodings:
                        current_encoding = face_encodings[0]
                        distance = face_recognition.face_distance([self.reference_face_encoding], current_encoding)[0]
                        analysis.confidence_scores['face_similarity'] = 1.0 - distance

                        # Only flag person switch if distance is significantly above tolerance
                        if distance > self.face_tolerance:
                            logger.warning(f"⚠️ Potential person switch detected: distance={distance:.3f} > tolerance={self.face_tolerance}")
                            analysis.confidence_scores['person_switch'] = distance
                        # Skip logging successful face recognition for cleaner logs
            except Exception as e:
                logger.warning(f"Face recognition failed: {e}")

        # Additional detection logic for new error types
        analysis = self._detect_additional_violations(analysis, frame, rgb_frame, face_mesh_results)

        return analysis

    def _calculate_eye_aspect_ratio(self, face_landmarks) -> float:
        """Calculate Eye Aspect Ratio for blink detection."""
        try:
            landmarks = face_landmarks.landmark

            # Left eye landmarks (approximate indices)
            left_eye = [
                (landmarks[33].x, landmarks[33].y),  # Left corner
                (landmarks[7].x, landmarks[7].y),    # Top
                (landmarks[163].x, landmarks[163].y), # Right corner
                (landmarks[144].x, landmarks[144].y), # Bottom
            ]

            # Right eye landmarks
            right_eye = [
                (landmarks[362].x, landmarks[362].y), # Left corner
                (landmarks[386].x, landmarks[386].y), # Top
                (landmarks[263].x, landmarks[263].y), # Right corner
                (landmarks[374].x, landmarks[374].y), # Bottom
            ]

            # Calculate EAR for both eyes
            left_ear = self._eye_aspect_ratio(left_eye)
            right_ear = self._eye_aspect_ratio(right_eye)

            return (left_ear + right_ear) / 2.0
        except Exception as e:
            logger.warning(f"EAR calculation failed: {e}")
            return 1.0  # Default to eyes open

    def _eye_aspect_ratio(self, eye_points: List[Tuple[float, float]]) -> float:
        """Calculate aspect ratio for a single eye."""
        if len(eye_points) < 4:
            return 1.0

        # Vertical distances
        A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[3]))

        # Horizontal distance
        C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[2]))

        # EAR calculation
        ear = A / (2.0 * C) if C > 0 else 1.0
        return ear

    def _calculate_gaze_direction(self, face_landmarks) -> float:
        """Calculate gaze direction deviation from center using improved algorithm."""
        try:
            landmarks = face_landmarks.landmark

            # Use improved landmarks for better gaze estimation
            # Left eye landmarks: inner corner, outer corner
            left_eye_inner = (landmarks[133].x, landmarks[133].y)
            left_eye_outer = (landmarks[33].x, landmarks[33].y)

            # Right eye landmarks
            right_eye_inner = (landmarks[362].x, landmarks[362].y)
            right_eye_outer = (landmarks[263].x, landmarks[263].y)

            # Calculate eye centers
            left_eye_center = ((left_eye_inner[0] + left_eye_outer[0]) / 2,
                              (left_eye_inner[1] + left_eye_outer[1]) / 2)
            right_eye_center = ((right_eye_inner[0] + right_eye_outer[0]) / 2,
                               (right_eye_inner[1] + right_eye_outer[1]) / 2)

            # Face center based on eyes
            face_center_x = (left_eye_center[0] + right_eye_center[0]) / 2
            face_center_y = (left_eye_center[1] + right_eye_center[1]) / 2

            # Nose tip for reference
            nose_tip = (landmarks[1].x, landmarks[1].y)

            # Calculate horizontal and vertical deviations separately
            horizontal_deviation = abs(nose_tip[0] - face_center_x)
            vertical_deviation = abs(nose_tip[1] - face_center_y)

            # Weight horizontal deviation more as sideways gaze is more critical
            deviation_score = (horizontal_deviation * 2.5 + vertical_deviation) / 3.5

            # Gaze calculation completed - skip debug for cleaner logs
            return deviation_score

        except Exception as e:
            logger.warning(f"Gaze calculation failed: {e}")
            return 0.0

    def _detect_additional_violations(self, analysis: FrameAnalysis, frame: np.ndarray, rgb_frame: np.ndarray, face_mesh_results) -> FrameAnalysis:
        """Detect additional violation types like face visibility, lighting, hand detection etc."""
        height, width = frame.shape[:2]

        # 1. FACE_NOT_VISIBLE - Check if face is clearly visible and well-positioned
        analysis.face_not_visible = self._detect_face_not_visible(analysis, frame, face_mesh_results)

        # 2. LOOKING_AWAY - More comprehensive away detection beyond gaze
        analysis.looking_away = self._detect_looking_away(analysis, face_mesh_results)

        # 3. UNUSUAL_LIGHTING - Detect poor lighting conditions
        analysis.unusual_lighting = self._detect_unusual_lighting(frame)

        # 4. SUSPICIOUS_MOVEMENT - Detect rapid/unusual movements (simplified version)
        analysis.suspicious_movement = self._detect_suspicious_movement(frame, analysis.timestamp)

        # 5. HANDS_NOT_VISIBLE - Basic hand detection using pose estimation
        analysis.hands_not_visible = self._detect_hands_not_visible(rgb_frame)

        # 6. WRITING_DETECTED - Detect writing/pen movements using hand tracking
        analysis.writing_detected = self._detect_writing_activity(rgb_frame)

        # Note: Audio-based detections (BACKGROUND_NOISE, AUDIO_MISMATCH, LIP_SYNC_MISMATCH)
        # will be handled separately in the video analysis loop with audio processing

        return analysis

    def _detect_face_not_visible(self, analysis: FrameAnalysis, frame: np.ndarray, face_mesh_results) -> bool:
        """Detect if face is not clearly visible or too small."""
        try:
            if not analysis.face_detected:
                return True

            # Check face mesh quality
            if face_mesh_results and face_mesh_results.multi_face_landmarks:
                landmarks = face_mesh_results.multi_face_landmarks[0].landmark

                # Calculate face bounding box
                x_coords = [lm.x for lm in landmarks]
                y_coords = [lm.y for lm in landmarks]

                face_width = max(x_coords) - min(x_coords)
                face_height = max(y_coords) - min(y_coords)

                # Face too small (less than 15% of frame width/height)
                if face_width < 0.15 or face_height < 0.15:
                    analysis.confidence_scores['face_size'] = min(face_width, face_height)
                    return True

                # Face too far from center or partially cut off
                face_center_x = (max(x_coords) + min(x_coords)) / 2
                face_center_y = (max(y_coords) + min(y_coords)) / 2

                # Check if face is too far from center (beyond 35% of frame)
                if abs(face_center_x - 0.5) > 0.35 or abs(face_center_y - 0.5) > 0.35:
                    analysis.confidence_scores['face_position'] = max(abs(face_center_x - 0.5), abs(face_center_y - 0.5))
                    return True

            return False

        except Exception as e:
            logger.warning(f"Face visibility detection failed: {e}")
            return False

    def _detect_looking_away(self, analysis: FrameAnalysis, face_mesh_results) -> bool:
        """Enhanced looking away detection using multiple factors."""
        try:
            # If no face detected, count as looking away
            if not analysis.face_detected:
                return True

            # Use existing gaze detection as primary indicator
            if analysis.gaze_off_center:
                return True

            # Additional check: if face mesh landmarks indicate extreme head turn
            if face_mesh_results and face_mesh_results.multi_face_landmarks:
                landmarks = face_mesh_results.multi_face_landmarks[0].landmark

                # Check head pose using nose and ear landmarks
                nose_tip = landmarks[1]  # Nose tip
                left_ear = landmarks[234]  # Left ear
                right_ear = landmarks[454]  # Right ear

                # Calculate head turn ratio
                ear_distance = abs(left_ear.x - right_ear.x)
                nose_deviation = abs(nose_tip.x - 0.5)

                # If head is turned significantly (nose far from center, ears uneven)
                if nose_deviation > 0.25 and ear_distance < 0.1:
                    analysis.confidence_scores['head_turn'] = nose_deviation
                    return True

            return False

        except Exception as e:
            logger.warning(f"Looking away detection failed: {e}")
            return False

    def _detect_unusual_lighting(self, frame: np.ndarray) -> bool:
        """Detect poor lighting conditions."""
        try:
            # Convert to grayscale for lighting analysis
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Calculate lighting metrics
            mean_brightness = np.mean(gray)
            std_brightness = np.std(gray)

            # Too dark (mean < 50)
            if mean_brightness < 50:
                return True

            # Too bright (mean > 200)
            if mean_brightness > 200:
                return True

            # Too much contrast variation (std > 80) indicating harsh lighting
            if std_brightness > 80:
                return True

            # Check for extreme shadows/highlights
            dark_pixels = np.sum(gray < 30) / gray.size
            bright_pixels = np.sum(gray > 225) / gray.size

            # More than 30% very dark or very bright pixels
            if dark_pixels > 0.3 or bright_pixels > 0.3:
                return True

            return False

        except Exception as e:
            logger.warning(f"Lighting detection failed: {e}")
            return False

    def _detect_suspicious_movement(self, frame: np.ndarray, timestamp: float) -> bool:
        """Detect suspicious rapid movements (simplified version)."""
        try:
            # Store previous frame for motion detection
            if not hasattr(self, 'previous_frame') or self.previous_frame is None:
                self.previous_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                self.previous_timestamp = timestamp
                return False

            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Calculate frame difference
            frame_diff = cv2.absdiff(self.previous_frame, current_gray)

            # Calculate motion intensity
            motion_pixels = np.sum(frame_diff > 30)  # Pixels with significant change
            total_pixels = frame_diff.size
            motion_ratio = motion_pixels / total_pixels

            # Update previous frame
            self.previous_frame = current_gray
            self.previous_timestamp = timestamp

            # Suspicious if more than 25% of frame changed significantly
            if motion_ratio > 0.25:
                return True

            return False

        except Exception as e:
            logger.warning(f"Movement detection failed: {e}")
            return False

    def _detect_hands_not_visible(self, rgb_frame: np.ndarray) -> bool:
        """Basic hand detection using MediaPipe pose estimation."""
        try:
            # Use MediaPipe Hands for hand detection
            import mediapipe as mp
            mp_hands = mp.solutions.hands
            hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            # Process frame
            results = hands.process(rgb_frame)

            # Check if hands are detected
            if results.multi_hand_landmarks:
                # At least one hand visible
                return False
            else:
                # No hands detected
                return True

        except Exception as e:
            logger.warning(f"Hand detection failed: {e}")
            # If detection fails, don't flag as error
            return False

    def _update_error_states(self, analysis: FrameAnalysis, timestamp: float, error_states: Dict):
        """Update ongoing error states based on frame analysis."""

        # No person detected
        if analysis.person_count == 0:
            if 'NO_PERSON_DETECTED' not in error_states or not error_states['NO_PERSON_DETECTED']:
                error_states['NO_PERSON_DETECTED'].append({'start': timestamp, 'end': None})
            else:
                # Continue existing error
                error_states['NO_PERSON_DETECTED'][-1]['end'] = timestamp
        else:
            # End ongoing no person error
            if 'NO_PERSON_DETECTED' in error_states and error_states['NO_PERSON_DETECTED']:
                if error_states['NO_PERSON_DETECTED'][-1]['end'] is None:
                    error_states['NO_PERSON_DETECTED'][-1]['end'] = timestamp

        # Multiple persons
        if analysis.person_count > 1:
            if 'MULTIPLE_PERSONS' not in error_states or not error_states['MULTIPLE_PERSONS']:
                error_states['MULTIPLE_PERSONS'].append({'start': timestamp, 'end': None})
            else:
                error_states['MULTIPLE_PERSONS'][-1]['end'] = timestamp
        else:
            if 'MULTIPLE_PERSONS' in error_states and error_states['MULTIPLE_PERSONS']:
                if error_states['MULTIPLE_PERSONS'][-1]['end'] is None:
                    error_states['MULTIPLE_PERSONS'][-1]['end'] = timestamp

        # Mobile phone detected
        if analysis.mobile_detected:
            if 'MOBILE_PHONE_DETECTED' not in error_states or not error_states['MOBILE_PHONE_DETECTED']:
                error_states['MOBILE_PHONE_DETECTED'].append({'start': timestamp, 'end': None})
            else:
                error_states['MOBILE_PHONE_DETECTED'][-1]['end'] = timestamp
        else:
            if 'MOBILE_PHONE_DETECTED' in error_states and error_states['MOBILE_PHONE_DETECTED']:
                if error_states['MOBILE_PHONE_DETECTED'][-1]['end'] is None:
                    error_states['MOBILE_PHONE_DETECTED'][-1]['end'] = timestamp

        # Eyes closed
        if analysis.eyes_closed:
            if 'EYES_CLOSED_PROLONGED' not in error_states or not error_states['EYES_CLOSED_PROLONGED']:
                error_states['EYES_CLOSED_PROLONGED'].append({'start': timestamp, 'end': None})
            else:
                error_states['EYES_CLOSED_PROLONGED'][-1]['end'] = timestamp
        else:
            if 'EYES_CLOSED_PROLONGED' in error_states and error_states['EYES_CLOSED_PROLONGED']:
                if error_states['EYES_CLOSED_PROLONGED'][-1]['end'] is None:
                    error_states['EYES_CLOSED_PROLONGED'][-1]['end'] = timestamp

        # Gaze off center
        if analysis.gaze_off_center:
            if 'GAZE_OFF_CENTER_PROLONGED' not in error_states or not error_states['GAZE_OFF_CENTER_PROLONGED']:
                error_states['GAZE_OFF_CENTER_PROLONGED'].append({'start': timestamp, 'end': None})
            else:
                error_states['GAZE_OFF_CENTER_PROLONGED'][-1]['end'] = timestamp
        else:
            if 'GAZE_OFF_CENTER_PROLONGED' in error_states and error_states['GAZE_OFF_CENTER_PROLONGED']:
                if error_states['GAZE_OFF_CENTER_PROLONGED'][-1]['end'] is None:
                    error_states['GAZE_OFF_CENTER_PROLONGED'][-1]['end'] = timestamp

        # Person switch
        if 'person_switch' in analysis.confidence_scores:
            if 'PERSON_SWITCH' not in error_states or not error_states['PERSON_SWITCH']:
                error_states['PERSON_SWITCH'].append({'start': timestamp, 'end': timestamp})

        # Face not visible
        if analysis.face_not_visible:
            self._track_error_state('FACE_NOT_VISIBLE', timestamp, error_states, True)
        else:
            self._track_error_state('FACE_NOT_VISIBLE', timestamp, error_states, False)

        # Looking away (enhanced detection)
        if analysis.looking_away:
            self._track_error_state('LOOKING_AWAY', timestamp, error_states, True)
        else:
            self._track_error_state('LOOKING_AWAY', timestamp, error_states, False)

        # Suspicious movement
        if analysis.suspicious_movement:
            self._track_error_state('SUSPICIOUS_MOVEMENT', timestamp, error_states, True)
        else:
            self._track_error_state('SUSPICIOUS_MOVEMENT', timestamp, error_states, False)

        # Unusual lighting
        if analysis.unusual_lighting:
            self._track_error_state('UNUSUAL_LIGHTING', timestamp, error_states, True)
        else:
            self._track_error_state('UNUSUAL_LIGHTING', timestamp, error_states, False)

        # Hands not visible
        if analysis.hands_not_visible:
            self._track_error_state('HANDS_NOT_VISIBLE', timestamp, error_states, True)
        else:
            self._track_error_state('HANDS_NOT_VISIBLE', timestamp, error_states, False)

        # Writing detected
        if analysis.writing_detected:
            self._track_error_state('WRITING_DETECTED', timestamp, error_states, True)
        else:
            self._track_error_state('WRITING_DETECTED', timestamp, error_states, False)

        # Background noise
        if analysis.background_noise:
            self._track_error_state('BACKGROUND_NOISE', timestamp, error_states, True)
        else:
            self._track_error_state('BACKGROUND_NOISE', timestamp, error_states, False)

        # Audio mismatch
        if analysis.audio_mismatch:
            self._track_error_state('AUDIO_MISMATCH', timestamp, error_states, True)
        else:
            self._track_error_state('AUDIO_MISMATCH', timestamp, error_states, False)

        # Lip sync mismatch
        if analysis.lip_sync_mismatch:
            self._track_error_state('LIP_SYNC_MISMATCH', timestamp, error_states, True)
        else:
            self._track_error_state('LIP_SYNC_MISMATCH', timestamp, error_states, False)

    def _detect_writing_activity(self, rgb_frame: np.ndarray) -> bool:
        """Detect writing activity by analyzing hand movements and positions."""
        try:
            import mediapipe as mp
            mp_hands = mp.solutions.hands
            hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7
            )

            # Process frame for hand detection
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Get key landmarks for writing detection
                    landmarks = hand_landmarks.landmark

                    # Index finger tip, thumb tip, and wrist
                    index_tip = landmarks[8]  # Index finger tip
                    thumb_tip = landmarks[4]  # Thumb tip
                    wrist = landmarks[0]      # Wrist
                    middle_tip = landmarks[12] # Middle finger tip

                    # Calculate hand orientation and finger positions
                    # Writing typically involves:
                    # 1. Index and thumb close together (pen grip)
                    # 2. Hand positioned below face level
                    # 3. Specific hand angle/orientation

                    # Check if index and thumb are close (pen grip indicator)
                    finger_distance = ((index_tip.x - thumb_tip.x) ** 2 +
                                     (index_tip.y - thumb_tip.y) ** 2) ** 0.5

                    # Check hand position (writing usually happens in lower part of frame)
                    hand_height = wrist.y  # Y coordinate (0 = top, 1 = bottom)

                    # Check if fingers are in writing position
                    # Index finger extended, others partially closed
                    index_extension = abs(index_tip.y - wrist.y)
                    middle_extension = abs(middle_tip.y - wrist.y)

                    # Writing indicators:
                    # 1. Fingers close together (pen grip): distance < 0.05
                    # 2. Hand in lower half of frame: hand_height > 0.4
                    # 3. Index finger more extended than middle: index_extension > middle_extension

                    if (finger_distance < 0.05 and  # Pen grip
                        hand_height > 0.4 and       # Lower position
                        index_extension > middle_extension):  # Writing posture

                        # Store previous positions for movement analysis
                        if not hasattr(self, 'previous_hand_positions'):
                            self.previous_hand_positions = []

                        current_pos = (index_tip.x, index_tip.y)
                        self.previous_hand_positions.append(current_pos)

                        # Keep only last 10 positions
                        if len(self.previous_hand_positions) > 10:
                            self.previous_hand_positions.pop(0)

                        # Check for writing-like movements (small, controlled motions)
                        if len(self.previous_hand_positions) >= 5:
                            movement_variance = self._calculate_hand_movement_variance()

                            # Writing involves controlled, small movements
                            # Variance between 0.001 and 0.01 indicates writing-like motion
                            if 0.001 < movement_variance < 0.01:
                                return True

            return False

        except Exception as e:
            logger.warning(f"Writing detection failed: {e}")
            return False

    def _calculate_hand_movement_variance(self) -> float:
        """Calculate variance in hand movements to detect writing patterns."""
        try:
            if len(self.previous_hand_positions) < 3:
                return 0.0

            # Calculate movement distances between consecutive positions
            movements = []
            for i in range(1, len(self.previous_hand_positions)):
                prev_x, prev_y = self.previous_hand_positions[i-1]
                curr_x, curr_y = self.previous_hand_positions[i]

                distance = ((curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2) ** 0.5
                movements.append(distance)

            # Calculate variance in movements
            if movements:
                mean_movement = sum(movements) / len(movements)
                variance = sum((m - mean_movement) ** 2 for m in movements) / len(movements)
                return variance

            return 0.0

        except Exception as e:
            logger.warning(f"Movement variance calculation failed: {e}")
            return 0.0

    def _analyze_audio(self, video_path: str, total_duration: float) -> Dict:
        """Extract and analyze audio for background noise, audio mismatch, and lip sync detection."""
        try:
            # Extract audio from video
            audio_data, sample_rate = librosa.load(video_path, sr=None)

            # Initialize results dictionary
            audio_results = {
                'background_noise_timestamps': [],
                'audio_mismatch_timestamps': [],
                'lip_sync_mismatch_timestamps': [],
                'audio_segments': [],
                'sample_rate': sample_rate
            }

            # Analyze audio in segments (every 0.5 seconds)
            segment_duration = 0.5
            samples_per_segment = int(sample_rate * segment_duration)

            for i in range(0, len(audio_data), samples_per_segment):
                start_time = i / sample_rate
                end_time = min((i + samples_per_segment) / sample_rate, total_duration)

                if start_time >= total_duration:
                    break

                segment = audio_data[i:i + samples_per_segment]

                # Analyze this audio segment
                segment_analysis = self._analyze_audio_segment(segment, sample_rate, start_time, end_time)
                audio_results['audio_segments'].append(segment_analysis)

                # Check for background noise
                if segment_analysis['has_background_noise']:
                    audio_results['background_noise_timestamps'].append((start_time, end_time))

                # Check for audio mismatch (silence when there should be speech)
                if segment_analysis['audio_mismatch']:
                    audio_results['audio_mismatch_timestamps'].append((start_time, end_time))

            # Detect lip sync mismatches (simplified approach)
            audio_results['lip_sync_mismatch_timestamps'] = self._detect_lip_sync_mismatches(audio_results['audio_segments'])

            logger.info(f"Audio analysis completed: {len(audio_results['background_noise_timestamps'])} noise periods, "
                       f"{len(audio_results['audio_mismatch_timestamps'])} audio mismatches")

            return audio_results

        except Exception as e:
            logger.error(f"Audio analysis failed: {e}")
            return {
                'background_noise_timestamps': [],
                'audio_mismatch_timestamps': [],
                'lip_sync_mismatch_timestamps': [],
                'audio_segments': [],
                'sample_rate': 0
            }

    def _analyze_audio_segment(self, segment: np.ndarray, sample_rate: int, start_time: float, end_time: float) -> Dict:
        """Analyze a single audio segment for various audio-based violations."""
        try:
            if len(segment) == 0:
                return {
                    'start_time': start_time,
                    'end_time': end_time,
                    'rms_energy': 0.0,
                    'spectral_centroid': 0.0,
                    'has_speech': False,
                    'has_background_noise': False,
                    'audio_mismatch': False
                }

            # Calculate audio features
            rms_energy = np.sqrt(np.mean(segment ** 2))

            # Spectral analysis
            if len(segment) > 1024:  # Need sufficient samples for FFT
                spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sample_rate)[0].mean()
            else:
                spectral_centroid = 0.0

            # Detect speech vs noise
            has_speech = self._detect_speech_in_segment(segment, sample_rate)

            # Background noise detection
            has_background_noise = self._detect_background_noise_in_segment(segment, rms_energy, spectral_centroid)

            # Audio mismatch detection (expected speech but got silence or noise)
            audio_mismatch = self._detect_audio_mismatch_in_segment(segment, rms_energy, has_speech)

            return {
                'start_time': start_time,
                'end_time': end_time,
                'rms_energy': rms_energy,
                'spectral_centroid': spectral_centroid,
                'has_speech': has_speech,
                'has_background_noise': has_background_noise,
                'audio_mismatch': audio_mismatch
            }

        except Exception as e:
            logger.warning(f"Audio segment analysis failed: {e}")
            return {
                'start_time': start_time,
                'end_time': end_time,
                'rms_energy': 0.0,
                'spectral_centroid': 0.0,
                'has_speech': False,
                'has_background_noise': False,
                'audio_mismatch': False
            }

    def _detect_speech_in_segment(self, segment: np.ndarray, sample_rate: int) -> bool:
        """Detect if audio segment contains speech."""
        try:
            # Simple speech detection based on energy and spectral characteristics
            rms_energy = np.sqrt(np.mean(segment ** 2))

            # Speech typically has RMS energy above a threshold
            if rms_energy < 0.01:  # Very quiet, likely not speech
                return False

            # Check for speech-like frequency content
            if len(segment) > 1024:
                # Compute zero crossing rate (speech has moderate ZCR)
                zero_crossings = np.sum(np.diff(np.sign(segment)) != 0)
                zcr = zero_crossings / len(segment)

                # Speech typically has ZCR between 0.01 and 0.1
                if 0.01 < zcr < 0.1 and rms_energy > 0.02:
                    return True

            return False

        except Exception as e:
            logger.warning(f"Speech detection failed: {e}")
            return False

    def _detect_background_noise_in_segment(self, segment: np.ndarray, rms_energy: float, spectral_centroid: float) -> bool:
        """Detect excessive background noise in audio segment."""
        try:
            # Background noise characteristics:
            # 1. Persistent low-level audio activity
            # 2. High spectral centroid (often contains high frequencies)
            # 3. Consistent energy without speech patterns

            # Check for persistent low-level noise
            if 0.005 < rms_energy < 0.03:  # Low but persistent energy
                if spectral_centroid > 2000:  # High frequency content (fan, AC, etc.)
                    return True

            # Check for very loud background noise
            if rms_energy > 0.1:  # Very loud audio
                # If it's not clearly speech, it's likely noise
                if not self._detect_speech_in_segment(segment, 44100):  # Use default sample rate
                    return True

            return False

        except Exception as e:
            logger.warning(f"Background noise detection failed: {e}")
            return False

    def _detect_audio_mismatch_in_segment(self, segment: np.ndarray, rms_energy: float, has_speech: bool) -> bool:
        """Detect audio-visual mismatch (expected speech but silence or noise)."""
        try:
            # Audio mismatch indicators:
            # 1. Very quiet when there should be speech (during exam questions/responses)
            # 2. Consistent noise without speech patterns
            # 3. Sudden audio changes

            # Very quiet audio (potential mismatch if video shows person speaking)
            if rms_energy < 0.005:
                return True

            # Audio present but no speech detected (could be mismatch)
            if rms_energy > 0.02 and not has_speech:
                return True

            return False

        except Exception as e:
            logger.warning(f"Audio mismatch detection failed: {e}")
            return False

    def _detect_lip_sync_mismatches(self, audio_segments: List[Dict]) -> List[Tuple[float, float]]:
        """Detect lip sync mismatches by analyzing speech patterns."""
        try:
            lip_sync_issues = []

            # Look for patterns that indicate lip sync issues
            for i in range(len(audio_segments) - 1):
                current_segment = audio_segments[i]
                next_segment = audio_segments[i + 1]

                # Detect sudden audio changes that might indicate sync issues
                energy_change = abs(current_segment['rms_energy'] - next_segment['rms_energy'])

                # Large energy changes combined with speech detection issues
                if energy_change > 0.05:
                    if (current_segment['has_speech'] != next_segment['has_speech']):
                        start_time = current_segment['start_time']
                        end_time = next_segment['end_time']
                        lip_sync_issues.append((start_time, end_time))

            return lip_sync_issues

        except Exception as e:
            logger.warning(f"Lip sync detection failed: {e}")
            return []

    def _add_audio_analysis_to_frame(self, analysis: FrameAnalysis, timestamp: float, audio_results: Dict) -> FrameAnalysis:
        """Add audio-based analysis results to frame analysis."""
        try:
            # Check background noise
            analysis.background_noise = any(
                start <= timestamp <= end
                for start, end in audio_results['background_noise_timestamps']
            )

            # Check audio mismatch
            analysis.audio_mismatch = any(
                start <= timestamp <= end
                for start, end in audio_results['audio_mismatch_timestamps']
            )

            # Check lip sync mismatch
            analysis.lip_sync_mismatch = any(
                start <= timestamp <= end
                for start, end in audio_results['lip_sync_mismatch_timestamps']
            )

            return analysis

        except Exception as e:
            logger.warning(f"Adding audio analysis to frame failed: {e}")
            return analysis

    def _track_error_state(self, error_type: str, timestamp: float, error_states: Dict, is_error: bool):
        """Helper method to track error state transitions."""
        if error_type not in error_states:
            error_states[error_type] = []

        if is_error:
            # Start or continue error
            if not error_states[error_type] or error_states[error_type][-1]['end'] is not None:
                # Start new error period
                error_states[error_type].append({'start': timestamp, 'end': None})
            else:
                # Continue existing error
                error_states[error_type][-1]['end'] = timestamp
        else:
            # End ongoing error
            if error_states[error_type] and error_states[error_type][-1]['end'] is None:
                error_states[error_type][-1]['end'] = timestamp

    def _process_error_states(self, error_states: Dict, penalty_calculator=None) -> List[ErrorInstance]:
        """Convert error states to detailed error instances with threshold filtering."""
        detailed_errors = []
        total_raw_errors = 0
        filtered_errors = 0

        for error_type, periods in error_states.items():
            for period in periods:
                start_time = period['start']
                end_time = period['end'] if period['end'] is not None else period['start']
                duration = end_time - start_time

                total_raw_errors += 1

                # Apply threshold filtering
                should_count = True
                if penalty_calculator:
                    should_count = penalty_calculator.should_count_error_instance(error_type, duration)
                    threshold = penalty_calculator.get_error_threshold(error_type)

                    logger.info(f"DETECTED ERROR: {error_type}")
                    logger.info(f"  ⏱️  Duration: {duration:.2f}s (from {start_time:.2f}s to {end_time:.2f}s)")
                    logger.info(f"  🚧 Threshold: {threshold:.2f}s")
                    logger.info(f"  ✅ Will count: {should_count}")

                    if not should_count:
                        logger.warning(f"❌ ERROR FILTERED: {error_type} duration {duration:.2f}s is below threshold {threshold:.2f}s")
                else:
                    # Fallback to legacy filtering for prolonged events
                    if error_type in ['EYES_CLOSED_PROLONGED', 'GAZE_OFF_CENTER_PROLONGED']:
                        min_duration = settings.EYES_CLOSED_DURATION_THRESHOLD if 'EYES' in error_type else settings.GAZE_OFF_CENTER_DURATION_THRESHOLD
                        should_count = duration >= min_duration

                if should_count:
                    detailed_errors.append(ErrorInstance(
                        error_type=error_type,
                        from_time=start_time,
                        to_time=end_time,
                        confidence=1.0  # Default confidence
                    ))

                    logger.info(f"Error counted: {error_type} from {start_time:.2f}s to {end_time:.2f}s "
                               f"(duration: {duration:.2f}s)")
                else:
                    filtered_errors += 1
                    logger.debug(f"Error filtered out: {error_type} duration {duration:.2f}s below threshold")

        logger.info(f"Error processing summary: {total_raw_errors} raw errors detected, "
                   f"{filtered_errors} filtered out by thresholds, "
                   f"{len(detailed_errors)} final errors counted")

        return detailed_errors

    def _calculate_errors_summary(self, detailed_errors: List[ErrorInstance], total_duration: float) -> Dict[str, Dict[str, float]]:
        """Calculate summary statistics for each error type."""
        summary = defaultdict(lambda: {'count': 0, 'total_time': 0.0, 'max_time': 0.0})

        for error in detailed_errors:
            error_type = error.error_type
            duration = error.to_time - error.from_time

            summary[error_type]['count'] += 1
            summary[error_type]['total_time'] += duration
            summary[error_type]['max_time'] = max(summary[error_type]['max_time'], duration)

        return dict(summary)