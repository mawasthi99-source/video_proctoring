from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime

class ImageValidationResult(BaseModel):
    is_valid: bool
    errors: List[str]
    face_count: int
    face_size_ratio: Optional[float]
    image_quality: str
    message: str

class ErrorInstance(BaseModel):
    error_type: str
    from_time: float
    to_time: float
    confidence: float

class VideoAnalysisResult(BaseModel):
    video_name: str
    total_duration: float
    genuinity_score: float
    total_penalty: float
    errors_summary: Dict[str, Dict[str, float]]  # {error_type: {count, total_time, max_time}}
    detailed_errors: List[ErrorInstance]
    report_path: str
    analysis_timestamp: datetime

class ErrorWeights(BaseModel):
    cw: float  # count weight
    tw: float  # total time weight
    mw: float  # max time weight

class FrameAnalysis(BaseModel):
    timestamp: float
    person_count: int
    face_detected: bool
    mobile_detected: bool
    eyes_closed: bool
    gaze_off_center: bool
    face_not_visible: bool
    looking_away: bool
    suspicious_movement: bool
    unusual_lighting: bool
    hands_not_visible: bool
    background_noise: bool
    writing_detected: bool
    audio_mismatch: bool
    lip_sync_mismatch: bool
    confidence_scores: Dict[str, float]