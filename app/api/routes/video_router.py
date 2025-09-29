from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
import os
import uuid
import logging
from datetime import datetime
import aiofiles
import asyncio

from app.models.schemas import VideoAnalysisResult, ErrorInstance
from app.services.video_analyzer import VideoAnalyzer
from app.services.penalty_calculator import PenaltyCalculator
from app.services.report_generator import ReportGenerator
from app.core.config import settings
from app.utils.file_utils import validate_file_size, get_file_extension, is_video_file

logger = logging.getLogger(__name__)
router = APIRouter()

video_analyzer = VideoAnalyzer()
penalty_calculator = PenaltyCalculator()
report_generator = ReportGenerator()

# Store for tracking analysis progress (in production, use Redis or database)
analysis_progress = {}

@router.post("/analyze-video", response_model=VideoAnalysisResult)
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video file to analyze for proctoring violations")
):
    """
    Analyze uploaded video for proctoring violations.

    This endpoint detects and flags the following errors:
    - NO_PERSON_DETECTED: No person visible in frame
    - MULTIPLE_PERSONS: Multiple people detected
    - MOBILE_PHONE_DETECTED: Mobile phone visible in video
    - EYES_CLOSED_PROLONGED: Eyes closed for extended periods
    - GAZE_OFF_CENTER_PROLONGED: Looking away from camera for too long
    - PERSON_SWITCH: Different person appears in video
    - LIP_SYNC_MISMATCH: Audio-visual synchronization issues
    - And other configurable violations

    Returns:
    - Genuinity score (0-10)
    - Detailed error timeline with timestamps
    - Summary statistics for each error type
    - PDF report with comprehensive analysis
    """
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")

        if not is_video_file(file.filename):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only video files are allowed (mp4, avi, mov, mkv, flv, wmv, webm)"
            )

        # Check file size
        file_content = await file.read()
        if not validate_file_size(file_content, settings.MAX_VIDEO_SIZE):
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size allowed: {settings.MAX_VIDEO_SIZE / (1024*1024):.1f}MB"
            )

        # Reset file pointer
        await file.seek(0)

        # Generate unique filename and analysis ID
        analysis_id = str(uuid.uuid4())
        file_extension = get_file_extension(file.filename)
        unique_filename = f"{analysis_id}{file_extension}"
        video_file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)

        try:
            # Save uploaded file
            async with aiofiles.open(video_file_path, 'wb') as video_file:
                content = await file.read()
                await video_file.write(content)

            logger.info(f"Starting video analysis for: {file.filename} (ID: {analysis_id})")

            # Initialize progress tracking
            analysis_progress[analysis_id] = {
                "status": "processing",
                "progress": 0,
                "message": "Starting video analysis..."
            }

            # Perform video analysis with penalty calculator for threshold filtering
            detailed_errors, errors_summary, total_duration = await asyncio.to_thread(
                video_analyzer.analyze_video,
                video_file_path,
                penalty_calculator
            )

            logger.info(f"Video analysis completed for {file.filename}. "
                       f"Duration: {total_duration:.2f}s, "
                       f"Errors found: {len(detailed_errors)}")

            # Calculate genuinity score
            genuinity_score = penalty_calculator.calculate_genuinity_score(errors_summary)
            total_penalty = penalty_calculator.calculate_penalty(errors_summary)

            # Create analysis result
            analysis_result = VideoAnalysisResult(
                video_name=file.filename,
                total_duration=total_duration,
                genuinity_score=genuinity_score,
                total_penalty=total_penalty,
                errors_summary=errors_summary,
                detailed_errors=detailed_errors,
                report_path="",  # Will be set after report generation
                analysis_timestamp=datetime.now()
            )

            # Generate PDF report
            report_path = await asyncio.to_thread(
                report_generator.generate_report,
                analysis_result
            )
            analysis_result.report_path = report_path

            # Update progress
            analysis_progress[analysis_id] = {
                "status": "completed",
                "progress": 100,
                "message": "Analysis completed successfully"
            }

            # Schedule cleanup of uploaded video file
            background_tasks.add_task(cleanup_video_file, video_file_path, analysis_id)

            logger.info(f"Video analysis completed successfully for {file.filename}. "
                       f"Genuinity score: {genuinity_score:.2f}")

            return analysis_result

        except Exception as e:
            # Update progress with error
            analysis_progress[analysis_id] = {
                "status": "error",
                "progress": 0,
                "message": f"Analysis failed: {str(e)}"
            }

            # Clean up uploaded file
            if os.path.exists(video_file_path):
                try:
                    os.remove(video_file_path)
                except Exception:
                    pass

            raise

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during video analysis")

@router.get("/analysis-progress/{analysis_id}")
async def get_analysis_progress(analysis_id: str):
    """Get the progress status of a video analysis."""
    if analysis_id not in analysis_progress:
        raise HTTPException(status_code=404, detail="Analysis ID not found")

    return analysis_progress[analysis_id]

@router.get("/download-report/{report_filename}")
async def download_report(report_filename: str):
    """Download the generated PDF report."""
    report_path = os.path.join(settings.REPORTS_DIR, report_filename)

    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="Report not found")

    return FileResponse(
        path=report_path,
        media_type='application/pdf',
        filename=report_filename
    )

@router.get("/error-configuration")
async def get_error_configuration():
    """Get current error weights and flags configuration."""
    try:
        # Get all configured error types
        error_types = list(penalty_calculator.error_weights.keys())

        config = {}
        for error_type in error_types:
            config[error_type] = penalty_calculator.get_error_details(error_type)

        return {
            "error_configuration": config,
            "max_genuinity_score": settings.MAX_GENUINITY_SCORE,
            "penalty_formula": "Penalty = cw*count + tw*total_time + mw*max_time (averaged across all errors)",
            "threshold_info": "Errors are only counted if their duration exceeds the configured threshold"
        }

    except Exception as e:
        logger.error(f"Error getting configuration: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving configuration")

@router.put("/error-configuration/{error_type}")
async def update_error_configuration(
    error_type: str,
    cw: float,
    tw: float,
    mw: float,
    flag: bool = True,
    threshold: float = None
):
    """Update error weights, flag, and threshold for a specific error type."""
    try:
        # Update weights
        weights_updated = penalty_calculator.update_error_weights(error_type, cw, tw, mw)
        if not weights_updated:
            raise HTTPException(status_code=500, detail="Failed to update error weights")

        # Update flag and threshold
        flag_updated = penalty_calculator.update_error_flag(error_type, flag, threshold)
        if not flag_updated:
            raise HTTPException(status_code=500, detail="Failed to update error flag/threshold")

        response_data = {
            "message": f"Configuration updated for {error_type}",
            "error_type": error_type,
            "weights": {"cw": cw, "tw": tw, "mw": mw},
            "flagged": flag
        }

        if threshold is not None:
            response_data["threshold_seconds"] = threshold

        return response_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating configuration: {e}")
        raise HTTPException(status_code=500, detail="Error updating configuration")

@router.get("/supported-errors")
async def get_supported_errors():
    """Get list of all supported error types that can be detected."""
    return {
        "supported_errors": [
            {
                "error_type": "NO_PERSON_DETECTED",
                "description": "No person visible in the video frame"
            },
            {
                "error_type": "MULTIPLE_PERSONS",
                "description": "Multiple people detected in the frame"
            },
            {
                "error_type": "MOBILE_PHONE_DETECTED",
                "description": "Mobile phone visible in the video"
            },
            {
                "error_type": "EYES_CLOSED_PROLONGED",
                "description": "Eyes closed for extended periods"
            },
            {
                "error_type": "GAZE_OFF_CENTER_PROLONGED",
                "description": "Looking away from camera for too long"
            },
            {
                "error_type": "LOOKING_AWAY",
                "description": "Frequent looking away from screen"
            },
            {
                "error_type": "SUSPICIOUS_MOVEMENT",
                "description": "Unusual or suspicious body movements"
            },
            {
                "error_type": "AUDIO_MISMATCH",
                "description": "Audio and visual content don't match"
            },
            {
                "error_type": "LIP_SYNC_MISMATCH",
                "description": "Lip movement doesn't match audio"
            },
            {
                "error_type": "PERSON_SWITCH",
                "description": "Different person appears in the video"
            },
            {
                "error_type": "FACE_NOT_VISIBLE",
                "description": "Face not clearly visible"
            },
            {
                "error_type": "BACKGROUND_NOISE",
                "description": "Excessive background noise"
            },
            {
                "error_type": "HANDS_NOT_VISIBLE",
                "description": "Hands not visible when required"
            },
            {
                "error_type": "UNUSUAL_LIGHTING",
                "description": "Poor or unusual lighting conditions"
            },
            {
                "error_type": "WRITING_DETECTED",
                "description": "Writing or note-taking activity detected"
            }
        ],
        "detection_capabilities": {
            "face_detection": True,
            "person_counting": True,
            "object_detection": True,
            "eye_tracking": True,
            "gaze_analysis": True,
            "lip_sync_analysis": True,
            "person_recognition": True,
            "audio_analysis": True
        }
    }

@router.get("/health")
async def video_service_health():
    """Health check for video analysis service."""
    try:
        # Test video analyzer initialization
        test_analyzer = VideoAnalyzer()
        test_calculator = PenaltyCalculator()
        test_generator = ReportGenerator()

        return {
            "status": "healthy",
            "service": "video_analysis",
            "models_loaded": True,
            "components": {
                "video_analyzer": "ready",
                "penalty_calculator": "ready",
                "report_generator": "ready"
            }
        }
    except Exception as e:
        logger.error(f"Video service health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "video_analysis",
                "error": str(e)
            }
        )

async def cleanup_video_file(file_path: str, analysis_id: str):
    """Background task to clean up uploaded video file after processing."""
    try:
        # Wait a bit before cleanup to ensure processing is complete
        await asyncio.sleep(300)  # 5 minutes

        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up video file: {file_path}")

        # Clean up progress tracking
        if analysis_id in analysis_progress:
            del analysis_progress[analysis_id]

    except Exception as e:
        logger.warning(f"Failed to cleanup video file {file_path}: {e}")