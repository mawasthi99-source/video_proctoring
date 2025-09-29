from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
import os
import uuid
import logging
import aiofiles

from app.models.schemas import ImageValidationResult
from app.services.image_validator import ImageValidator
from app.core.config import settings
from app.utils.file_utils import validate_file_size, get_file_extension, is_image_file

logger = logging.getLogger(__name__)
router = APIRouter()

image_validator = ImageValidator()

@router.post("/validate-image", response_model=ImageValidationResult)
async def validate_image(
    file: UploadFile = File(..., description="Image file to validate")
):
    """
    Validate uploaded image for proctoring compliance.

    This endpoint checks for:
    - Exactly one person visible
    - Exactly one complete face
    - Face properly positioned (not touching borders)
    - Face adequate size (≥ 10% of image)
    - Normal face proportions
    - Good image quality

    What gets rejected:
    - No person visible
    - Multiple people in frame
    - No face detected
    - Multiple faces
    - Partial/cropped faces (too close to edges)
    - Faces too small (< 10% of image dimensions)
    - Distorted faces (unusual width/height ratio)
    - Poor image quality (can't decode/enhance)
    """
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")

        if not is_image_file(file.filename):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only image files are allowed (jpg, jpeg, png, bmp, tiff)"
            )

        # Check file size
        file_content = await file.read()
        if not validate_file_size(file_content, settings.MAX_IMAGE_SIZE):
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size allowed: {settings.MAX_IMAGE_SIZE / (1024*1024):.1f}MB"
            )

        # Reset file pointer
        await file.seek(0)

        # Generate unique filename
        file_extension = get_file_extension(file.filename)
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        temp_file_path = os.path.join(settings.TEMP_DIR, unique_filename)

        try:
            # Save uploaded file temporarily
            async with aiofiles.open(temp_file_path, 'wb') as temp_file:
                content = await file.read()
                await temp_file.write(content)

            logger.info(f"Processing image validation for: {file.filename}")

            # Validate image
            validation_result = image_validator.validate_image(temp_file_path)

            logger.info(f"Image validation completed for {file.filename}. "
                       f"Valid: {validation_result.is_valid}, "
                       f"Errors: {len(validation_result.errors)}")

            return validation_result

        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except Exception as e:
                    logger.warning(f"Failed to remove temporary file {temp_file_path}: {e}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image validation: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during image validation")

@router.get("/image-validation-info")
async def get_image_validation_info():
    """
    Get information about image validation criteria and requirements.
    """
    return {
        "validation_criteria": {
            "accepted": [
                "Exactly 1 person visible",
                "Exactly 1 complete face",
                "Face properly positioned (not touching borders)",
                "Face adequate size (≥ 10% of image)",
                "Normal face proportions",
                "Good image quality"
            ],
            "rejected": [
                "No person visible",
                "Multiple people in frame",
                "No face detected",
                "Multiple faces",
                "Partial/cropped faces (too close to edges)",
                "Faces too small (< 10% of image dimensions)",
                "Distorted faces (unusual width/height ratio)",
                "Poor image quality (can't decode/enhance)"
            ]
        },
        "technical_requirements": {
            "max_file_size_mb": settings.MAX_IMAGE_SIZE / (1024 * 1024),
            "supported_formats": ["jpg", "jpeg", "png", "bmp", "tiff"],
            "min_face_size_ratio": settings.MIN_FACE_SIZE_RATIO,
            "face_aspect_ratio_range": {
                "min": settings.MIN_FACE_WIDTH_HEIGHT_RATIO,
                "max": settings.MAX_FACE_WIDTH_HEIGHT_RATIO
            }
        }
    }

@router.get("/health")
async def image_service_health():
    """Health check for image validation service."""
    try:
        # Test image validator initialization
        test_validator = ImageValidator()
        return {
            "status": "healthy",
            "service": "image_validation",
            "models_loaded": True
        }
    except Exception as e:
        logger.error(f"Image service health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "image_validation",
                "error": str(e)
            }
        )