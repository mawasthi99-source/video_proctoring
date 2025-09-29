from fastapi import HTTPException
import logging

logger = logging.getLogger(__name__)

class ProctoringException(Exception):
    """Base exception for proctoring system."""

    def __init__(self, message: str, error_code: str = None):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)

class ImageValidationError(ProctoringException):
    """Exception raised when image validation fails."""
    pass

class VideoAnalysisError(ProctoringException):
    """Exception raised when video analysis fails."""
    pass

class ModelLoadError(ProctoringException):
    """Exception raised when AI models fail to load."""
    pass

class ConfigurationError(ProctoringException):
    """Exception raised when configuration is invalid."""
    pass

class FileProcessingError(ProctoringException):
    """Exception raised when file processing fails."""
    pass

class ReportGenerationError(ProctoringException):
    """Exception raised when report generation fails."""
    pass

def handle_proctoring_exception(exc: ProctoringException) -> HTTPException:
    """Convert proctoring exceptions to HTTP exceptions."""
    logger.error(f"Proctoring error: {exc.message} (Code: {exc.error_code})")

    if isinstance(exc, ImageValidationError):
        return HTTPException(status_code=400, detail=exc.message)
    elif isinstance(exc, VideoAnalysisError):
        return HTTPException(status_code=422, detail=exc.message)
    elif isinstance(exc, ModelLoadError):
        return HTTPException(status_code=503, detail="Service temporarily unavailable")
    elif isinstance(exc, ConfigurationError):
        return HTTPException(status_code=500, detail="Configuration error")
    elif isinstance(exc, FileProcessingError):
        return HTTPException(status_code=400, detail=exc.message)
    elif isinstance(exc, ReportGenerationError):
        return HTTPException(status_code=500, detail="Report generation failed")
    else:
        return HTTPException(status_code=500, detail="Internal server error")

def log_and_raise_http_exception(status_code: int, detail: str, error_code: str = None):
    """Log error and raise HTTP exception."""
    logger.error(f"HTTP {status_code}: {detail} (Code: {error_code})")
    raise HTTPException(status_code=status_code, detail=detail)