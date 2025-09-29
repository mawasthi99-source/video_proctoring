import os
import mimetypes
from typing import List, Optional

# Supported file types
SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
SUPPORTED_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}

SUPPORTED_IMAGE_MIMES = {
    'image/jpeg', 'image/jpg', 'image/png', 'image/bmp', 'image/tiff'
}
SUPPORTED_VIDEO_MIMES = {
    'video/mp4', 'video/avi', 'video/quicktime', 'video/x-msvideo',
    'video/x-matroska', 'video/x-flv', 'video/x-ms-wmv', 'video/webm'
}

def get_file_extension(filename: str) -> str:
    """Get file extension from filename."""
    return os.path.splitext(filename.lower())[1]

def is_image_file(filename: str) -> bool:
    """Check if file is a supported image format."""
    extension = get_file_extension(filename)
    return extension in SUPPORTED_IMAGE_EXTENSIONS

def is_video_file(filename: str) -> bool:
    """Check if file is a supported video format."""
    extension = get_file_extension(filename)
    return extension in SUPPORTED_VIDEO_EXTENSIONS

def validate_file_size(file_content: bytes, max_size: int) -> bool:
    """Validate file size against maximum allowed size."""
    return len(file_content) <= max_size

def validate_file_type_by_content(file_content: bytes, expected_type: str) -> bool:
    """
    Validate file type by examining file content (magic bytes).

    Args:
        file_content: File content as bytes
        expected_type: 'image' or 'video'

    Returns:
        bool: True if file type matches expected type
    """
    if not file_content:
        return False

    # Check magic bytes for common file types
    if expected_type == 'image':
        # JPEG
        if file_content.startswith(b'\xff\xd8\xff'):
            return True
        # PNG
        if file_content.startswith(b'\x89PNG\r\n\x1a\n'):
            return True
        # BMP
        if file_content.startswith(b'BM'):
            return True
        # TIFF
        if file_content.startswith(b'II*\x00') or file_content.startswith(b'MM\x00*'):
            return True

    elif expected_type == 'video':
        # MP4
        if b'ftyp' in file_content[4:12]:
            return True
        # AVI
        if file_content.startswith(b'RIFF') and b'AVI ' in file_content[8:12]:
            return True
        # MOV/QuickTime
        if b'moov' in file_content[:100] or b'mdat' in file_content[:100]:
            return True

    return False

def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by removing/replacing problematic characters.

    Args:
        filename: Original filename

    Returns:
        str: Sanitized filename
    """
    import re

    # Remove path separators and other problematic characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)

    # Remove any non-printable characters
    filename = re.sub(r'[^\x20-\x7E]', '', filename)

    # Limit length
    name, ext = os.path.splitext(filename)
    if len(name) > 100:
        name = name[:100]

    return name + ext

def ensure_directory_exists(directory_path: str) -> bool:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        directory_path: Path to directory

    Returns:
        bool: True if directory exists or was created successfully
    """
    try:
        os.makedirs(directory_path, exist_ok=True)
        return True
    except Exception:
        return False

def get_file_info(file_path: str) -> dict:
    """
    Get comprehensive file information.

    Args:
        file_path: Path to file

    Returns:
        dict: File information including size, type, etc.
    """
    try:
        stat = os.stat(file_path)
        mime_type, _ = mimetypes.guess_type(file_path)

        return {
            'path': file_path,
            'name': os.path.basename(file_path),
            'size': stat.st_size,
            'size_mb': round(stat.st_size / (1024 * 1024), 2),
            'extension': get_file_extension(file_path),
            'mime_type': mime_type,
            'is_image': is_image_file(file_path),
            'is_video': is_video_file(file_path),
            'created': stat.st_ctime,
            'modified': stat.st_mtime
        }
    except Exception as e:
        return {
            'path': file_path,
            'error': str(e)
        }

def cleanup_temp_files(temp_dir: str, max_age_hours: int = 24) -> int:
    """
    Clean up temporary files older than specified age.

    Args:
        temp_dir: Temporary directory path
        max_age_hours: Maximum age in hours before cleanup

    Returns:
        int: Number of files cleaned up
    """
    import time

    if not os.path.exists(temp_dir):
        return 0

    cleaned_count = 0
    max_age_seconds = max_age_hours * 3600
    current_time = time.time()

    try:
        for filename in os.listdir(temp_dir):
            file_path = os.path.join(temp_dir, filename)
            if os.path.isfile(file_path):
                file_age = current_time - os.path.getmtime(file_path)
                if file_age > max_age_seconds:
                    try:
                        os.remove(file_path)
                        cleaned_count += 1
                    except Exception:
                        pass  # Skip files that can't be removed
    except Exception:
        pass

    return cleaned_count