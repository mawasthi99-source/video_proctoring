from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
import uvicorn
import os
from typing import Dict, Any
import logging

from app.api.routes import image_router, video_router
from app.core.config import settings
from app.core.logging_config import setup_logging

app = FastAPI(
    title="Video Proctoring API",
    description="Robust and efficient proctoring system for candidate interviews",
    version="1.0.0"
)

setup_logging()
logger = logging.getLogger(__name__)

app.include_router(image_router.router, prefix="/api/v1", tags=["image"])
app.include_router(video_router.router, prefix="/api/v1", tags=["video"])

@app.get("/")
async def root():
    return {"message": "Video Proctoring API is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )