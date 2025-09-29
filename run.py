#!/usr/bin/env python3
"""
Video Proctoring System Startup Script

This script provides various ways to run the video proctoring system
with different configurations and options.
"""

import os
import sys
import argparse
import uvicorn
from app.core.config import settings

def run_development():
    """Run in development mode with hot reload."""
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level="info"
    )

def run_production():
    """Run in production mode."""
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=4,
        log_level="warning"
    )

def run_testing():
    """Run in testing mode with different port."""
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8001,
        log_level="debug"
    )

def setup_directories():
    """Ensure all required directories exist."""
    directories = [
        settings.UPLOAD_DIR,
        settings.TEMP_DIR,
        settings.REPORTS_DIR,
        settings.CONFIG_DIR,
        "logs"
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Directory created/verified: {directory}")

def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        'fastapi', 'uvicorn', 'opencv-python', 'mediapipe',
        'face-recognition', 'reportlab', 'pandas', 'numpy',
        'Pillow', 'ultralytics', 'librosa', 'speechrecognition'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✓ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} - MISSING")

    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install " + " ".join(missing_packages))
        return False

    print("\n✓ All dependencies are installed!")
    return True

def main():
    parser = argparse.ArgumentParser(description="Video Proctoring System")
    parser.add_argument(
        '--mode', '-m',
        choices=['dev', 'prod', 'test'],
        default='dev',
        help='Run mode (default: dev)'
    )
    parser.add_argument(
        '--check-deps', '-c',
        action='store_true',
        help='Check if all dependencies are installed'
    )
    parser.add_argument(
        '--setup', '-s',
        action='store_true',
        help='Setup required directories'
    )
    parser.add_argument(
        '--host',
        default=settings.HOST,
        help=f'Host to bind to (default: {settings.HOST})'
    )
    parser.add_argument(
        '--port', '-p',
        type=int,
        default=settings.PORT,
        help=f'Port to bind to (default: {settings.PORT})'
    )

    args = parser.parse_args()

    # Setup directories
    if args.setup:
        setup_directories()
        return

    # Check dependencies
    if args.check_deps:
        if not check_dependencies():
            sys.exit(1)
        return

    # Ensure directories exist before running
    setup_directories()

    # Update settings if custom host/port provided
    if args.host != settings.HOST:
        settings.HOST = args.host
    if args.port != settings.PORT:
        settings.PORT = args.port

    print(f"Starting Video Proctoring System in {args.mode} mode...")
    print(f"Server will be available at: http://{settings.HOST}:{settings.PORT}")
    print(f"API documentation: http://{settings.HOST}:{settings.PORT}/docs")
    print()

    # Run based on mode
    if args.mode == 'dev':
        run_development()
    elif args.mode == 'prod':
        run_production()
    elif args.mode == 'test':
        run_testing()

if __name__ == "__main__":
    main()