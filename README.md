# Video Proctoring FastAPI Framework

A robust and efficient video proctoring system built with FastAPI that provides comprehensive analysis of candidate interviews through image validation and video monitoring.

## Features

### Image Validation API
- **Face Detection**: Validates exactly one person with one complete face
- **Quality Checks**: Ensures proper image quality and face positioning
- **Size Validation**: Checks face size ratio (≥ 10% of image)
- **Aspect Ratio**: Validates normal face proportions
- **Edge Detection**: Rejects partial/cropped faces

### Video Analysis API
- **Person Detection**: Detects no person, multiple persons
- **Mobile Phone Detection**: Identifies mobile devices in frame
- **Eye Tracking**: Monitors prolonged eye closure
- **Gaze Analysis**: Tracks off-center gaze patterns
- **Person Switching**: Detects if different person appears
- **Lip Sync Analysis**: Checks for audio-visual mismatch
- **Time-based Error Tracking**: Records error duration and frequency

### Scoring System
- **Genuinity Score**: 0-10 scale based on violation penalties
- **Configurable Weights**: JSON-based penalty configuration
- **Penalty Formula**: `Penalty = cw*count + tw*total_time + mw*max_time`
- **Flag Management**: CSV-based error filtering

### Reporting
- **PDF Reports**: Detailed analysis with error timeline
- **Error Summary**: Count, total time, and max duration per error
- **Time Formatting**: HH:MM:SS format for error periods
- **Recommendations**: Based on genuinity score

## API Endpoints

### Image Validation
- `POST /api/v1/validate-image` - Validate uploaded image
- `GET /api/v1/image-validation-info` - Get validation criteria
- `GET /api/v1/health` - Image service health check

### Video Analysis
- `POST /api/v1/analyze-video` - Analyze uploaded video
- `GET /api/v1/analysis-progress/{analysis_id}` - Check analysis progress
- `GET /api/v1/download-report/{report_filename}` - Download PDF report
- `GET /api/v1/error-configuration` - Get current error configuration
- `PUT /api/v1/error-configuration/{error_type}` - Update error weights and thresholds
- `GET /api/v1/supported-errors` - List all detectable errors
- `GET /api/v1/health` - Video service health check

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd video_proctoring
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Setup environment**
```bash
cp .env.example .env
# Edit .env with your configuration
```

4. **Run the application**
```bash
python main.py
```

The API will be available at `http://localhost:8000`

## Configuration

### Error Weights (`config/error_weights.json`)
Configure penalty weights for each error type:
```json
{
  "ERROR_TYPE": {
    "cw": 2.0,  // Count weight
    "tw": 0.5,  // Total time weight
    "mw": 1.0   // Max time weight
  }
}
```

### Error Flags (`config/error_flags.csv`)
Enable/disable specific error detection with threshold configuration:
```csv
ERROR_NAME,FLAG,THRESHOLD_SECONDS
MOBILE_PHONE_DETECTED,YES,3.0
BACKGROUND_NOISE,NO,5.0
```

The threshold parameter ensures that errors are only counted if their duration exceeds the specified threshold. For example, if mobile phone is detected for 2 seconds but the threshold is 3.0 seconds, it won't be counted as an error.

## Supported Error Types with Realistic Thresholds

| Error Type | Default Threshold | Weight (cw/tw/mw) | Description |
|------------|------------------|-------------------|-------------|
| `NO_PERSON_DETECTED` | 2.0s | 3.0/0.8/1.5 | No person visible |
| `MULTIPLE_PERSONS` | 1.5s | 2.5/0.6/1.2 | Multiple people detected |
| `MOBILE_PHONE_DETECTED` | 3.0s | 4.0/1.2/2.0 | Mobile phone visible |
| `EYES_CLOSED_PROLONGED` | 3.0s | 1.5/0.3/0.8 | Eyes closed too long |
| `GAZE_OFF_CENTER_PROLONGED` | 4.0s | 1.2/0.25/0.6 | Looking away too long |
| `PERSON_SWITCH` | 0.5s | 8.0/3.0/5.0 | Different person appears |
| `LIP_SYNC_MISMATCH` | 2.0s | 4.5/1.5/2.5 | Audio-visual mismatch |
| `LOOKING_AWAY` | 2.5s | 1.0/0.2/0.5 | Frequent looking away |
| `SUSPICIOUS_MOVEMENT` | 2.0s | 2.0/0.4/1.0 | Unusual movements |
| `FACE_NOT_VISIBLE` | 2.0s | 2.2/0.5/1.1 | Face not clearly visible |
| `WRITING_DETECTED` | 3.0s | 3.5/0.9/1.8 | Writing activity detected |

**Note**: Only errors exceeding their threshold duration are counted. The penalty time includes the threshold duration.

## File Limits

- **Images**: 10MB max (JPG, PNG, BMP, TIFF)
- **Videos**: 500MB max (MP4, AVI, MOV, MKV, FLV, WMV, WebM)

## Directory Structure

```
video_proctoring/
├── app/
│   ├── api/routes/          # API route handlers
│   ├── core/                # Core configuration and utilities
│   ├── models/              # Pydantic schemas
│   ├── services/            # Business logic services
│   └── utils/               # Utility functions
├── config/                  # Configuration files
├── reports/                 # Generated PDF reports
├── uploads/                 # Uploaded video files
├── temp/                    # Temporary files
└── logs/                    # Application logs
```

## Usage Examples

### Image Validation
```python
import requests

with open('candidate_photo.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/v1/validate-image',
        files={'file': f}
    )

result = response.json()
print(f"Valid: {result['is_valid']}")
print(f"Errors: {result['errors']}")
```

### Video Analysis
```python
import requests

with open('interview_video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/v1/analyze-video',
        files={'file': f}
    )

result = response.json()
print(f"Genuinity Score: {result['genuinity_score']}/10")
print(f"Report: {result['report_path']}")
```

## Technical Details

### Computer Vision Models
- **MediaPipe**: Face detection, pose estimation, hand tracking
- **OpenCV**: Image processing and analysis
- **Face Recognition**: Person switching detection
- **YOLO**: Object detection (mobile phones)

### Performance Considerations
- Asynchronous processing for large videos
- Background task cleanup
- Configurable frame rate analysis
- Memory-efficient video processing

### Security Features
- File type validation by content
- Size limit enforcement
- Temporary file cleanup
- Input sanitization

## Error Handling

The system includes comprehensive error handling:
- Custom exception classes
- Detailed logging
- Graceful degradation
- User-friendly error messages

## Monitoring and Analytics

### Error Tracking
- SQLite database for error analytics
- Trend analysis over time
- Performance metrics
- Session detail tracking

### Logging
- Structured logging with timestamps
- Different log levels (INFO, WARNING, ERROR)
- File and console output
- Rotation and cleanup

## Development

### Adding New Error Types
1. Add to `error_weights.json`
2. Add to `error_flags.csv`
3. Implement detection logic in `VideoAnalyzer`
4. Update documentation

### Customizing Analysis
- Modify thresholds in `config/error_flags.csv`
- Adjust penalty weights in `config/error_weights.json`
- Update model parameters in `config.py`
- Configure detection sensitivity via API endpoints

## addintional
install cmake binary for proper detection

## Support

For issues and support, please contact the development team or create an issue in the repository.