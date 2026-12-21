
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.backend.services.video_processor import VideoProcessor


video_path = (
    PROJECT_ROOT
    / "moment_detr/run_on_video/example/RoripwjYFp8_60.0_210.0.mp4"
)

processor = VideoProcessor(segment_duration=150)

result = processor.process_video(
    video_path=video_path,
    video_id="test-video-001",
)

print("\nProcessing result:")
print(result)
