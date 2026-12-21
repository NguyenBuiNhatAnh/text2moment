
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv(
    "MINIO_SECRET_KEY",
    "change_this_password_123",
)
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"

VIDEO_BUCKET = "videos"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{PROJECT_ROOT / 'app' / 'backend' / 'text2moment.db'}",
)

MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500 MB
VIDEO_FEATURE_BUCKET = "video-features"