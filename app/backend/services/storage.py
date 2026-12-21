
from datetime import timedelta

from minio import Minio

from app.backend.config import (
    MINIO_ENDPOINT,
    MINIO_ACCESS_KEY,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
    VIDEO_BUCKET,
    VIDEO_FEATURE_BUCKET,
)

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=MINIO_SECURE,
)


def initialize_storage():
    """Create required buckets if they do not exist."""
    required_buckets = [
        VIDEO_BUCKET,
        VIDEO_FEATURE_BUCKET,
    ]

    for bucket in required_buckets:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)


def upload_video(file_object, object_name, file_size, content_type):
    """Upload original video to MinIO."""
    return client.put_object(
        bucket_name=VIDEO_BUCKET,
        object_name=object_name,
        data=file_object,
        length=file_size,
        content_type=content_type,
    )


def upload_feature(object_name, file_object, file_size):
    """Upload one segment's CLIP features to MinIO."""
    return client.put_object(
        bucket_name=VIDEO_FEATURE_BUCKET,
        object_name=object_name,
        data=file_object,
        length=file_size,
        content_type="application/octet-stream",
    )


def get_video_url(object_name, expires_seconds=3600):
    """Generate a temporary URL for video playback."""
    return client.presigned_get_object(
        VIDEO_BUCKET,
        object_name,
        expires=timedelta(seconds=expires_seconds),
    )


def get_feature(object_name):
    """Download a feature object from MinIO."""
    return client.get_object(
        VIDEO_FEATURE_BUCKET,
        object_name,
    )
