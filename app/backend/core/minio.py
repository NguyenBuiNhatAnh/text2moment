from minio import Minio

from core.config import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)

minio_client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=MINIO_SECURE,
)


def ensure_bucket():
    if not minio_client.bucket_exists(MINIO_BUCKET):
        minio_client.make_bucket(MINIO_BUCKET)


def upload_file(
    object_name: str,
    file_stream,
    file_size: int,
    content_type: str,
):
    minio_client.put_object(
        bucket_name=MINIO_BUCKET,
        object_name=object_name,
        data=file_stream,
        length=file_size,
        content_type=content_type,
    )


def delete_file(object_name: str):
    minio_client.remove_object(MINIO_BUCKET, object_name)
