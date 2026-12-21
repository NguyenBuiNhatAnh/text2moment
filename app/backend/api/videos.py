from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from minio.error import S3Error

from core.config import MINIO_BUCKET
from core.minio import minio_client, upload_file

router = APIRouter(prefix="/api/videos", tags=["Videos"])

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@router.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    original_name = video.filename or "video"
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {extension}",
        )

    video_id = str(uuid4())
    object_name = f"uploads/{video_id}{extension}"

    try:
        video.file.seek(0, 2)
        file_size = video.file.tell()
        video.file.seek(0)

        if file_size == 0:
            raise HTTPException(status_code=400, detail="Empty video file")

        upload_file(
            object_name=object_name,
            file_stream=video.file,
            file_size=file_size,
            content_type=video.content_type or "application/octet-stream",
        )

        return {
            "video_id": video_id,
            "filename": original_name,
            "object_name": object_name,
            "bucket": MINIO_BUCKET,
            "size": file_size,
            "message": "Video uploaded successfully",
        }

    except S3Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"MinIO upload failed: {exc}",
        ) from exc
    finally:
        await video.close()


@router.get("/")
def list_videos():
    try:
        objects = minio_client.list_objects(
            MINIO_BUCKET,
            prefix="uploads/",
            recursive=True,
        )

        return {
            "videos": [
                {
                    "object_name": obj.object_name,
                    "size": obj.size,
                    "last_modified": (
                        obj.last_modified.isoformat()
                        if obj.last_modified
                        else None
                    ),
                }
                for obj in objects
            ]
        }
    except S3Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Cannot list videos: {exc}",
        ) from exc


@router.get("/{video_id}/play")
def play_video(video_id: str):
    from datetime import timedelta
    from fastapi.responses import RedirectResponse

    prefix = f"uploads/{video_id}"
    objects = minio_client.list_objects(
        MINIO_BUCKET,
        prefix=prefix,
        recursive=True,
    )

    object_name = next(
        (
            obj.object_name
            for obj in objects
            if obj.object_name.startswith(prefix + ".")
        ),
        None,
    )

    if object_name is None:
        raise HTTPException(status_code=404, detail="Video not found")

    try:
        url = minio_client.presigned_get_object(
            MINIO_BUCKET,
            object_name,
            expires=timedelta(hours=1),
        )
        return RedirectResponse(url=url)
    except S3Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Cannot generate video URL: {exc}",
        ) from exc
