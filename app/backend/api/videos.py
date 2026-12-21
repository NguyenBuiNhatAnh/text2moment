
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.backend.models import Video
from app.backend.config import MAX_UPLOAD_SIZE
from app.backend.services.storage import upload_video, get_video_url

router = APIRouter(prefix="/api/videos", tags=["Videos"])

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


@router.post("/upload")
def upload_video_api(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    original_name = Path(file.filename or "video").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format.",
        )

    # Check file size without loading the entire file into RAM.
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Empty file.")

    if file_size > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 500 MB.")

    video_id = str(uuid.uuid4())
    object_name = f"{video_id}{extension}"

    try:
        upload_video(
            file_object=file.file,
            object_name=object_name,
            file_size=file_size,
            content_type=file.content_type or "application/octet-stream",
        )

        video = Video(
            id=video_id,
            filename=original_name,
            object_name=object_name,
            content_type=file.content_type,
            file_size=file_size,
            status="uploaded",
        )

        db.add(video)
        db.commit()
        db.refresh(video)

        return {
            "video_id": video.id,
            "filename": video.filename,
            "file_size": video.file_size,
            "status": video.status,
            "message": "Video uploaded successfully.",
            "playback_url": get_video_url(video.object_name),
        }

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(exc)}",
        ) from exc

    finally:
        file.file.close()


@router.get("")
def list_videos(db: Session = Depends(get_db)):
    videos = db.query(Video).order_by(Video.created_at.desc()).all()

    return [
        {
            "video_id": video.id,
            "filename": video.filename,
            "file_size": video.file_size,
            "status": video.status,
            "created_at": video.created_at.isoformat(),
        }
        for video in videos
    ]


@router.get("/{video_id}")
def get_video(video_id: str, db: Session = Depends(get_db)):
    video = db.query(Video).filter(Video.id == video_id).first()

    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    return {
        "video_id": video.id,
        "filename": video.filename,
        "file_size": video.file_size,
        "status": video.status,
        "playback_url": get_video_url(video.object_name),
    }
