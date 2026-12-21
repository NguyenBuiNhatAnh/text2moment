import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from minio.error import S3Error
from pydantic import BaseModel

from core.config import MINIO_BUCKET
from core.minio import minio_client

router = APIRouter(prefix="/api/videos", tags=["Localization"])


class LocalizationRequest(BaseModel):
    query: str


def find_video_object(video_id: str):
    prefix = f"uploads/{video_id}"

    objects = minio_client.list_objects(
        MINIO_BUCKET,
        prefix=prefix,
        recursive=True,
    )

    for obj in objects:
        if obj.object_name.startswith(prefix + "."):
            return obj.object_name

    return None


@router.post("/{video_id}/localize")
def localize_video(
    video_id: str,
    body: LocalizationRequest,
    request: Request,
):
    query = body.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    localizer = getattr(request.app.state, "clip_localizer", None)

    if localizer is None:
        raise HTTPException(
            status_code=503,
            detail="CLIP model is not initialized",
        )

    temp_path = None

    try:
        object_name = find_video_object(video_id)

        if object_name is None:
            raise HTTPException(status_code=404, detail="Video not found")

        suffix = Path(object_name).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            prefix="text2moment_",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name

        minio_client.fget_object(
            MINIO_BUCKET,
            object_name,
            temp_path,
        )

        result = localizer.localize_video(temp_path, query)

        return {
            "video_id": video_id,
            "query": query,
            **result,
        }

    except HTTPException:
        raise
    except (ValueError, S3Error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Localization failed: {exc}",
        ) from exc
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
