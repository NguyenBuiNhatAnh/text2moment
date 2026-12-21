
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, Integer, DateTime
from sqlalchemy import ForeignKey

from app.backend.database import Base
from sqlalchemy import (
    Column, String, Float, Integer, DateTime,
    ForeignKey, UniqueConstraint,
)


class Video(Base):
    __tablename__ = "videos"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False)
    object_name = Column(String(512), unique=True, nullable=False)
    content_type = Column(String(100), nullable=True)
    file_size = Column(Integer, nullable=False)

    duration = Column(Float, nullable=True)
    fps = Column(Float, nullable=True)
    num_frames = Column(Integer, nullable=True)

    status = Column(String(30), default="uploaded", nullable=False)
    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class VideoSegment(Base):
    __tablename__ = "video_segments"

    __table_args__ = (
        UniqueConstraint(
            "video_id",
            "segment_index",
            name="uq_video_segment_index",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)

    video_id = Column(
        String(36),
        ForeignKey("videos.id"),
        nullable=False,
        index=True,
    )

    segment_index = Column(Integer, nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    duration = Column(Float, nullable=False)

    feature_object_name = Column(String(512), nullable=False)
    num_frames = Column(Integer, nullable=False)