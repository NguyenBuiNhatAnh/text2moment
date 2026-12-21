
import io
import math
from pathlib import Path

import ffmpeg
import numpy as np
import torch

from app.backend.services.clip_extractor import CLIPVideoExtractor


class VideoProcessor:
    """
    Split a video into segments of at most 150 seconds,
    extract CLIP features, and optionally upload each feature.
    """

    def __init__(
        self,
        extractor=None,
        segment_duration=150.0,
    ):
        self.segment_duration = float(segment_duration)
        self.extractor = extractor or CLIPVideoExtractor()

    @staticmethod
    def get_video_duration(video_path):
        """Read video duration using FFprobe."""
        probe = ffmpeg.probe(str(video_path))

        video_stream = next(
            (
                stream for stream in probe["streams"]
                if stream["codec_type"] == "video"
            ),
            None,
        )

        if video_stream is None:
            raise ValueError("No video stream found")

        duration = video_stream.get("duration")

        if duration is None:
            duration = probe["format"].get("duration")

        if duration is None:
            raise ValueError("Cannot determine video duration")

        duration = float(duration)

        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid video duration")

        return duration

    def build_segments(self, duration):
        segments = []
        start = 0.0
        index = 0

        # Phần dư nhỏ hơn ngưỡng này sẽ được gộp vào segment trước
        min_segment_duration = 2.0

        while start < duration:
            remaining = duration - start

            # Không tạo segment mới nếu phần dư quá ngắn
            if remaining < min_segment_duration and segments:
                segments[-1]["end_time"] = duration
                segments[-1]["duration"] = (
                    duration - segments[-1]["start_time"]
                )
                break

            end = min(start + self.segment_duration, duration)

            segments.append({
                "segment_index": index,
                "start_time": start,
                "end_time": end,
                "duration": end - start,
            })

            start = end
            index += 1

        return segments

    @staticmethod
    def serialize_features(features):
        """Serialize features into an NPZ byte stream."""
        buffer = io.BytesIO()

        np.savez_compressed(
            buffer,
            features=features,
        )

        buffer.seek(0)
        return buffer

    @torch.no_grad()
    def process_video(
        self,
        video_path,
        video_id,
        upload_feature=None,
    ):
        """
        Args:
            video_path: Local path to the original video.
            video_id: ID used to organize feature objects.
            upload_feature: Optional callback:
                upload_feature(object_name, file_buffer, length)

        Returns:
            List of segment metadata.
        """
        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        duration = self.get_video_duration(video_path)
        segments = self.build_segments(duration)

        results = []

        for segment in segments:
            start = segment["start_time"]
            end = segment["end_time"]

            print(
                f"Processing segment {segment['segment_index']}: "
                f"{start:.2f}s - {end:.2f}s"
            )

            features = self.extractor.extract_segment(
                str(video_path),
                start_time=start,
                end_time=end,
            )

            if isinstance(features, torch.Tensor):
                features = features.detach().cpu().numpy()

            features = np.asarray(
                features,
                dtype=np.float16,
            )

            if features.ndim != 2 or features.shape[1] != 512:
                raise ValueError(
                    f"Unexpected feature shape: {features.shape}"
                )

            if not 0 < features.shape[0] <= 75:
                raise ValueError(
                    f"Invalid frame count: {features.shape[0]}"
                )

            object_name = (
                f"{video_id}/"
                f"segment_{segment['segment_index']:04d}.npz"
            )

            feature_buffer = self.serialize_features(features)

            if upload_feature is not None:
                upload_feature(
                    object_name,
                    feature_buffer,
                    feature_buffer.getbuffer().nbytes,
                )

            results.append({
                **segment,
                "object_name": object_name,
                "num_frames": int(features.shape[0]),
                "feature_shape": list(features.shape),
                "feature_dtype": str(features.dtype),
            })

            print(
                f"  Feature shape: {features.shape}, "
                f"dtype: {features.dtype}"
            )

        return {
            "video_id": str(video_id),
            "duration": duration,
            "num_segments": len(results),
            "segments": results,
        }
