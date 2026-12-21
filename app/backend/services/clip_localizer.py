from pathlib import Path

import clip
import cv2
import numpy as np
import torch
from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.zeroshot import localize


class ClipLocalizer:
    """
    Zero-shot moment localization using OpenAI CLIP ViT-B/32.

    One frame is sampled every 2 seconds. Each frame represents
    a 2-second video interval, matching src.zeroshot.localize().
    """

    SAMPLE_INTERVAL = 2.0
    BATCH_SIZE = 32

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model, self.preprocess = clip.load(
            "ViT-B/32",
            device=self.device,
        )
        self.model.eval()

        print(f"CLIP ViT-B/32 loaded on {self.device}")

    def _extract_frames(self, video_path: str):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Cannot open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if not fps or fps <= 0 or not frame_count or frame_count <= 0:
            cap.release()
            raise ValueError("Cannot read video duration or FPS")

        duration = frame_count / fps
        timestamps = np.arange(
            0,
            duration,
            self.SAMPLE_INTERVAL,
            dtype=np.float32,
        )

        frames = []

        for timestamp in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            frames.append(self.preprocess(image))

        cap.release()

        if not frames:
            raise ValueError("No frames could be extracted from video")

        return frames, duration

    @torch.inference_mode()
    def _encode_frames(self, frames):
        features = []

        for start in range(0, len(frames), self.BATCH_SIZE):
            batch = torch.stack(
                frames[start:start + self.BATCH_SIZE]
            ).to(self.device)

            encoded = self.model.encode_image(batch)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            features.append(encoded)

        return torch.cat(features, dim=0)

    @torch.inference_mode()
    def _encode_text(self, query: str):
        tokens = clip.tokenize([query], truncate=True).to(self.device)
        features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features

    def localize_video(self, video_path: str, query: str):
        frames, duration = self._extract_frames(video_path)

        video_features = self._encode_frames(frames)
        text_features = self._encode_text(query)

        # Cosine similarity because both feature vectors are L2-normalized.
        similarities = (
            video_features @ text_features.T
        ).squeeze(-1)

        similarities = similarities.cpu().numpy().astype(np.float32)

        # Use the same localization algorithm and parameters as the research code.
        segments = localize(
            similarities,
            duration,
            w=3,
            lam=0.25,
            fb=2,
        )

        return {
            "duration": round(float(duration), 3),
            "sample_interval": self.SAMPLE_INTERVAL,
            "num_frames": len(frames),
            "device": self.device,
            "segments": [
                {
                    "start": round(float(start), 3),
                    "end": round(float(end), 3),
                    "score": round(float(score), 6),
                }
                for start, end, score in segments
            ],
            "similarities": [
                round(float(score), 6)
                for score in similarities
            ],
        }
