
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Add Moment-DETR source directory to Python path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOMENT_DETR_ROOT = PROJECT_ROOT / "moment_detr"

if str(MOMENT_DETR_ROOT) not in sys.path:
    sys.path.insert(0, str(MOMENT_DETR_ROOT))

from run_on_video.data_utils import ClipFeatureExtractor


class CLIPVideoExtractor:
    """
    Extract CLIP ViT-B/32 frame features using the same
    preprocessing pipeline as Moment-DETR.
    """

    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        self.extractor = ClipFeatureExtractor(
            framerate=0.5,
            size=224,
            centercrop=True,
            model_name_or_path="ViT-B/32",
            device=device,
        )

    @torch.no_grad()
    def extract(self, video_path):
        """
        Returns:
            features: numpy.ndarray, shape (T, 512), float16
        """
        features = self.extractor.encode_video(str(video_path))

        features = F.normalize(
            features,
            dim=-1,
            eps=1e-5,
        )

        return features.cpu().numpy().astype("float16")

    @torch.no_grad()
    def extract_segment(
        self,
        video_path,
        start_time=0.0,
        end_time=None,
    ):
        features = self.extractor.encode_video(
            video_path,
            start_time=start_time,
            end_time=end_time,
            bsz=32,
        )

        features = F.normalize(
            features,
            dim=-1,
            eps=1e-5,
        )

        return features.cpu().numpy().astype("float16")
