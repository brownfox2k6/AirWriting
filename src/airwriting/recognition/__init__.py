"""Character trajectory rendering, geometric augmentation, and recognition models."""

from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dollar_p import (
    DollarPRecognizer,
    greedy_cloud_match,
    normalize_cloud,
    resample_cloud,
)
from airwriting.recognition.renderer import (
    AugmentConfig,
    RenderConfig,
    augment_sample,
    build_default_36_samples,
    render_trajectory_image,
    save_preview_grid,
)

__all__ = [
    "AugmentConfig",
    "DollarPRecognizer",
    "Prediction",
    "Recognizer",
    "RenderConfig",
    "augment_sample",
    "build_default_36_samples",
    "greedy_cloud_match",
    "normalize_cloud",
    "render_trajectory_image",
    "resample_cloud",
    "save_preview_grid",
]
