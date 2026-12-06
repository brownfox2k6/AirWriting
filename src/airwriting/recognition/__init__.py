"""Character trajectory rendering, geometric augmentation, and recognition models."""

from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dollar_p import (
    DollarPRecognizer,
    greedy_cloud_match,
    normalize_cloud,
    resample_cloud,
)
from airwriting.recognition.mobilenet import MobileNetV3Recognizer, build_mobilenet_v3_small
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
    "MobileNetV3Recognizer",
    "Prediction",
    "Recognizer",
    "RenderConfig",
    "augment_sample",
    "build_default_36_samples",
    "build_mobilenet_v3_small",
    "greedy_cloud_match",
    "normalize_cloud",
    "render_trajectory_image",
    "resample_cloud",
    "save_preview_grid",
]
