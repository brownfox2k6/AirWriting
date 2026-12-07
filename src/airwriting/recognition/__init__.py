"""Character trajectory rendering, geometric augmentation, and recognition models."""

from airwriting.recognition.ai_plots import (
    AIPlotsResult,
    generate_ai_plots,
    load_benchmark_report,
    select_winning_model,
)
from airwriting.recognition.base import Prediction, Recognizer
from airwriting.recognition.dollar_p import (
    DollarPRecognizer,
    greedy_cloud_match,
    normalize_cloud,
    preprocess_sample_for_recognition,
    resample_cloud,
)
from airwriting.recognition.factory import DEFAULT_MOBILENET_CHECKPOINT, create_recognizer
from airwriting.recognition.mobilenet import MobileNetV3Recognizer, build_mobilenet_v3_small
from airwriting.recognition.renderer import (
    AugmentConfig,
    RenderConfig,
    augment_sample,
    build_default_36_samples,
    render_trajectory_image,
    save_preview_grid,
)
from airwriting.recognition.starter_templates import (
    get_reference_template,
    load_recognition_templates,
    load_starter_templates,
)

__all__ = [
    "AIPlotsResult",
    "AugmentConfig",
    "DEFAULT_MOBILENET_CHECKPOINT",
    "DollarPRecognizer",
    "MobileNetV3Recognizer",
    "Prediction",
    "Recognizer",
    "RenderConfig",
    "augment_sample",
    "build_default_36_samples",
    "build_mobilenet_v3_small",
    "create_recognizer",
    "generate_ai_plots",
    "get_reference_template",
    "greedy_cloud_match",
    "load_benchmark_report",
    "load_recognition_templates",
    "load_starter_templates",
    "normalize_cloud",
    "preprocess_sample_for_recognition",
    "render_trajectory_image",
    "resample_cloud",
    "save_preview_grid",
    "select_winning_model",
]
