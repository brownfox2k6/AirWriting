"""Factory for creating hot-swappable character Recognizer instances from AppConfig."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from airwriting.config import AppConfig
from airwriting.core.trajectory import CharacterSample
from airwriting.recognition.base import Recognizer
from airwriting.recognition.dollar_p import DollarPRecognizer
from airwriting.recognition.starter_templates import load_recognition_templates

DEFAULT_MOBILENET_CHECKPOINT = (
    Path(__file__).resolve().parents[3] / "models" / "mobilenet_v3_small.pt"
)


def create_recognizer(
    config: AppConfig,
    *,
    checkpoint_path: Path | str | None = None,
    templates: Sequence[CharacterSample] | None = None,
) -> Recognizer:
    """Instantiate the configured Recognizer (``dollar_p`` or ``mobilenet_v3``)."""
    model_name = config.recognition.active_model
    if model_name == "dollar_p":
        resolved_templates = (
            load_recognition_templates(config) if templates is None else list(templates)
        )
        return DollarPRecognizer(
            resolved_templates,
            aspect_weight=0.35,
            calibrated_confidence=True,
            filter_micro_strokes=True,
        )

    if model_name == "mobilenet_v3":
        resolved_path = (
            Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_MOBILENET_CHECKPOINT
        )
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"MobileNetV3 checkpoint not found at {resolved_path}. "
                "Train a model or pass checkpoint_path explicitly."
            )
        from airwriting.recognition.mobilenet import MobileNetV3Recognizer

        return MobileNetV3Recognizer(resolved_path)

    raise ValueError(f"Unsupported recognition model: {model_name!r}")
