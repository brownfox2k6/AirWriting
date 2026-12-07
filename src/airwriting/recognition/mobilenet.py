"""MobileNetV3-Small architecture and CPU trajectory recognizer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from airwriting.core.trajectory import CharacterSample
from airwriting.recognition.base import Prediction
from airwriting.recognition.renderer import RenderConfig, render_trajectory_image


def _validate_class_labels(class_labels: Sequence[str]) -> tuple[str, ...]:
    labels = tuple(class_labels)
    if not labels:
        raise ValueError("class_labels must contain at least one label")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("class_labels must contain non-empty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("class_labels must be unique")
    return labels


def build_mobilenet_v3_small(
    class_labels: Sequence[str], *, pretrained_backbone: bool = True
) -> nn.Module:
    """Build MobileNetV3-Small with an output unit for each ordered label."""
    labels = _validate_class_labels(class_labels)
    if not isinstance(pretrained_backbone, bool):
        raise ValueError("pretrained_backbone must be a bool")
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
    model = mobilenet_v3_small(weights=weights)
    final_layer = model.classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise RuntimeError("Unexpected torchvision MobileNetV3-Small classifier layout")
    model.classifier[-1] = nn.Linear(final_layer.in_features, len(labels))
    return model


def _image_tensor(sample: CharacterSample, render_config: RenderConfig) -> Tensor:
    """Render one sample and return normalized CHW float input for MobileNet."""
    image = render_trajectory_image(sample, render_config)
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
    mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return (tensor - mean) / std


class MobileNetV3Recognizer:
    """Load a trained checkpoint and predict labels from a CharacterSample on CPU."""

    def __init__(self, checkpoint_path: Path | str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid MobileNet checkpoint")
        labels = _validate_class_labels(checkpoint.get("class_labels", ()))
        raw_render_config = checkpoint.get("render_config")
        if not isinstance(raw_render_config, dict):
            raise ValueError("Checkpoint render_config must be a mapping")
        self.class_labels = labels
        self.render_config = RenderConfig(**raw_render_config)
        self.model = build_mobilenet_v3_small(labels, pretrained_backbone=False)
        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint model_state_dict must be a mapping")
        self.model.load_state_dict(state_dict)
        self.model.to(torch.device("cpu"))
        self.model.eval()

    @torch.inference_mode()
    def predict_top_k(self, sample: CharacterSample, k: int = 3) -> list[Prediction]:
        """Return up to ``k`` distinct labels ranked by CPU softmax confidence."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        inputs = _image_tensor(sample, self.render_config).unsqueeze(0)
        # Single-sample MobileNetV3 on Apple Silicon CPUs hits multi-thread barrier overhead;
        # scoping 1 thread during forward cuts latency from ~25 ms to ~6 ms without side effects.
        previous_threads = torch.get_num_threads()
        if previous_threads != 1:
            torch.set_num_threads(1)
        try:
            logits = self.model(inputs)[0]
        finally:
            if previous_threads != 1:
                torch.set_num_threads(previous_threads)
        probabilities = torch.softmax(logits, dim=0)
        count = min(k, len(self.class_labels))
        scores, indices = torch.topk(probabilities, count)
        return [
            Prediction(label=self.class_labels[int(index)], confidence=float(score) * 100.0)
            for score, index in zip(scores, indices, strict=True)
        ]
