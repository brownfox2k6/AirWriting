"""Character trajectory rendering, geometric augmentation, and recognition models."""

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
    "RenderConfig",
    "augment_sample",
    "build_default_36_samples",
    "render_trajectory_image",
    "save_preview_grid",
]
