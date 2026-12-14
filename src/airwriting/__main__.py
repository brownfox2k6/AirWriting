"""CLI entry point for launching the AirWriting PyQt6 application."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from PyQt6.QtWidgets import QApplication

from airwriting.config import load_config
from airwriting.core.camera import DEFAULT_TARGET_FPS
from airwriting.core.tracking import MediaPipeHandDetector
from airwriting.ui.main_window import MainWindow
from airwriting.ui.theme import build_app_stylesheet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airwriting",
        description=(
            "AirWriting PyQt6 application with mirrored webcam, Active ROI, and handedness."
        ),
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera device index (default: 0)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a custom JSON configuration file",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_TARGET_FPS,
        help=f"Target webcam capture FPS (default: {int(DEFAULT_TARGET_FPS)})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(path=args.config)

    app = QApplication(sys.argv if argv is None else ["airwriting", *argv])
    app.setStyleSheet(build_app_stylesheet())
    window = MainWindow(
        config,
        hand_detector_factory=lambda: MediaPipeHandDetector(mirrored=True),
        camera_index=args.camera_index,
        target_fps=args.fps,
        auto_start=True,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
