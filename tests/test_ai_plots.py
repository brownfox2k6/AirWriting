"""Tests for AI benchmark evaluation plots (Confusion Matrix 36x36 and $P vs MobileNetV3)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from airwriting.config import load_config
from airwriting.recognition.ai_plots import (
    _build_comparison_figure,
    _build_confusion_figure,
    generate_ai_plots,
    load_benchmark_report,
    main,
    select_winning_model,
)


def _build_synthetic_benchmark_dict(
    *,
    dollar_p_top1: float = 0.892,
    mobilenet_top1: float = 0.958,
    dollar_p_f1: float = 0.885,
    mobilenet_f1: float = 0.954,
) -> dict[str, Any]:
    cfg = load_config()
    labels = list(cfg.characters.all_labels)
    eval_chars = list(cfg.experiment.evaluation_characters)
    idx = {lbl: i for i, lbl in enumerate(labels)}

    def _matrix_with_confusions(
        diag_val: int, pair_errors: dict[tuple[str, str], int]
    ) -> list[list[int]]:
        mat = [[0 for _ in labels] for _ in labels]
        for i in range(len(labels)):
            mat[i][i] = diag_val
        for (true_l, pred_l), err_cnt in pair_errors.items():
            ti, pi = idx[true_l], idx[pred_l]
            mat[ti][ti] = max(0, mat[ti][ti] - err_cnt)
            mat[ti][pi] += err_cnt
        return mat

    dp_matrix = _matrix_with_confusions(12, {("0", "O"): 3, ("1", "I"): 2, ("O", "0"): 2})
    mn_matrix = _matrix_with_confusions(12, {("0", "O"): 2, ("1", "I"): 1})

    def _report_block(
        true_lbls: list[str],
        top1: float,
        top3: float,
        f1: float,
        mean_ms: float,
        p95_ms: float,
        counts: list[list[int]],
    ) -> dict[str, Any]:
        return {
            "sample_count": len(true_lbls) * 12,
            "top1_accuracy": top1,
            "top3_accuracy": top3,
            "macro_precision": f1 + 0.004,
            "macro_recall": f1 - 0.002,
            "macro_f1": f1,
            "class_metrics": [],
            "missing_support_labels": [],
            "confusion": {
                "true_labels": true_lbls,
                "predicted_labels": labels,
                "counts": counts,
            },
            "confusion_pairs": [],
            "latency": {
                "mean_ms": mean_ms,
                "p95_ms": p95_ms,
                "measured_samples": len(true_lbls) * 12,
                "warmup_runs": 1,
                "warmup_source": "train/W01/0_01.json",
            },
        }

    subset_rows_dp = [dp_matrix[idx[lbl]] for lbl in eval_chars]
    subset_rows_mn = [mn_matrix[idx[lbl]] for lbl in eval_chars]

    return {
        "schema_version": 1,
        "manifest": {
            "file_name": "split_manifest.json",
            "sha256": "abc123",
            "schema_version": 2,
            "seed": 42,
            "train_samples": 1200,
            "val_samples": 300,
            "test_samples": len(labels) * 12,
        },
        "model_ids": ["dollar_p", "mobilenet_v3"],
        "class_labels": labels,
        "evaluation_characters": eval_chars,
        "evaluation_config": {"top_k": 3},
        "dollar_p_template_source": "train",
        "dollar_p_template_count": 720,
        "models": {
            "dollar_p": {
                "model_id": "dollar_p",
                "checkpoint": None,
                "full": _report_block(
                    labels, dollar_p_top1, 0.968, dollar_p_f1, 4.2, 6.8, dp_matrix
                ),
                "subset": _report_block(
                    eval_chars,
                    min(1.0, dollar_p_top1 + 0.018),
                    0.980,
                    min(1.0, dollar_p_f1 + 0.015),
                    4.1,
                    6.5,
                    subset_rows_dp,
                ),
            },
            "mobilenet_v3": {
                "model_id": "mobilenet_v3",
                "checkpoint": {
                    "path": "checkpoints/mobilenet.pt",
                    "sha256": "def456",
                    "size_bytes": 10,
                },
                "full": _report_block(
                    labels, mobilenet_top1, 0.994, mobilenet_f1, 9.4, 14.2, mn_matrix
                ),
                "subset": _report_block(
                    eval_chars,
                    min(1.0, mobilenet_top1 + 0.010),
                    0.996,
                    min(1.0, mobilenet_f1 + 0.010),
                    9.1,
                    13.8,
                    subset_rows_mn,
                ),
            },
        },
    }


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_benchmark_report_validation_and_winner_selection(tmp_path: Path) -> None:
    valid_path = _write_json(tmp_path / "bench.json", _build_synthetic_benchmark_dict())
    report = load_benchmark_report(valid_path)
    assert select_winning_model(report) == "mobilenet_v3"

    # Tie on top1_accuracy breaks by macro_f1, then subset.top1, then lower latency
    tie_report = _build_synthetic_benchmark_dict(
        dollar_p_top1=0.95, mobilenet_top1=0.95, dollar_p_f1=0.945, mobilenet_f1=0.940
    )
    assert select_winning_model(tie_report) == "dollar_p"

    # Missing model fails validation
    missing_model = _build_synthetic_benchmark_dict()
    del missing_model["models"]["mobilenet_v3"]
    bad1 = _write_json(tmp_path / "bad1.json", missing_model)
    with pytest.raises(ValueError):
        load_benchmark_report(bad1)

    # Non-rectangular / mismatched confusion matrix fails validation
    bad_matrix = _build_synthetic_benchmark_dict()
    bad_matrix["models"]["mobilenet_v3"]["full"]["confusion"]["counts"].pop()
    bad2 = _write_json(tmp_path / "bad2.json", bad_matrix)
    with pytest.raises(ValueError):
        load_benchmark_report(bad2)

    # Negative confusion count or out-of-range metric fails validation
    neg_count = _build_synthetic_benchmark_dict()
    neg_count["models"]["dollar_p"]["full"]["confusion"]["counts"][0][0] = -1
    bad3 = _write_json(tmp_path / "bad3.json", neg_count)
    with pytest.raises(ValueError):
        load_benchmark_report(bad3)

    bad_acc = _build_synthetic_benchmark_dict(mobilenet_top1=1.2)
    bad4 = _write_json(tmp_path / "bad4.json", bad_acc)
    with pytest.raises(ValueError):
        load_benchmark_report(bad4)

    # Empty true_labels, duplicate class_labels, mismatched label order, and bool count/metric
    empty_true = _build_synthetic_benchmark_dict()
    empty_true["models"]["dollar_p"]["full"]["confusion"]["true_labels"] = []
    empty_true["models"]["dollar_p"]["full"]["confusion"]["counts"] = []
    with pytest.raises(ValueError):
        load_benchmark_report(_write_json(tmp_path / "empty_true.json", empty_true))

    dup_class = _build_synthetic_benchmark_dict()
    dup_class["class_labels"][1] = dup_class["class_labels"][0]
    with pytest.raises(ValueError):
        load_benchmark_report(_write_json(tmp_path / "dup_class.json", dup_class))

    bool_count = _build_synthetic_benchmark_dict()
    bool_count["models"]["dollar_p"]["full"]["confusion"]["counts"][0][0] = True
    with pytest.raises(ValueError):
        load_benchmark_report(_write_json(tmp_path / "bool_count.json", bool_count))

    bool_acc = _build_synthetic_benchmark_dict()
    bool_acc["models"]["dollar_p"]["full"]["top1_accuracy"] = False
    with pytest.raises(ValueError):
        load_benchmark_report(_write_json(tmp_path / "bool_acc.json", bool_acc))

    # Reject DPI < 300, bool DPI, or unknown winner_model
    with pytest.raises(ValueError):
        generate_ai_plots(valid_path, tmp_path / "out", dpi=150)
    with pytest.raises(ValueError):
        generate_ai_plots(valid_path, tmp_path / "out", dpi=cast(Any, True))
    with pytest.raises(ValueError):
        generate_ai_plots(valid_path, tmp_path / "out", winner_model="resnet18")


def _read_png_dimensions_and_dpi(png_path: Path) -> tuple[int, int, float | None]:
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    width = 0
    height = 0
    dpi_x: float | None = None
    while offset < len(raw):
        length = struct.unpack(">I", raw[offset : offset + 4])[0]
        chunk_type = raw[offset + 4 : offset + 8]
        data = raw[offset + 8 : offset + 8 + length]
        if chunk_type == b"IHDR":
            width, height = struct.unpack(">II", data[:8])
        elif chunk_type == b"pHYs" and len(data) == 9 and data[8] == 1:
            px_per_meter_x = struct.unpack(">I", data[0:4])[0]
            dpi_x = px_per_meter_x * 0.0254
        offset += 12 + length
    return width, height, dpi_x


def test_generate_ai_plots_emits_300dpi_png_and_pdf_files(tmp_path: Path) -> None:
    bench_path = _write_json(tmp_path / "benchmark.json", _build_synthetic_benchmark_dict())
    out_dir = tmp_path / "figures"
    result = generate_ai_plots(bench_path, out_dir, dpi=300)

    assert result.winner_model == "mobilenet_v3"
    assert result.dpi == 300
    assert result.confusion_png.name == "fig4_ai_confusion_matrix_36.png"
    assert result.confusion_pdf.name == "fig4_ai_confusion_matrix_36.pdf"
    assert result.comparison_png.name == "fig5_ai_benchmark_comparison.png"
    assert result.comparison_pdf.name == "fig5_ai_benchmark_comparison.pdf"

    for pdf_path in (result.confusion_pdf, result.comparison_pdf):
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0
        assert pdf_path.read_bytes().startswith(b"%PDF-")

    for png_path in (result.confusion_png, result.comparison_png):
        assert png_path.exists()
        assert png_path.stat().st_size > 0
        w, h, dpi_x = _read_png_dimensions_and_dpi(png_path)
        assert dpi_x is not None and dpi_x >= 299.5
        assert w >= 3000 and h >= 1500

    # Perfect 0-error confusion matrix renders without error
    perfect = _build_synthetic_benchmark_dict(mobilenet_top1=1.0, mobilenet_f1=1.0)
    labels = perfect["class_labels"]
    perfect_mat = [[10 if i == j else 0 for j in range(len(labels))] for i in range(len(labels))]
    perfect["models"]["mobilenet_v3"]["full"]["confusion"]["counts"] = perfect_mat
    perfect_path = _write_json(tmp_path / "perfect.json", perfect)
    perfect_res = generate_ai_plots(perfect_path, tmp_path / "perfect_figs")
    assert perfect_res.confusion_png.exists() and perfect_res.confusion_png.stat().st_size > 0


def test_matplotlib_agg_backend_and_non_overlapping_figure_layout() -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    assert matplotlib.get_backend().lower() == "agg"
    report = _build_synthetic_benchmark_dict()

    fig4 = _build_confusion_figure(report, "mobilenet_v3")
    try:
        fig4.canvas.draw()
        renderer = fig4.canvas.get_renderer()
        ax = fig4.axes[0]
        assert len(ax.get_xticklabels()) == 36
        assert len(ax.get_yticklabels()) == 36
        assert len(ax.patches) >= 2  # highlights (0, O) and (1, I) confusable cells
        assert len(ax.texts) >= 38  # non-zero cell counts rendered

        xlabel_box = ax.xaxis.label.get_window_extent(renderer=renderer)
        for footnote in fig4.texts:
            fn_box = footnote.get_window_extent(renderer=renderer)
            assert not fn_box.overlaps(xlabel_box), "Footnote must not overlap X-axis label"
    finally:
        plt.close(fig4)

    fig5 = _build_comparison_figure(report)
    try:
        fig5.canvas.draw()
        renderer = fig5.canvas.get_renderer()
        ax_acc, ax_lat = fig5.axes[0], fig5.axes[1]

        # Accuracy panel legend must stay strictly above all bar patches
        acc_legend = ax_acc.get_legend()
        assert acc_legend is not None
        acc_leg_box = acc_legend.get_window_extent(renderer=renderer)
        for bar_patch in ax_acc.patches:
            assert not acc_leg_box.overlaps(bar_patch.get_window_extent(renderer=renderer))

        # DollarP bars have B&W-friendly hatch pattern while MobileNetV3 bars do not
        hatches = [p.get_hatch() for p in ax_acc.patches]
        assert any(h == "//" for h in hatches) and any(h is None for h in hatches)

        lat_legend = ax_lat.get_legend()
        assert lat_legend is not None
        lat_leg_box = lat_legend.get_window_extent(renderer=renderer)
        for bar_patch in ax_lat.patches:
            assert not lat_leg_box.overlaps(bar_patch.get_window_extent(renderer=renderer))
    finally:
        plt.close(fig5)


def test_cli_generates_plots_headless_and_handles_overrides_and_errors(tmp_path: Path) -> None:
    bench_path = _write_json(tmp_path / "bench.json", _build_synthetic_benchmark_dict())
    out_dir = tmp_path / "cli_figs"

    env = dict(os.environ)
    env["DISPLAY"] = ""
    env["QT_QPA_PLATFORM"] = "offscreen"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "airwriting.recognition.ai_plots",
            "--input",
            str(bench_path),
            "--output-dir",
            str(out_dir),
            "--dpi",
            "300",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    for filename in (
        "fig4_ai_confusion_matrix_36.png",
        "fig4_ai_confusion_matrix_36.pdf",
        "fig5_ai_benchmark_comparison.png",
        "fig5_ai_benchmark_comparison.pdf",
    ):
        target = out_dir / filename
        assert target.exists() and target.stat().st_size > 0

    override_dir = tmp_path / "cli_dp"
    assert (
        main(
            [
                "--input",
                str(bench_path),
                "--output-dir",
                str(override_dir),
                "--winner-model",
                "dollar_p",
            ]
        )
        == 0
    )
    assert (override_dir / "fig4_ai_confusion_matrix_36.png").exists()

    # Invalid DPI or missing file returns exit code 2 cleanly
    assert (
        main(["--input", str(bench_path), "--output-dir", str(override_dir), "--dpi", "150"]) == 2
    )
    assert main(["--input", str(tmp_path / "missing.json"), "--output-dir", str(override_dir)]) == 2
