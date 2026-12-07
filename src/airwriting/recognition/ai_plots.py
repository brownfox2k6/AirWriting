"""Headless Matplotlib visualization CLI for AI benchmark evaluation (Issue #41)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib
import numpy as np

# Enforce non-interactive Agg backend before pyplot is ever imported (headless CI safe).
if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

EXPECTED_AI_MODEL_IDS: Final[tuple[str, ...]] = ("dollar_p", "mobilenet_v3")
MODEL_DISPLAY_NAMES: Final[dict[str, str]] = {
    "dollar_p": "$P Point-Cloud",
    "mobilenet_v3": "MobileNetV3-Small",
}
_CONFUSABLE_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("0", "O"),
        ("O", "0"),
        ("1", "I"),
        ("I", "1"),
        ("5", "S"),
        ("S", "5"),
        ("2", "Z"),
        ("Z", "2"),
        ("8", "B"),
        ("B", "8"),
    }
)


@dataclass(frozen=True)
class AIPlotsResult:
    """File paths and metadata emitted by ``generate_ai_plots``."""

    winner_model: str
    confusion_png: Path
    confusion_pdf: Path
    comparison_png: Path
    comparison_pdf: Path
    dpi: int


def _pyplot() -> tuple[Any, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if plt.get_backend().lower() != "agg":
        plt.switch_backend("Agg")
    return plt, Rectangle


def _validate_unit_metric(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value!r}")
    return float(value)


def _validate_non_neg_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return float(value)


def _validate_label_list(raw: Any, name: str) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{name} must be a non-empty list of strings")
    if any(not isinstance(lbl, str) or not lbl for lbl in raw):
        raise ValueError(f"{name} must contain only non-empty strings")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{name} must not contain duplicate labels")
    return raw


def _validate_metric_block(
    block: Any,
    context: str,
    class_labels: list[str],
    *,
    require_full_true_labels: bool,
) -> None:
    if not isinstance(block, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    for metric_name in ("top1_accuracy", "top3_accuracy", "macro_f1"):
        if metric_name not in block:
            raise ValueError(f"{context} missing {metric_name!r}")
        _validate_unit_metric(block[metric_name], f"{context}.{metric_name}")

    latency = block.get("latency")
    if not isinstance(latency, Mapping):
        raise ValueError(f"{context}.latency must be a JSON object")
    _validate_non_neg_float(latency.get("mean_ms"), f"{context}.latency.mean_ms")
    _validate_non_neg_float(latency.get("p95_ms"), f"{context}.latency.p95_ms")

    confusion = block.get("confusion")
    if not isinstance(confusion, Mapping):
        raise ValueError(f"{context}.confusion must be a JSON object")
    true_labels = _validate_label_list(confusion.get("true_labels"), f"{context}.true_labels")
    pred_labels = _validate_label_list(
        confusion.get("predicted_labels"), f"{context}.predicted_labels"
    )
    if pred_labels != class_labels:
        raise ValueError(f"{context}.confusion.predicted_labels must match class_labels")
    if require_full_true_labels and true_labels != class_labels:
        raise ValueError(f"{context}.confusion.true_labels must match class_labels")
    if not require_full_true_labels and not set(true_labels).issubset(set(class_labels)):
        raise ValueError(f"{context}.confusion.true_labels contains unknown label(s)")

    counts = confusion.get("counts")
    if not isinstance(counts, list) or len(counts) != len(true_labels):
        raise ValueError(f"{context}.confusion.counts row count must equal {len(true_labels)}")
    for r_idx, row in enumerate(counts):
        if not isinstance(row, list) or len(row) != len(pred_labels):
            raise ValueError(
                f"{context}.confusion.counts[{r_idx}] width must equal {len(pred_labels)}"
            )
        for c_idx, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or cell < 0:
                raise ValueError(
                    f"{context}.confusion.counts[{r_idx}][{c_idx}] must be int >= 0, got {cell!r}"
                )


def load_benchmark_report(path: Path | str) -> dict[str, Any]:
    """Load and validate a benchmark JSON report produced by ``benchmark.py`` (#22)."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid benchmark JSON file: {source}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Benchmark JSON root must be an object")

    class_labels = _validate_label_list(raw.get("class_labels"), "class_labels")
    models = raw.get("models")
    if not isinstance(models, Mapping):
        raise ValueError("Benchmark JSON must contain a 'models' mapping")
    for model_id in EXPECTED_AI_MODEL_IDS:
        if model_id not in models:
            raise ValueError(f"Benchmark JSON missing required model {model_id!r}")
        entry = models[model_id]
        if not isinstance(entry, Mapping):
            raise ValueError(f"models[{model_id!r}] must be an object")
        _validate_metric_block(
            entry.get("full"),
            f"models.{model_id}.full",
            class_labels,
            require_full_true_labels=True,
        )
        _validate_metric_block(
            entry.get("subset"),
            f"models.{model_id}.subset",
            class_labels,
            require_full_true_labels=False,
        )

    return raw


def select_winning_model(report: Mapping[str, Any]) -> str:
    """Return the higher-performing model ID (``dollar_p`` or ``mobilenet_v3``)."""
    models = report["models"]

    def _rank_key(model_id: str) -> tuple[float, float, float, float, str]:
        full = models[model_id]["full"]
        subset = models[model_id]["subset"]
        return (
            float(full["top1_accuracy"]),
            float(full["macro_f1"]),
            float(subset["top1_accuracy"]),
            -float(full["latency"]["mean_ms"]),
            model_id,
        )

    return max(EXPECTED_AI_MODEL_IDS, key=_rank_key)


def _validate_dpi(dpi: int) -> int:
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 300:
        raise ValueError(f"dpi must be an integer >= 300 for publication quality, got {dpi!r}")
    return dpi


def _save_png_and_pdf(fig: Any, base_path: Path, dpi: int) -> tuple[Path, Path]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
    return png_path, pdf_path


def _annotate_confusion_cells_and_highlights(
    ax: Any,
    rectangle_cls: Any,
    matrix: np.ndarray,
    true_labels: Sequence[str],
    pred_labels: Sequence[str],
    vmax: int,
) -> bool:
    threshold = vmax * 0.55
    text_size = 7.5 if len(true_labels) >= 24 else 9.0
    off_diag: list[tuple[int, int, int, str, str]] = []

    for r_idx, t_lbl in enumerate(true_labels):
        for c_idx, p_lbl in enumerate(pred_labels):
            val = int(matrix[r_idx, c_idx])
            if val <= 0:
                continue
            is_diag = t_lbl == p_lbl
            ax.text(
                c_idx,
                r_idx,
                str(val),
                ha="center",
                va="center",
                fontsize=text_size,
                fontweight="bold" if is_diag else "normal",
                color="white" if val > threshold else "#0f172a",
            )
            if not is_diag:
                off_diag.append((val, r_idx, c_idx, t_lbl, p_lbl))

    top_off_diag = {
        (r_idx, c_idx) for _val, r_idx, c_idx, _t, _p in sorted(off_diag, reverse=True)[:5]
    }
    highlighted = False
    for _val, r_idx, c_idx, t_lbl, p_lbl in off_diag:
        is_classic = (t_lbl, p_lbl) in _CONFUSABLE_PAIRS
        if not (is_classic or (r_idx, c_idx) in top_off_diag):
            continue
        highlighted = True
        ax.add_patch(
            rectangle_cls(
                (c_idx - 0.48, r_idx - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor="#dc2626" if is_classic else "#d97706",
                linewidth=1.8 if is_classic else 1.3,
                linestyle="-" if is_classic else "--",
            )
        )
    return highlighted


def _build_confusion_figure(report: Mapping[str, Any], winner_model: str) -> Any:
    plt, rectangle_cls = _pyplot()
    full = report["models"][winner_model]["full"]
    confusion = full["confusion"]
    true_labels: list[str] = list(confusion["true_labels"])
    pred_labels: list[str] = list(confusion["predicted_labels"])
    matrix = np.asarray(confusion["counts"], dtype=np.int64)

    fig, ax = plt.subplots(figsize=(14.5, 12.8))
    vmax = max(1, int(np.max(matrix)))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    cbar = fig.colorbar(image, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Số lượng mẫu (Counts)", fontsize=11)

    ax.set_xticks(range(len(pred_labels)))
    ax.set_xticklabels(pred_labels, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(true_labels)))
    ax.set_yticklabels(true_labels, fontsize=9, fontweight="bold")
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Nhãn thực tế (True Label)", fontsize=12, fontweight="bold", labelpad=10)

    top1_pct = float(full["top1_accuracy"]) * 100.0
    f1_pct = float(full["macro_f1"]) * 100.0
    display_name = MODEL_DISPLAY_NAMES.get(winner_model, winner_model)
    ax.set_title(
        f"Ma trận nhầm lẫn 36×36 — {display_name} "
        f"(Top-1: {top1_pct:.1f}%, Macro-F1: {f1_pct:.1f}%)",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )

    highlighted = _annotate_confusion_cells_and_highlights(
        ax, rectangle_cls, matrix, true_labels, pred_labels, vmax
    )
    ax.set_xticks(np.arange(-0.5, len(pred_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(true_labels), 1), minor=True)
    ax.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.subplots_adjust(bottom=0.12)
    if highlighted:
        fig.text(
            0.5,
            0.02,
            "Khung đỏ nét liền: cặp ký tự dễ nhầm phổ biến (0/O, 1/I, 5/S, 2/Z, 8/B) · "
            "Khung cam nét đứt: lỗi sai cao nhất khác",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#334155",
        )
    return fig


def plot_confusion_matrix_36(
    report: Mapping[str, Any],
    output_dir: Path | str,
    *,
    winner_model: str,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render 36x36 confusion matrix (.png >=300 DPI + .pdf) highlighting confusable pairs."""
    validated_dpi = _validate_dpi(dpi)
    if winner_model not in EXPECTED_AI_MODEL_IDS:
        raise ValueError(
            f"winner_model must be one of {EXPECTED_AI_MODEL_IDS}, got {winner_model!r}"
        )

    plt, _ = _pyplot()
    fig = _build_confusion_figure(report, winner_model)
    try:
        dest = Path(output_dir) / "fig4_ai_confusion_matrix_36"
        return _save_png_and_pdf(fig, dest, validated_dpi)
    finally:
        plt.close(fig)


def _draw_grouped_comparison_bars(
    ax: Any,
    x_labels: Sequence[str],
    dp_vals: Sequence[float],
    mn_vals: Sequence[float],
    value_fmt: str,
    y_label: str,
    title: str,
) -> None:
    x_pos = np.arange(len(x_labels))
    width = 0.36
    bars_dp = ax.bar(
        x_pos - width / 2.0,
        dp_vals,
        width,
        label=MODEL_DISPLAY_NAMES["dollar_p"],
        color="#0284c7",
        edgecolor="#0f172a",
        linewidth=0.8,
        hatch="//",
    )
    bars_mn = ax.bar(
        x_pos + width / 2.0,
        mn_vals,
        width,
        label=MODEL_DISPLAY_NAMES["mobilenet_v3"],
        color="#ea580c",
        edgecolor="#0f172a",
        linewidth=0.8,
    )
    for bars in (bars_dp, bars_mn):
        for bar in bars:
            height = float(bar.get_height())
            ax.annotate(
                value_fmt.format(height),
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=30)
    ax.grid(axis="y", linestyle="--", alpha=0.45)


def _extract_accuracy_scores(model_entry: Mapping[str, Any]) -> list[float]:
    return [
        float(model_entry[scope][metric]) * 100.0
        for scope in ("full", "subset")
        for metric in ("top1_accuracy", "top3_accuracy", "macro_f1")
    ]


def _build_comparison_figure(report: Mapping[str, Any]) -> Any:
    plt, _ = _pyplot()
    dp = report["models"]["dollar_p"]
    mn = report["models"]["mobilenet_v3"]

    metric_labels = (
        "Top-1\n(36 lớp)",
        "Top-3\n(36 lớp)",
        "Macro-F1\n(36 lớp)",
        "Top-1\n(16 lớp)",
        "Top-3\n(16 lớp)",
        "Macro-F1\n(16 lớp)",
    )
    dp_scores = _extract_accuracy_scores(dp)
    mn_scores = _extract_accuracy_scores(mn)

    dp_lat = [float(dp["full"]["latency"]["mean_ms"]), float(dp["full"]["latency"]["p95_ms"])]
    mn_lat = [float(mn["full"]["latency"]["mean_ms"]), float(mn["full"]["latency"]["p95_ms"])]

    fig, (ax_acc, ax_lat) = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.6),
        gridspec_kw={"width_ratios": [2.1, 1.0]},
    )

    _draw_grouped_comparison_bars(
        ax_acc,
        metric_labels,
        dp_scores,
        mn_scores,
        "{:.1f}%",
        "Điểm đánh giá (%)",
        "So sánh độ chính xác & Macro-F1 (36 lớp vs 16 lớp thực nghiệm)",
    )
    ax_acc.set_ylim(0.0, 114.0)
    ax_acc.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )

    _draw_grouped_comparison_bars(
        ax_lat,
        ("Mean CPU\n(36 lớp)", "P95 CPU\n(36 lớp)"),
        dp_lat,
        mn_lat,
        "{:.1f} ms",
        "Độ trễ suy luận CPU (ms/ký tự)",
        "So sánh tốc độ suy luận CPU",
    )
    ax_lat.axhline(
        20.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label="Ngưỡng mục tiêu (20 ms)",
    )
    max_lat = max([20.0, *dp_lat, *mn_lat])
    ax_lat.set_ylim(0.0, max_lat * 1.25)
    ax_lat.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        fontsize=8.5,
    )

    fig.suptitle(
        "Đối chiếu mô hình nhận diện: $P Point-Cloud vs MobileNetV3-Small",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return fig


def plot_benchmark_comparison(
    report: Mapping[str, Any],
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render side-by-side accuracy/F1 and CPU latency comparison chart (.png + .pdf)."""
    validated_dpi = _validate_dpi(dpi)
    plt, _ = _pyplot()
    fig = _build_comparison_figure(report)
    try:
        dest = Path(output_dir) / "fig5_ai_benchmark_comparison"
        return _save_png_and_pdf(fig, dest, validated_dpi)
    finally:
        plt.close(fig)


def generate_ai_plots(
    benchmark_json_path: Path | str,
    output_dir: Path | str,
    *,
    dpi: int = 300,
    winner_model: str | None = None,
) -> AIPlotsResult:
    """Generate both ``fig4_ai_confusion_matrix_36`` and ``fig5_ai_benchmark_comparison``."""
    validated_dpi = _validate_dpi(dpi)
    report = load_benchmark_report(benchmark_json_path)
    chosen_winner = select_winning_model(report) if winner_model is None else winner_model
    if chosen_winner not in EXPECTED_AI_MODEL_IDS:
        raise ValueError(
            f"winner_model must be one of {EXPECTED_AI_MODEL_IDS}, got {chosen_winner!r}"
        )

    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cm_png, cm_pdf = plot_confusion_matrix_36(
        report,
        dest_dir,
        winner_model=chosen_winner,
        dpi=validated_dpi,
    )
    cmp_png, cmp_pdf = plot_benchmark_comparison(report, dest_dir, dpi=validated_dpi)
    return AIPlotsResult(
        winner_model=chosen_winner,
        confusion_png=cm_png,
        confusion_pdf=cm_pdf,
        comparison_png=cmp_png,
        comparison_pdf=cmp_pdf,
        dpi=validated_dpi,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render 300+ DPI AI evaluation figures (fig4 & fig5) from benchmark JSON.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to JSON benchmark report emitted by airwriting.recognition.benchmark.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for PNG and PDF figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output raster DPI (must be >= 300, default: 300).",
    )
    parser.add_argument(
        "--winner-model",
        choices=EXPECTED_AI_MODEL_IDS,
        default=None,
        help="Optional override for the confusion matrix model ID (auto-selected by default).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: ``python -m airwriting.recognition.ai_plots``."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        result = generate_ai_plots(
            args.input,
            args.output_dir,
            dpi=args.dpi,
            winner_model=args.winner_model,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"AI plot error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Saved AI plots (winner={result.winner_model}, dpi={result.dpi}): "
        f"{result.confusion_png.name}, {result.confusion_pdf.name}, "
        f"{result.comparison_png.name}, {result.comparison_pdf.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
