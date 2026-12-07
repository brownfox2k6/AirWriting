"""Headless Matplotlib visualization CLI for HCI statistical reports (Issue #29: RQ1–RQ3)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib
import numpy as np

from airwriting.experiment.aggregate import (
    EXPECTED_MECHANISMS,
    PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS,
    PARTICIPANT_MECHANISM_COLUMNS,
)

# Enforce non-interactive Agg backend even if a transitive package import loaded pyplot earlier.
matplotlib.use("Agg", force=True)

EXPECTED_STATS_SCHEMA_VERSION: Final[int] = 1
MECHANISM_LABELS: Final[dict[str, str]] = {
    "M1": "M1\n(Dwell)",
    "M2": "M2\n(Cử chỉ)",
    "M3": "M3\n(Space)",
}
MECHANISM_LEGEND_LABELS: Final[dict[str, str]] = {
    "M1": "M1 — Dwell-Velocity (Dừng tại chỗ)",
    "M2": "M2 — Cử chỉ 1/2 ngón (Gesture)",
    "M3": "M3 — Phím Space (Hybrid Baseline)",
}
# Colorblind-safe & grayscale-distinguishable palette + hatches.
MECHANISM_COLORS: Final[dict[str, str]] = {
    "M1": "#0284c7",  # deep sky blue
    "M2": "#0f766e",  # teal green
    "M3": "#ea580c",  # warm orange
}
MECHANISM_HATCHES: Final[dict[str, str | None]] = {
    "M1": "///",
    "M2": "...",
    "M3": None,
}
# Distinct session-level SUS styling so it cannot be visually confused with M1/M2/M3.
SUS_SESSION_COLOR: Final[str] = "#6d28d9"
SUS_SESSION_HATCH: Final[str] = "xxx"

# Five core behavioral HCI metrics compared in Fig 1 (RQ1).
RQ1_PLOT_METRICS: Final[tuple[tuple[str, str, str], ...]] = (
    ("task_time_mean_s", "Thời gian hoàn thành (Task Time)", "Thời gian (giây)"),
    (
        "success_stroke_time_mean_s",
        "Thời gian nét thành công (Success Stroke)",
        "Thời gian (giây)",
    ),
    ("false_start_total", "Lỗi viết nhầm nét (False Start)", "Tổng số lần / block"),
    ("false_end_total", "Lỗi ngắt nét sớm (False End)", "Tổng số lần / block"),
    ("rewrite_count_total", "Số lần viết lại (Rewrite Count)", "Tổng số lần / block"),
)

# All five core behavioral HCI metrics for Fig 2 (RQ2): Mechanism x Stroke Type (Single/Multi).
RQ2_PLOT_METRICS: Final[tuple[tuple[str, str, str], ...]] = (
    ("task_time_mean_s", "Thời gian hoàn thành (Task Time)", "Thời gian (giây)"),
    (
        "success_stroke_time_mean_s",
        "Thời gian nét thành công (Success Stroke)",
        "Thời gian (giây)",
    ),
    ("false_start_total", "Lỗi viết nhầm nét (False Start)", "Tổng số lần / loại nét"),
    ("false_end_total", "Lỗi ngắt nét sớm (False End)", "Tổng số lần / loại nét"),
    ("rewrite_count_total", "Số lần viết lại (Rewrite Count)", "Tổng số lần / loại nét"),
)

NASA_TLX_PLOT_SUBSCALES: Final[tuple[tuple[str, str], ...]] = (
    ("nasa_mental", "Tinh thần\n(Mental)"),
    ("nasa_physical", "Thể chất\n(Physical)"),
    ("nasa_temporal", "Thời gian\n(Temporal)"),
    ("nasa_performance", "Hiệu suất\n(Performance)"),
    ("nasa_effort", "Nỗ lực\n(Effort)"),
    ("nasa_frustration", "Bức bối\n(Frustration)"),
)

_PAIRWISE_BRACKET_ORDER: Final[tuple[tuple[str, str], ...]] = (
    ("M1", "M2"),
    ("M2", "M3"),
    ("M1", "M3"),
)

_STRING_CSV_FIELDS: Final[frozenset[str]] = frozenset(
    {"participant_id", "order_group", "mechanism", "char_type"}
)
_NUMERIC_PM_FIELDS: Final[frozenset[str]] = (
    frozenset(PARTICIPANT_MECHANISM_COLUMNS) - _STRING_CSV_FIELDS
)
_NUMERIC_CT_FIELDS: Final[frozenset[str]] = (
    frozenset(PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS) - _STRING_CSV_FIELDS
)

_REQUIRED_RQ3_METRICS: Final[tuple[str, ...]] = (
    "nasa_tlx_total",
    *(key for key, _label in NASA_TLX_PLOT_SUBSCALES),
    "delta_borg",
    "sus_score",
)


@dataclass(frozen=True)
class _MedianIqr:
    median: float
    low_err: float
    high_err: float


@dataclass(frozen=True)
class _ChartypeSeriesStyle:
    char_type: str
    label: str
    color: str
    linestyle: str
    marker: str
    x_offset: float


_CHARTYPE_SERIES_STYLES: Final[tuple[_ChartypeSeriesStyle, ...]] = (
    _ChartypeSeriesStyle(
        char_type="single",
        label="Đơn nét (Single-stroke) — Trung vị & IQR",
        color="#0284c7",
        linestyle="-",
        marker="o",
        x_offset=-0.07,
    ),
    _ChartypeSeriesStyle(
        char_type="multi",
        label="Đa nét (Multi-stroke) — Trung vị & IQR",
        color="#ea580c",
        linestyle="--",
        marker="s",
        x_offset=0.07,
    ),
)


@dataclass(frozen=True)
class HciPlotData:
    """Validated participant-level CSV rows and #28 statistics bundle for HCI plotting."""

    participant_mechanism_rows: tuple[dict[str, Any], ...]
    chartype_rows: tuple[dict[str, Any], ...]
    stats: Mapping[str, Any]
    participant_count: int
    alpha: float


@dataclass(frozen=True)
class HciPlotsResult:
    """Output file paths and metadata emitted by ``generate_hci_plots``."""

    participant_count: int
    fig1_png: Path
    fig1_pdf: Path
    fig2_png: Path
    fig2_pdf: Path
    fig3_png: Path
    fig3_pdf: Path
    dpi: int


def _pyplot() -> Any:
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() != "agg":
        plt.switch_backend("Agg")
    return plt


def _validate_dpi(dpi: int) -> int:
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 300:
        raise ValueError(f"dpi must be an integer >= 300 for publication quality, got {dpi!r}")
    return dpi


def _validate_alpha(value: Any, name: str = "alpha") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 < float(value) < 1.0)
    ):
        raise ValueError(f"{name} must be finite and in (0, 1), got {value!r}")
    return float(value)


def _nested_mapping(root: Any, *keys: str) -> Mapping[str, Any] | None:
    current: Any = root
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current if isinstance(current, Mapping) else None


def _save_png_and_pdf(fig: Any, base_path: Path, dpi: int) -> tuple[Path, Path]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
    return png_path, pdf_path


def _render_and_save(
    builder: Callable[[HciPlotData], Any],
    data: HciPlotData,
    output_dir: Path | str,
    stem: str,
    dpi: int,
) -> tuple[Path, Path]:
    validated_dpi = _validate_dpi(dpi)
    plt = _pyplot()
    fig = builder(data)
    try:
        return _save_png_and_pdf(fig, Path(output_dir) / stem, validated_dpi)
    finally:
        plt.close(fig)


def format_p_significance(p_value: float | None, *, alpha: float = 0.05) -> str:
    """Convert an adjusted p-value into standard HCI significance notation (***, **, *, ns)."""
    if p_value is None:
        return "N/A"
    if (
        isinstance(p_value, bool)
        or not isinstance(p_value, (int, float))
        or not math.isfinite(p_value)
    ):
        raise ValueError(f"p_value must be finite or None, got {p_value!r}")
    if p_value < 0.0 or p_value > 1.0:
        raise ValueError(f"p_value must be in [0.0, 1.0], got {p_value!r}")
    validated_alpha = _validate_alpha(alpha, "alpha")
    p = float(p_value)
    if p >= validated_alpha:
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    return "*"


def _significance_legend_lines(alpha: float, *, p_label: str = "p_adj") -> list[str]:
    lines: list[str] = []
    if alpha <= 0.001:
        lines.append(f"• *** : {p_label} < {alpha:g}")
    else:
        lines.append(f"• *** : {p_label} < 0.001")
        if alpha <= 0.01:
            lines.append(f"• **  : {p_label} < {alpha:g}")
        else:
            lines.append(f"• **  : {p_label} < 0.01")
            lines.append(f"• *   : {p_label} < {alpha:g}")
    lines.append(f"• ns  : {p_label} ≥ {alpha:g} (không có ý nghĩa)")
    return lines


def _significance_inline_key(alpha: float) -> str:
    if alpha <= 0.001:
        tiers = f"*** < {alpha:g}"
    elif alpha <= 0.01:
        tiers = f"*** < 0.001, ** < {alpha:g}"
    else:
        tiers = f"*** < 0.001, ** < 0.01, * < {alpha:g}"
    return f"{tiers}, ns ≥ {alpha:g} (không có ý nghĩa)"


def _format_p_short(p_value: float | None) -> str:
    if p_value is None:
        return "N/A"
    if p_value < 0.001:
        return "< 0.001"
    return f"= {p_value:.3f}"


def _parse_optional_float(raw: str, context: str) -> float | None:
    cleaned = raw.strip()
    if cleaned == "":
        return None
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"{context}: invalid numeric value {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}: numeric value must be finite, got {raw!r}")
    return value


def _load_validated_csv(
    path: Path,
    required_columns: tuple[str, ...],
    numeric_fields: frozenset[str],
    *,
    is_chartype: bool,
) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = sorted(set(required_columns) - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path}: missing required columns: {missing}")
        parsed_rows: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, ...]] = set()
        for row_no, raw_row in enumerate(reader, start=2):
            if None in raw_row or any(val is None for val in raw_row.values()):
                raise ValueError(f"{path}: malformed CSV row {row_no}")
            pid = raw_row["participant_id"].strip()
            mech = raw_row["mechanism"].strip()
            if not pid:
                raise ValueError(f"{path}: empty participant_id at row {row_no}")
            if mech not in EXPECTED_MECHANISMS:
                raise ValueError(f"{path}: invalid mechanism {mech!r} at row {row_no}")
            parsed: dict[str, Any] = {
                "participant_id": pid,
                "mechanism": mech,
            }
            identity: tuple[str, ...]
            if is_chartype:
                char_type = raw_row["char_type"].strip().lower()
                if char_type not in {"single", "multi"}:
                    raise ValueError(f"{path}: invalid char_type {char_type!r} at row {row_no}")
                parsed["char_type"] = char_type
                identity = (pid, mech, char_type)
            else:
                identity = (pid, mech)
            if identity in seen_keys:
                raise ValueError(f"{path}: duplicate observation key {identity} at row {row_no}")
            seen_keys.add(identity)
            for field in numeric_fields:
                parsed[field] = _parse_optional_float(
                    raw_row[field], f"{path.name}:{row_no}/{field}"
                )
            parsed_rows.append(parsed)
    if not parsed_rows:
        raise ValueError(f"{path}: CSV contains no data rows")
    return tuple(parsed_rows)


def _load_validated_stats_json(path: Path) -> tuple[dict[str, Any], float]:
    if not path.is_file():
        raise FileNotFoundError(f"Stats JSON file does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid stats JSON file: {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Stats JSON root must be a JSON object")
    schema_version = raw.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != EXPECTED_STATS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported stats_results.json schema_version={schema_version!r}; "
            f"expected {EXPECTED_STATS_SCHEMA_VERSION}"
        )
    rqs = raw.get("research_questions")
    if not isinstance(rqs, Mapping):
        raise ValueError("Stats JSON missing 'research_questions' mapping")
    required_by_rq: dict[str, tuple[str, ...]] = {
        "rq1": tuple(key for key, _, _ in RQ1_PLOT_METRICS),
        "rq2": tuple(key for key, _, _ in RQ2_PLOT_METRICS),
        "rq3": _REQUIRED_RQ3_METRICS,
    }
    for rq_key, expected_metrics in required_by_rq.items():
        metrics_map = _nested_mapping(rqs, rq_key, "metrics")
        if metrics_map is None:
            raise ValueError(f"Stats JSON missing research_questions.{rq_key}.metrics")
        missing_metrics = [
            metric
            for metric in expected_metrics
            if not isinstance(metrics_map.get(metric), Mapping)
        ]
        if missing_metrics:
            raise ValueError(f"Stats JSON missing required {rq_key} metric(s): {missing_metrics}")
    metadata = raw.get("metadata")
    raw_alpha = metadata.get("alpha", 0.05) if isinstance(metadata, Mapping) else 0.05
    alpha = _validate_alpha(raw_alpha, "Stats JSON metadata.alpha")
    return raw, alpha


def _deduplicated_sus_scores(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    by_pid: dict[str, float] = {}
    for row in rows:
        pid = str(row["participant_id"])
        val = row.get("sus_score")
        if val is None:
            continue
        score = float(val)
        if pid in by_pid and not math.isclose(by_pid[pid], score, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Conflicting session-level sus_score for {pid!r}: {by_pid[pid]!r} vs {score!r}"
            )
        by_pid[pid] = score
    return [by_pid[pid] for pid in sorted(by_pid)]


def load_hci_plot_data(
    participant_mechanism_csv: Path | str,
    chartype_csv: Path | str,
    stats_json: Path | str,
) -> HciPlotData:
    """Load and validate #27 summary CSVs and #28 ``stats_results.json``."""
    pm_rows = _load_validated_csv(
        Path(participant_mechanism_csv),
        PARTICIPANT_MECHANISM_COLUMNS,
        _NUMERIC_PM_FIELDS,
        is_chartype=False,
    )
    ct_rows = _load_validated_csv(
        Path(chartype_csv),
        PARTICIPANT_MECHANISM_CHARTYPE_COLUMNS,
        _NUMERIC_CT_FIELDS,
        is_chartype=True,
    )
    stats, alpha = _load_validated_stats_json(Path(stats_json))

    pm_pids = {str(row["participant_id"]) for row in pm_rows}
    ct_pids = {str(row["participant_id"]) for row in ct_rows}
    if pm_pids != ct_pids:
        raise ValueError(
            "Participant mismatch between participant-mechanism and chartype CSVs: "
            f"pm_only={sorted(pm_pids - ct_pids)}, ct_only={sorted(ct_pids - pm_pids)}"
        )

    stats_n = stats.get("participant_count")
    if isinstance(stats_n, bool) or not isinstance(stats_n, int) or stats_n != len(pm_pids):
        raise ValueError(
            f"stats_results.json participant_count={stats_n!r} does not match CSV N={len(pm_pids)}"
        )

    # Validate session-level SUS consistency across mechanism rows upfront.
    _deduplicated_sus_scores(pm_rows)

    return HciPlotData(
        participant_mechanism_rows=pm_rows,
        chartype_rows=ct_rows,
        stats=stats,
        participant_count=len(pm_pids),
        alpha=alpha,
    )


def _metric_values_by_mechanism(
    rows: Sequence[Mapping[str, Any]],
    metric_name: str,
) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {mech: [] for mech in EXPECTED_MECHANISMS}
    for row in rows:
        val = row.get(metric_name)
        if val is not None:
            grouped[str(row["mechanism"])].append(float(val))
    return grouped


def _median_and_iqr(values: Sequence[float]) -> _MedianIqr | None:
    if not values:
        return None
    q1, med, q3 = np.quantile(np.asarray(values, dtype=float), [0.25, 0.50, 0.75], method="linear")
    return _MedianIqr(
        median=float(med),
        low_err=max(0.0, float(med - q1)),
        high_err=max(0.0, float(q3 - med)),
    )


def _lookup_pairwise_label(
    metric_stats: Mapping[str, Any] | None,
    first: str,
    second: str,
    *,
    alpha: float,
) -> str:
    if not isinstance(metric_stats, Mapping):
        return "N/A"
    pairwise = metric_stats.get("pairwise")
    if not isinstance(pairwise, Sequence):
        return "N/A"
    for item in pairwise:
        if not isinstance(item, Mapping):
            continue
        pair = (item.get("first"), item.get("second"))
        if pair == (first, second) or pair == (second, first):
            raw_p = item.get("p_adjusted")
            return format_p_significance(
                None if raw_p is None else float(raw_p),
                alpha=alpha,
            )
    return "N/A"


def _format_friedman_subtitle(metric_stats: Mapping[str, Any] | None, *, alpha: float) -> str:
    friedman = _nested_mapping(metric_stats, "friedman")
    if friedman is None:
        return "Friedman: N/A"
    stat = friedman.get("statistic")
    p_val = friedman.get("p_value")
    w_val = friedman.get("kendalls_w")
    if stat is None or p_val is None:
        return "Friedman: N/A"
    sig = format_p_significance(float(p_val), alpha=alpha)
    w_part = f", W = {float(w_val):.2f}" if w_val is not None else ""
    return f"Friedman χ² = {float(stat):.2f}, p {_format_p_short(float(p_val))} ({sig}){w_part}"


def _draw_boxplot_with_points_and_brackets(
    ax: Any,
    grouped: Mapping[str, Sequence[float]],
    metric_stats: Mapping[str, Any] | None,
    *,
    alpha: float,
    seed: int,
    allow_negative: bool = False,
) -> None:
    positions = [1.0, 2.0, 3.0]
    rng = np.random.default_rng(seed)

    non_empty_data: list[list[float]] = []
    non_empty_pos: list[float] = []
    non_empty_mechs: list[str] = []
    all_values: list[float] = []

    for pos, mech in zip(positions, EXPECTED_MECHANISMS, strict=True):
        vals = [float(v) for v in grouped.get(mech, ())]
        if vals:
            non_empty_data.append(vals)
            non_empty_pos.append(pos)
            non_empty_mechs.append(mech)
            all_values.extend(vals)

    if non_empty_data:
        bp = ax.boxplot(
            non_empty_data,
            positions=non_empty_pos,
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            whiskerprops={"color": "#334155", "linewidth": 1.2},
            capprops={"color": "#334155", "linewidth": 1.2},
            boxprops={"edgecolor": "#0f172a", "linewidth": 1.2},
        )
        for box, mech in zip(bp["boxes"], non_empty_mechs, strict=True):
            box.set_facecolor(MECHANISM_COLORS[mech])
            box.set_alpha(0.55)
            hatch = MECHANISM_HATCHES[mech]
            if hatch:
                box.set_hatch(hatch)

        for pos, mech, vals in zip(non_empty_pos, non_empty_mechs, non_empty_data, strict=True):
            jitter = rng.uniform(-0.11, 0.11, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                s=26,
                color=MECHANISM_COLORS[mech],
                edgecolors="#0f172a",
                linewidths=0.7,
                alpha=0.9,
                zorder=4,
            )

    data_min = min(all_values) if all_values else 0.0
    data_max = max(all_values) if all_values else 1.0
    raw_span = data_max - data_min
    span = raw_span if raw_span > 1e-9 else max(abs(data_max) * 0.35, 1.0)

    # Stack 3 pairwise significance brackets cleanly above data_max with zero overlap.
    mech_to_x = {mech: pos for pos, mech in zip(positions, EXPECTED_MECHANISMS, strict=True)}
    bracket_base = data_max + 0.08 * span
    tier_step = 0.14 * span
    tick_h = 0.03 * span

    for tier_idx, (first, second) in enumerate(_PAIRWISE_BRACKET_ORDER):
        label = _lookup_pairwise_label(metric_stats, first, second, alpha=alpha)
        x1, x2 = mech_to_x[first], mech_to_x[second]
        y_line = bracket_base + tier_idx * tier_step
        is_sig = label in {"*", "**", "***"}
        line_color = "#0f172a" if is_sig else "#64748b"
        ax.plot(
            [x1, x1, x2, x2],
            [y_line - tick_h, y_line, y_line, y_line - tick_h],
            color=line_color,
            linewidth=1.1 if is_sig else 0.85,
            linestyle="-" if is_sig else ":",
        )
        ax.text(
            (x1 + x2) / 2.0,
            y_line + 0.012 * span,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5 if is_sig else 8.0,
            fontweight="bold" if is_sig else "normal",
            color=line_color,
        )

    y_top = bracket_base + (len(_PAIRWISE_BRACKET_ORDER) + 0.35) * tier_step
    if allow_negative:
        y_bottom = min(0.0, data_min) - 0.12 * span
    else:
        y_bottom = max(0.0, data_min - 0.12 * span) if data_min > 0.0 else -0.05 * span
    ax.set_ylim(y_bottom, y_top)
    ax.set_xlim(0.45, 3.55)
    ax.set_xticks(positions)
    ax.set_xticklabels([MECHANISM_LABELS[m] for m in EXPECTED_MECHANISMS], fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _build_fig1_hci_metrics(data: HciPlotData) -> Any:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = _pyplot()
    fig, axes_grid = plt.subplots(2, 3, figsize=(15.0, 9.2))
    axes = list(axes_grid.flat)
    rq1_metrics: Mapping[str, Any] = data.stats["research_questions"]["rq1"]["metrics"]

    for idx, (metric_key, title_vi, y_label) in enumerate(RQ1_PLOT_METRICS):
        ax = axes[idx]
        grouped = _metric_values_by_mechanism(data.participant_mechanism_rows, metric_key)
        metric_stats = rq1_metrics.get(metric_key)
        _draw_boxplot_with_points_and_brackets(
            ax,
            grouped,
            metric_stats,
            alpha=data.alpha,
            seed=100 + idx,
            allow_negative=False,
        )
        subtitle = _format_friedman_subtitle(metric_stats, alpha=data.alpha)
        ax.set_title(f"{title_vi}\n{subtitle}", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel(y_label, fontsize=9.5, fontweight="bold")

    # 6th panel: shared legend + statistical annotation key (zero overlap with data panels).
    legend_ax = axes[5]
    legend_ax.axis("off")
    handles: list[Any] = [
        Patch(
            facecolor=MECHANISM_COLORS[mech],
            edgecolor="#0f172a",
            alpha=0.55,
            hatch=MECHANISM_HATCHES[mech] or "",
            label=MECHANISM_LEGEND_LABELS[mech],
        )
        for mech in EXPECTED_MECHANISMS
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#475569",
            markeredgecolor="#0f172a",
            markersize=6,
            label=f"Mỗi chấm = 1 người tham gia (N = {data.participant_count})",
        )
    )
    legend_ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.96),
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.5,
        title="Chú giải cơ chế & phân bố",
        title_fontsize=10.5,
    )
    sig_note = "\n".join(
        [
            "Ký hiệu ý nghĩa thống kê",
            "(Wilcoxon ghép cặp + hiệu chỉnh Bonferroni):",
            *_significance_legend_lines(data.alpha, p_label="p_adj"),
        ]
    )
    legend_ax.text(
        0.04,
        0.34,
        sig_note,
        transform=legend_ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        f"RQ1 — So sánh 5 chỉ số hiệu năng HCI giữa M1, M2, M3 (N = {data.participant_count})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def plot_hci_metrics_comparison(
    data: HciPlotData,
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render ``fig1_hci_metrics_comparison`` (.png >= 300 DPI + .pdf) for RQ1."""
    return _render_and_save(
        _build_fig1_hci_metrics,
        data,
        output_dir,
        "fig1_hci_metrics_comparison",
        dpi,
    )


def _chartype_values_by_cell(
    rows: Sequence[Mapping[str, Any]],
    metric_name: str,
) -> dict[tuple[str, str], list[float]]:
    cells: dict[tuple[str, str], list[float]] = {
        (mech, ctype): [] for mech in EXPECTED_MECHANISMS for ctype in ("single", "multi")
    }
    for row in rows:
        val = row.get(metric_name)
        if val is not None:
            cells[(str(row["mechanism"]), str(row["char_type"]))].append(float(val))
    return cells


def _format_rq2_pairwise_note(metric_stats: Mapping[str, Any] | None, *, alpha: float) -> str:
    if not isinstance(metric_stats, Mapping):
        return ""
    pairs = [
        f"{first}–{second}: {_lookup_pairwise_label(metric_stats, first, second, alpha=alpha)}"
        for first, second in _PAIRWISE_BRACKET_ORDER
    ]
    return "Post-hoc Δ(Đa−Đơn): " + " | ".join(pairs)


def _build_fig2_interaction_stroke_type(data: HciPlotData) -> Any:
    plt = _pyplot()
    fig, axes_grid = plt.subplots(2, 3, figsize=(15.2, 9.4))
    axes = list(axes_grid.flat)
    rq2_metrics: Mapping[str, Any] = data.stats["research_questions"]["rq2"]["metrics"]

    base_x = np.array([1.0, 2.0, 3.0])
    legend_handles: list[Any] = []
    legend_labels: list[str] = []

    for idx, (metric_key, title_vi, y_label) in enumerate(RQ2_PLOT_METRICS):
        ax = axes[idx]
        cells = _chartype_values_by_cell(data.chartype_rows, metric_key)
        metric_stats = rq2_metrics.get(metric_key)
        all_tops: list[float] = []
        all_bottoms: list[float] = []

        for style in _CHARTYPE_SERIES_STYLES:
            xs: list[float] = []
            meds: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for x_pos, mech in zip(base_x, EXPECTED_MECHANISMS, strict=True):
                summary = _median_and_iqr(cells[(mech, style.char_type)])
                if summary is None:
                    continue
                xs.append(float(x_pos) + style.x_offset)
                meds.append(summary.median)
                lows.append(summary.low_err)
                highs.append(summary.high_err)
                all_tops.append(summary.median + summary.high_err)
                all_bottoms.append(summary.median - summary.low_err)

            if xs:
                container = ax.errorbar(
                    xs,
                    meds,
                    yerr=[lows, highs],
                    color=style.color,
                    linestyle=style.linestyle,
                    marker=style.marker,
                    markersize=7.5,
                    markeredgecolor="#0f172a",
                    markeredgewidth=0.9,
                    linewidth=2.0,
                    capsize=4.5,
                    elinewidth=1.3,
                    label=style.label,
                )
                if idx == 0:
                    legend_handles.append(container)
                    legend_labels.append(style.label)

        y_min = min(all_bottoms) if all_bottoms else 0.0
        y_max = max(all_tops) if all_tops else 1.0
        span = (y_max - y_min) if (y_max - y_min) > 1e-9 else max(abs(y_max) * 0.35, 1.0)
        lower_lim = max(0.0, y_min - 0.12 * span) if y_min > 0.0 else -0.06 * span
        ax.set_ylim(lower_lim, y_max + 0.30 * span)
        ax.set_xlim(0.55, 3.45)
        ax.set_xticks(base_x)
        ax.set_xticklabels([MECHANISM_LABELS[m] for m in EXPECTED_MECHANISMS], fontsize=9.5)
        ax.set_ylabel(y_label, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        subtitle = _format_friedman_subtitle(metric_stats, alpha=data.alpha)
        ax.set_title(f"{title_vi}\nΔ(Đa−Đơn) {subtitle}", fontsize=10.0, fontweight="bold", pad=8)

        posthoc_note = _format_rq2_pairwise_note(metric_stats, alpha=data.alpha)
        if posthoc_note:
            ax.text(
                0.5,
                0.97,
                posthoc_note,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.0,
                color="#334155",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#f8fafc",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.92,
                },
            )

    # 6th panel: shared legend + RQ2 statistical key (mirrors Fig 1, zero data overlap).
    legend_ax = axes[5]
    legend_ax.axis("off")
    if legend_handles:
        legend_ax.legend(
            legend_handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.96),
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            fontsize=9.3,
            title=f"Chú giải loại ký tự (N = {data.participant_count})",
            title_fontsize=10.3,
        )
    rq2_key = "\n".join(
        [
            "Kiểm định tương tác Δ(Đa nét − Đơn nét):",
            "• Tiêu đề phụ: Friedman omnibus (p, W)",
            "• Hộp trên biểu đồ: Wilcoxon + Bonferroni (p_adj)",
            *_significance_legend_lines(data.alpha, p_label="p / p_adj"),
        ]
    )
    legend_ax.text(
        0.04,
        0.48,
        rq2_key,
        transform=legend_ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.0,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        "RQ2 — Tương tác Cơ chế (M1/M2/M3) × Loại ký tự (Đơn nét / Đa nét), "
        f"N = {data.participant_count}",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def plot_interaction_stroke_type(
    data: HciPlotData,
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render ``fig2_interaction_stroke_type`` (.png >= 300 DPI + .pdf) for RQ2."""
    return _render_and_save(
        _build_fig2_interaction_stroke_type,
        data,
        output_dir,
        "fig2_interaction_stroke_type",
        dpi,
    )


def _draw_nasa_tlx_panel(ax: Any, data: HciPlotData, rq3_metrics: Mapping[str, Any]) -> None:
    x_pos = np.arange(len(NASA_TLX_PLOT_SUBSCALES), dtype=float)
    width = 0.25
    offsets = (-width, 0.0, width)

    # Compute each subscale summary once across all mechanisms.
    summaries_by_subscale: dict[str, dict[str, _MedianIqr | None]] = {}
    for key, _label in NASA_TLX_PLOT_SUBSCALES:
        grouped = _metric_values_by_mechanism(data.participant_mechanism_rows, key)
        summaries_by_subscale[key] = {
            mech: _median_and_iqr(grouped[mech]) for mech in EXPECTED_MECHANISMS
        }

    for mech, offset in zip(EXPECTED_MECHANISMS, offsets, strict=True):
        meds: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for key, _label in NASA_TLX_PLOT_SUBSCALES:
            summary = summaries_by_subscale[key][mech]
            if summary is None:
                meds.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
            else:
                meds.append(summary.median)
                lows.append(summary.low_err)
                highs.append(summary.high_err)

        ax.bar(
            x_pos + offset,
            meds,
            width,
            yerr=[lows, highs],
            capsize=3.0,
            color=MECHANISM_COLORS[mech],
            edgecolor="#0f172a",
            linewidth=0.9,
            alpha=0.72,
            hatch=MECHANISM_HATCHES[mech] or "",
            error_kw={"ecolor": "#334155", "elinewidth": 1.0},
            label=MECHANISM_LEGEND_LABELS[mech],
        )

    # Annotate Friedman omnibus significance cleanly above each subscale's tallest IQR whisker.
    for idx, (key, _label) in enumerate(NASA_TLX_PLOT_SUBSCALES):
        max_top = max(
            (
                summary.median + summary.high_err
                for summary in summaries_by_subscale[key].values()
                if summary is not None
            ),
            default=0.0,
        )
        friedman = _nested_mapping(rq3_metrics.get(key), "friedman")
        p_val = friedman.get("p_value") if friedman is not None else None
        sig = format_p_significance(None if p_val is None else float(p_val), alpha=data.alpha)
        is_sig = sig in {"*", "**", "***"}
        ax.text(
            x_pos[idx],
            min(109.0, max_top + 4.5),
            sig,
            ha="center",
            va="bottom",
            fontsize=9.2 if is_sig else 8.5,
            fontweight="bold" if is_sig else "normal",
            color="#0f172a" if is_sig else "#64748b",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([label for _k, label in NASA_TLX_PLOT_SUBSCALES], fontsize=9.5)
    ax.set_ylabel("Điểm NASA-TLX (0–100)\nTrung vị & IQR", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    total_sub = _format_friedman_subtitle(rq3_metrics.get("nasa_tlx_total"), alpha=data.alpha)
    ax.set_title(
        f"(A) 6 thành phần tải công việc NASA-TLX (Tổng NASA-TLX: {total_sub})",
        fontsize=11.0,
        fontweight="bold",
        pad=32,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.8,
    )


def _draw_sus_panel(ax: Any, data: HciPlotData, rq3_metrics: Mapping[str, Any]) -> None:
    sus_scores = _deduplicated_sus_scores(data.participant_mechanism_rows)
    rng = np.random.default_rng(303)

    if sus_scores:
        bp = ax.boxplot(
            [sus_scores],
            positions=[1.0],
            widths=0.38,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            whiskerprops={"color": "#334155", "linewidth": 1.2},
            capprops={"color": "#334155", "linewidth": 1.2},
            boxprops={"edgecolor": "#0f172a", "linewidth": 1.2},
        )
        bp["boxes"][0].set_facecolor(SUS_SESSION_COLOR)
        bp["boxes"][0].set_alpha(0.42)
        bp["boxes"][0].set_hatch(SUS_SESSION_HATCH)

        jitter = rng.uniform(-0.09, 0.09, size=len(sus_scores))
        ax.scatter(
            np.full(len(sus_scores), 1.0) + jitter,
            sus_scores,
            s=32,
            color=SUS_SESSION_COLOR,
            edgecolors="#0f172a",
            linewidths=0.8,
            alpha=0.9,
            zorder=4,
        )

    ax.axhline(68.0, color="#d97706", linestyle="--", linewidth=1.3, zorder=2)
    ax.axhline(80.0, color="#15803d", linestyle="-.", linewidth=1.3, zorder=2)
    ax.text(
        1.42,
        66.0,
        "Ngưỡng TB ngành (68)",
        va="top",
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        color="#b45309",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
        zorder=5,
    )
    ax.text(
        1.42,
        82.0,
        "Mức khả dụng tốt (80)",
        va="bottom",
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        color="#166534",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
        zorder=5,
    )

    desc = _nested_mapping(rq3_metrics.get("sus_score"), "descriptive", "all") or {}
    n_sus = desc.get("n") if desc.get("n") is not None else len(sus_scores)
    med = desc.get("median")
    iqr = desc.get("iqr")
    mean = desc.get("mean")
    sd = desc.get("sd")
    if med is None and sus_scores:
        summary = _median_and_iqr(sus_scores)
        assert summary is not None
        med = summary.median
        iqr = summary.low_err + summary.high_err
        mean = float(np.mean(sus_scores))
        sd = float(np.std(sus_scores, ddof=1)) if len(sus_scores) > 1 else None

    summary_lines = [f"N = {n_sus} (cấp phiên)"]
    if med is not None and iqr is not None:
        summary_lines.append(f"Trung vị: {float(med):.1f} (IQR: {float(iqr):.1f})")
    if mean is not None:
        sd_part = f" ± {float(sd):.1f}" if sd is not None else ""
        summary_lines.append(f"TB ± SD: {float(mean):.1f}{sd_part}")

    ax.text(
        1.42,
        24.0,
        "\n".join(summary_lines),
        va="center",
        ha="left",
        fontsize=8.8,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    ax.set_xlim(0.5, 2.35)
    ax.set_ylim(0.0, 108.0)
    ax.set_xticks([1.0])
    ax.set_xticklabels(["Hệ thống AirWriting\n(Cấp phiên)"], fontsize=9.5)
    ax.set_ylabel("Điểm SUS (0–100)", fontsize=9.8, fontweight="bold")
    ax.set_title("(C) Điểm khả dụng hệ thống SUS", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _build_fig3_subjective_nasa_tlx_borg(data: HciPlotData) -> Any:
    plt = _pyplot()
    fig = plt.figure(figsize=(14.2, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)
    rq3_metrics: Mapping[str, Any] = data.stats["research_questions"]["rq3"]["metrics"]

    ax_tlx = fig.add_subplot(gs[0, :])
    _draw_nasa_tlx_panel(ax_tlx, data, rq3_metrics)

    ax_borg = fig.add_subplot(gs[1, 0])
    borg_grouped = _metric_values_by_mechanism(data.participant_mechanism_rows, "delta_borg")
    borg_stats = rq3_metrics.get("delta_borg")
    _draw_boxplot_with_points_and_brackets(
        ax_borg,
        borg_grouped,
        borg_stats,
        alpha=data.alpha,
        seed=202,
        allow_negative=True,
    )
    ax_borg.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    borg_sub = _format_friedman_subtitle(borg_stats, alpha=data.alpha)
    ax_borg.set_title(
        f"(B) Mức tăng mỏi tay ΔBorg CR10 (Sau − Trước)\n{borg_sub}",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_borg.set_ylabel("ΔBorg CR10 (điểm)", fontsize=9.8, fontweight="bold")

    ax_sus = fig.add_subplot(gs[1, 1])
    _draw_sus_panel(ax_sus, data, rq3_metrics)

    fig.suptitle(
        "RQ3 — Đánh giá chủ quan: NASA-TLX, Mức tăng mỏi tay ΔBorg CR10 & SUS "
        f"(N = {data.participant_count})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.015,
        "Chú thích thống kê: Panel (A) hiển thị Friedman omnibus (p) cho từng thành phần; "
        "Panel (B) hiển thị Wilcoxon ghép cặp + Bonferroni (p_adj) · "
        f"{_significance_inline_key(data.alpha)}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#334155",
    )
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.07, right=0.97)
    return fig


def plot_subjective_nasa_tlx_borg(
    data: HciPlotData,
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render ``fig3_subjective_nasa_tlx_borg`` (.png >= 300 DPI + .pdf) for RQ3."""
    return _render_and_save(
        _build_fig3_subjective_nasa_tlx_borg,
        data,
        output_dir,
        "fig3_subjective_nasa_tlx_borg",
        dpi,
    )


def generate_hci_plots(
    participant_mechanism_csv: Path | str,
    chartype_csv: Path | str,
    stats_json: Path | str,
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> HciPlotsResult:
    """Generate all 3 HCI report figures (RQ1, RQ2, RQ3) as 300+ DPI PNG and vector PDF."""
    validated_dpi = _validate_dpi(dpi)
    data = load_hci_plot_data(participant_mechanism_csv, chartype_csv, stats_json)
    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    fig1_png, fig1_pdf = plot_hci_metrics_comparison(data, dest_dir, dpi=validated_dpi)
    fig2_png, fig2_pdf = plot_interaction_stroke_type(data, dest_dir, dpi=validated_dpi)
    fig3_png, fig3_pdf = plot_subjective_nasa_tlx_borg(data, dest_dir, dpi=validated_dpi)
    return HciPlotsResult(
        participant_count=data.participant_count,
        fig1_png=fig1_png,
        fig1_pdf=fig1_pdf,
        fig2_png=fig2_png,
        fig2_pdf=fig2_pdf,
        fig3_png=fig3_png,
        fig3_pdf=fig3_pdf,
        dpi=validated_dpi,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render publication-grade HCI statistical figures (fig1–fig3, >=300 DPI PNG + PDF) "
            "from #27 aggregated CSVs and #28 stats_results.json."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory containing by_participant_mechanism.csv, "
            "by_participant_mechanism_chartype.csv, and stats_results.json."
        ),
    )
    parser.add_argument(
        "--participant-mechanism",
        type=Path,
        default=None,
        help="Path to by_participant_mechanism.csv (#27).",
    )
    parser.add_argument(
        "--chartype",
        type=Path,
        default=None,
        help="Path to by_participant_mechanism_chartype.csv (#27).",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="Path to stats_results.json (#28).",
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
    return parser


def _resolve_cli_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    base_dir: Path | None = args.input_dir
    pm_path = args.participant_mechanism or (
        base_dir / "by_participant_mechanism.csv" if base_dir is not None else None
    )
    ct_path = args.chartype or (
        base_dir / "by_participant_mechanism_chartype.csv" if base_dir is not None else None
    )
    stats_path = args.stats_json or (
        base_dir / "stats_results.json" if base_dir is not None else None
    )
    missing: list[str] = []
    if pm_path is None:
        missing.append("--participant-mechanism")
    if ct_path is None:
        missing.append("--chartype")
    if stats_path is None:
        missing.append("--stats-json")
    if missing:
        raise ValueError(
            f"Missing required input path(s): {', '.join(missing)} (or provide --input-dir)"
        )
    assert pm_path is not None and ct_path is not None and stats_path is not None
    return pm_path, ct_path, stats_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: ``python -m airwriting.experiment.plots``."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        pm_path, ct_path, stats_path = _resolve_cli_inputs(args)
        result = generate_hci_plots(
            pm_path,
            ct_path,
            stats_path,
            args.output_dir,
            dpi=args.dpi,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"HCI plot error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Saved HCI plots (N={result.participant_count}, dpi={result.dpi}): "
        f"{result.fig1_png.name}, {result.fig1_pdf.name}, "
        f"{result.fig2_png.name}, {result.fig2_pdf.name}, "
        f"{result.fig3_png.name}, {result.fig3_pdf.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
