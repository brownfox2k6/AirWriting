"""Tests for publication-quality HCI statistical plots (Issue #29: RQ1, RQ2, RQ3)."""

from __future__ import annotations

import ast
import csv
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from airwriting.experiment.aggregate import (
    aggregate_experiment_data,
    generate_synthetic_dataset,
)
from airwriting.experiment.plots import (
    MECHANISM_COLORS,
    MECHANISM_HATCHES,
    RQ1_PLOT_METRICS,
    RQ2_PLOT_METRICS,
    SUS_SESSION_COLOR,
    SUS_SESSION_HATCH,
    _build_fig1_hci_metrics,
    _build_fig2_interaction_stroke_type,
    _build_fig3_subjective_nasa_tlx_borg,
    _significance_legend_lines,
    format_p_significance,
    generate_hci_plots,
    load_hci_plot_data,
    main,
    plot_hci_metrics_comparison,
    plot_interaction_stroke_type,
    plot_subjective_nasa_tlx_borg,
)
from airwriting.experiment.stats import analyze_experiment, write_stats_reports


def _run_pipeline_27_28(
    tmp_path: Path,
    *,
    num_participants: int = 12,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    agg_dir = tmp_path / "aggregated"
    stats_dir = tmp_path / "stats"
    generate_synthetic_dataset(raw_dir, num_participants=num_participants, seed=seed)
    agg = aggregate_experiment_data(raw_dir, agg_dir)
    stats_res = analyze_experiment(agg.participant_mechanism_path, agg.chartype_path, alpha=alpha)
    stats_json, _, _ = write_stats_reports(stats_res, stats_dir)
    return agg.participant_mechanism_path, agg.chartype_path, stats_json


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


def _assert_300dpi_pair(png_path: Path, pdf_path: Path, expected_stem: str) -> None:
    assert png_path.name == f"{expected_stem}.png"
    assert pdf_path.name == f"{expected_stem}.pdf"
    assert png_path.exists() and png_path.stat().st_size > 0
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    w, h, dpi_x = _read_png_dimensions_and_dpi(png_path)
    assert dpi_x is not None and dpi_x >= 299.5
    assert w >= 2400 and h >= 1500


def test_format_p_significance_and_input_validation(tmp_path: Path) -> None:
    assert format_p_significance(0.0004) == "***"
    assert format_p_significance(0.005) == "**"
    assert format_p_significance(0.049) == "*"
    assert format_p_significance(0.05) == "ns"
    assert format_p_significance(0.8) == "ns"
    assert format_p_significance(None) == "N/A"
    # Custom alpha overrides * cutoff cleanly and omits unreachable * tier from legend
    assert format_p_significance(0.03, alpha=0.01) == "ns"
    assert format_p_significance(0.008, alpha=0.01) == "**"
    legend_lines_001 = _significance_legend_lines(0.01)
    assert len(legend_lines_001) == 3
    assert "• *   :" not in "\n".join(legend_lines_001)
    assert "• **  : p_adj < 0.01" in legend_lines_001

    pm_csv, ct_csv, stats_json = _run_pipeline_27_28(tmp_path)
    data = load_hci_plot_data(pm_csv, ct_csv, stats_json)
    assert data.participant_count == 12
    assert data.alpha == pytest.approx(0.05)
    assert len(data.participant_mechanism_rows) == 36
    assert len(data.chartype_rows) == 72

    # Missing file fails cleanly
    with pytest.raises(FileNotFoundError):
        load_hci_plot_data(tmp_path / "missing.csv", ct_csv, stats_json)

    # Boolean schema_version (True == 1) and missing required metrics fail validation
    base_stats = json.loads(stats_json.read_text(encoding="utf-8"))
    bool_schema = dict(base_stats, schema_version=True)
    bool_schema_path = tmp_path / "bool_schema.json"
    bool_schema_path.write_text(json.dumps(bool_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_hci_plot_data(pm_csv, ct_csv, bool_schema_path)

    missing_metric_stats = json.loads(stats_json.read_text(encoding="utf-8"))
    del missing_metric_stats["research_questions"]["rq1"]["metrics"]["task_time_mean_s"]
    missing_metric_path = tmp_path / "missing_metric.json"
    missing_metric_path.write_text(json.dumps(missing_metric_stats), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required rq1 metric"):
        load_hci_plot_data(pm_csv, ct_csv, missing_metric_path)

    # Mismatched participant_count in stats JSON fails validation
    wrong_n_stats = dict(base_stats, participant_count=99)
    wrong_n_path = tmp_path / "wrong_n.json"
    wrong_n_path.write_text(json.dumps(wrong_n_stats), encoding="utf-8")
    with pytest.raises(ValueError, match="participant_count"):
        load_hci_plot_data(pm_csv, ct_csv, wrong_n_path)

    # Duplicate CSV rows fail validation
    dup_pm = tmp_path / "dup_pm.csv"
    pm_lines = pm_csv.read_text(encoding="utf-8").splitlines()
    dup_pm.write_text("\n".join([*pm_lines, pm_lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate observation key"):
        load_hci_plot_data(dup_pm, ct_csv, stats_json)

    # Conflicting SUS scores within one participant fail validation
    conflict_sus_pm = tmp_path / "conflict_sus.csv"
    with pm_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["sus_score"] = "50.0"
    rows[1]["sus_score"] = "85.0"
    with conflict_sus_pm.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Conflicting session-level sus_score"):
        load_hci_plot_data(conflict_sus_pm, ct_csv, stats_json)

    # Cross-file participant mismatch between pm and ct fails validation
    trimmed_ct = tmp_path / "trimmed_ct.csv"
    with ct_csv.open("r", encoding="utf-8", newline="") as handle:
        ct_rows = [r for r in csv.DictReader(handle) if r["participant_id"] != "P01"]
        ct_fields = list(ct_rows[0])
    with trimmed_ct.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ct_fields)
        writer.writeheader()
        writer.writerows(ct_rows)
    with pytest.raises(ValueError, match="Participant mismatch"):
        load_hci_plot_data(pm_csv, trimmed_ct, stats_json)

    # Reject DPI < 300 or bool DPI
    with pytest.raises(ValueError, match="300"):
        plot_hci_metrics_comparison(data, tmp_path / "figs", dpi=150)
    with pytest.raises(ValueError, match="300"):
        plot_hci_metrics_comparison(data, tmp_path / "figs", dpi=cast(Any, True))


def test_fig1_hci_metrics_comparison_outputs_300dpi_and_significance_annotations(
    tmp_path: Path,
) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    assert matplotlib.get_backend().lower() == "agg"
    pm_csv, ct_csv, stats_json = _run_pipeline_27_28(tmp_path)
    data = load_hci_plot_data(pm_csv, ct_csv, stats_json)

    png_path, pdf_path = plot_hci_metrics_comparison(data, tmp_path / "figs", dpi=300)
    _assert_300dpi_pair(png_path, pdf_path, "fig1_hci_metrics_comparison")

    # Verify all 5 required HCI metrics render statistical symbols from stats_results.json
    fig = _build_fig1_hci_metrics(data)
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 6
        assert len(RQ1_PLOT_METRICS) == 5
        metric_axes = fig.axes[:5]
        all_texts = [t.get_text() for ax in metric_axes for t in ax.texts]
        assert any(txt in {"*", "**", "***", "ns"} for txt in all_texts)
        for ax in metric_axes:
            sig_labels = [
                t.get_text() for t in ax.texts if t.get_text() in {"*", "**", "***", "ns", "N/A"}
            ]
            assert len(sig_labels) == 3
            assert len(ax.collections) >= 3
            hatches = {p.get_hatch() for p in ax.patches}
            assert len(hatches) >= 2
    finally:
        plt.close(fig)


def test_fig2_interaction_stroke_type_outputs_300dpi_and_rq2_annotations(
    tmp_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    pm_csv, ct_csv, stats_json = _run_pipeline_27_28(tmp_path)
    data = load_hci_plot_data(pm_csv, ct_csv, stats_json)

    png_path, pdf_path = plot_interaction_stroke_type(data, tmp_path / "figs", dpi=300)
    _assert_300dpi_pair(png_path, pdf_path, "fig2_interaction_stroke_type")

    fig = _build_fig2_interaction_stroke_type(data)
    try:
        fig.canvas.draw()
        assert len(RQ2_PLOT_METRICS) == 5
        assert len(fig.axes) == 6  # 5 RQ2 behavioral metrics + 1 shared legend/key panel
        for ax in fig.axes[:5]:
            linestyles = {line.get_linestyle() for line in ax.lines}
            assert "-" in linestyles and "--" in linestyles
            title_text = ax.get_title()
            assert "Friedman" in title_text
            assert any(sym in title_text for sym in ("***", "**", "*", "ns", "N/A"))
        legend_panel = fig.axes[5]
        assert legend_panel.get_legend() is not None
        key_text = " ".join(t.get_text() for t in legend_panel.texts)
        assert "Wilcoxon" in key_text and "Friedman" in key_text
    finally:
        plt.close(fig)


def test_fig3_subjective_nasa_tlx_borg_sus_outputs_300dpi_and_deduplicates_sus(
    tmp_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    pm_csv, ct_csv, stats_json = _run_pipeline_27_28(tmp_path)
    data = load_hci_plot_data(pm_csv, ct_csv, stats_json)

    png_path, pdf_path = plot_subjective_nasa_tlx_borg(data, tmp_path / "figs", dpi=300)
    _assert_300dpi_pair(png_path, pdf_path, "fig3_subjective_nasa_tlx_borg")

    # Session-level SUS must use color & hatch distinct from M1/M2/M3
    assert SUS_SESSION_COLOR not in MECHANISM_COLORS.values()
    assert SUS_SESSION_HATCH not in MECHANISM_HATCHES.values()

    fig = _build_fig3_subjective_nasa_tlx_borg(data)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert len(fig.axes) == 3
        ax_tlx, ax_borg, ax_sus = fig.axes

        # Panel A: 6 NASA-TLX subscales x 3 mechanisms = 18 grouped bars + non-overlapping legend
        assert len(ax_tlx.get_xticklabels()) == 6
        assert len(ax_tlx.patches) == 18
        tlx_sig = [
            t.get_text() for t in ax_tlx.texts if t.get_text() in {"*", "**", "***", "ns", "N/A"}
        ]
        assert len(tlx_sig) == 6
        tlx_legend = ax_tlx.get_legend()
        assert tlx_legend is not None
        leg_box = tlx_legend.get_window_extent(renderer=renderer)
        for bar_patch in ax_tlx.patches:
            assert not leg_box.overlaps(bar_patch.get_window_extent(renderer=renderer))

        # Panel B: ΔBorg CR10 has 3 pairwise significance annotations & 3 scatter collections
        borg_sig = [
            t.get_text() for t in ax_borg.texts if t.get_text() in {"*", "**", "***", "ns", "N/A"}
        ]
        assert len(borg_sig) == 3
        assert len(ax_borg.collections) >= 3

        # Panel C: Session-level SUS deduplicates 36 CSV rows -> 12 unique participant points
        assert len(ax_sus.collections) == 1
        assert len(ax_sus.collections[0].get_offsets()) == 12
        sus_texts = " ".join(t.get_text() for t in ax_sus.texts)
        assert "N = 12" in sus_texts
        assert "68" in sus_texts and "80" in sus_texts

        # Footnote distinguishes Panel (A) Friedman omnibus vs Panel (B) Wilcoxon + Bonferroni
        footnote_text = " ".join(t.get_text() for t in fig.texts)
        assert "Panel (A)" in footnote_text and "Panel (B)" in footnote_text
        for fn in fig.texts:
            fn_box = fn.get_window_extent(renderer=renderer)
            assert not fn_box.overlaps(ax_borg.xaxis.get_tightbbox(renderer=renderer))
            assert not fn_box.overlaps(ax_sus.xaxis.get_tightbbox(renderer=renderer))
    finally:
        plt.close(fig)


def test_generate_hci_plots_and_cli_end_to_end_pipeline_27_28_29(tmp_path: Path) -> None:
    pm_csv, ct_csv, stats_json = _run_pipeline_27_28(tmp_path, num_participants=12, seed=42)

    api_out = tmp_path / "api_figs"
    result = generate_hci_plots(pm_csv, ct_csv, stats_json, api_out, dpi=300)
    assert result.participant_count == 12
    assert result.dpi == 300
    _assert_300dpi_pair(result.fig1_png, result.fig1_pdf, "fig1_hci_metrics_comparison")
    _assert_300dpi_pair(result.fig2_png, result.fig2_pdf, "fig2_interaction_stroke_type")
    _assert_300dpi_pair(result.fig3_png, result.fig3_pdf, "fig3_subjective_nasa_tlx_borg")

    # Headless CLI subprocess invocation (CI-like DISPLAY="" & QT_QPA_PLATFORM="offscreen")
    cli_out = tmp_path / "cli_figs"
    env = dict(os.environ)
    env["DISPLAY"] = ""
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "airwriting.experiment.plots",
            "--participant-mechanism",
            str(pm_csv),
            "--chartype",
            str(ct_csv),
            "--stats-json",
            str(stats_json),
            "--output-dir",
            str(cli_out),
            "--dpi",
            "300",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    for stem in (
        "fig1_hci_metrics_comparison",
        "fig2_interaction_stroke_type",
        "fig3_subjective_nasa_tlx_borg",
    ):
        _assert_300dpi_pair(cli_out / f"{stem}.png", cli_out / f"{stem}.pdf", stem)

    # Single-folder --input-dir convenience mode works when all 3 files share a folder
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "by_participant_mechanism.csv").write_text(
        pm_csv.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (bundle_dir / "by_participant_mechanism_chartype.csv").write_text(
        ct_csv.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (bundle_dir / "stats_results.json").write_text(
        stats_json.read_text(encoding="utf-8"), encoding="utf-8"
    )
    bundle_out = tmp_path / "bundle_figs"
    assert main(["--input-dir", str(bundle_dir), "--output-dir", str(bundle_out)]) == 0
    assert (bundle_out / "fig1_hci_metrics_comparison.png").exists()
    assert (bundle_out / "fig2_interaction_stroke_type.png").exists()
    assert (bundle_out / "fig3_subjective_nasa_tlx_borg.png").exists()

    # Error exit codes (DPI < 300, missing file, missing inputs)
    assert (
        main(
            [
                "--input-dir",
                str(bundle_dir),
                "--output-dir",
                str(bundle_out),
                "--dpi",
                "150",
            ]
        )
        == 2
    )
    assert main(["--input-dir", str(tmp_path / "missing"), "--output-dir", str(bundle_out)]) == 2
    assert main(["--output-dir", str(bundle_out)]) == 2


def test_plots_edge_cases_all_zero_negative_borg_null_stats_and_no_ai_dependency(
    tmp_path: Path,
) -> None:
    # 1. plots.py must stay strictly decoupled from AI models (#22) and UI/PyQt6.
    plots_src = (
        Path(__file__).resolve().parents[1] / "src" / "airwriting" / "experiment" / "plots.py"
    )
    tree = ast.parse(plots_src.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module)
    for forbidden_prefix in (
        "torch",
        "torchvision",
        "PyQt6",
        "airwriting.recognition",
        "airwriting.ui",
    ):
        assert not any(
            name == forbidden_prefix or name.startswith(forbidden_prefix + ".")
            for name in imported_roots
        ), f"Unexpected import of {forbidden_prefix} in plots.py"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, matplotlib; import airwriting.experiment.plots; "
                "assert matplotlib.get_backend().lower() == 'agg'; "
                "forbidden = [m for m in ('torch', 'torchvision', 'airwriting.recognition', "
                "'airwriting.ui') if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
                "assert not forbidden, f'Forbidden runtime imports loaded: {forbidden}'"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    # 2. All-zero metrics, negative delta_borg, blank cell, null JSON sub-blocks, and alpha=0.01
    raw_dir = tmp_path / "raw"
    agg_dir = tmp_path / "agg"
    stats_dir = tmp_path / "stats"
    generate_synthetic_dataset(raw_dir, num_participants=12, seed=7)
    agg = aggregate_experiment_data(raw_dir, agg_dir)

    with agg.participant_mechanism_path.open("r", encoding="utf-8", newline="") as handle:
        pm_rows = list(csv.DictReader(handle))
        pm_fields = list(pm_rows[0])
    for idx, row in enumerate(pm_rows):
        row["false_start_total"] = "0"
        row["delta_borg"] = "-1.5" if row["mechanism"] == "M3" else "2.0"
        if idx == 0:
            row["success_stroke_time_mean_s"] = ""
    with agg.participant_mechanism_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pm_fields)
        writer.writeheader()
        writer.writerows(pm_rows)

    with agg.chartype_path.open("r", encoding="utf-8", newline="") as handle:
        ct_rows = list(csv.DictReader(handle))
        ct_fields = list(ct_rows[0])
    for row in ct_rows:
        row["false_end_total"] = "0"
    with agg.chartype_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ct_fields)
        writer.writeheader()
        writer.writerows(ct_rows)

    stats_res = analyze_experiment(agg.participant_mechanism_path, agg.chartype_path, alpha=0.01)
    stats_json, _, _ = write_stats_reports(stats_res, stats_dir)

    # Simulate null friedman / null descriptive sub-objects in stats_results.json (must not crash)
    patched_stats = json.loads(stats_json.read_text(encoding="utf-8"))
    patched_stats["research_questions"]["rq3"]["metrics"]["nasa_mental"]["friedman"] = None
    patched_stats["research_questions"]["rq3"]["metrics"]["sus_score"]["descriptive"] = None
    stats_json.write_text(json.dumps(patched_stats), encoding="utf-8")

    out_dir = tmp_path / "edge_figs"
    res = generate_hci_plots(
        agg.participant_mechanism_path,
        agg.chartype_path,
        stats_json,
        out_dir,
        dpi=300,
    )
    _assert_300dpi_pair(res.fig1_png, res.fig1_pdf, "fig1_hci_metrics_comparison")
    _assert_300dpi_pair(res.fig2_png, res.fig2_pdf, "fig2_interaction_stroke_type")
    _assert_300dpi_pair(res.fig3_png, res.fig3_pdf, "fig3_subjective_nasa_tlx_borg")
