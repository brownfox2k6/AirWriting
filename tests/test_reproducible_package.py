"""End-to-end reproducibility, privacy, and packaging checks for Issue #30."""

from __future__ import annotations

import re
from pathlib import Path

from PyQt6.QtCore import QCoreApplication

from airwriting.config import load_config, validate_config
from airwriting.core.trajectory import load_sample, validate_sample
from airwriting.experiment.aggregate import aggregate_experiment_data
from airwriting.experiment.aggregate import main as aggregate_main
from airwriting.experiment.plots import main as plots_main
from airwriting.experiment.stats import main as stats_main
from airwriting.recognition.ai_plots import load_benchmark_report
from airwriting.recognition.ai_plots import main as ai_plots_main
from airwriting.recognition.dataset import main as dataset_main
from airwriting.recognition.dataset import scan_and_validate_dataset
from airwriting.recognition.factory import create_recognizer
from airwriting.recognition.renderer import RenderConfig, render_trajectory_image
from airwriting.recognition.renderer import main as renderer_main
from airwriting.ui.lab_lookup import LabCatalog
from airwriting.ui.main_window import AppMode, MainWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "data" / "samples"
TRAJECTORIES_DIR = SAMPLES_DIR / "trajectories"
EXPERIMENT_DIR = SAMPLES_DIR / "experiment"
AI_BENCHMARK_JSON = SAMPLES_DIR / "ai_benchmark" / "benchmark_sample.json"

_FORBIDDEN_SAMPLE_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".gif",
        ".webp",
        ".tif",
        ".tiff",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
    }
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:[\s.-]?\d){8,10}(?!\d)")


def test_locked_default_config_catalog_and_dollar_p_recognizer() -> None:
    config = load_config()
    validate_config(config)

    assert len(config.characters.all_labels) == 36
    assert set(config.characters.all_labels) == {
        *(str(d) for d in range(10)),
        *(chr(c) for c in range(ord("A"), ord("Z") + 1)),
    }

    eval_chars = config.experiment.evaluation_characters
    assert len(eval_chars) == 16
    single_count = sum(1 for ch in eval_chars if config.characters.char_type(ch) == "single")
    multi_count = sum(1 for ch in eval_chars if config.characters.char_type(ch) == "multi")
    assert single_count == 8
    assert multi_count == 8

    assert (config.roi.x_min, config.roi.y_min, config.roi.x_max, config.roi.y_max) == (
        0.15,
        0.15,
        0.85,
        0.85,
    )
    assert config.one_euro.enabled is True
    assert (config.one_euro.min_cutoff, config.one_euro.beta, config.one_euro.d_cutoff) == (
        1.0,
        0.05,
        1.0,
    )
    assert (
        config.m1_dwell.dwell_start_s,
        config.m1_dwell.dwell_end_s,
        config.m1_dwell.dwell_radius,
        config.m1_dwell.commit_timeout_s,
    ) == (0.45, 0.45, 0.03, 1.1)
    assert (
        config.m2_gesture.debounce_s,
        config.m2_gesture.commit_hold_s,
        config.m2_gesture.commit_timeout_s,
    ) == (0.18, 0.45, 0.95)
    assert (config.m3_spacebar.commit_timeout_s, config.m3_spacebar.use_timeout_commit) == (
        1.0,
        False,
    )
    assert config.recognition.active_model == "mobilenet_v3"
    assert config.recognition.confidence_threshold == 0.7
    assert config.recognition.top_k == 3

    catalog = LabCatalog.from_json()
    assert len(catalog.records) == 46

    recognizer = create_recognizer(config)
    sample_zero_path = next(TRAJECTORIES_DIR.rglob("0_*.json"))
    sample = load_sample(sample_zero_path, config=config)
    preds = recognizer.predict_top_k(sample, k=config.recognition.top_k)
    assert len(preds) == 3
    assert preds[0].label == "0"


def test_anonymous_36_trajectory_samples_pass_validation_dataset_cli_and_renderer(
    tmp_path: Path,
) -> None:
    config = load_config()
    assert TRAJECTORIES_DIR.is_dir()

    json_files = sorted(TRAJECTORIES_DIR.rglob("*.json"))
    assert len(json_files) == 36

    report = scan_and_validate_dataset(TRAJECTORIES_DIR, config)
    assert report.sample_count == 36
    assert report.invalid_files == ()
    assert report.missing_classes == ()
    assert {entry.writer_id for entry in report.valid_entries} == {"W01", "W02", "W03"}

    assert dataset_main(["--data-dir", str(TRAJECTORIES_DIR), "--validate-only"]) == 0

    render_cfg = RenderConfig(image_size=64)
    for path in json_files:
        sample = load_sample(path, config=config)
        validate_sample(sample, config=config)
        assert sample.num_strokes == config.characters.expected_strokes(sample.label)
        img = render_trajectory_image(sample, render_cfg)
        assert img.shape == (64, 64, 3)
        assert img.max() > 0

    preview_png = tmp_path / "preview_36_chars.png"
    assert (
        renderer_main(
            [
                "--data-dir",
                str(TRAJECTORIES_DIR),
                "--output",
                str(preview_png),
                "--size",
                "48",
            ]
        )
        == 0
    )
    assert preview_png.is_file() and preview_png.stat().st_size > 0


def test_hci_experiment_sample_runs_strict_aggregate_stats_and_plots_cli(tmp_path: Path) -> None:
    for filename in ("telemetry.csv", "block_questionnaires.csv", "session_summary.csv"):
        assert (EXPERIMENT_DIR / filename).is_file()

    agg_dir = tmp_path / "aggregated"
    assert (
        aggregate_main(
            ["--input-dir", str(EXPERIMENT_DIR), "--output-dir", str(agg_dir), "--strict"]
        )
        == 0
    )
    pm_csv = agg_dir / "by_participant_mechanism.csv"
    ct_csv = agg_dir / "by_participant_mechanism_chartype.csv"
    assert pm_csv.is_file() and ct_csv.is_file()

    # Verify aggregated counts & zero integrity issues via Python API into a separate dir
    agg_check = aggregate_experiment_data(EXPERIMENT_DIR, tmp_path / "agg_check")
    assert agg_check.participant_count == 12
    assert agg_check.official_trial_count == 576
    assert agg_check.issues == ()

    stats_dir = tmp_path / "stats"
    assert (
        stats_main(
            [
                "--participant-mechanism",
                str(pm_csv),
                "--chartype",
                str(ct_csv),
                "--output-dir",
                str(stats_dir),
            ]
        )
        == 0
    )
    stats_json = stats_dir / "stats_results.json"
    for name in ("stats_results.json", "results_tables.md", "results_tables.tex"):
        target = stats_dir / name
        assert target.is_file() and target.stat().st_size > 0

    figs_dir = tmp_path / "figures"
    assert (
        plots_main(
            [
                "--participant-mechanism",
                str(pm_csv),
                "--chartype",
                str(ct_csv),
                "--stats-json",
                str(stats_json),
                "--output-dir",
                str(figs_dir),
                "--dpi",
                "300",
            ]
        )
        == 0
    )
    for stem in (
        "fig1_hci_metrics_comparison",
        "fig2_interaction_stroke_type",
        "fig3_subjective_nasa_tlx_borg",
    ):
        for ext in (".png", ".pdf"):
            fig_path = figs_dir / f"{stem}{ext}"
            assert fig_path.is_file() and fig_path.stat().st_size > 0


def test_ai_benchmark_sample_runs_ai_plots_cli_headless(tmp_path: Path) -> None:
    assert AI_BENCHMARK_JSON.is_file()
    report = load_benchmark_report(AI_BENCHMARK_JSON)
    assert len(report["class_labels"]) == 36
    assert set(report["models"].keys()) == {"dollar_p", "mobilenet_v3"}

    out_dir = tmp_path / "ai_figures"
    assert (
        ai_plots_main(
            [
                "--input",
                str(AI_BENCHMARK_JSON),
                "--output-dir",
                str(out_dir),
                "--dpi",
                "300",
            ]
        )
        == 0
    )
    for stem in ("fig4_ai_confusion_matrix_36", "fig5_ai_benchmark_comparison"):
        for ext in (".png", ".pdf"):
            fig_path = out_dir / f"{stem}{ext}"
            assert fig_path.is_file() and fig_path.stat().st_size > 0


def test_samples_directory_enforces_privacy_and_size_budget() -> None:
    assert SAMPLES_DIR.is_dir()
    files = [p for p in SAMPLES_DIR.rglob("*") if p.is_file()]
    assert len(list(TRAJECTORIES_DIR.rglob("*.json"))) == 36
    assert len(list(EXPERIMENT_DIR.glob("*.csv"))) == 3
    assert AI_BENCHMARK_JSON.is_file()

    total_bytes = 0
    for path in files:
        assert path.suffix.lower() not in _FORBIDDEN_SAMPLE_EXTENSIONS, f"Forbidden file: {path}"
        total_bytes += path.stat().st_size
        content = path.read_text(encoding="utf-8")
        assert _EMAIL_RE.search(content) is None, f"Email-like PII found in {path}"
        assert _PHONE_RE.search(content) is None, f"Phone-like PII found in {path}"

    assert total_bytes < 512 * 1024


def test_main_window_headless_smoke_across_all_three_modes(qt_app: QCoreApplication) -> None:
    config = load_config()
    window = MainWindow(config, auto_start=False)
    try:
        assert window.app_mode is AppMode.DEMO
        assert len(window.lab_catalog.records) == 46
        assert window.recognizer is not None

        window.set_app_mode(AppMode.DATA_COLLECTOR)
        assert window.app_mode is AppMode.DATA_COLLECTOR

        window.set_app_mode(AppMode.EXPERIMENT_RUNNER)
        assert window.app_mode is AppMode.EXPERIMENT_RUNNER

        window.set_app_mode(AppMode.DEMO)
        assert window.app_mode is AppMode.DEMO
        qt_app.processEvents()
    finally:
        window.close()
        qt_app.processEvents()
