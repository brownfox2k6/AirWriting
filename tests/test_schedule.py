"""Unit tests for the balanced within-subjects experiment schedule generator."""

from __future__ import annotations

import itertools
import os
import random
import subprocess
import sys
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any, cast

import pytest

from airwriting.config import CharacterSetConfig, ExperimentConfig, load_config
from airwriting.experiment import (
    BALANCED_PERMUTATIONS,
    CodeBlock,
    MechanismBlockSchedule,
    ParticipantSchedule,
    generate_participant_schedule,
)


def _subprocess_env_with_src(*, extra: dict[str, str] | None = None) -> dict[str, str]:
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing}" if existing else src_root
    if extra:
        env.update(extra)
    return env


def test_schedule_module_has_no_pyqt6_dependency() -> None:
    """Schedule generation must remain pure Python and headless-testable."""
    src_path = (
        Path(__file__).resolve().parents[1] / "src" / "airwriting" / "experiment" / "schedule.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ast, importlib.util, pathlib, sys; "
                "sys.modules['PyQt6'] = None; "
                f"p = pathlib.Path({str(src_path)!r}); "
                "tree = ast.parse(p.read_text(encoding='utf-8')); "
                "imports = [n.module for n in ast.walk(tree) "
                "if isinstance(n, ast.ImportFrom) and n.module] "
                "+ [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]; "
                "assert not any(m.startswith('PyQt6') for m in imports), imports; "
                "spec = importlib.util.spec_from_file_location('standalone_schedule', p); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['standalone_schedule'] = mod; "
                "spec.loader.exec_module(mod); "
                "sched = mod.generate_participant_schedule('P01'); "
                "assert sched.participant_id == 'P01'; "
                "assert sys.modules.get('PyQt6') is None"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env_with_src(),
    )
    assert proc.returncode == 0, proc.stderr


def test_balanced_permutations_cover_all_six_mechanism_orders() -> None:
    """BALANCED_PERMUTATIONS must contain all 6 distinct permutations of M1, M2, M3."""
    expected = set(itertools.permutations(("M1", "M2", "M3")))
    assert len(BALANCED_PERMUTATIONS) == 6
    assert set(BALANCED_PERMUTATIONS) == expected


def test_p01_to_p12_counterbalance_each_permutation_exactly_twice() -> None:
    """Across P01..P12, each of the 6 permutations and order groups 1..6 appears twice."""
    schedules = [generate_participant_schedule(f"P{i:02d}") for i in range(1, 13)]

    order_counts = Counter(schedule.mechanism_order for schedule in schedules)
    group_counts = Counter(schedule.order_group for schedule in schedules)

    assert len(order_counts) == 6
    assert set(order_counts.keys()) == set(BALANCED_PERMUTATIONS)
    assert all(count == 2 for count in order_counts.values())

    assert set(group_counts.keys()) == {1, 2, 3, 4, 5, 6}
    assert all(count == 2 for count in group_counts.values())

    for schedule in schedules:
        assert schedule.mechanism_order == BALANCED_PERMUTATIONS[schedule.order_group - 1]
        assert tuple(block.mechanism for block in schedule.blocks) == schedule.mechanism_order
        assert tuple(block.block_index for block in schedule.blocks) == (1, 2, 3)


def test_every_block_covers_all_16_evaluation_chars_and_balances_stroke_types() -> None:
    """Each block of P01..P12 covers all 16 evaluation chars with 2 single + 2 multi per code."""
    config = load_config()
    expected_eval_set = set(config.experiment.evaluation_characters)
    assert len(expected_eval_set) == 16

    for idx in range(1, 13):
        pid = f"P{idx:02d}"
        schedule = generate_participant_schedule(pid, config=config)
        assert schedule.participant_id == pid
        assert len(schedule.blocks) == 3

        block_code_sequences: list[tuple[tuple[str, ...], ...]] = []
        for block in schedule.blocks:
            # Warm-up: 4 unique evaluation characters, 2 single + 2 multi.
            assert len(block.warmup_chars) == 4
            assert len(set(block.warmup_chars)) == 4
            assert set(block.warmup_chars).issubset(expected_eval_set)
            warmup_types = Counter(config.characters.char_type(ch) for ch in block.warmup_chars)
            assert warmup_types == {"single": 2, "multi": 2}

            # Main codes: 4 codes x 4 chars covering the exact 16 evaluation chars.
            assert len(block.codes) == 4
            assert tuple(code.code_index for code in block.codes) == (1, 2, 3, 4)

            all_block_chars: list[str] = []
            for code in block.codes:
                assert len(code.chars) == 4
                assert len(set(code.chars)) == 4
                code_types = Counter(config.characters.char_type(ch) for ch in code.chars)
                assert code_types == {"single": 2, "multi": 2}
                all_block_chars.extend(code.chars)

            assert len(all_block_chars) == 16
            assert set(all_block_chars) == expected_eval_set
            block_code_sequences.append(tuple(code.chars for code in block.codes))

        # Order of codes must differ across the 3 mechanism blocks for the same participant.
        assert len(set(block_code_sequences)) == 3


def test_deterministic_generation_and_isolated_global_random_state() -> None:
    """Repeated calls for the same participant are identical and leave global random untouched."""
    random.seed(12345)
    expected_next_global = random.getstate()

    first = generate_participant_schedule("P05")
    state_after_first = random.getstate()

    # Mutate global RNG wildly before generating again.
    random.seed(999999)
    _ = [random.random() for _ in range(50)]

    second = generate_participant_schedule("P05")

    assert first == second
    assert state_after_first == expected_next_global


def test_deterministic_across_processes_and_pythonhashseed() -> None:
    """Schedule output must not depend on PYTHONHASHSEED across separate processes."""
    src_path = (
        Path(__file__).resolve().parents[1] / "src" / "airwriting" / "experiment" / "schedule.py"
    )
    script = (
        "import dataclasses, importlib.util, json, pathlib, sys; "
        f"p = pathlib.Path({str(src_path)!r}); "
        "spec = importlib.util.spec_from_file_location('standalone_schedule', p); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['standalone_schedule'] = mod; "
        "spec.loader.exec_module(mod); "
        "print(json.dumps(dataclasses.asdict(mod.generate_participant_schedule('P05'))))"
    )
    outputs: list[str] = []
    for hash_seed in ("1", "42"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            env=_subprocess_env_with_src(extra={"PYTHONHASHSEED": hash_seed}),
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(proc.stdout.strip())

    assert outputs[0] == outputs[1]


def test_pilot_p00_and_extended_p13_plus_are_supported() -> None:
    """Pilot participant P00 and expanded cohort IDs (P13, P100) generate valid schedules."""
    config = load_config()
    expected_eval_set = set(config.experiment.evaluation_characters)

    for pid in ("P00", "P13", "P14", "P100"):
        schedule = generate_participant_schedule(pid, config=config)
        assert schedule.participant_id == pid
        assert 1 <= schedule.order_group <= 6
        assert schedule.mechanism_order == BALANCED_PERMUTATIONS[schedule.order_group - 1]
        assert len(schedule.blocks) == 3
        for block in schedule.blocks:
            assert len(block.warmup_chars) == 4
            assert len(block.codes) == 4
            block_chars = [ch for code in block.codes for ch in code.chars]
            assert set(block_chars) == expected_eval_set

    # Pilot P00 uses canonical order group 1, and P13 wraps cleanly to order group 1.
    pilot = generate_participant_schedule("P00")
    assert pilot.order_group == 1
    assert pilot.mechanism_order == BALANCED_PERMUTATIONS[0]

    extended = generate_participant_schedule("P13")
    assert extended.order_group == 1
    assert extended.mechanism_order == BALANCED_PERMUTATIONS[0]


def test_respects_custom_config_evaluation_characters_instead_of_all_labels() -> None:
    """Scheduler reads config.experiment.evaluation_characters, not all_labels."""
    base = load_config()
    custom_eval = ("0", "1", "7", "G", "B", "D", "F", "P")  # 4 single + 4 multi
    custom_config = replace(
        base,
        experiment=ExperimentConfig(
            evaluation_characters=custom_eval,
            max_attempts_per_char=base.experiment.max_attempts_per_char,
            rest_duration_s=base.experiment.rest_duration_s,
            false_end_break_s=base.experiment.false_end_break_s,
        ),
    )

    schedule = generate_participant_schedule("P03", config=custom_config)
    for block in schedule.blocks:
        assert set(block.warmup_chars).issubset(set(custom_eval))
        assert len(block.codes) == 2
        block_chars = [ch for code in block.codes for ch in code.chars]
        assert set(block_chars) == set(custom_eval)
        for code in block.codes:
            counts = Counter(custom_config.characters.char_type(ch) for ch in code.chars)
            assert counts == {"single": 2, "multi": 2}

    # Minimal 4-character pool (2 single + 2 multi -> 1 code/block) still yields 3 distinct blocks.
    minimal_eval = ("2", "3", "4", "5")
    minimal_config = replace(
        base,
        experiment=replace(base.experiment, evaluation_characters=minimal_eval),
    )
    minimal_schedule = generate_participant_schedule("P04", config=minimal_config)
    minimal_signatures = [tuple(c.chars for c in b.codes) for b in minimal_schedule.blocks]
    assert len(set(minimal_signatures)) == 3
    for block in minimal_schedule.blocks:
        assert len(block.codes) == 1
        assert set(block.codes[0].chars) == set(minimal_eval)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        "01",
        "P",
        "P0",
        "P1",
        "P000",
        "P001",
        "p01",
        "A01",
        "P-01",
        "P01 ",
        " P01",
        "P01\n",
        "P01A",
        "P01_extra",
        "P\u0660\u0661",
    ],
)
def test_invalid_participant_id_raises_value_error(bad_id: str) -> None:
    """Empty or malformed participant IDs must be rejected with ValueError."""
    with pytest.raises(ValueError):
        generate_participant_schedule(bad_id)


@pytest.mark.parametrize("bad_non_str", [None, 1, ["P01"]])
def test_non_string_participant_id_raises_value_error(bad_non_str: Any) -> None:
    """Non-string participant IDs must be rejected with ValueError."""
    with pytest.raises(ValueError):
        generate_participant_schedule(cast(str, bad_non_str))


def test_unbalanced_or_invalid_evaluation_characters_raises_value_error() -> None:
    """Config whose evaluation_characters cannot form 2-single+2-multi codes must fail clearly."""
    base = load_config()

    # Empty evaluation_characters.
    empty_config = replace(
        base,
        experiment=replace(base.experiment, evaluation_characters=()),
    )
    with pytest.raises(ValueError, match="empty"):
        generate_participant_schedule("P01", config=empty_config)

    # Odd count of single/multi (3 single + 3 multi).
    odd_config = replace(
        base,
        experiment=replace(base.experiment, evaluation_characters=("2", "3", "6", "4", "5", "A")),
    )
    with pytest.raises(ValueError, match="even"):
        generate_participant_schedule("P01", config=odd_config)

    # Unequal single vs multi (4 single + 2 multi).
    unequal_config = replace(
        base,
        experiment=replace(base.experiment, evaluation_characters=("2", "3", "6", "8", "4", "5")),
    )
    with pytest.raises(ValueError, match="equal"):
        generate_participant_schedule("P01", config=unequal_config)

    # Duplicate label in evaluation_characters.
    dup_config = replace(
        base,
        experiment=replace(base.experiment, evaluation_characters=("2", "2", "4", "5")),
    )
    with pytest.raises(ValueError, match="duplicate"):
        generate_participant_schedule("P01", config=dup_config)

    # Unknown label not in characters.expected_strokes_map.
    unknown_config = replace(
        base,
        characters=CharacterSetConfig(expected_strokes_map={"2": 1, "3": 1, "4": 2, "5": 2}),
        experiment=replace(base.experiment, evaluation_characters=("2", "3", "4", "Z")),
    )
    with pytest.raises(ValueError, match="unknown"):
        generate_participant_schedule("P01", config=unknown_config)


def test_schedule_dataclasses_are_frozen_and_validate_invariants() -> None:
    """Exported schedule dataclasses must be immutable and enforce structural invariants."""
    code = CodeBlock(code_index=1, chars=("2", "3", "4", "5"))
    block_m1 = MechanismBlockSchedule(
        mechanism="M1",
        block_index=1,
        warmup_chars=("2", "3", "4", "5"),
        codes=(code,),
    )
    block_m2 = MechanismBlockSchedule(
        mechanism="M2",
        block_index=2,
        warmup_chars=("2", "3", "4", "5"),
        codes=(CodeBlock(code_index=1, chars=("3", "2", "5", "4")),),
    )
    block_m3 = MechanismBlockSchedule(
        mechanism="M3",
        block_index=3,
        warmup_chars=("2", "3", "4", "5"),
        codes=(CodeBlock(code_index=1, chars=("4", "2", "5", "3")),),
    )
    schedule = ParticipantSchedule(
        participant_id="P01",
        order_group=1,
        mechanism_order=("M1", "M2", "M3"),
        blocks=(block_m1, block_m2, block_m3),
    )

    with pytest.raises(FrozenInstanceError):
        schedule.order_group = 2  # type: ignore[misc]

    with pytest.raises(ValueError):
        CodeBlock(code_index=0, chars=("2", "3", "4", "5"))
    with pytest.raises(ValueError):
        CodeBlock(code_index=True, chars=("2", "3", "4", "5"))
    with pytest.raises(ValueError):
        CodeBlock(code_index=1, chars=("2", "3", "4"))
    with pytest.raises(ValueError):
        MechanismBlockSchedule(
            mechanism="M4",
            block_index=1,
            warmup_chars=("2", "3", "4", "5"),
            codes=(code,),
        )
    with pytest.raises(ValueError, match="duplicate"):
        MechanismBlockSchedule(
            mechanism="M1",
            block_index=1,
            warmup_chars=("2", "3", "4", "5"),
            codes=(
                CodeBlock(code_index=1, chars=("2", "3", "4", "5")),
                CodeBlock(code_index=2, chars=("2", "6", "A", "E")),
            ),
        )
    with pytest.raises(ValueError):
        ParticipantSchedule(
            participant_id="P01",
            order_group=7,
            mechanism_order=("M1", "M2", "M3"),
            blocks=schedule.blocks,
        )
    with pytest.raises(ValueError):
        ParticipantSchedule(
            participant_id="P01",
            order_group=True,
            mechanism_order=("M1", "M2", "M3"),
            blocks=schedule.blocks,
        )
    with pytest.raises(ValueError, match="mechanism_order"):
        ParticipantSchedule(
            participant_id="P01",
            order_group=1,
            mechanism_order=("M3", "M2", "M1"),
            blocks=schedule.blocks,
        )
    with pytest.raises(ValueError, match="does not match"):
        ParticipantSchedule(
            participant_id="P01",
            order_group=1,
            mechanism_order=("M1", "M2", "M3"),
            blocks=(
                block_m1,
                MechanismBlockSchedule(
                    mechanism="M3",
                    block_index=2,
                    warmup_chars=("2", "3", "4", "5"),
                    codes=(CodeBlock(code_index=1, chars=("3", "2", "5", "4")),),
                ),
                block_m3,
            ),
        )


def test_single_mechanism_schedule_m2_only_and_validation() -> None:
    """Single-mechanism schedule ('M2',) builds 1 block (4 warm-up + 16 formal chars)."""
    config = load_config()
    sched = generate_participant_schedule("P01", config=config, mechanisms=("M2",))
    assert sched.order_group == 1
    assert sched.mechanism_order == ("M2",)
    assert len(sched.blocks) == 1
    block = sched.blocks[0]
    assert block.mechanism == "M2"
    assert block.block_index == 1
    assert len(block.warmup_chars) == 4
    assert len(block.codes) == 4
    formal_chars = [ch for code in block.codes for ch in code.chars]
    assert len(formal_chars) == 16
    assert set(formal_chars) == set(config.experiment.evaluation_characters)

    for bad_mechs in ((), ("M2", "M2"), ("M4",), "M2"):
        with pytest.raises(ValueError):
            generate_participant_schedule(
                "P01",
                config=config,
                mechanisms=cast(Any, bad_mechs),
            )
