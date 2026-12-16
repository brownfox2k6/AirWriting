"""Deterministic within-subjects counterbalanced schedule generator (6 permutations x 4 codes)."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, cast

from airwriting.config import AppConfig, load_config

BALANCED_PERMUTATIONS: Final[tuple[tuple[str, str, str], ...]] = (
    ("M1", "M2", "M3"),
    ("M1", "M3", "M2"),
    ("M2", "M1", "M3"),
    ("M2", "M3", "M1"),
    ("M3", "M1", "M2"),
    ("M3", "M2", "M1"),
)

_VALID_MECHANISMS: Final[frozenset[str]] = frozenset({"M1", "M2", "M3"})
_PARTICIPANT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^P(0[0-9]|[1-9][0-9]+)\Z")
_CHARS_PER_CODE: Final[int] = 4
_SINGLE_PER_CODE: Final[int] = 2
_MULTI_PER_CODE: Final[int] = 2
_MAX_DISTINCT_BLOCK_ATTEMPTS: Final[int] = 64


def _require_non_bool_int_range(value: int, low: int, high: int | None, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be an integer {bound}, got {value!r}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be an integer [{low}, {high}], got {value!r}")
    return value


def _validate_char_tuple(chars: tuple[str, ...], expected_len: int, name: str) -> None:
    if not isinstance(chars, tuple) or len(chars) != expected_len:
        raise ValueError(f"{name} must be a tuple of {expected_len} character labels")
    for label in chars:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{name} contains an invalid character label: {label!r}")
    if len(set(chars)) != expected_len:
        raise ValueError(f"{name} must not contain duplicate character labels: {chars!r}")


def _parse_participant_id(participant_id: str) -> int:
    if not isinstance(participant_id, str):
        raise ValueError(f"participant_id must be a string, got {participant_id!r}")
    match = _PARTICIPANT_ID_PATTERN.match(participant_id)
    if match is None:
        raise ValueError(
            f"Invalid participant_id {participant_id!r}; expected 'P00', 'P01'..'P12', or 'P13+'"
        )
    return int(match.group(1))


@dataclass(frozen=True)
class CodeBlock:
    """One 4-character target code containing 2 single-stroke and 2 multi-stroke characters."""

    code_index: int
    chars: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_bool_int_range(self.code_index, 1, None, "code_index")
        _validate_char_tuple(self.chars, _CHARS_PER_CODE, "chars")


@dataclass(frozen=True)
class MechanismBlockSchedule:
    """Schedule for one mechanism block: 4 warm-up characters followed by balanced 4-char codes."""

    mechanism: str
    block_index: int
    warmup_chars: tuple[str, ...]
    codes: tuple[CodeBlock, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.mechanism, str) or self.mechanism not in _VALID_MECHANISMS:
            raise ValueError(
                f"mechanism must be one of {sorted(_VALID_MECHANISMS)}, got {self.mechanism!r}"
            )
        _require_non_bool_int_range(self.block_index, 1, 3, "block_index")
        _validate_char_tuple(self.warmup_chars, _CHARS_PER_CODE, "warmup_chars")
        if not isinstance(self.codes, tuple) or not self.codes:
            raise ValueError("codes must be a non-empty tuple of CodeBlock instances")
        seen_chars: set[str] = set()
        for expected_idx, code in enumerate(self.codes, start=1):
            if not isinstance(code, CodeBlock):
                raise ValueError(f"codes must contain CodeBlock instances, got {code!r}")
            if code.code_index != expected_idx:
                raise ValueError(
                    f"codes must have sequential code_index starting at 1; "
                    f"expected {expected_idx}, got {code.code_index}"
                )
            overlap = seen_chars.intersection(code.chars)
            if overlap:
                raise ValueError(f"codes contain duplicate character(s): {sorted(overlap)}")
            seen_chars.update(code.chars)


@dataclass(frozen=True)
class ParticipantSchedule:
    """Complete deterministic counterbalanced schedule for one participant."""

    participant_id: str
    order_group: int
    mechanism_order: tuple[str, ...]
    blocks: tuple[MechanismBlockSchedule, ...]

    def __post_init__(self) -> None:
        _parse_participant_id(self.participant_id)
        if not isinstance(self.mechanism_order, tuple) or not self.mechanism_order:
            raise ValueError("mechanism_order must be a non-empty tuple of mechanism IDs")
        for mech in self.mechanism_order:
            if not isinstance(mech, str) or mech not in _VALID_MECHANISMS:
                raise ValueError(
                    f"mechanism_order entries must be in {sorted(_VALID_MECHANISMS)}, got {mech!r}"
                )
        if len(set(self.mechanism_order)) != len(self.mechanism_order):
            raise ValueError(
                f"mechanism_order must not contain duplicates: {self.mechanism_order!r}"
            )
        if len(self.mechanism_order) == len(BALANCED_PERMUTATIONS[0]):
            _require_non_bool_int_range(
                self.order_group,
                1,
                len(BALANCED_PERMUTATIONS),
                "order_group",
            )
            expected_order = BALANCED_PERMUTATIONS[self.order_group - 1]
            if self.mechanism_order != expected_order:
                raise ValueError(
                    f"mechanism_order {self.mechanism_order!r} does not match "
                    f"order_group {self.order_group} ({expected_order!r})"
                )
        else:
            _require_non_bool_int_range(self.order_group, 1, 1, "order_group")
        if not isinstance(self.blocks, tuple) or len(self.blocks) != len(self.mechanism_order):
            raise ValueError(
                f"blocks must be a tuple of {len(self.mechanism_order)} "
                "MechanismBlockSchedule items"
            )
        for expected_idx, (block, expected_mech) in enumerate(
            zip(self.blocks, self.mechanism_order, strict=True),
            start=1,
        ):
            if not isinstance(block, MechanismBlockSchedule):
                raise ValueError(
                    f"blocks must contain MechanismBlockSchedule instances, got {block!r}"
                )
            if block.block_index != expected_idx:
                raise ValueError(
                    f"blocks must have sequential block_index 1..{len(self.mechanism_order)}; "
                    f"expected {expected_idx}, got {block.block_index}"
                )
            if block.mechanism != expected_mech:
                raise ValueError(
                    f"block {expected_idx} mechanism {block.mechanism!r} does not match "
                    f"mechanism_order entry {expected_mech!r}"
                )


def _partition_evaluation_characters(
    config: AppConfig,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    eval_chars = config.experiment.evaluation_characters
    if not eval_chars:
        raise ValueError("config.experiment.evaluation_characters must not be empty")
    if len(set(eval_chars)) != len(eval_chars):
        raise ValueError("config.experiment.evaluation_characters must not contain duplicates")

    expected_map = config.characters.expected_strokes_map
    unknown = [ch for ch in eval_chars if ch not in expected_map]
    if unknown:
        raise ValueError(
            f"config.experiment.evaluation_characters contains unknown label(s): {unknown}"
        )

    single_chars = tuple(ch for ch in eval_chars if config.characters.char_type(ch) == "single")
    multi_chars = tuple(ch for ch in eval_chars if config.characters.char_type(ch) == "multi")

    if len(single_chars) != len(multi_chars):
        raise ValueError(
            "config.experiment.evaluation_characters must contain an equal number of "
            f"single-stroke ({len(single_chars)}) and multi-stroke ({len(multi_chars)}) characters"
        )
    if len(single_chars) < _SINGLE_PER_CODE or len(single_chars) % _SINGLE_PER_CODE != 0:
        raise ValueError(
            "config.experiment.evaluation_characters must contain an even count (>= 2) of "
            f"single-stroke and multi-stroke characters, got {len(single_chars)} each"
        )
    return single_chars, multi_chars


def _make_block_rng(participant_id: str, mechanism: str, salt: int = 0) -> random.Random:
    payload = f"airwriting-schedule-v1:{participant_id}:{mechanism}:{salt}".encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return random.Random(seed)


def _build_mechanism_block(
    participant_id: str,
    mechanism: str,
    block_index: int,
    single_chars: tuple[str, ...],
    multi_chars: tuple[str, ...],
    *,
    salt: int = 0,
) -> MechanismBlockSchedule:
    rng = _make_block_rng(participant_id, mechanism, salt=salt)

    warmup_list = [
        *rng.sample(single_chars, _SINGLE_PER_CODE),
        *rng.sample(multi_chars, _MULTI_PER_CODE),
    ]
    rng.shuffle(warmup_list)

    shuffled_single = list(single_chars)
    shuffled_multi = list(multi_chars)
    rng.shuffle(shuffled_single)
    rng.shuffle(shuffled_multi)

    num_codes = len(single_chars) // _SINGLE_PER_CODE
    codes: list[CodeBlock] = []
    for idx in range(num_codes):
        start = idx * _SINGLE_PER_CODE
        code_chars = [
            *shuffled_single[start : start + _SINGLE_PER_CODE],
            *shuffled_multi[start : start + _MULTI_PER_CODE],
        ]
        rng.shuffle(code_chars)
        codes.append(CodeBlock(code_index=idx + 1, chars=tuple(code_chars)))

    return MechanismBlockSchedule(
        mechanism=mechanism,
        block_index=block_index,
        warmup_chars=tuple(warmup_list),
        codes=tuple(codes),
    )


def generate_participant_schedule(
    participant_id: str,
    config: AppConfig | None = None,
    *,
    mechanisms: Sequence[str] | None = None,
) -> ParticipantSchedule:
    """Generate a deterministic schedule for ``participant_id``.

    By default (``mechanisms=None``), maps ``P01..P12`` evenly across all 6 permutations of
    ``("M1", "M2", "M3")`` (2 participants per permutation), supports pilot ``P00`` (order
    group 1) and extended cohorts ``P13+``, and partitions
    ``config.experiment.evaluation_characters`` into balanced 4-character codes (2 single-stroke
    + 2 multi-stroke each) plus a separate 4-character warm-up set per mechanism block.
    When ``mechanisms`` is provided (e.g., ``("M2",)``), generates blocks only for those
    distinct mechanisms in the given order.
    """
    participant_num = _parse_participant_id(participant_id)
    app_config = load_config() if config is None else config
    single_chars, multi_chars = _partition_evaluation_characters(app_config)

    if mechanisms is None:
        perm_index = (
            0 if participant_num == 0 else (participant_num - 1) % len(BALANCED_PERMUTATIONS)
        )
        order_group = perm_index + 1
        mechanism_order: tuple[str, ...] = BALANCED_PERMUTATIONS[perm_index]
    else:
        if (
            isinstance(mechanisms, (str, bytes))
            or not isinstance(mechanisms, Sequence)
            or not mechanisms
        ):
            raise ValueError("mechanisms must be a non-empty sequence of mechanism IDs")
        for mech in mechanisms:
            if not isinstance(mech, str) or mech not in _VALID_MECHANISMS:
                raise ValueError(
                    f"mechanisms entries must be in {sorted(_VALID_MECHANISMS)}, got {mech!r}"
                )
        if len(set(mechanisms)) != len(mechanisms):
            raise ValueError(f"mechanisms must not contain duplicates: {tuple(mechanisms)!r}")
        mechanism_order = tuple(mechanisms)
        if len(mechanism_order) == len(BALANCED_PERMUTATIONS[0]):
            order_group = (
                BALANCED_PERMUTATIONS.index(cast(tuple[str, str, str], mechanism_order)) + 1
            )
        else:
            order_group = 1

    blocks: list[MechanismBlockSchedule] = []
    seen_code_sequences: set[tuple[tuple[str, ...], ...]] = set()
    for block_index, mechanism in enumerate(mechanism_order, start=1):
        chosen_block: MechanismBlockSchedule | None = None
        for salt in range(_MAX_DISTINCT_BLOCK_ATTEMPTS):
            candidate = _build_mechanism_block(
                participant_id=participant_id,
                mechanism=mechanism,
                block_index=block_index,
                single_chars=single_chars,
                multi_chars=multi_chars,
                salt=salt,
            )
            signature = tuple(code.chars for code in candidate.codes)
            if signature not in seen_code_sequences:
                seen_code_sequences.add(signature)
                chosen_block = candidate
                break
        if chosen_block is None:
            raise ValueError(
                f"Unable to generate distinct code orderings across blocks for {participant_id!r}"
            )
        blocks.append(chosen_block)

    return ParticipantSchedule(
        participant_id=participant_id,
        order_group=order_group,
        mechanism_order=mechanism_order,
        blocks=tuple(blocks),
    )
