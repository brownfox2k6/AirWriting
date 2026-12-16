"""Unit tests for M2 2D hand pose classification and temporal debounce."""

from __future__ import annotations

import math

import pytest

from airwriting.interaction.hand_pose import (
    HandDistanceStatus,
    HandPose,
    PoseDebouncer,
    classify_hand_distance,
    classify_hand_pose,
    compute_palm_scale,
)


def _build_hand_landmarks(
    *,
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    pinch: bool = False,
    index_override: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    | None = None,
) -> list[tuple[float, float, float]]:
    """Build a realistic normalized 21-landmark right hand fixture."""
    pts: list[tuple[float, float, float]] = [(0.50, 0.70, 0.0)]  # 0: WRIST

    # 1-4: THUMB (CMC, MCP, IP, TIP)
    pts.append((0.46, 0.66, 0.0))
    pts.append((0.43, 0.61, 0.0))
    if pinch:
        index = True
        pts.append((0.44, 0.50, 0.0))
        pts.append((0.45, 0.44, 0.0))
    elif thumb:
        pts.append((0.40, 0.57, 0.0))
        pts.append((0.37, 0.54, 0.0))
    else:
        pts.append((0.47, 0.59, 0.0))
        pts.append((0.52, 0.60, 0.0))

    fingers = (
        ((0.46, 0.56), index, index_override),  # 5-8: INDEX
        ((0.50, 0.55), middle, None),  # 9-12: MIDDLE
        ((0.54, 0.56), ring, None),  # 13-16: RING
        ((0.57, 0.58), pinky, None),  # 17-20: PINKY
    )
    for (mx, my), extended, override in fingers:
        pts.append((mx, my, 0.0))  # MCP
        if override is not None:
            pip_xy, dip_xy, tip_xy = override
            pts.append((pip_xy[0], pip_xy[1], 0.0))
            pts.append((dip_xy[0], dip_xy[1], 0.0))
            pts.append((tip_xy[0], tip_xy[1], 0.0))
        elif extended:
            pts.append((mx, my - 0.06, 0.0))
            pts.append((mx, my - 0.10, 0.0))
            pts.append((mx, my - 0.13, 0.0))
        else:
            pts.append((mx, my - 0.04, 0.0))
            pts.append((mx, my + 0.01, 0.0))
            pts.append((mx, my + 0.04, 0.0))

    return pts


def _transform_landmarks(
    landmarks: list[tuple[float, float, float]],
    *,
    scale: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    mirror_x: bool = False,
) -> list[tuple[float, float, float]]:
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cx, cy = landmarks[0][0], landmarks[0][1]
    transformed: list[tuple[float, float, float]] = []
    for x, y, z in landmarks:
        rx = (x - cx) * scale
        ry = (y - cy) * scale
        nx = cx + (rx * cos_a - ry * sin_a) + dx
        ny = cy + (rx * sin_a + ry * cos_a) + dy
        if mirror_x:
            nx = 1.0 - nx
        transformed.append((nx, ny, z))
    return transformed


def test_classify_hand_pose_distinguishes_pinch_released_open_palm_and_labels() -> None:
    pinch_grip = _build_hand_landmarks(pinch=True)
    pinch_relaxed_others = _build_hand_landmarks(pinch=True, middle=True, ring=True, pinky=True)
    released_one = _build_hand_landmarks(index=True)
    released_two = _build_hand_landmarks(index=True, middle=True)
    open_palm = _build_hand_landmarks(thumb=True, index=True, middle=True, ring=True, pinky=True)

    assert classify_hand_pose(pinch_grip) is HandPose.PINCH
    assert classify_hand_pose(pinch_relaxed_others) is HandPose.PINCH
    assert HandPose.PINCH.display_label == "Chụm ngón (Viết)"
    assert classify_hand_pose(released_one) is HandPose.RELEASED
    assert classify_hand_pose(released_two) is HandPose.RELEASED
    assert HandPose.RELEASED.display_label == "Mở ngón (Nhấc bút)"
    assert classify_hand_pose(open_palm) is HandPose.OPEN_PALM
    assert HandPose.OPEN_PALM.display_label == "Xòe 5 ngón (Chốt)"
    assert HandPose.UNKNOWN.display_label == "Không xác định"


def test_classify_hand_pose_returns_unknown_for_invalid_or_deadzone_and_applies_hysteresis() -> (
    None
):
    fist = _build_hand_landmarks()
    curled_pinch = _build_hand_landmarks()
    curled_pinch[4] = (0.46, 0.58, 0.0)  # Near curled index tip (reach < 1.0 * palm_scale)
    open_thumb_and_index = _build_hand_landmarks(thumb=True, index=True)
    open_thumb_index_middle = _build_hand_landmarks(thumb=True, index=True, middle=True)
    deadzone_index = _build_hand_landmarks(
        index=True,
        index_override=((0.46, 0.50), (0.47, 0.49), (0.48, 0.478)),
    )
    degenerate_palm = [(0.5, 0.5, 0.0) for _ in range(21)]

    # Open index + thumb apart safely hovers in RELEASED (State 1), never auto-inks
    assert classify_hand_pose(open_thumb_and_index) is HandPose.RELEASED
    assert classify_hand_pose(open_thumb_index_middle) is HandPose.RELEASED

    # Closed fist (even with thumb touching curled index) & malformed inputs classify as UNKNOWN
    assert classify_hand_pose(fist) is HandPose.UNKNOWN
    assert classify_hand_pose(curled_pinch) is HandPose.UNKNOWN
    assert classify_hand_pose(deadzone_index) is HandPose.UNKNOWN
    assert classify_hand_pose(None) is HandPose.UNKNOWN
    assert classify_hand_pose(fist[:20]) is HandPose.UNKNOWN
    assert classify_hand_pose(degenerate_palm) is HandPose.UNKNOWN

    # Loose thumb-index gap (pinch_ratio=0.32) lies in deadzone (PINCH_ENTER=0.26, EXIT=0.38):
    # starting a pinch from RELEASED requires <= 0.26, while an active pinch holds until > 0.38.
    hysteresis_hand = _build_hand_landmarks(pinch=True)
    ix, iy, iz = hysteresis_hand[8]
    hysteresis_hand[4] = (ix - 0.048, iy, iz)  # 0.048 / 0.15 == 0.32
    assert classify_hand_pose(hysteresis_hand, was_pinching=False) is HandPose.UNKNOWN
    assert classify_hand_pose(hysteresis_hand, was_pinching=True) is HandPose.PINCH

    # Slightly relaxed/bent 5-finger hand (cos_bend < 0.60 on middle/ring/pinky) must stay RELEASED,
    # not prematurely trigger OPEN_PALM commit.
    relaxed_open = _build_hand_landmarks(thumb=True, index=True, middle=True, ring=True, pinky=True)
    for mcp_idx, pip_idx, dip_idx, tip_idx in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        mx, my, mz = relaxed_open[mcp_idx]
        relaxed_open[pip_idx] = (mx, my - 0.06, mz)
        relaxed_open[dip_idx] = (mx + 0.04, my - 0.09, mz)
        relaxed_open[tip_idx] = (mx + 0.06, my - 0.10, mz)
    assert classify_hand_pose(relaxed_open) is HandPose.RELEASED

    with pytest.raises(ValueError):
        classify_hand_pose(fist, aspect_ratio=0.0)


def test_classify_hand_pose_handles_3d_depth_tilt_toward_camera() -> None:
    """Index finger tilted forward in z (foreshortened in 2D) still classifies via 3D landmarks."""
    tilted = _build_hand_landmarks(thumb=True, index=True)
    # Tilted forward toward camera: 2D y foreshortens while -z captures depth extension
    tilted[6] = (0.46, 0.535, -0.05)  # PIP
    tilted[7] = (0.46, 0.520, -0.09)  # DIP
    tilted[8] = (0.46, 0.510, -0.125)  # TIP
    assert classify_hand_pose(tilted, aspect_ratio=16.0 / 9.0) is HandPose.RELEASED


def test_classify_hand_pose_compensates_for_widescreen_aspect_ratio() -> None:
    aspect = 16.0 / 9.0
    for base_landmarks, expected in (
        (_build_hand_landmarks(pinch=True), HandPose.PINCH),
        (_build_hand_landmarks(index=True), HandPose.RELEASED),
        (
            _build_hand_landmarks(thumb=True, index=True, middle=True, ring=True, pinky=True),
            HandPose.OPEN_PALM,
        ),
    ):
        rotated = _transform_landmarks(base_landmarks, angle_deg=35.0)
        # Simulate MediaPipe normalized x compression on a 16:9 webcam frame
        widescreen = [(0.5 + (x - 0.5) / aspect, y, z) for x, y, z in rotated]
        assert classify_hand_pose(widescreen, aspect_ratio=aspect) is expected


def test_classify_hand_pose_is_invariant_to_scale_translation_rotation_and_mirroring() -> None:
    fixtures = [
        (_build_hand_landmarks(pinch=True), HandPose.PINCH),
        (_build_hand_landmarks(index=True), HandPose.RELEASED),
        (
            _build_hand_landmarks(thumb=True, index=True, middle=True, ring=True, pinky=True),
            HandPose.OPEN_PALM,
        ),
    ]

    for base_landmarks, expected in fixtures:
        # Far distance (~70 cm, 0.5x scale) and close distance (~50 cm, 1.6x scale)
        far_hand = _transform_landmarks(base_landmarks, scale=0.5, dx=-0.15, dy=-0.1)
        close_hand = _transform_landmarks(base_landmarks, scale=1.6, dx=0.1, dy=0.05)
        tilted_pos = _transform_landmarks(base_landmarks, angle_deg=30.0)
        tilted_neg = _transform_landmarks(base_landmarks, angle_deg=-30.0)
        left_hand = _transform_landmarks(base_landmarks, mirror_x=True)
        left_tilted_far = _transform_landmarks(
            base_landmarks, scale=0.65, dx=0.12, angle_deg=-25.0, mirror_x=True
        )

        assert classify_hand_pose(far_hand) is expected
        assert classify_hand_pose(close_hand) is expected
        assert classify_hand_pose(tilted_pos) is expected
        assert classify_hand_pose(tilted_neg) is expected
        assert classify_hand_pose(left_hand) is expected
        assert classify_hand_pose(left_tilted_far) is expected


def test_pose_debouncer_rejects_short_flickers_below_threshold() -> None:
    debouncer = PoseDebouncer(debounce_s=0.12)

    assert debouncer.stable_pose is HandPose.UNKNOWN
    # Promote to PINCH after >= 0.12s
    assert debouncer.update(HandPose.PINCH, 1.00) is HandPose.UNKNOWN
    assert debouncer.update(HandPose.PINCH, 1.08) is HandPose.UNKNOWN
    assert debouncer.update(HandPose.PINCH, 1.12) is HandPose.PINCH

    # 1-2 frame flicker (0.06s < 0.12s) must not switch away from PINCH
    assert debouncer.update(HandPose.RELEASED, 1.15) is HandPose.PINCH
    assert debouncer.update(HandPose.RELEASED, 1.18) is HandPose.PINCH
    assert debouncer.update(HandPose.PINCH, 1.21) is HandPose.PINCH

    # Candidate timer restarts fresh if RELEASED reappears (must hold full 0.12s again)
    assert debouncer.update(HandPose.RELEASED, 1.24) is HandPose.PINCH
    assert debouncer.update(HandPose.RELEASED, 1.32) is HandPose.PINCH


def test_pose_debouncer_switches_after_continuous_hold_and_handles_timestamps() -> None:
    debouncer = PoseDebouncer(debounce_s=0.12)
    debouncer.update(HandPose.PINCH, 1.00)
    assert debouncer.update(HandPose.PINCH, 1.12) is HandPose.PINCH

    assert debouncer.update(HandPose.OPEN_PALM, 2.00) is HandPose.PINCH
    # Non-increasing timestamp cannot advance candidate duration prematurely
    assert debouncer.update(HandPose.OPEN_PALM, 1.95) is HandPose.PINCH
    assert debouncer.update(HandPose.OPEN_PALM, 2.11) is HandPose.PINCH
    assert debouncer.update(HandPose.OPEN_PALM, 2.12) is HandPose.OPEN_PALM
    assert debouncer.stable_pose is HandPose.OPEN_PALM


def test_pose_debouncer_supports_zero_threshold_runtime_update_reset_and_validation() -> None:
    immediate = PoseDebouncer(debounce_s=0.0)
    assert immediate.update(HandPose.RELEASED, 1.0) is HandPose.RELEASED
    assert immediate.update(HandPose.PINCH, 1.01) is HandPose.PINCH

    immediate.set_debounce_s(0.15)
    assert immediate.debounce_s == pytest.approx(0.15)
    assert immediate.update(HandPose.OPEN_PALM, 2.0) is HandPose.PINCH

    immediate.reset()
    assert immediate.stable_pose is HandPose.UNKNOWN

    immediate.reset(HandPose.RELEASED)
    assert immediate.stable_pose is HandPose.RELEASED

    with pytest.raises(ValueError):
        PoseDebouncer(debounce_s=-0.01)
    with pytest.raises(ValueError):
        immediate.set_debounce_s(-0.1)


def test_compute_palm_scale_and_classify_hand_distance() -> None:
    base = _build_hand_landmarks(index=True)
    # Default fixture has wrist=(0.50, 0.70, 0.0) and middle MCP=(0.50, 0.55, 0.0) -> 0.15
    assert compute_palm_scale(base) == pytest.approx(0.15)
    assert classify_hand_distance(base) is HandDistanceStatus.OPTIMAL
    assert HandDistanceStatus.OPTIMAL.display_label == "Khoảng cách chuẩn"

    far_hand = _transform_landmarks(base, scale=0.5)  # palm scale ~0.075 < 0.10
    close_hand = _transform_landmarks(base, scale=2.2)  # palm scale ~0.33 > 0.30
    assert classify_hand_distance(far_hand) is HandDistanceStatus.TOO_FAR
    assert classify_hand_distance(close_hand) is HandDistanceStatus.TOO_CLOSE

    # Degenerate or missing landmarks classify cleanly as UNKNOWN
    degenerate = [(0.5, 0.5, 0.0) for _ in range(21)]
    assert compute_palm_scale(None) is None
    assert compute_palm_scale(base[:20]) is None
    assert compute_palm_scale(degenerate) is None
    assert classify_hand_distance(None) is HandDistanceStatus.UNKNOWN
    assert classify_hand_distance(degenerate) is HandDistanceStatus.UNKNOWN

    # Aspect ratio compensates compressed horizontal palm on widescreen webcam
    rotated = _transform_landmarks(base, angle_deg=90.0)
    widescreen_optimal = [(0.5 + (x - 0.5) / (16.0 / 9.0), y, z) for x, y, z in rotated]
    assert classify_hand_distance(widescreen_optimal, aspect_ratio=16.0 / 9.0) is (
        HandDistanceStatus.OPTIMAL
    )

    with pytest.raises(ValueError):
        compute_palm_scale(base, aspect_ratio=0.0)
    with pytest.raises(ValueError):
        classify_hand_distance(base, too_far_max=0.25, too_close_min=0.20)
    with pytest.raises(ValueError):
        classify_hand_distance(base, too_far_max=0.0)


def test_pinch_release_avoids_deadzone_and_uses_fast_asymmetric_debounce() -> None:
    fist = _build_hand_landmarks()
    deadzone_index = _build_hand_landmarks(
        index=True,
        index_override=((0.46, 0.50), (0.47, 0.49), (0.48, 0.478)),
    )
    # Slightly curved index on pinch release resolves to RELEASED (no UNKNOWN stall),
    # while a closed fist or non-pinching deadzone still stays UNKNOWN.
    assert classify_hand_pose(deadzone_index, was_pinching=False) is HandPose.UNKNOWN
    assert classify_hand_pose(deadzone_index, was_pinching=True) is HandPose.RELEASED
    assert classify_hand_pose(fist, was_pinching=True) is HandPose.UNKNOWN

    debouncer = PoseDebouncer(debounce_s=0.18, release_debounce_s=0.05)
    assert debouncer.effective_release_debounce_s == pytest.approx(0.05)
    # Entering PINCH still requires full 0.18s debounce
    assert debouncer.update(HandPose.PINCH, 1.00) is HandPose.UNKNOWN
    assert debouncer.update(HandPose.PINCH, 1.10) is HandPose.UNKNOWN
    assert debouncer.update(HandPose.PINCH, 1.18) is HandPose.PINCH

    # Releasing PINCH -> RELEASED -> OPEN_PALM shares timer and promotes in 0.05s
    assert debouncer.update(HandPose.RELEASED, 2.00) is HandPose.PINCH
    assert debouncer.update(HandPose.RELEASED, 2.02) is HandPose.PINCH
    assert debouncer.update(HandPose.OPEN_PALM, 2.05) is HandPose.OPEN_PALM

    with pytest.raises(ValueError):
        PoseDebouncer(debounce_s=0.18, release_debounce_s=-0.01)
