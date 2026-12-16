"""Unit tests for generated earcon waveforms and state-transition playback."""

from __future__ import annotations

import numpy as np

from airwriting.interaction.state_machine import InteractionState
from airwriting.ui.earcons import EarconEvent, EarconPlayer


class RecordingAudioBackend:
    def __init__(self) -> None:
        self.events: list[EarconEvent] = []

    def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
        self.events.append(event)


class FailingAudioBackend:
    def __init__(self) -> None:
        self.calls = 0

    def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
        self.calls += 1
        raise RuntimeError("audio device unavailable")


def test_earcon_pcm_patterns_are_short_distinct_and_faded() -> None:
    pcm = {event: EarconPlayer.generate_pcm(event) for event in EarconEvent}
    samples = {event: np.frombuffer(data, dtype="<i2") for event, data in pcm.items()}

    assert len(samples[EarconEvent.PEN_DOWN]) == 2646
    assert len(samples[EarconEvent.PEN_UP]) == 2646
    assert len(samples[EarconEvent.COMMIT]) == 4410
    assert len({data for data in pcm.values()}) == len(EarconEvent)
    for waveform in samples.values():
        assert waveform[0] == 0
        assert waveform[-1] == 0
        assert np.max(np.abs(waveform)) > 1000


def test_notify_transition_plays_only_the_three_defined_transitions() -> None:
    backend = RecordingAudioBackend()
    player = EarconPlayer(backend=backend)

    assert (
        player.notify_transition(InteractionState.HOVER, InteractionState.INKING)
        is EarconEvent.PEN_DOWN
    )
    assert (
        player.notify_transition(
            InteractionState.INKING,
            InteractionState.WAITING_NEXT_STROKE,
        )
        is EarconEvent.PEN_UP
    )
    assert (
        player.notify_transition(InteractionState.INKING, InteractionState.HOVER)
        is EarconEvent.PEN_UP
    )
    assert (
        player.notify_transition(InteractionState.WAITING_NEXT_STROKE, InteractionState.COMMITTED)
        is EarconEvent.COMMIT
    )
    assert player.notify_transition(InteractionState.HOVER, InteractionState.HOVER) is None
    assert player.notify_transition(InteractionState.INKING, InteractionState.OUT_OF_RANGE) is None
    assert player.notify_transition(InteractionState.COMMITTED, InteractionState.COMMITTED) is None
    assert backend.events == [
        EarconEvent.PEN_DOWN,
        EarconEvent.PEN_UP,
        EarconEvent.PEN_UP,
        EarconEvent.COMMIT,
    ]


def test_audio_toggle_prevents_playback_and_reenables_immediately() -> None:
    backend = RecordingAudioBackend()
    player = EarconPlayer(backend=backend)

    player.set_enabled(False)
    assert player.notify_transition(InteractionState.HOVER, InteractionState.INKING) is None
    assert backend.events == []

    player.set_enabled(True)
    assert (
        player.notify_transition(InteractionState.HOVER, InteractionState.INKING)
        is EarconEvent.PEN_DOWN
    )
    assert backend.events == [EarconEvent.PEN_DOWN]


def test_backend_failure_falls_back_silently_and_toggle_allows_retry() -> None:
    backend = FailingAudioBackend()
    player = EarconPlayer(backend=backend)

    assert player.notify_transition(InteractionState.HOVER, InteractionState.INKING) is None
    assert player.notify_transition(InteractionState.HOVER, InteractionState.INKING) is None
    assert backend.calls == 1

    player.set_enabled(False)
    player.set_enabled(True)
    assert player.notify_transition(InteractionState.HOVER, InteractionState.INKING) is None
    assert backend.calls == 2


def test_notify_lab_lookup_plays_multimodal_hazard_and_incompatibility_earcons() -> None:
    backend = RecordingAudioBackend()
    player = EarconPlayer(backend=backend)

    assert player.notify_lab_lookup("safe") is EarconEvent.LOOKUP_SAFE
    assert player.notify_lab_lookup("caution") is EarconEvent.LOOKUP_SAFE
    assert player.notify_lab_lookup("danger") is EarconEvent.LOOKUP_DANGER
    assert (
        player.notify_lab_lookup("safe", has_incompatibility=True)
        is EarconEvent.INCOMPATIBILITY_ALERT
    )
    assert (
        player.notify_lab_lookup("danger", has_incompatibility=True)
        is EarconEvent.INCOMPATIBILITY_ALERT
    )
    assert backend.events == [
        EarconEvent.LOOKUP_SAFE,
        EarconEvent.LOOKUP_SAFE,
        EarconEvent.LOOKUP_DANGER,
        EarconEvent.INCOMPATIBILITY_ALERT,
        EarconEvent.INCOMPATIBILITY_ALERT,
    ]

    player.set_enabled(False)
    assert player.notify_lab_lookup("danger", has_incompatibility=True) is None
    assert len(backend.events) == 5


def test_notify_transition_suppresses_dwell_end_to_inking_spam() -> None:
    backend = RecordingAudioBackend()
    player = EarconPlayer(backend=backend)

    assert player.notify_transition(InteractionState.DWELL_END, InteractionState.INKING) is None
    assert (
        player.notify_transition(
            InteractionState.DWELL_END,
            InteractionState.WAITING_NEXT_STROKE,
        )
        is EarconEvent.PEN_UP
    )
    assert (
        player.notify_transition(InteractionState.DWELL_END, InteractionState.HOVER)
        is EarconEvent.PEN_UP
    )
    assert backend.events == [EarconEvent.PEN_UP, EarconEvent.PEN_UP]


def test_earcon_player_close_invokes_backend_close_and_noop_otherwise() -> None:
    class ClosableBackend(RecordingAudioBackend):
        def __init__(self) -> None:
            super().__init__()
            self.closed = 0

        def close(self) -> None:
            self.closed += 1

    closable = ClosableBackend()
    player1 = EarconPlayer(backend=closable)
    player1.close()
    assert closable.closed == 1

    plain = RecordingAudioBackend()
    player2 = EarconPlayer(backend=plain)
    player2.close()
