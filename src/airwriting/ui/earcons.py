"""Short, non-blocking audio cues for interaction state transitions."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

import numpy as np

from airwriting.interaction.state_machine import InteractionState

DEFAULT_SAMPLE_RATE = 44_100
_AMPLITUDE = 0.45


class EarconEvent(StrEnum):
    """User-facing interaction and chemical lookup hazard audio cues."""

    PEN_DOWN = "pen_down"
    PEN_UP = "pen_up"
    COMMIT = "commit"
    LOOKUP_SAFE = "lookup_safe"
    LOOKUP_DANGER = "lookup_danger"
    INCOMPATIBILITY_ALERT = "incompatibility_alert"


class AudioBackend(Protocol):
    """Boundary for asynchronous playback implementations and deterministic test fakes."""

    def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
        """Begin playback and return without waiting for the sound to finish."""


class _QtAudioBackend:
    """Lazy Qt Multimedia backend that streams raw PCM through push-mode QAudioSink."""

    def __init__(self) -> None:
        self._cached_device: Any = None
        self._streams: dict[int, tuple[Any, Any]] = {}

    def play(self, event: EarconEvent, pcm_data: bytes, sample_rate: int) -> None:
        del event
        from PyQt6.QtGui import QGuiApplication
        from PyQt6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

        if QGuiApplication.platformName().lower() == "offscreen":
            raise RuntimeError("Audio output is unavailable on the offscreen platform")

        try:
            device = self._cached_device
            if device is None:
                device = QMediaDevices.defaultAudioOutput()
                if device.isNull():
                    raise RuntimeError("No audio output device is available")
                self._cached_device = device

            stream = self._streams.get(sample_rate)
            if (
                stream is None
                or stream[0].error() is not QAudio.Error.NoError
                or not stream[1].isOpen()
            ):
                if stream is not None:
                    stream[0].stop()
                    stream[0].deleteLater()
                    self._streams.pop(sample_rate, None)
                audio_format = QAudioFormat()
                audio_format.setSampleRate(sample_rate)
                audio_format.setChannelCount(1)
                audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                if not device.isFormatSupported(audio_format):
                    raise RuntimeError(
                        "The default audio device does not support the earcon format"
                    )
                sink = QAudioSink(device, audio_format)
                sink.setBufferSize(max(32768, sample_rate))
                io_device = sink.start()
                if io_device is None or sink.error() is not QAudio.Error.NoError:
                    sink.stop()
                    sink.deleteLater()
                    raise RuntimeError("Qt could not start earcon playback")
                stream = (sink, io_device)
                self._streams[sample_rate] = stream

            sink, io_device = stream
            written = io_device.write(pcm_data)
            if written < 0 or sink.error() is not QAudio.Error.NoError:
                raise RuntimeError("Qt could not write earcon playback")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Stop and release all cached push-mode audio sinks cleanly."""
        streams = list(self._streams.values())
        self._streams.clear()
        self._cached_device = None
        for sink, _io_device in streams:
            try:
                sink.stop()
                sink.deleteLater()
            except Exception:
                pass


class EarconPlayer:
    """Generate and asynchronously play sounds for selected interaction transitions."""

    def __init__(self, *, backend: AudioBackend | None = None, enabled: bool = True) -> None:
        self._backend = backend if backend is not None else _QtAudioBackend()
        self._enabled = enabled
        self._backend_failed = False
        self._pcm_cache: dict[tuple[EarconEvent, int], bytes] = {}

    @property
    def enabled(self) -> bool:
        """Whether audio playback is currently requested by the user."""
        return self._enabled

    @staticmethod
    def generate_pcm(
        event: EarconEvent,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> bytes:
        """Return mono signed 16-bit little-endian PCM with a smooth edge envelope."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        duration_s: float
        frequencies: tuple[float, ...]
        duration_s, frequencies = {
            EarconEvent.PEN_DOWN: (0.06, (220.0,)),
            EarconEvent.PEN_UP: (0.06, (660.0,)),
            EarconEvent.COMMIT: (0.10, (523.25, 783.99)),
            EarconEvent.LOOKUP_SAFE: (0.14, (587.33, 880.0)),
            EarconEvent.LOOKUP_DANGER: (0.18, (440.0, 330.0, 440.0)),
            EarconEvent.INCOMPATIBILITY_ALERT: (0.24, (880.0, 622.25, 880.0, 622.25)),
        }[event]
        sample_count = round(duration_s * sample_rate)
        times = np.arange(sample_count, dtype=np.float64) / sample_rate
        if len(frequencies) == 1:
            frequency_track = np.full(sample_count, frequencies[0], dtype=np.float64)
        elif len(frequencies) == 2:
            frequency_track = np.where(times < duration_s / 2, frequencies[0], frequencies[1])
        else:
            segment_indices = np.minimum(
                len(frequencies) - 1,
                np.floor(times / duration_s * len(frequencies)).astype(np.int64),
            )
            frequency_track = np.asarray(frequencies, dtype=np.float64)[segment_indices]
        phase_steps = 2.0 * np.pi * frequency_track / sample_rate
        phase = np.cumsum(phase_steps) - phase_steps
        attack_s = min(0.008, duration_s / 4)
        release_s = min(0.016, duration_s / 4)
        attack = np.sin(0.5 * np.pi * np.clip(times / attack_s, 0.0, 1.0)) ** 2
        release = np.sin(0.5 * np.pi * np.clip((duration_s - times) / release_s, 0.0, 1.0)) ** 2
        envelope = np.minimum(attack, release)
        samples = np.rint(_AMPLITUDE * envelope * np.sin(phase) * 32767.0)
        return samples.astype("<i2").tobytes()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or mute immediately; reenabling permits a fresh backend attempt."""
        if enabled and not self._enabled:
            self._backend_failed = False
        self._enabled = enabled

    def close(self) -> None:
        """Release underlying audio backend resources if supported."""
        close_fn = getattr(self._backend, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def notify_transition(
        self,
        prev_state: InteractionState,
        next_state: InteractionState,
    ) -> EarconEvent | None:
        """Play one event for a defined state transition and return its event kind."""
        if prev_state is next_state:
            return None

        event: EarconEvent | None = None
        if next_state is InteractionState.INKING:
            if prev_state is not InteractionState.DWELL_END:
                event = EarconEvent.PEN_DOWN
        elif prev_state in {
            InteractionState.INKING,
            InteractionState.DWELL_END,
        } and next_state in {
            InteractionState.WAITING_NEXT_STROKE,
            InteractionState.HOVER,
        }:
            event = EarconEvent.PEN_UP
        elif next_state is InteractionState.COMMITTED:
            event = EarconEvent.COMMIT

        if event is None:
            return None
        return self.play_event(event)

    def play_event(self, event: EarconEvent) -> EarconEvent | None:
        """Play one ``EarconEvent`` asynchronously if audio is enabled and healthy."""
        if not self._enabled or self._backend_failed:
            return None

        try:
            cache_key = (event, DEFAULT_SAMPLE_RATE)
            pcm_data = self._pcm_cache.get(cache_key)
            if pcm_data is None:
                pcm_data = self.generate_pcm(event, sample_rate=DEFAULT_SAMPLE_RATE)
                self._pcm_cache[cache_key] = pcm_data
            self._backend.play(event, pcm_data, DEFAULT_SAMPLE_RATE)
        except Exception:
            self._backend_failed = True
            return None
        return event

    def notify_lab_lookup(
        self,
        hazard_level: str,
        *,
        has_incompatibility: bool = False,
    ) -> EarconEvent | None:
        """Play a multimodal hazard earcon for a chemical lookup or incompatibility alert."""
        if has_incompatibility:
            event = EarconEvent.INCOMPATIBILITY_ALERT
        elif hazard_level == "danger":
            event = EarconEvent.LOOKUP_DANGER
        else:
            event = EarconEvent.LOOKUP_SAFE
        return self.play_event(event)
