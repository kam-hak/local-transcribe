"""Offline stand-ins for transcribe.cpp models.

Results are built from transcribe_cpp's own frozen dataclasses, not hand-written shapes, so
a field rename in a new transcribe-cpp release fails here in CI instead of hiding behind a fake.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager

import transcribe_cpp
from transcribe_cpp import Capabilities, Result, Segment, SpeakerSegment, Timings, Token

SAMPLE_RATE = 16_000


def caps(
    *,
    languages: tuple[str, ...] = ("en",),
    max_timestamp_kind: str = "word",
    max_audio_ms: int = 0,
) -> Capabilities:
    return Capabilities(
        native_sample_rate=SAMPLE_RATE,
        languages=languages,
        max_timestamp_kind=max_timestamp_kind,
        supports_language_detect=len(languages) > 1,
        supports_translate=False,
        supports_streaming=False,
        supports_spec_decode=False,
        max_audio_ms=max_audio_ms,
        translate_target_languages=(),
    )


def word(text: str, t0_ms: int, t1_ms: int) -> transcribe_cpp.Word:
    return transcribe_cpp.Word(
        text=text, t0_ms=t0_ms, t1_ms=t1_ms, seg_index=0, first_token=0, n_tokens=1
    )


def token(text: str, t0_ms: int, t1_ms: int) -> Token:
    return Token(
        text=text, id=0, p=1.0, t0_ms=t0_ms, t1_ms=t1_ms, seg_index=0, word_index=0
    )


def segment(text: str, t0_ms: int, t1_ms: int) -> Segment:
    return Segment(
        text=text,
        t0_ms=t0_ms,
        t1_ms=t1_ms,
        first_word=0,
        n_words=0,
        first_token=0,
        n_tokens=0,
        speaker_id=0,
    )


def speaker_segment(t0_ms: int, t1_ms: int, speaker_id: int) -> SpeakerSegment:
    return SpeakerSegment(t0_ms=t0_ms, t1_ms=t1_ms, speaker_id=speaker_id, p=1.0)


def result(
    text: str = "",
    *,
    words: Iterable[transcribe_cpp.Word] = (),
    tokens: Iterable[Token] = (),
    segments: Iterable[Segment] = (),
) -> Result:
    return Result(
        text=text,
        raw_text=text,
        language="",
        timestamp_kind="word",
        segments=tuple(segments),
        speaker_segments=(),
        words=tuple(words),
        tokens=tuple(tokens),
        timings=Timings(load_ms=0.0, mel_ms=0.0, encode_ms=0.0, decode_ms=0.0),
    )


class FakeModel:
    """A transcribe.cpp `Model` look-alike whose sessions call `run` and record each call."""

    def __init__(
        self,
        capabilities: Capabilities,
        run: Callable[..., Result],
        *,
        features: Iterable[str] = (),
        diarize: Callable[..., list[SpeakerSegment]] | None = None,
    ) -> None:
        self.capabilities = capabilities
        self.features = frozenset(features)
        self.calls: list[tuple[int, dict]] = []
        self._run = run
        self._diarize = diarize

    def supports(self, feature: str) -> bool:
        return feature in self.features

    @contextmanager
    def session(self):
        yield _Session(self)

    @contextmanager
    def diarize_session(self):
        assert self._diarize is not None, "this fake model cannot diarize"
        yield _DiarizeSession(self._diarize)


class _Session:
    def __init__(self, model: FakeModel) -> None:
        self._model = model

    def run(self, pcm, **kwargs) -> Result:
        self._model.calls.append((len(pcm), kwargs))
        return self._model._run(pcm, **kwargs)


class _DiarizeSession:
    def __init__(self, fn) -> None:
        self.run = fn


class FakeModelCache:
    """Stands in for `models.ModelCache`: hands out fake models, never loads or downloads."""

    def __init__(self, models: dict[str, FakeModel] | None = None, default=None):
        self.models = models or {}
        self.default = default

    def get(self, filename: str, auto_download: bool = True) -> FakeModel:
        if filename in self.models:
            return self.models[filename]
        assert self.default is not None, f"unexpected model {filename}"
        return self.default


def speech_report(lang_probs: tuple[tuple[str, float], ...], ms: int = 5000):
    """A one-span AcousticReport, as `analyze_audio` would return for `ms` of speech."""
    from local_transcribe.planner import summarize_languages
    from local_transcribe.types import AcousticReport, SpeechSpan

    span = SpeechSpan(0, ms, lang_probs, lang_probs[0][0], lang_probs[0][1])
    return AcousticReport(
        ms, ms, (span,), *summarize_languages([span], ms), speech=((0, ms),)
    )


ENGLISH = (("en", 0.95), ("de", 0.05))
# Swahili's published error rate is far above 5%, so the planner flags it for cloud.
SWAHILI = (("sw", 0.7), ("en", 0.3))
