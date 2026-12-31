"""Acoustic pre-flight: Silero VAD speech windows and VoxLingua107 language ID."""

from __future__ import annotations

import itertools
import math

import numpy as np

from local_transcribe.audio import SAMPLE_RATE, pcm_duration_ms
from local_transcribe.models import ModelCache
from local_transcribe.planner import renormalize_report, summarize_languages
from local_transcribe.types import (
    AcousticReport,
    SpeechSpan,
    TranscribeConfig,
    normalize_lang_code,
)

VAD_MODEL_FILENAME = "silero-vad-v6.2-F32.gguf"
LANGID_MODEL_FILENAME = "lang-id-voxlingua107-ecapa-Q8_0.gguf"

MERGE_GAP_MS = 400
SPLIT_OVER_MS = 12_000
MAX_WINDOW_MS = 10_000
MIN_WINDOW_MS = 1000
LANGID_TOP_K = 8


def _fallback_language(cfg: TranscribeConfig) -> str:
    return normalize_lang_code(cfg.allowed_langs[0]) if cfg.allowed_langs else "en"


def _empty_report(duration_ms: int, cfg: TranscribeConfig) -> AcousticReport:
    return AcousticReport(
        duration_ms=duration_ms,
        speech_ms=0,
        spans=(),
        lang_shares=(),
        dominant_language=_fallback_language(cfg),
    )


def build_windows(segments: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge VAD segments across short gaps, split long runs, and drop sub-second windows."""
    merged: list[list[int]] = []
    for start, end in segments:
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= MERGE_GAP_MS:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    windows: list[tuple[int, int]] = []
    for start, end in merged:
        dur = end - start
        if dur <= SPLIT_OVER_MS:
            windows.append((start, end))
            continue
        pieces = math.ceil(dur / MAX_WINDOW_MS)
        bounds = [start + round(i * dur / pieces) for i in range(pieces + 1)]
        windows.extend(itertools.pairwise(bounds))

    kept = [w for w in windows if w[1] - w[0] >= MIN_WINDOW_MS]
    return kept or windows


def _langid_probs(
    session, pcm: np.ndarray, min_samples: int, allowed: frozenset[str]
) -> tuple[tuple[str, float], ...]:
    if len(pcm) < min_samples:
        pcm = np.pad(pcm, (0, min_samples - len(pcm)))
    candidates = session.run(pcm).candidates
    probs: dict[str, float] = {}
    for rank, cand in enumerate(candidates):
        code = normalize_lang_code(cand.code)
        if rank < LANGID_TOP_K or code in allowed:
            probs[code] = probs.get(code, 0.0) + float(cand.p)
    return tuple(sorted(probs.items(), key=lambda item: (-item[1], item[0])))


def analyze_audio(
    pcm: np.ndarray,
    cfg: TranscribeConfig,
    model_cache: ModelCache | None = None,
) -> AcousticReport:
    """Return speech spans with language probabilities, renormalized to `cfg.allowed_langs`."""
    duration_ms = pcm_duration_ms(pcm)
    if len(pcm) == 0:
        return _empty_report(0, cfg)
    cache = model_cache or ModelCache()

    with cache.get(VAD_MODEL_FILENAME).vad_session() as vad:
        vad_res = vad.run(pcm)
    segments = [
        (
            round(s.start_sample * 1000 / SAMPLE_RATE),
            round(s.end_sample * 1000 / SAMPLE_RATE),
        )
        for s in vad_res.segments
    ]
    windows = build_windows(segments)
    if not windows:
        return _empty_report(duration_ms, cfg)

    lid_model = cache.get(LANGID_MODEL_FILENAME)
    min_samples = int(lid_model.langid_info.min_audio_ms * SAMPLE_RATE / 1000)
    allowed = frozenset(normalize_lang_code(c) for c in cfg.allowed_langs or ())
    spans = []
    with lid_model.langid_session() as lid:
        for start, end in windows:
            window_pcm = pcm[start * SAMPLE_RATE // 1000 : end * SAMPLE_RATE // 1000]
            lang_probs = _langid_probs(lid, window_pcm, min_samples, allowed)
            language, lang_prob = (
                lang_probs[0] if lang_probs else (_fallback_language(cfg), 0.0)
            )
            spans.append(SpeechSpan(start, end, lang_probs, language, lang_prob))

    speech_ms = sum(s.end_ms - s.start_ms for s in spans)
    shares, dominant, minor, unclear = summarize_languages(spans, speech_ms)
    raw = AcousticReport(
        duration_ms=duration_ms,
        speech_ms=speech_ms,
        spans=tuple(spans),
        lang_shares=shares,
        dominant_language=dominant,
        minor_shares=minor,
        unclear_share=unclear,
        speech=tuple(segments),
    )
    return renormalize_report(raw, cfg.allowed_langs)
