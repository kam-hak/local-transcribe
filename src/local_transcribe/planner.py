"""Pure language accounting and execution planning."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from local_transcribe.error_rates import (
    PARAKEET_EN,
    PARAKEET_V3,
    PUBLISHED_ERROR,
    WHISPER,
)
from local_transcribe.types import (
    AcousticReport,
    Plan,
    SpeechSpan,
    TranscribeConfig,
    normalize_lang_code,
)

MIN_SPAN_LANG_PROB = 0.65
AUTO_DETECT_MIN_SHARE = 0.15
SHORT_CLIP_MIN_SHARE = 0.20
SHORT_CLIP_MIN_MS = 30_000
ALLOWED_LANGS_MIN_SHARE = 0.05
CLOUD_ASR_MODEL = "scribe_v2"
DIARIZER_MODEL = "diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf"
MAX_PUBLISHED_ERROR = 5.0
WORD_TIMES_WORTH = 2.0


def auto_detect_min_share(speech_ms: int) -> float:
    """15% of speech, raised to 20% (at most 30s) so one stray window cannot reroute a short clip."""
    if speech_ms <= 0:
        return AUTO_DETECT_MIN_SHARE
    short_clip = min(SHORT_CLIP_MIN_SHARE, SHORT_CLIP_MIN_MS / speech_ms)
    return max(AUTO_DETECT_MIN_SHARE, short_clip)


def summarize_languages(
    spans: Sequence[SpeechSpan],
    speech_ms: int,
    min_share: float | None = None,
) -> tuple[tuple[tuple[str, float], ...], str, float]:
    """Return (language shares sorted descending, dominant language, unclear share).

    A language counts when its spans with `lang_prob >= MIN_SPAN_LANG_PROB` cover at
    least `min_share` of `speech_ms`, which defaults to `auto_detect_min_share`. The
    unclear share is the speech that no counted language accounts for.
    """
    if min_share is None:
        min_share = auto_detect_min_share(speech_ms)
    confident: dict[str, int] = defaultdict(int)
    overall: dict[str, int] = defaultdict(int)
    for span in spans:
        dur = max(0, span.end_ms - span.start_ms)
        overall[span.language] += dur
        if span.lang_prob >= MIN_SPAN_LANG_PROB:
            confident[span.language] += dur

    shares = tuple(
        sorted(
            (
                (code, dur / speech_ms)
                for code, dur in confident.items()
                if speech_ms > 0 and dur > 0 and dur / speech_ms >= min_share
            ),
            key=lambda item: (-item[1], item[0]),
        )
    )
    if not overall:
        return shares, "en", 0.0
    unclear = max(0.0, 1.0 - sum(share for _, share in shares))
    if shares:
        return shares, shares[0][0], unclear
    guess = min(overall.items(), key=lambda item: (-item[1], item[0]))[0]
    return shares, guess, unclear


def _renormalize_span(span: SpeechSpan, allowed: tuple[str, ...]) -> SpeechSpan:
    probs: dict[str, float] = defaultdict(float)
    for code, p in span.lang_probs:
        norm = normalize_lang_code(code)
        if norm in allowed:
            probs[norm] += p
    total = sum(probs.values())
    if total <= 0:
        lang_probs: tuple[tuple[str, float], ...] = ((allowed[0], 1.0),)
    else:
        lang_probs = tuple(
            sorted(
                ((code, p / total) for code, p in probs.items()),
                key=lambda item: (-item[1], item[0]),
            )
        )
    return replace(
        span,
        lang_probs=lang_probs,
        language=lang_probs[0][0],
        lang_prob=lang_probs[0][1],
    )


def renormalize_report(
    report: AcousticReport, allowed_langs: tuple[str, ...] | None
) -> AcousticReport:
    """Restrict every span's language probabilities to `allowed_langs` and recompute shares."""
    if not allowed_langs:
        return report
    allowed = tuple(dict.fromkeys(normalize_lang_code(code) for code in allowed_langs))
    spans = tuple(_renormalize_span(span, allowed) for span in report.spans)
    shares, dominant, unclear = summarize_languages(
        spans, report.speech_ms, ALLOWED_LANGS_MIN_SHARE
    )
    return replace(
        report,
        spans=spans,
        lang_shares=shares,
        dominant_language=dominant,
        unclear_share=unclear,
    )


def is_unclear(report: AcousticReport) -> bool:
    """True when enough speech is in an unrecognized language to change the plan."""
    return report.unclear_share >= auto_detect_min_share(report.speech_ms)


def only_language(report: AcousticReport) -> str | None:
    """The language of the whole recording, or None when it is mixed or unclear."""
    if len(report.lang_shares) > 1 or is_unclear(report):
        return None
    return report.dominant_language


def _plan_langs(report: AcousticReport) -> frozenset[str]:
    """The counted languages, plus the best guess for unclear speech when there is much of it."""
    langs = {code for code, _ in report.lang_shares}
    if is_unclear(report):
        guesses: dict[str, int] = defaultdict(int)
        for span in report.spans:
            if span.language not in langs:
                guesses[span.language] += span.end_ms - span.start_ms
        if guesses:
            langs.add(min(guesses, key=lambda code: (-guesses[code], code)))
    return frozenset(langs or {report.dominant_language})


def _worst_error(model: str, langs: frozenset[str]) -> float:
    return max(PUBLISHED_ERROR[model].get(code, math.inf) for code in langs)


def _route_local(langs: frozenset[str]) -> str:
    """Prefer Parakeet, which times each word; Whisper times whole passages, so it must be clearly more accurate."""
    if langs == {"en"}:
        return PARAKEET_EN
    parakeet, whisper = (_worst_error(m, langs) for m in (PARAKEET_V3, WHISPER))
    if parakeet < math.inf and parakeet <= whisper + WORD_TIMES_WORTH:
        return PARAKEET_V3
    return WHISPER


def _assess(report: AcousticReport) -> tuple[str, bool, tuple[str, ...]]:
    """Return (local model, cloud_recommended, reasons) for the languages in `report`."""
    langs = _plan_langs(report)
    model = _route_local(langs)
    described = ", ".join(
        f"{code} ({share * 100:.1f}%)" for code, share in report.lang_shares
    ) or (f"{report.dominant_language} (no significant language detected)")
    reasons = [f"Languages: {described}; local model {model}"]
    if is_unclear(report):
        reasons.append(
            f"{report.unclear_share * 100:.0f}% of the speech is in an unclear language; "
            "name the languages with -l if you know them"
        )
    flagged = False
    for code in sorted(langs):
        error = PUBLISHED_ERROR[model].get(code)
        if error is None:
            reasons.append(f"{code}: no published error rate for {model}")
        elif error > MAX_PUBLISHED_ERROR:
            reasons.append(f"{code}: {error:.1f}% published error rate for {model}")
        else:
            continue
        flagged = True
    if flagged:
        reasons.append("Consider the cloud engine (ElevenLabs Scribe v2)")
    return model, flagged, tuple(reasons)


def make_plan(
    report: AcousticReport, cfg: TranscribeConfig, cloud_available: bool = False
) -> Plan:
    """Choose engine and models for a report. `auto` always plans local; the CLI may flip it."""
    model, cloud_recommended, reasons = _assess(report)
    if cfg.engine == "cloud":
        reasons = ("Engine set to cloud (ElevenLabs Scribe v2)",) + reasons
        if not cloud_available:
            reasons += ("Cloud engine requested but not available",)
        return Plan(
            engine="cloud",
            asr_model=CLOUD_ASR_MODEL,
            diarizer_model=None,
            cloud_recommended=cloud_recommended,
            reasons=reasons,
            lang_shares=report.lang_shares,
            dominant_language=report.dominant_language,
        )

    if cloud_recommended and not cloud_available:
        reasons += ("Cloud engine not available; staying local",)
    return Plan(
        engine="local",
        asr_model=model,
        diarizer_model=DIARIZER_MODEL if cfg.diarize else None,
        cloud_recommended=cloud_recommended,
        reasons=reasons,
        lang_shares=report.lang_shares,
        dominant_language=report.dominant_language,
    )


def with_cloud_engine(plan: Plan) -> Plan:
    """Return `plan` switched to the ElevenLabs Scribe v2 cloud engine."""
    return replace(
        plan,
        engine="cloud",
        asr_model=CLOUD_ASR_MODEL,
        diarizer_model=None,
        reasons=plan.reasons + ("Switched to cloud (ElevenLabs Scribe v2)",),
    )
