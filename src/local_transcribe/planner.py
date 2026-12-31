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
NAMED_LANG_MIN_PROB = 0.05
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
) -> tuple[tuple[tuple[str, float], ...], str, tuple[tuple[str, float], ...], float]:
    """Return (language shares, dominant language, minor shares, unclear share).

    Speech is clear when its window has `lang_prob >= MIN_SPAN_LANG_PROB`. A language counts
    when its clear speech covers `min_share` of `speech_ms`, which defaults to
    `auto_detect_min_share`. Clear speech in other languages is minor.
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

    if speech_ms <= 0 or not overall:
        return (), "en", (), 0.0
    ranked = sorted(confident.items(), key=lambda item: (-item[1], item[0]))
    clear = [(code, dur / speech_ms) for code, dur in ranked if dur > 0]
    shares = tuple(item for item in clear if item[1] >= min_share)
    minor = tuple(item for item in clear if item[1] < min_share)
    unclear = max(0.0, 1.0 - sum(share for _, share in clear))
    guess = min(overall.items(), key=lambda item: (-item[1], item[0]))[0]
    return shares, shares[0][0] if shares else guess, minor, unclear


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
    """Restrict every span to `allowed_langs`. Any clear speech in a named language then counts."""
    if not allowed_langs:
        return report
    allowed = tuple(dict.fromkeys(normalize_lang_code(code) for code in allowed_langs))
    spans = tuple(_renormalize_span(span, allowed) for span in report.spans)
    shares, dominant, minor, unclear = summarize_languages(spans, report.speech_ms, 0)
    return replace(
        report,
        spans=spans,
        lang_shares=shares,
        dominant_language=dominant,
        minor_shares=minor,
        unclear_share=unclear,
        heard_instead=_heard_instead(report, allowed),
    )


def _heard_instead(report: AcousticReport, allowed: tuple[str, ...]) -> str | None:
    """The main language of the speech that is in no named language, if that is most of it."""
    strange: dict[str, int] = defaultdict(int)
    for span in report.spans:
        named = sum(p for code, p in span.lang_probs if code in allowed)
        if named < NAMED_LANG_MIN_PROB:
            strange[span.language] += span.end_ms - span.start_ms
    if 2 * sum(strange.values()) <= report.speech_ms:
        return None
    return min(strange, key=lambda code: (-strange[code], code))


def is_unsettled(report: AcousticReport) -> bool:
    """True when the counted languages leave out enough speech to change the plan."""
    counted = sum(share for _, share in report.lang_shares)
    left_out = 1.0 - counted if report.speech_ms > 0 else 0.0
    return left_out >= auto_detect_min_share(report.speech_ms)


def only_language(report: AcousticReport, cfg: TranscribeConfig) -> str | None:
    """The language of the whole recording, or None when it may be mixed or is unclear."""
    if len(cfg.allowed_langs or ()) > 1 or len(report.lang_shares) > 1:
        return None
    if is_unsettled(report):
        return None
    return report.dominant_language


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


def _assess(
    report: AcousticReport, cfg: TranscribeConfig
) -> tuple[str, bool, tuple[str, ...]]:
    """Return (local model, cloud_recommended, reasons). The first reason sums up; the rest are warnings."""
    named = frozenset(normalize_lang_code(code) for code in cfg.allowed_langs or ())
    found = frozenset(code for code, _ in report.lang_shares)
    langs = named or found or {report.dominant_language}
    if is_unsettled(report) and not named:
        model = WHISPER
    else:
        model = _route_local(frozenset(langs))
    described = ", ".join(
        f"{code} ({share * 100:.1f}%)" for code, share in report.lang_shares
    ) or (f"{report.dominant_language} (no significant language detected)")
    reasons = [f"Languages: {described}; local model {model}"]
    if report.heard_instead:
        reasons.append(
            f"This sounds like {report.heard_instead}, which -l does not name; "
            "the transcript may be invented"
        )
    if report.unclear_share >= auto_detect_min_share(report.speech_ms):
        reasons.append(
            f"{report.unclear_share * 100:.0f}% of the speech is in an unclear language; "
            "name the languages with -l if you know them"
        )
    if report.minor_shares and model == PARAKEET_EN:
        others = ", ".join(code for code, _ in report.minor_shares)
        reasons.append(
            f"A little speech sounds like {others}; {model} knows only English, "
            "so name the languages with -l if that is right"
        )
    if cfg.vocab_terms and model != WHISPER and cfg.engine != "cloud":
        reasons.append(f"--vocab has no effect with {model}")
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
    model, cloud_recommended, reasons = _assess(report, cfg)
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
