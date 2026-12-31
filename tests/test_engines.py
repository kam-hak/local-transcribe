import itertools
import subprocess
import sys
import urllib.request
from types import SimpleNamespace

import fakes
import httpx
import numpy as np
import pytest
import transcribe_cpp
from fakes import FakeModelCache

from local_transcribe import analyze as analyze_mod
from local_transcribe.analyze import analyze_audio, build_windows
from local_transcribe.audio import AUDIO_PREP_DESC, decode_audio_pcm, pcm_duration_ms
from local_transcribe.cli import describe_result
from local_transcribe.models import MODEL_URLS, ModelCache, resolve_model_path
from local_transcribe.planner import (
    CLOUD_ASR_MODEL,
    DIARIZER_MODEL,
    make_plan,
    summarize_languages,
)
from local_transcribe.transcribe import (
    _normalize_elevenlabs_words,
    execute_plan,
    join_short,
    plan_slices,
    silence_cuts,
    transcribe_cloud_words,
)
from local_transcribe.types import (
    SCHEMA_VERSION,
    AcousticReport,
    Plan,
    SpeechSpan,
    TranscribeConfig,
    Word,
)

LOCAL_MODELS = (
    "silero-vad-v6.2-F32.gguf",
    "parakeet-unified-en-0.6b-Q8_0.gguf",
    "lang-id-voxlingua107-ecapa-Q8_0.gguf",
    "diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf",
)


@pytest.mark.metal
@pytest.mark.parametrize("filename", LOCAL_MODELS)
def test_resolve_model_path_finds_local_gguf(filename):
    path = resolve_model_path(filename, auto_download=False)
    assert path.name == filename
    assert path.stat().st_size > 0


def test_resolve_model_path_unknown_model_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_TRANSCRIBE_MODELS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no known download URL"):
        resolve_model_path("not-a-model.gguf")


def test_decode_audio_missing_ffmpeg_gives_install_hint(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="brew install ffmpeg"):
        decode_audio_pcm(audio)


def test_build_windows_merges_splits_and_drops_short():
    windows = build_windows([(0, 500), (800, 2000), (5000, 5300), (10_000, 35_000)])
    assert windows[0] == (0, 2000)
    assert (5000, 5300) not in windows
    long_run = windows[1:]
    assert long_run[0][0] == 10_000 and long_run[-1][1] == 35_000
    assert all(b - a <= 10_000 for a, b in long_run)
    assert all(a2 == b1 for (_, b1), (a2, _) in itertools.pairwise(long_run))


def test_build_windows_keeps_short_segments_when_nothing_else():
    assert build_windows([(0, 300), (2000, 2500)]) == [(0, 300), (2000, 2500)]
    assert build_windows([]) == []


def test_plan_slices_cuts_at_silence():
    slices = plan_slices(70_000, 28_000, [10_000, 25_000, 40_000, 52_000])
    assert slices == [(0, 25_000), (25_000, 52_000), (52_000, 70_000)]
    assert plan_slices(70_000, 28_000, []) == [
        (0, 28_000),
        (28_000, 56_000),
        (56_000, 70_000),
    ]
    assert plan_slices(5000, 28_000, []) == [(0, 5000)]


def _mixed_report(*spans, total=None):
    speech = tuple((a, b) for a, b, _ in spans)
    spans = tuple(SpeechSpan(a, b, ((c, 0.9),), c, 0.9) for a, b, c in spans)
    speech_ms = sum(b - a for a, b in speech)
    shares = summarize_languages(spans, speech_ms)
    return AcousticReport(
        total or speech[-1][1], speech_ms, spans, *shares, speech=speech
    )


@pytest.mark.parametrize(
    "report, n_calls, language",
    [
        (_mixed_report((0, 9000, "en"), (11_000, 20_000, "ja")), 2, None),
        (_mixed_report((0, 9000, "ja"), (11_000, 20_000, "ja")), 1, "ja"),
    ],
)
def test_mixed_languages_run_one_stretch_at_a_time_without_a_hint(
    report, n_calls, language, tmp_path
):
    model = fakes.FakeModel(
        fakes.caps(languages=("en", "ja"), max_timestamp_kind="segment"),
        lambda pcm, **kw: fakes.result("x", segments=[fakes.segment("x", 0, 60_000)]),
    )
    cfg = TranscribeConfig()
    plan = make_plan(report, cfg)
    pcm = np.zeros(20 * 16_000, dtype=np.float32)
    cache = FakeModelCache(default=model)

    out = execute_plan(plan, pcm, tmp_path / "a.wav", report, cfg, cache)

    assert len(model.calls) == n_calls
    assert {kw["language"] for _, kw in model.calls} == {language}
    assert sum(n for n, _ in model.calls) == len(pcm), (
        "every sample is transcribed once"
    )
    assert max(w.end for w in out.words) == 20_000, "no word ends after the audio"


def test_a_short_reply_is_never_cut_and_joins_its_nearer_neighbour():
    # A real case: "Never." at 15.4 s fell on the midpoint between two longer stretches.
    speech = ((10_000, 14_686), (15_410, 15_830), (16_898, 20_000))
    joined = join_short(speech)
    assert joined == [(10_000, 15_830), (16_898, 20_000)]
    assert silence_cuts(joined, 0) == [16_364]
    assert join_short(((0, 300),)) == [(0, 300)]
    assert join_short(((0, 300), (400, 600), (9000, 9500))) == [(0, 9500)]


def test_quick_turns_are_cut_at_every_silence():
    # A real case: sentences 0.3 s apart in turn English and Spanish.
    turns = tuple((i * 1800, i * 1800 + 1500) for i in range(8))
    assert len(silence_cuts(join_short(turns), 0)) == 7


def test_nothing_is_transcribed_where_nobody_speaks(tmp_path):
    model = fakes.FakeModel(fakes.caps(), lambda pcm, **kw: fakes.result("Thank you."))
    report = AcousticReport(60_000, 0, (), (), "en")
    cfg = TranscribeConfig()
    pcm = np.zeros(60 * 16_000, dtype=np.float32)
    cache = FakeModelCache(default=model)
    out = execute_plan(make_plan(report, cfg), pcm, tmp_path / "a", report, cfg, cache)
    assert model.calls == [] and out.text == "" and out.words == ()
    assert "! No speech found" in describe_result(out)


def test_the_last_word_of_a_turn_keeps_its_speaker(tmp_path):
    words = [fakes.word("wall.", 5360, 7040), fakes.word("I", 7040, 7120)]
    turns = [fakes.speaker_segment(0, 5680, 1), fakes.speaker_segment(6640, 13_600, 2)]
    model = fakes.FakeModel(
        fakes.caps(),
        lambda pcm, **kw: fakes.result(words=words),
        diarize=lambda pcm: turns,
    )
    report = _mixed_report((2210, 5630, "en"), (6626, 13_534, "en"))
    cfg = TranscribeConfig(diarize=True)
    pcm = np.zeros(14 * 16_000, dtype=np.float32)
    cache = FakeModelCache(default=model)
    out = execute_plan(make_plan(report, cfg), pcm, tmp_path / "a", report, cfg, cache)
    assert [(w.text, w.end, w.speaker) for w in out.words] == [
        ("wall.", 5630, "A"),
        ("I", 7120, "B"),
    ]


def test_the_receipt_names_lost_speech_and_unused_vocabulary(tmp_path):
    model = fakes.FakeModel(
        fakes.caps(), lambda pcm, **kw: fakes.result(words=[fakes.word("hi", 0, 900)])
    )
    report = _mixed_report((0, 1000, "en"), (61_000, 68_000, "en"))
    cfg = TranscribeConfig(vocab_terms=("Kubernetes",))
    pcm = np.zeros(68 * 16_000, dtype=np.float32)
    cache = FakeModelCache(default=model)
    out = execute_plan(make_plan(report, cfg), pcm, tmp_path / "a", report, cfg, cache)
    receipt = describe_result(out)
    assert "! Few or no words for 7s of speech, at 01:01" in receipt
    assert "Vocabulary:    0 terms" in receipt


@pytest.mark.parametrize("code, hint", [("jv", "jw"), ("fil", "tl"), ("ja", "ja")])
def test_whisper_is_told_a_language_by_its_own_name(code, hint, tmp_path):
    model = fakes.FakeModel(
        fakes.caps(languages=("en", "ja", "jw", "tl"), max_timestamp_kind="segment"),
        lambda pcm, **kw: fakes.result("x"),
    )
    report = _mixed_report((0, 9000, code))
    cfg = TranscribeConfig()
    pcm = np.zeros(9 * 16_000, dtype=np.float32)
    cache = FakeModelCache(default=model)
    execute_plan(make_plan(report, cfg), pcm, tmp_path / "a", report, cfg, cache)
    assert [kw["language"] for _, kw in model.calls] == [hint]


def test_the_engine_loads_with_stderr_closed():
    code = "import os; os.close(2); import sys; sys.stderr = None; import local_transcribe.models"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_the_engine_prints_nothing():
    code = "import local_transcribe.models"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
    assert proc.stdout == b"" and proc.stderr == b""


@pytest.mark.online
@pytest.mark.parametrize("url", MODEL_URLS.values(), ids=MODEL_URLS.keys())
def test_every_model_address_answers(url):
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as response:
        assert response.status == 200


class _FakeSession:
    def __init__(self, fn):
        self.run = fn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeAnalysisCache:
    """VAD finds `n_segments` 1.5 s speech runs; LangID returns `script[i]` as the top
    language on its i-th call (English when the script runs out)."""

    def __init__(self, n_segments, script=()):
        self.langid_calls = 0
        self.script = list(script)
        segs = tuple(
            transcribe_cpp.VadSegment(
                start_sample=i * 48_000, end_sample=i * 48_000 + 24_000
            )
            for i in range(n_segments)
        )
        vad_result = transcribe_cpp.VadResult(probs=(), first_frame=0, segments=segs)
        self.vad = SimpleNamespace(
            vad_session=lambda: _FakeSession(lambda pcm: vad_result)
        )
        self.lid = SimpleNamespace(
            langid_info=transcribe_cpp.LangIdInfo(
                sample_rate=16_000, n_labels=107, min_audio_ms=500, max_audio_ms=0
            ),
            langid_session=lambda: _FakeSession(self._langid),
        )

    def _langid(self, pcm):
        call = self.langid_calls
        self.langid_calls += 1
        top = self.script[call] if call < len(self.script) else "en"
        other = "jpn" if top == "en" else "en"
        return transcribe_cpp.LangIdResult(
            candidates=(_candidate(0, top, 0.9), _candidate(1, other, 0.1)),
            allowed_mass=1.0,
        )

    def get(self, filename, auto_download=True):
        return self.vad if filename == analyze_mod.VAD_MODEL_FILENAME else self.lid


def _candidate(index, code, p):
    return transcribe_cpp.LangIdCandidate(
        index=index, code=code, name=code, p=p, logit=0.0
    )


def test_analyze_audio_checks_the_language_of_every_window():
    script = (["en"] * 3 + ["ja"] * 2) * 16
    cache = _FakeAnalysisCache(80, script)
    report = analyze_audio(
        np.zeros(80 * 48_000, dtype=np.float32), TranscribeConfig(), cache
    )
    assert [s.language for s in report.spans] == script
    assert dict(report.lang_shares) == {"en": 0.6, "ja": 0.4}
    assert report.speech_ms == 80 * 1500
    assert len(report.speech) == 80 and report.speech[1] == (3000, 4500)


def test_analyze_audio_reports_unclear_speech(monkeypatch):
    cache = _FakeAnalysisCache(4)
    monkeypatch.setattr(
        analyze_mod, "_langid_probs", lambda *a: (("gl", 0.5), ("es", 0.47))
    )
    report = analyze_audio(
        np.zeros(192_000, dtype=np.float32), TranscribeConfig(), cache
    )
    assert report.lang_shares == () and report.unclear_share == 1.0


def test_analyze_audio_empty_pcm_uses_allowed_language():
    report = analyze_audio(
        np.zeros(0, dtype=np.float32),
        TranscribeConfig(allowed_langs=("ja", "en")),
        object(),
    )
    assert report == AcousticReport(0, 0, (), (), "ja")


@pytest.mark.metal
def test_local_metal_end_to_end(sample15s):
    cache = ModelCache()
    pcm = decode_audio_pcm(sample15s)
    assert pcm.dtype == np.float32
    assert abs(len(pcm) - 240_000) <= 1600
    assert pcm_duration_ms(pcm) == pytest.approx(15_000, abs=100)

    cfg = TranscribeConfig(diarize=True)
    report = analyze_audio(pcm, cfg, cache)
    assert report.dominant_language == "en"
    assert report.speech_ms > 0

    plan = make_plan(report, cfg)
    assert plan.engine == "local"
    assert plan.asr_model == "parakeet-unified-en-0.6b-Q8_0.gguf"
    assert plan.diarizer_model == DIARIZER_MODEL

    result = execute_plan(plan, pcm, sample15s, report, cfg, cache)
    assert result.words and result.chunks and result.utterances
    assert all(w.text.strip() and w.speaker and w.language for w in result.words)
    english = sum(w.language == "en" for w in result.words)
    assert english > len(result.words) // 2, "LangID may mis-tag short windows"
    assert result.dominant_language == "en"
    assert result.text.strip()
    assert result.provenance.diarizer_model == DIARIZER_MODEL
    assert result.provenance.audio_prep == AUDIO_PREP_DESC

    payload = result.to_jsonl_dict(sample15s, sample15s.stat().st_size, "audio/wav")
    assert payload["schema_version"] == SCHEMA_VERSION == 2
    assert payload["language_code"] == "en"
    assert payload["provenance"]["engine"] == "local"
    assert payload["provenance"]["diarization_enabled"] is True


SCRIBE_WORDS = [
    {"text": "Hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0"},
    {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing", "speaker_id": "speaker_0"},
    {"text": "there.", "start": 0.5, "end": 0.9, "type": "word", "speaker_id": "speaker_0"},
    {"text": "Konnichiwa", "start": 3.0, "end": 3.6, "type": "word", "speaker_id": "speaker_1"},
    {"text": "friend.", "start": 3.7, "end": 4.1, "type": "word", "speaker_id": "speaker_1"},
]  # fmt: skip


def test_normalize_elevenlabs_words_converts_seconds_and_labels_speakers():
    assert _normalize_elevenlabs_words(SCRIBE_WORDS) == [
        Word("Hello", 0, 400, "A"),
        Word("there.", 500, 900, "A"),
        Word("Konnichiwa", 3000, 3600, "B"),
        Word("friend.", 3700, 4100, "B"),
    ]


@pytest.fixture
def scribe(monkeypatch):
    monkeypatch.delenv("LOCAL_TRANSCRIBE_CLOUD_MODEL", raising=False)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "https://scribe.test/v1")
    captured = {}

    def fake_post(url, *, headers, files, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["fields"] = [(k, v[1]) for k, v in files if k != "file"]
        payload = {"text": "Hello there. Konnichiwa friend.", "words": SCRIBE_WORDS}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr(httpx, "post", fake_post)
    return captured


def _report(shares):
    spans = (
        SpeechSpan(0, 1000, (("en", 0.9),), "en", 0.9),
        SpeechSpan(3000, 4200, (("ja", 0.8),), "ja", 0.8),
    )
    return AcousticReport(5000, 2200, spans, shares, "en")


def test_transcribe_cloud_words_sends_scribe_fields(scribe, tmp_path):
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"\x00" * 64)
    shares = (("en", 1.0),)
    plan = Plan("cloud", CLOUD_ASR_MODEL, None, False, ("test",), shares, "en")
    terms = tuple(f"term{i}" for i in range(120))
    cfg = TranscribeConfig(diarize=False, vocab_terms=terms)

    words, text = transcribe_cloud_words(audio, plan, _report(shares), cfg)

    assert scribe["url"] == "https://scribe.test/v1/speech-to-text"
    assert scribe["headers"] == {"xi-api-key": "test-key"}
    fields = scribe["fields"]
    assert ("model_id", "scribe_v2") in fields
    assert ("diarize", "false") in fields
    assert ("language_code", "en") in fields
    assert [v for k, v in fields if k == "keyterms"] == list(terms[:100])
    assert text == "Hello there. Konnichiwa friend."
    assert [w.text for w in words] == ["Hello", "there.", "Konnichiwa", "friend."]


def test_transcribe_cloud_words_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    plan = Plan("cloud", CLOUD_ASR_MODEL, None, False, (), (), "en")
    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
        transcribe_cloud_words(
            tmp_path / "x.mp3", plan, _report(()), TranscribeConfig()
        )


def test_execute_plan_cloud_segments_and_provenance(scribe, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CLOUD_MODEL", "scribe_v2_test")
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"\x00" * 64)
    shares = (("en", 0.6), ("ja", 0.4))
    plan = Plan("cloud", CLOUD_ASR_MODEL, None, False, ("test",), shares, "en")
    cfg = TranscribeConfig(diarize=True, vocab_terms=("PostgreSQL", "GraphQL"))

    result = execute_plan(
        plan, np.zeros(80_000, dtype=np.float32), audio, _report(shares), cfg
    )

    fields = scribe["fields"]
    assert ("model_id", "scribe_v2_test") in fields
    assert ("diarize", "true") in fields
    assert not any(k == "language_code" for k, _ in fields)
    assert [v for k, v in fields if k == "keyterms"] == ["PostgreSQL", "GraphQL"]

    assert [w.text for w in result.words] == [
        "Hello",
        "there.",
        "Konnichiwa",
        "friend.",
    ]
    assert [w.language for w in result.words] == ["en", "en", "ja", "ja"]
    assert [w.speaker for w in result.words] == ["A", "A", "B", "B"]
    assert [u.speaker for u in result.utterances] == ["A", "B"]
    assert result.chunks and result.text == "Hello there. Konnichiwa friend."
    assert result.duration_ms == 5000

    prov = result.provenance
    assert prov.engine == "cloud"
    assert prov.asr_model == "scribe_v2_test"
    assert prov.diarizer_model == "scribe_v2_test_diarize"
    assert prov.diarization_enabled is True
    assert prov.lang_distribution == shares
    assert prov.vocab_count == 2
    assert prov.vocab_sha256 and len(prov.vocab_sha256) == 64
    assert prov.chunking_strategy == "uax29_uterm_pause_v1"
    assert prov.audio_prep == AUDIO_PREP_DESC


# Local ASR glue: execute_plan on a fake transcribe.cpp model whose results are
# transcribe_cpp's own dataclasses (see tests/fakes.py).

SR = 16_000
ASR_FILE = "asr.gguf"


def _local_plan(dominant="en", diarizer=None):
    return Plan("local", ASR_FILE, diarizer, False, (), ((dominant, 1.0),), dominant)


def _silent_report(ms, dominant="en"):
    return AcousticReport(ms, ms, (), ((dominant, 1.0),), dominant)


def _run_local(model, seconds, cfg=None, dominant="en", models=None):
    pcm = np.zeros(seconds * SR, dtype=np.float32)
    cache = FakeModelCache({ASR_FILE: model, **(models or {})})
    plan = _local_plan(dominant, diarizer=next(iter(models), None) if models else None)
    report = _silent_report(seconds * 1000, dominant)
    return execute_plan(plan, pcm, "clip.wav", report, cfg or TranscribeConfig(), cache)


def _timed(words):
    return [(w.text, w.start, w.end) for w in words]


@pytest.mark.parametrize(
    "pieces",
    [
        ["▁Hel", "lo", ",", "▁wor", "ld."],  # sentencepiece (Parakeet, Qwen3)
        [" Hel", "lo", ",", " wor", "ld."],  # byte-level BPE (Whisper)
    ],
)
def test_local_tokens_join_into_words_with_slice_offsets(pieces):
    times = [(0, 100), (100, 200), (200, 250), (300, 400), (400, 500)]
    tokens = [fakes.token(p, t0, t1) for p, (t0, t1) in zip(pieces, times)]
    model = fakes.FakeModel(
        fakes.caps(max_timestamp_kind="token", max_audio_ms=30_000),
        lambda pcm, **kw: fakes.result("Hello, world.", tokens=tokens),
    )

    result = _run_local(model, 40)  # two slices: [0, 28 s) and [28 s, 40 s)

    assert _timed(result.words) == [
        ("Hello,", 0, 250),
        ("world.", 300, 500),
        ("Hello,", 28_000, 28_250),
        ("world.", 28_300, 28_500),
    ]


def test_local_words_are_stripped_and_blank_words_dropped():
    words = [
        fakes.word(" Hello", 0, 400),
        fakes.word(" ", 400, 450),
        fakes.word("world.", 500, 900),
    ]
    model = fakes.FakeModel(
        fakes.caps(), lambda pcm, **kw: fakes.result("Hello world.", words=words)
    )

    assert _timed(_run_local(model, 5).words) == [
        ("Hello", 0, 400),
        ("world.", 500, 900),
    ]


def test_segment_only_models_spread_words_evenly_over_each_segment():
    segs = [fakes.segment(" one two three four ", 1000, 5000)]
    model = fakes.FakeModel(
        fakes.caps(max_timestamp_kind="segment"),
        lambda pcm, **kw: fakes.result("one two three four", segments=segs),
    )

    assert _timed(_run_local(model, 6).words) == [
        ("one", 1000, 2000),
        ("two", 2000, 3000),
        ("three", 3000, 4000),
        ("four", 4000, 5000),
    ]


def _echo_model(**caps_kw):
    return fakes.FakeModel(
        fakes.caps(**caps_kw),
        lambda pcm, **kw: fakes.result("hi", words=[fakes.word("hi", 10, 20)]),
    )


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("token", "word"), ("word", "word"), ("segment", "segment"), ("none", "none")],
)
def test_asr_asks_for_the_finest_timestamps_up_to_words(kind, expected):
    model = _echo_model(max_timestamp_kind=kind)
    _run_local(model, 5)
    assert [kw["timestamps"] for _, kw in model.calls] == [expected]


@pytest.mark.parametrize(
    ("languages", "expected"),
    [(("en", "de"), "en"), (("en",), None), (("de", "fr"), None)],
)
def test_asr_pins_language_only_on_multilingual_models_that_know_it(
    languages, expected
):
    model = _echo_model(languages=languages)
    _run_local(model, 5, dominant="en")
    assert model.calls[0][1]["language"] == expected


@pytest.mark.parametrize(
    ("features", "terms", "expected"),
    [
        ({"vocabulary"}, ("PostgreSQL", "GraphQL"), ["PostgreSQL", "GraphQL"]),
        ((), ("PostgreSQL",), None),
        ({"vocabulary"}, (), None),
    ],
)
def test_asr_passes_vocabulary_only_when_the_model_supports_it(
    features, terms, expected
):
    model = fakes.FakeModel(
        fakes.caps(),
        lambda pcm, **kw: fakes.result("hi", words=[fakes.word("hi", 10, 20)]),
        features=features,
    )
    _run_local(model, 5, cfg=TranscribeConfig(vocab_terms=terms))
    assert model.calls[0][1]["vocabulary"] == expected


def test_bounded_models_get_every_slice_under_their_window():
    model = _echo_model(max_audio_ms=30_000)

    result = _run_local(model, 70)

    lengths = [n for n, _ in model.calls]
    assert lengths == [28 * SR, 28 * SR, 14 * SR]
    assert [w.start for w in result.words] == [10, 28_010, 56_010]


def _too_long_over(limit_s):
    def run(pcm, **kw):
        if len(pcm) > limit_s * SR:
            raise transcribe_cpp.InputTooLong("input too long")
        return fakes.result("hi", words=[fakes.word("hi", 10, 20)])

    return run


def test_unbounded_model_that_rejects_long_input_is_retried_in_windows():
    model = fakes.FakeModel(fakes.caps(max_audio_ms=0), _too_long_over(28))

    result = _run_local(model, 70)

    assert [n for n, _ in model.calls] == [70 * SR, 28 * SR, 28 * SR, 14 * SR]
    assert [w.start for w in result.words] == [10, 28_010, 56_010]


def test_bounded_model_that_still_rejects_its_window_raises():
    model = fakes.FakeModel(fakes.caps(max_audio_ms=30_000), _too_long_over(10))
    with pytest.raises(transcribe_cpp.InputTooLong):
        _run_local(model, 40)


def test_slices_too_short_for_the_model_are_skipped():
    def run(pcm, **kw):
        if len(pcm) < 2 * SR:
            raise transcribe_cpp.InputTooShort("input too short")
        return fakes.result("hi", words=[fakes.word("hi", 10, 20)])

    model = fakes.FakeModel(fakes.caps(max_audio_ms=30_000), run)

    result = _run_local(model, 57)  # slices of 28 s, 28 s and 1 s

    assert len(model.calls) == 3
    assert [w.start for w in result.words] == [10, 28_010]
    assert result.text == "hi hi"


def test_local_diarization_labels_words_by_speaker_turn():
    asr = fakes.FakeModel(
        fakes.caps(),
        lambda pcm, **kw: fakes.result(
            "Hi. Yo.",
            words=[fakes.word("Hi.", 100, 400), fakes.word("Yo.", 1200, 1500)],
        ),
    )
    turns = [fakes.speaker_segment(0, 1000, 0), fakes.speaker_segment(1000, 2000, 1)]
    diar = fakes.FakeModel(fakes.caps(), None, diarize=lambda pcm: turns)

    result = _run_local(
        asr, 5, cfg=TranscribeConfig(diarize=True), models={"diar.gguf": diar}
    )

    assert [w.speaker for w in result.words] == ["A", "B"]
    assert [u.speaker for u in result.utterances] == ["A", "B"]
    assert result.provenance.diarizer_model == "diar.gguf"
