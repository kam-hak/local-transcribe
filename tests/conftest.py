import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pytest
import transcribe_cpp
from fakes import ENGLISH, FakeModel, FakeModelCache, caps, result, speech_report, word

SAY = Path("/usr/bin/say")
SPOKEN_SAMPLE_TEXT = (
    "Today we are testing local speech transcription and speaker diarization "
    "on Apple Silicon Metal. The recording should be detected as English, "
    "transcribed with the Parakeet model, and split into clear sentences."
)

# Captured before any test rewrites HOME, so the metal tier can still find GGUF models.
_REAL_HOME = Path.home()
_MODEL_DIRS = (
    Path(".local") / "share" / "local-transcribe" / "models",
    Path("Library") / "Application Support" / "Hex" / "models",
)
METAL_MODELS = (
    "silero-vad-v6.2-F32.gguf",
    "lang-id-voxlingua107-ecapa-Q8_0.gguf",
    "parakeet-unified-en-0.6b-Q8_0.gguf",
    "diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf",
)
_SCRUBBED_ENV = (
    "ELEVENLABS_API_KEY",
    "ELEVENLABS_BASE_URL",
    "LOCAL_TRANSCRIBE_CLOUD_MODEL",
    "LOCAL_TRANSCRIBE_MODELS_DIR",
)


def _model_exists(name: str) -> bool:
    chosen = os.getenv("LOCAL_TRANSCRIBE_MODELS_DIR")
    folders = [Path(chosen).expanduser()] if chosen else []
    folders += [_REAL_HOME / folder for folder in _MODEL_DIRS]
    return any((folder / name).is_file() for folder in folders)


def _network_blocked(*args, **kwargs):
    raise AssertionError(
        "tests must not reach the network; monkeypatch httpx in the test that needs it"
    )


@pytest.fixture(autouse=True)
def isolated_env(tmp_path_factory, monkeypatch, request):
    """Run every test with a throwaway HOME and cwd, no cloud credentials and no network.

    `cli.main` calls `load_env()`, which reads `./.env` and `~/.config/local-transcribe/.env`
    into `os.environ`. Without this, a real ELEVENLABS_API_KEY on the developer's machine
    would enter the test process and turn "key unset" cases into real uploads.
    """
    is_metal = request.node.get_closest_marker("metal") is not None
    if is_metal and (missing := [m for m in METAL_MODELS if not _model_exists(m)]):
        pytest.skip(
            f"run local-transcribe -d on an English recording first: no {missing[0]}"
        )
    home = tmp_path_factory.mktemp("home")
    if is_metal:
        for rel in _MODEL_DIRS:
            real = _REAL_HOME / rel
            if real.is_dir():
                (home / rel).parent.mkdir(parents=True, exist_ok=True)
                (home / rel).symlink_to(real)
    work = tmp_path_factory.mktemp("cwd")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    for var in _SCRUBBED_ENV:
        if is_metal and var == "LOCAL_TRANSCRIBE_MODELS_DIR":
            continue
        # setenv first so monkeypatch restores (or removes) whatever load_dotenv writes.
        monkeypatch.setenv(var, "scrubbed")
        monkeypatch.delenv(var)
    monkeypatch.setattr(httpx, "post", _network_blocked)
    monkeypatch.setattr(httpx, "stream", _network_blocked)
    return home


SCRIBE_WORDS = [
    {"text": "Hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0"},
    {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing", "speaker_id": "speaker_0"},
    {"text": "there.", "start": 0.5, "end": 0.9, "type": "word", "speaker_id": "speaker_0"},
    {"text": "Konnichiwa", "start": 3.0, "end": 3.6, "type": "word", "speaker_id": "speaker_1"},
    {"text": "friend.", "start": 3.7, "end": 4.1, "type": "word", "speaker_id": "speaker_1"},
]  # fmt: skip


@dataclass
class OfflinePipeline:
    """Records what the real CLI pipeline did when decode, analysis and models are faked.

    `reports` maps an input's file name to the language probabilities its analysis returns
    (English when absent). Names in `fail_decode` / `fail_asr` raise at that stage.
    """

    reports: dict[str, tuple[tuple[str, float], ...]] = field(default_factory=dict)
    fail_decode: set[str] = field(default_factory=set)
    fail_asr: set[str] = field(default_factory=set)
    uploads: list[dict] = field(default_factory=list)
    model: FakeModel | None = None
    _names: list[str] = field(default_factory=list)

    def name_of(self, pcm) -> str:
        return self._names[int(pcm[0])]


@pytest.fixture
def offline_pipeline(monkeypatch):
    """Run `cli.main` end to end without ffmpeg, models or network.

    Fakes only the seams: `decode_audio_pcm`, `analyze_audio`, `ModelCache` and
    `httpx.post` (which records each upload). Planning, the cloud prompt, execution,
    segmentation and output writing are the real code.
    """
    from local_transcribe import analyze, audio, models
    from local_transcribe.planner import renormalize_report

    pipe = OfflinePipeline()

    def decode(path):
        name = Path(path).name
        if name in pipe.fail_decode:
            raise RuntimeError(f"ffmpeg failed decoding {path}")
        if name not in pipe._names:
            pipe._names.append(name)
        # The first sample tags the PCM with its file so later stages can tell inputs apart.
        return np.full(5 * 16_000, float(pipe._names.index(name)), dtype=np.float32)

    def analyze_audio(pcm, cfg, cache=None):
        report = speech_report(pipe.reports.get(pipe.name_of(pcm), ENGLISH))
        return renormalize_report(report, cfg.allowed_langs)

    def asr(pcm, **kwargs):
        if pipe.name_of(pcm) in pipe.fail_asr:
            raise transcribe_cpp.TranscribeError("decoder failed")
        return result(
            "Hello world.", words=[word("Hello", 0, 400), word("world.", 500, 900)]
        )

    def post(url, *, headers, files, timeout):
        pipe.uploads.append(
            {
                "url": url,
                "file": next(v[0] for k, v in files if k == "file"),
                "fields": [(k, v[1]) for k, v in files if k != "file"],
            }
        )
        payload = {"text": "Hello there. Konnichiwa friend.", "words": SCRIBE_WORDS}
        return _FakeResponse(payload)

    pipe.model = FakeModel(caps(languages=("en", "sw")), asr)
    monkeypatch.setattr(audio, "decode_audio_pcm", decode)
    monkeypatch.setattr(analyze, "analyze_audio", analyze_audio)
    monkeypatch.setattr(
        models, "ModelCache", lambda: FakeModelCache(default=pipe.model)
    )
    monkeypatch.setattr(httpx, "post", post)
    return pipe


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _to_wav_15s(source: Path, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
         "-af", "apad", "-t", "15", "-ar", "16000", "-ac", "1", str(out)],
        check=True,
    )  # fmt: skip


@pytest.fixture(scope="session")
def sample15s(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    work = tmp_path_factory.mktemp("audio")
    out = work / "sample15s.wav"
    env_sample = os.getenv("LOCAL_TRANSCRIBE_SAMPLE_AUDIO")
    if env_sample:
        source = Path(env_sample)
        if not source.exists():
            pytest.skip(f"LOCAL_TRANSCRIBE_SAMPLE_AUDIO not found: {source}")
    elif SAY.exists():
        source = work / "spoken.aiff"
        subprocess.run([str(SAY), "-o", str(source), SPOKEN_SAMPLE_TEXT], check=True)
    else:
        pytest.skip("set LOCAL_TRANSCRIBE_SAMPLE_AUDIO; /usr/bin/say is macOS-only")
    _to_wav_15s(source, out)
    return out
