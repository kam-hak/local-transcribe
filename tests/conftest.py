import os
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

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
_SCRUBBED_ENV = (
    "ELEVENLABS_API_KEY",
    "ELEVENLABS_BASE_URL",
    "LOCAL_TRANSCRIBE_CLOUD_MODEL",
    "LOCAL_TRANSCRIBE_MODELS_DIR",
)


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
