import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from local_transcribe import cli
from local_transcribe.cli import PlannedFile, confirm_batch
from local_transcribe.planner import make_plan
from local_transcribe.types import AcousticReport, SpeechSpan, TranscribeConfig

EN_MODEL = "parakeet-unified-en-0.6b-Q8_0.gguf"


def run_local_transcribe(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "local_transcribe.cli", *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )


@pytest.mark.metal
def test_plan_prints_breakdown_and_writes_nothing(sample15s):
    proc = run_local_transcribe("--plan", str(sample15s))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert "en: " in proc.stderr
    assert EN_MODEL in proc.stderr
    assert not Path(str(sample15s) + ".transcript.jsonl").exists()


@pytest.mark.metal
def test_stdout_carries_only_jsonl(sample15s):
    proc = run_local_transcribe("-y", "-o", "-", str(sample15s))
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["schema_version"] == 2
    assert payload["chunks"] and payload["utterances"] and payload["words"]
    assert payload["provenance"]["asr_model"] == EN_MODEL
    assert payload["source_file"] == str(sample15s)
    assert "Receipt" in proc.stderr
    assert "Segmentation:" in proc.stderr
    assert not Path(str(sample15s) + ".transcript.jsonl").exists()


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == version("local-transcribe")


def test_missing_input_exits_2(tmp_path):
    proc = run_local_transcribe("--plan", str(tmp_path / "nope.wav"))
    assert proc.returncode == 2
    assert "not found" in proc.stderr


def test_explicit_jsonl_output_needs_one_input(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    assert cli.main(["-o", str(tmp_path / "x.jsonl"), str(a), str(b)]) == 2


def _words_payload() -> dict:
    words = []
    t = 0
    for sentence in ("Hello there my friend.", "This is a test.", "Goodbye now."):
        for token in sentence.split():
            words.append(
                {
                    "text": token,
                    "start": t,
                    "end": t + 300,
                    "speaker": "SPEAKER_00",
                    "language": "en",
                }
            )
            t += 350
        t += 3000
    return {
        "schema_version": 2,
        "text": "",
        "utterances": [],
        "chunks": [],
        "words": words,
        "provenance": {"engine": "local"},
    }


def test_rechunk_in_place_and_stdout(tmp_path, capsys):
    path = tmp_path / "sample.transcript.jsonl"
    path.write_text(json.dumps(_words_payload()) + "\n", encoding="utf-8")

    assert cli.main(["rechunk", str(path)]) == 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["chunks"] and payload["utterances"]
    assert payload["text"].startswith("Hello there my friend.")
    assert payload["provenance"] == {"engine": "local"}
    assert not path.with_name(path.name + ".partial").exists()

    capsys.readouterr()
    assert cli.main(["rechunk", "-o", "-", str(path)]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["chunks"] == payload["chunks"]


def test_rechunk_without_words_fails(tmp_path):
    path = tmp_path / "bad.transcript.jsonl"
    path.write_text(json.dumps({"text": "no words"}) + "\n", encoding="utf-8")
    assert cli.main(["rechunk", str(path)]) == 1


def _long_tail_item() -> PlannedFile:
    span = SpeechSpan(0, 60_000, (("sw", 0.7), ("en", 0.3)), "sw", 0.7)
    report = AcousticReport(60_000, 60_000, (span,), (("sw", 1.0),), "sw")
    plan = make_plan(report, TranscribeConfig())
    assert plan.cloud_recommended
    return PlannedFile(Path("a.wav"), "a.wav", report, plan, report)


def test_confirm_batch_non_interactive_stays_local():
    item = _long_tail_item()
    cfg = confirm_batch([item], TranscribeConfig(), prompt_allowed=False)
    assert cfg == TranscribeConfig()
    assert item.plan.engine == "local"


def test_confirm_batch_restrict_replans_without_reanalysis(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    answers = iter(["r", "en"])
    monkeypatch.setattr(cli, "ask", lambda prompt: next(answers))
    item = _long_tail_item()
    cfg = confirm_batch([item], TranscribeConfig(), prompt_allowed=True)
    assert cfg.allowed_langs == ("en",)
    assert item.plan.asr_model == EN_MODEL
    assert not item.plan.cloud_recommended


def test_transcribe_loads_working_directory_env_before_global(
    isolated_env, monkeypatch
):
    from local_transcribe import models

    home = isolated_env
    (home / ".config" / "local-transcribe").mkdir(parents=True)
    (home / ".config" / "local-transcribe" / ".env").write_text(
        "ELEVENLABS_API_KEY=from-global\nELEVENLABS_BASE_URL=https://global.test/v1\n"
    )
    Path(".env").write_text("ELEVENLABS_API_KEY=from-cwd\n")
    Path("a.wav").write_bytes(b"x")
    monkeypatch.setattr(models, "ModelCache", lambda: None)
    seen = {}

    def fake_preflight(paths, cfg, cache):
        seen["key"] = os.environ.get("ELEVENLABS_API_KEY")
        seen["base_url"] = os.environ.get("ELEVENLABS_BASE_URL")
        return [], []

    monkeypatch.setattr(cli, "run_preflight", fake_preflight)

    assert cli.main(["--engine", "cloud", "--plan", "a.wav"]) == 0
    assert seen == {"key": "from-cwd", "base_url": "https://global.test/v1"}


def _inputs(tmp_path, *names: str) -> list[Path]:
    paths = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x00" * 64)
        paths.append(path)
    return paths


def _transcripts(root: Path) -> list[Path]:
    return sorted(root.rglob("*.transcript.jsonl*"))


def test_stdout_mode_prints_one_json_line_per_file_and_nothing_else(
    offline_pipeline, tmp_path, capsys
):
    a, b = _inputs(tmp_path, "a.wav", "b.wav")

    assert cli.main(["-y", "-o", "-", str(a), str(b)]) == 0

    out, err = capsys.readouterr()
    payloads = [json.loads(line) for line in out.splitlines()]
    assert [p["source_file"] for p in payloads] == [str(a), str(b)]
    assert all(p["schema_version"] == 2 for p in payloads)
    assert [w["text"] for w in payloads[0]["words"]] == ["Hello", "world."]
    assert "Receipt" in err and "Segmentation:" in err
    assert "2 transcribed, 0 failed" in err
    assert _transcripts(tmp_path) == []


def test_default_output_lands_next_to_each_input(offline_pipeline, tmp_path):
    a, b = _inputs(tmp_path, "one/a.wav", "two/b.m4a")

    assert cli.main(["-y", str(a), str(b)]) == 0

    assert _transcripts(tmp_path) == [
        tmp_path / "one" / "a.wav.transcript.jsonl",
        tmp_path / "two" / "b.m4a.transcript.jsonl",
    ]
    payload = json.loads((tmp_path / "two" / "b.m4a.transcript.jsonl").read_text())
    assert payload["source_file"] == str(b)
    assert payload["text"] == "Hello world."


def test_a_file_that_fails_to_transcribe_does_not_stop_the_batch(
    offline_pipeline, tmp_path, capsys
):
    bad, good = _inputs(tmp_path, "bad.wav", "good.wav")
    offline_pipeline.fail_asr.add("bad.wav")

    assert cli.main(["-y", str(bad), str(good)]) == cli.EXIT_FAILED

    assert _transcripts(tmp_path) == [tmp_path / "good.wav.transcript.jsonl"]
    err = capsys.readouterr().err
    assert f"✗ {bad}: decoder failed" in err
    assert "1 transcribed, 1 failed" in err


def test_a_file_that_fails_to_decode_does_not_stop_the_batch(
    offline_pipeline, tmp_path, capsys
):
    bad, good = _inputs(tmp_path, "bad.wav", "good.wav")
    offline_pipeline.fail_decode.add("bad.wav")

    assert cli.main(["-y", str(bad), str(good)]) == cli.EXIT_FAILED

    assert _transcripts(tmp_path) == [tmp_path / "good.wav.transcript.jsonl"]
    assert "1 transcribed, 1 failed" in capsys.readouterr().err


def test_plan_only_prints_the_plan_and_transcribes_nothing(
    offline_pipeline, tmp_path, capsys
):
    (a,) = _inputs(tmp_path, "a.wav")

    assert cli.main(["--plan", str(a)]) == 0

    out, err = capsys.readouterr()
    assert out == ""
    assert "Pre-flight plan" in err and EN_MODEL in err
    assert offline_pipeline.model.calls == []
    assert _transcripts(tmp_path) == []


def test_same_named_inputs_colliding_in_one_output_dir_exit_2(
    offline_pipeline, tmp_path
):
    a1, a2 = _inputs(tmp_path, "x/a.wav", "y/a.wav")
    out = tmp_path / "out"

    assert cli.main(["-y", "-o", f"{out}/", str(a1), str(a2)]) == cli.EXIT_USAGE

    assert not out.exists()
    assert offline_pipeline.model.calls == []
