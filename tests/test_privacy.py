"""The README's privacy promise, checked over every combination of the inputs that decide it.

README "Privacy and sensitive recordings": local transcription never sends audio over the
network; `--engine local` and `--engine auto` upload nothing unless the user accepts the
cloud prompt; `-y` with `--engine auto` never uploads, because `-y` skips the prompt.

The oracle below is written from that text, not from the code. Every cell runs the real
`cli.main`; only decode, analysis, models and `httpx.post` are faked (`offline_pipeline`).
"""

import itertools
import sys

import pytest
from fakes import ENGLISH, SWAHILI, speech_report

from local_transcribe import cli
from local_transcribe.planner import make_plan
from local_transcribe.types import TranscribeConfig

# What the user types at each prompt, in order. "r" asks for languages next.
ANSWER_SCRIPTS = {"": [""], "c": ["c"], "r": ["r", "en"]}

ENGINES = ("auto", "local", "cloud")
MATRIX = list(
    itertools.product(
        ENGINES,
        (True, False),  # key set
        (True, False),  # file flagged for cloud
        (True, False),  # stdin is a TTY
        (True, False),  # -y
        ANSWER_SCRIPTS,
    )
)


def expected_upload(engine, key, flagged, tty, yes, answer) -> bool:
    if not key:
        return False
    if engine == "cloud":
        return True
    return engine == "auto" and not yes and tty and flagged and answer == "c"


def expected_prompt(engine, key, flagged, tty, yes) -> bool:
    return engine == "auto" and key and flagged and tty and not yes


class ScriptedStdin:
    def __init__(self, tty: bool, answers: list[str]):
        self._tty = tty
        self._answers = list(answers)
        self.reads = 0

    def isatty(self) -> bool:
        return self._tty

    def readline(self) -> str:
        self.reads += 1
        assert self._answers, (
            "the CLI prompted more times than the answer script allows"
        )
        return self._answers.pop(0) + "\n"


def _cell_id(cell) -> str:
    engine, key, flagged, tty, yes, answer = cell
    return "-".join(
        [
            engine,
            "key" if key else "nokey",
            "flagged" if flagged else "plain",
            "tty" if tty else "pipe",
            "y" if yes else "noy",
            f"ans{answer or 'L'}",
        ]
    )


@pytest.mark.parametrize("cell", MATRIX, ids=[_cell_id(c) for c in MATRIX])
def test_audio_leaves_the_machine_only_when_the_readme_says(
    cell, offline_pipeline, monkeypatch, tmp_path
):
    engine, key, flagged, tty, yes, answer = cell
    if key:
        monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    stdin = ScriptedStdin(tty, ANSWER_SCRIPTS[answer])
    monkeypatch.setattr(sys, "stdin", stdin)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"\x00" * 64)
    offline_pipeline.reports["clip.wav"] = SWAHILI if flagged else ENGLISH

    argv = ["--engine", engine, *(["-y"] if yes else []), str(audio)]
    code = cli.main(argv)

    usage_error = engine == "cloud" and not key
    uploads = offline_pipeline.uploads
    if expected_upload(*cell):
        assert [u["file"] for u in uploads] == ["clip.wav"]
        assert uploads[0]["url"] == "https://api.elevenlabs.io/v1/speech-to-text"
    else:
        assert uploads == []
    # Every file that did not upload was transcribed locally, so no cell passes vacuously.
    local_runs = len(offline_pipeline.model.calls)
    assert local_runs == (0 if usage_error or expected_upload(*cell) else 1)
    assert (stdin.reads > 0) == expected_prompt(engine, key, flagged, tty, yes)
    assert code == (cli.EXIT_USAGE if usage_error else cli.EXIT_OK)


@pytest.mark.parametrize(
    "engine, key, said",
    [("auto", True, True), ("auto", False, False), ("local", True, False)],
)
def test_the_cloud_is_mentioned_only_when_it_could_be_used(engine, key, said):
    cfg = TranscribeConfig(engine=engine)
    plan = make_plan(speech_report(SWAHILI), cfg, cloud_available=key)
    assert any("cloud" in reason for reason in plan.reasons) == said
    assert any("published error rate" in reason for reason in plan.reasons)


@pytest.mark.parametrize("engine", ["auto", "local"])
def test_planner_never_picks_cloud_for_auto_or_local_even_with_a_key(engine):
    report = speech_report(SWAHILI)
    plan = make_plan(report, TranscribeConfig(engine=engine), cloud_available=True)
    assert plan.cloud_recommended
    assert plan.engine == "local"
