"""The autouse `isolated_env` fixture keeps the developer's machine out of every test."""

import os
from pathlib import Path

import httpx
import pytest

from local_transcribe import cli


def test_load_env_cannot_see_a_developer_dotenv():
    cli.load_env()
    assert "ELEVENLABS_API_KEY" not in os.environ
    assert not cli.cloud_available()


def test_home_and_cwd_are_throwaway(isolated_env):
    assert Path.home() == isolated_env
    assert not (Path.home() / ".config" / "local-transcribe").exists()
    assert not Path(".env").exists()


def test_network_is_blocked_unless_a_test_fakes_it():
    with pytest.raises(AssertionError, match="network"):
        httpx.post("https://api.elevenlabs.io/v1/speech-to-text")
    with pytest.raises(AssertionError, match="network"):
        httpx.stream("GET", "https://huggingface.co/")
