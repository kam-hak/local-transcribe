# Contributing

Bug reports are welcome. Please give the output of `local-transcribe --version` and the plan (`--plan`), and never attach a private recording.

```bash
git clone https://github.com/kam-hak/local-transcribe.git
cd local-transcribe
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -m "not metal and not online"
pytest
```

The first `pytest` command runs the unit tests on any platform. A plain `pytest` also runs the `metal` tests, which need `ffmpeg` and the English and speaker models (they are skipped without them; `local-transcribe -d` on an English recording downloads them), and the `online` test, which asks Hugging Face whether every model address still answers. CI runs everything except the `metal` tests, and repeats the `online` test each week. The `metal` tests synthesize a 15-second English clip with macOS `say`. To test against your own recording instead, set `LOCAL_TRANSCRIBE_SAMPLE_AUDIO` to its path.

Every test runs with a throwaway `HOME` and working directory, no `ELEVENLABS_*` variables and uploads blocked, so an API key in your `.env` never reaches the tests and no test can upload audio.
