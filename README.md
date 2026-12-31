# local-transcribe

Transcribes recordings on an Apple silicon Mac, without sending them anywhere.

It works out which languages are in a recording, picks a speech model that handles them, and shows that model's published error rate before it starts. It can label speakers, and it handles recordings that switch between languages. Each recording becomes one `.transcript.jsonl` file.

## Privacy and sensitive recordings

> [!WARNING]
> Local transcription runs entirely on your Mac and never sends audio over the network. This covers `--engine local` and the default `--engine auto`, unless you accept the cloud prompt.
>
> ElevenLabs Scribe v2 (`--engine cloud`) is an optional cloud engine, offered when the local model's published error rate is above 5%. **ElevenLabs is not private.** When you select the cloud engine, `local-transcribe` uploads the audio file to ElevenLabs servers at `https://api.elevenlabs.io/v1/speech-to-text`.
>
> Do not pass `--engine cloud` or accept the interactive cloud prompt for confidential, regulated, or sensitive recordings unless your organization authorizes cloud processing. For sensitive data, pass `--engine local`. Running with `-y` and `--engine auto` also never uploads, because `-y` skips the prompt and keeps every file local.

## Install

With [Homebrew](https://brew.sh), two commands install the CLI and its dependencies:

```bash
brew install uv ffmpeg
uv tool install git+https://github.com/kam-hak/local-transcribe.git
```

`uv tool install` puts `local-transcribe` on your `PATH` in its own environment. The `transcribe-cpp` dependency pulls the prebuilt `transcribe-cpp-native` wheel, which bundles the Metal build of `transcribe.cpp`, so you do not need a compiler or Xcode.

You need:

- An Apple Silicon Mac (M1 or newer) with Metal GPU support.
- `ffmpeg` on your `PATH`.
- Disk space for GGUF models. The CLI downloads each model from Hugging Face the first time a file needs it, into `~/.local/share/local-transcribe/models`. English with diarization needs about 900 MB for Parakeet Unified En (731 MB), Sortformer (139 MB), VoxLingua107 (27 MB), and Silero VAD (1 MB). If the Hex dictation app is installed, the CLI also reuses models that it finds in `~/Library/Application Support/Hex/models`.

## Optional cloud setup (ElevenLabs)

The cloud engine needs an ElevenLabs API key. Save the key in one of three places:

- `~/.config/local-transcribe/.env`, which applies in every directory.
- `.env` in the directory where you run `local-transcribe`.
- An exported `ELEVENLABS_API_KEY` variable in your shell.

To save the key globally, run:

```bash
mkdir -p ~/.config/local-transcribe
echo 'ELEVENLABS_API_KEY=your_api_key_here' >> ~/.config/local-transcribe/.env
chmod 600 ~/.config/local-transcribe/.env
```

If a variable is set in more than one place, the shell environment wins, then the working-directory `.env`, then the global file.

`local-transcribe` calls ElevenLabs only when you pass `--engine cloud` or choose `[c]` at an interactive prompt.


## How it works

- **Local unless you say otherwise.** After the models are downloaded, every stage runs offline on the GPU. The cloud engine runs only when you pass `--engine cloud` or accept an interactive prompt.
- **Languages, found or named.** Every stretch of speech is checked with VoxLingua107. A language counts when it covers 15% of the speech (20% on clips under 150 seconds). The plan also shows smaller shares, and speech that was `unclear`. When you name the languages with `-l en,es`, only those are considered, and the model is one that covers them all.
- **A model for the languages found.**

  | Languages | Local model | Times |
  | --- | --- | --- |
  | English | Parakeet Unified En | each word |
  | 24 other European languages, alone or mixed with English | Parakeet TDT v3, or Whisper where its published error rate is more than 2 points lower (such as Greek or Swedish) | each word, or each passage with Whisper |
  | Anything else | Whisper Large v3 Turbo | each passage |

  Whisper gives a start and end for each passage, and the tool spreads them evenly over its words. Treat word times and speaker labels from Whisper as approximate.
- **Mixed recordings.** When a recording has more than one language, or you name more than one, it is cut at every silence and each piece is transcribed on its own. Given the whole recording at once, these models drop or translate sentences.
- **Published error rates.** `--plan` flags a language when the chosen model gets more than 5% of its words wrong on [FLEURS](https://huggingface.co/datasets/google/fleurs), a test set of read speech, or when no figure exists. Most languages are flagged: German is at 5.2%, Polish at 7.4% and Persian at 31%. The figures come from [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/tree/v0.4.1/docs/models). Expect more errors in conversation and noise.
- **Speaker diarization (`-d`).** Labels words by speaker (`A`, `B`, `C`, ...) using NVIDIA Sortformer 4spk v2.1 locally or Scribe v2 in the cloud.
- **Paragraphs.** Words are grouped into sentences and into paragraphs of about 300 characters, using punctuation, pauses and speaker changes. Run `local-transcribe rechunk` to regroup an existing transcript.
- **Dry run.** `--plan` shows the languages, the model and any warning, and transcribes nothing.

```console
$ local-transcribe --plan -d interview.wav
Analyzing interview.wav ...

Pre-flight plan
File           Duration  Speech  Languages             Engine / ASR model                       Diarizer
-------------  --------  ------  --------------------  ---------------------------------------  ----------
interview.wav  00:25     00:22   en: 60.4%, ja: 39.6%  local: whisper-large-v3-turbo-Q8_0.gguf  Sortformer
```

Without `--plan`, the CLI writes the transcript next to the input as `interview.wav.transcript.jsonl` and prints a receipt on `stderr` that lists every step that produced it. The receipt also names stretches of speech of a second or more that ended up with few or no words.

## Known limits

- **Name the languages if you know them.** Detection makes mistakes. It often reads Spanish as Galician or Catalan. The words usually still come out in Spanish, but the model, the warnings and the language labels are then wrong, and one-word replies suffer: in a made-up recording of 100 English and Spanish sentences, each followed by a one-word reply, 95 replies came back with `-l en,es` and 81 without.
- **Quick changes of language.** With a third of a second between turns, sentences came back complete. With less, some were lost. A change within a sentence is not separated.
- **Invented text.** Whisper can invent a sentence where speech is unclear, or over music. If you name a language that is not spoken, the whole transcript can be invented. The plan warns when the speech sounds like something else.
- **Accuracy has not been measured here.** These tests used synthetic voices. The error rates are the engine author's.

## Models

The CLI runs GGUF conversions of these models from [handy-computer on Hugging Face](https://huggingface.co/handy-computer). The dates are when each model was published on Hugging Face, and the benchmark figures come from each model card.

| Model | Upstream ID | Released | License | Benchmark |
| --- | --- | --- | --- | --- |
| Parakeet Unified En 0.6B | [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | Apr 2026 | NVIDIA Open Model License | Unified FastConformer RNN-T for English. Offline WER averages 5.9% across the eight Hugging Face Open ASR Leaderboard datasets, and is 1.63% on LibriSpeech test-clean. |
| Parakeet TDT 0.6B v3 | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Aug 2025 | CC-BY-4.0 | Transcribes 25 European languages and detects the language itself. |
| Whisper Large v3 Turbo | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | Oct 2024 | MIT | An 809M-parameter Whisper Large v3 with the decoder cut from 32 layers to 4. Error rates vary widely by language, and long-tail languages are much less accurate than English. |
| Sortformer 4spk v2.1 | [`nvidia/diar_streaming_sortformer_4spk-v2.1`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | Oct 2025 | NVIDIA Open Model License | Streaming speaker diarization for up to four speakers. |
| VoxLingua107 ECAPA-TDNN | [`speechbrain/lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | 2021 | Apache-2.0 | Spoken language identification for 107 languages, with a 6.7% error rate on the VoxLingua107 development set. |

## Quickstart

1. Inspect the language mix and the planned models without transcribing.

   ```bash
   local-transcribe --plan -d recording.mp3
   ```

2. Transcribe locally with speaker diarization.

   ```bash
   local-transcribe -d recording.mp3
   ```

3. Restrict detection to the languages you expect. The CLI then ignores false positives from other languages.

   ```bash
   local-transcribe -d -l en,ja interview.m4a
   ```

4. Stream JSONL to `stdout` for a Unix pipeline. Tables, prompts, and receipts go to `stderr`, so `stdout` carries only transcript lines.

   ```bash
   local-transcribe -y -o - recording.wav | jq .provenance
   ```

5. Re-chunk an existing transcript to apply the current segmenter to it.

   ```bash
   local-transcribe rechunk recording.mp3.transcript.jsonl
   ```

## CLI reference

```text
local-transcribe [options] FILE [FILE ...]
local-transcribe rechunk [-o OUTPUT] FILE.jsonl [FILE.jsonl ...]
```

| Option | Meaning |
| --- | --- |
| `-o`, `--output` | Output directory, a `.jsonl` path (one input only), or `-` for `stdout`. The default is `<FILE>.transcript.jsonl` next to each input. For `rechunk`, a directory or `-`. The default rewrites each file in place. |
| `-d`, `--diarize` | Label words by speaker. |
| `-l`, `--langs` | Comma-separated ISO 639-1 codes, such as `en,es`. Language ID considers only these languages. Without this option, the CLI detects languages automatically. |
| `--engine` | `auto` (default), `local`, or `cloud`. `auto` plans local and asks before it switches flagged files to the cloud. |
| `--vocab` | A file with one term per line. Lines that start with `#` are comments. Only Whisper and Scribe v2 use it, and the plan says when it has no effect. Scribe v2 receives the first 100 terms as keyterms. |
| `--plan` | Print the pre-flight plan and exit without transcribing. |
| `-y`, `--yes` | Never prompt. Files flagged for the cloud stay local. |

When a file is flagged for the cloud in an interactive run, the CLI offers three choices. You can continue locally (the default), switch flagged files to Scribe v2, or restrict languages and re-plan.

| Exit code | Meaning |
| --- | --- |
| `0` | Every file succeeded. |
| `1` | At least one file failed. The other files still finish. |
| `2` | Usage error, such as a missing input or `--engine cloud` without an API key. |

The CLI reads environment variables from the shell, from `.env` in the working directory, and from `~/.config/local-transcribe/.env`.

| Variable | Purpose |
| --- | --- |
| `LOCAL_TRANSCRIBE_MODELS_DIR` | Directory for downloaded GGUF models. The default is `~/.local/share/local-transcribe/models`. |
| `ELEVENLABS_API_KEY` | Enables `--engine cloud` and the cloud choice in the prompt. |
| `ELEVENLABS_BASE_URL` | ElevenLabs API base URL. The default is `https://api.elevenlabs.io/v1`. |
| `LOCAL_TRANSCRIBE_CLOUD_MODEL` | Scribe model ID. The default is `scribe_v2`. |

## Output schema

Each `.transcript.jsonl` file holds one JSON object per line with `schema_version: 2`. All `start` and `end` values are integer milliseconds.

| Field | Content |
| --- | --- |
| `schema_version` | `2` |
| `text` | Full transcript, joined from the chunks. |
| `chunks` | Paragraph chunks. Each has `speaker`, `start`, `end`, `text`, and `language`. |
| `utterances` | Speaker turns, with the same fields as chunks. |
| `words` | Each word with `text`, `start`, `end`, `speaker`, and `language`. |
| `source_file`, `mime_type`, `file_size_bytes` | The input audio file. |
| `duration_seconds` | Audio duration. |
| `language_code` | Dominant ISO 639-1 language. |
| `provenance` | `audio_prep`, `engine`, `asr_model`, `diarizer_model`, `diarization_enabled`, `allowed_langs`, `lang_distribution`, `vocab_count`, `vocab_sha256`, `chunking_strategy`, and `elapsed_ms`. |

## Development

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

The first `pytest` command runs the unit tests on any platform. A plain `pytest` also runs the `metal` tests, which need the GGUF models and `ffmpeg`, and the `online` test, which asks Hugging Face whether every model address still answers. CI runs everything except the `metal` tests, and repeats the `online` test each week. The `metal` tests synthesize a 15-second English clip with macOS `say`. To test against your own recording instead, set `LOCAL_TRANSCRIBE_SAMPLE_AUDIO` to its path.

Every test runs with a throwaway `HOME` and working directory, no `ELEVENLABS_*` variables and uploads blocked, so an API key in your `.env` never reaches the tests and no test can upload audio.

## License

MIT. See [LICENSE](LICENSE).
