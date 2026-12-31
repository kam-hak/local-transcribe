# Reference

## Command line

```text
local-transcribe [options] FILE [FILE ...]
local-transcribe rechunk [-o OUTPUT] FILE.jsonl [FILE.jsonl ...]
```

| Option | Meaning |
| --- | --- |
| `-o`, `--output` | Output directory, a `.jsonl` path (one input only), or `-` for `stdout`. The default is `<FILE>.transcript.jsonl` next to each input. For `rechunk`, a directory or `-`. The default rewrites each file in place. |
| `-d`, `--diarize` | Label words by speaker. |
| `-l`, `--langs` | Comma-separated ISO 639-1 codes, such as `en,es`. Language ID considers only these languages. Without this option, the CLI detects languages automatically. |
| `--engine` | `auto` (default), `local`, or `cloud`. `auto` runs locally. If a key is set, it asks before it uploads a flagged file. |
| `--vocab` | A file with one term per line. Lines that start with `#` are comments. Only Whisper and Scribe v2 use it, and the plan says when it has no effect. Scribe v2 receives the first 100 terms as keyterms. |
| `--plan` | Print the pre-flight plan and exit without transcribing. |
| `-y`, `--yes` | Never prompt. Every file stays local. |
| `--version` | Print the version. |

When a language's published error rate is above 5%, or there is none, the plan says so. If an ElevenLabs key is set, an interactive run then offers three choices. You can continue locally (the default), switch flagged files to Scribe v2, or restrict languages and re-plan.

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

`rechunk` groups an existing transcript into sentences and paragraphs again, with the current rules.

With `-o -`, tables, prompts and receipts go to `stderr`, so `stdout` carries only transcript lines:

```bash
local-transcribe -y -o - recording.wav | jq .provenance
```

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

## Cloud setup (ElevenLabs)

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
