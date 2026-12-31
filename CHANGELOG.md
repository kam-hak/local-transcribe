# Changelog

## Unreleased

- Fix three model addresses. On a Mac without the models, 0.1.0 stopped with `401 Unauthorized` before it transcribed anything.
- Transcribe recordings with several languages one stretch of speech at a time. Whole sentences used to go missing, or came back translated.
- Show speech in an unclear language in the plan, and stop choosing the English-only model when there is much of it.
- Replace the "5% or less" language table, which did not match its source, with the engine's published error rate for each language. Many more languages are now flagged.
- Remove Qwen3-ASR. Its address never worked, and it returns no times, so word times and speakers would have been invented. Its languages now go to Whisper.
- Keep the real start of long tokens such as spoken years and whole Japanese sentences. They were cut to their last 0.4 seconds, which moved paragraphs and changed speakers.
- Name stretches of speech without words in the receipt, and never end a word after the audio does.
- Hide the engine's start-up log.
- Remove `transcribe_audio_file` from the package exports. Nothing in the CLI used it; call `decode_audio_pcm`, `analyze_audio`, `make_plan` and `execute_plan` instead, as the CLI does.
- Hold `transcribe-cpp` below 0.5. A fresh install resolved 0.6.0, which has not yet passed the `metal` tests.
- Offline tests now cover the privacy rules, the CLI pipeline, the local ASR glue and the language analyzer, and they run with no access to your `.env` files or the network.

## 0.1.0 (2026-11-08)

Initial 0.1.0 pre-release.

- `local-transcribe` CLI with local Metal transcription through `transcribe.cpp`.
- Acoustic pre-flight with Silero VAD and VoxLingua107 language ID, and per-language routing to Parakeet Unified En, Parakeet TDT v3, Qwen3-ASR, or Whisper Large v3 Turbo.
- Automatic language detection with a 15% minimum share (up to 20% on short clips), or a 5% minimum share for languages passed with `--langs`.
- Local speaker diarization with Sortformer 4spk v2.1.
- Optional ElevenLabs Scribe v2 cloud engine, called directly over HTTPS with no other SDK.
- `.env` loading from the working directory and from `~/.config/local-transcribe/.env`.
- Script-aware sentence and paragraph chunking, and `local-transcribe rechunk` for existing transcripts.
- `.transcript.jsonl` output with `schema_version: 2` and a provenance record.
