# Changelog

## 0.2.0 (2026-12-31)

- Fix three model addresses. On a Mac without the models, 0.1.0 stopped with `401 Unauthorized` before it transcribed anything.
- Cut recordings with several languages at every silence and transcribe each piece on its own. Whole sentences used to go missing, or came back translated.
- Check the language of every stretch of speech, not 32 samples. Show small shares and unclear speech in the plan, and stop choosing the English-only model when there is much of it.
- With `-l`, choose a model that covers every named language, and warn when the speech sounds like none of them. `-l en,he` used to ignore Hebrew, and the same went for Norwegian, Javanese and Filipino.
- Replace the "5% or less" language table, which did not match its source, with the engine's published error rate for each language. Many more languages are now flagged.
- Remove Qwen3-ASR. Its address never worked, and it returns no times, so word times and speakers would have been invented. Its languages now go to Whisper.
- Stop giving the last word before a pause to the next speaker or paragraph.
- Name stretches of speech with few or no words in the receipt, say when no speech was found, and do not transcribe silence.
- Say when `--vocab` has no effect, and stop recording it as used.
- Hide the engine's start-up log.
- Offer the cloud only when an ElevenLabs key is set.
- Add `--version`.
- Shorten the README. The details moved to `docs/`.
- Remove `transcribe_audio_file` from the package exports. Nothing in the CLI used it; call `decode_audio_pcm`, `analyze_audio`, `make_plan` and `execute_plan` instead, as the CLI does.
- Hold `transcribe-cpp` below 0.5. A fresh install resolved 0.6.0, which has not yet passed the `metal` tests.
- Offline tests now cover the privacy rules, the CLI pipeline, the local ASR glue and the language analyzer, and they run with no access to your `.env` files or the network.

## 0.1.0 (2026-11-08)

Do not install this version: its model addresses do not work.

Initial 0.1.0 pre-release.

- `local-transcribe` CLI with local Metal transcription through `transcribe.cpp`.
- Acoustic pre-flight with Silero VAD and VoxLingua107 language ID, and per-language routing to Parakeet Unified En, Parakeet TDT v3, Qwen3-ASR, or Whisper Large v3 Turbo.
- Automatic language detection with a 15% minimum share (up to 20% on short clips), or a 5% minimum share for languages passed with `--langs`.
- Local speaker diarization with Sortformer 4spk v2.1.
- Optional ElevenLabs Scribe v2 cloud engine, called directly over HTTPS with no other SDK.
- `.env` loading from the working directory and from `~/.config/local-transcribe/.env`.
- Script-aware sentence and paragraph chunking, and `local-transcribe rechunk` for existing transcripts.
- `.transcript.jsonl` output with `schema_version: 2` and a provenance record.
