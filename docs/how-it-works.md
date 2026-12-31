# How it works

- **Local unless you say otherwise.** After the models are downloaded, every stage runs offline, the models on the GPU.
- **Languages, found or named.** Speech is found with Silero VAD, and every stretch of a second or more is checked with VoxLingua107. A language counts when it covers 15% of the speech, or up to 20% when there is less than 200 seconds of speech. The plan also shows smaller shares, and speech that was `unclear`. When you name the languages with `-l en,es`, only those are considered, and the model is one that covers them all.
- **A model for the languages found.**

  | Languages | Local model | Times |
  | --- | --- | --- |
  | English, clearly | Parakeet Unified En | each word |
  | 24 other European languages, alone or mixed with English | Parakeet TDT v3, or Whisper where its published error rate is more than 2 points lower (such as Greek or Swedish) | each word, or each passage with Whisper |
  | Anything else, or much unclear speech | Whisper Large v3 Turbo | each passage |

  Whisper gives a start and end for each passage, and the tool spreads them evenly over its words. Treat word times and speaker labels from Whisper as approximate.
- **Mixed recordings.** When a recording has more than one language, or you name more than one, it is cut at the silences and each piece is transcribed on its own. A piece under a second joins its nearer neighbor. Given the whole recording at once, these models drop or translate sentences.
- **Published error rates.** `--plan` flags a language when the chosen model gets more than 5% of its words wrong (of its characters, for languages such as Japanese and Thai) on [FLEURS](https://huggingface.co/datasets/google/fleurs), a test set of read speech, or when no figure exists. Most languages are flagged: German is at 5.2%, Polish at 7.4% and Persian at 31%. The figures come from [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/tree/v0.4.1/docs/models). Expect more errors in conversation and noise.
- **Speaker diarization (`-d`).** Labels words by speaker (`A`, `B`, `C`, ...) using NVIDIA Sortformer 4spk v2.1 locally or Scribe v2 in the cloud.
- **Paragraphs.** Words are grouped into sentences and into paragraphs of about 300 characters, using punctuation, pauses and speaker changes. Run `local-transcribe rechunk` to regroup an existing transcript.

## Models

The CLI runs GGUF conversions of these models from [handy-computer on Hugging Face](https://huggingface.co/handy-computer). The dates are when each model was published on Hugging Face, and the benchmark figures come from each model card.

| Model | Upstream ID | Released | License | Benchmark |
| --- | --- | --- | --- | --- |
| Parakeet Unified En 0.6B | [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | Apr 2026 | NVIDIA Open Model License | Unified FastConformer RNN-T for English. Offline WER averages 5.9% across the eight Hugging Face Open ASR Leaderboard datasets, and is 1.63% on LibriSpeech test-clean. |
| Parakeet TDT 0.6B v3 | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Aug 2025 | CC-BY-4.0 | Transcribes 25 European languages and detects the language itself. |
| Whisper Large v3 Turbo | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | Oct 2024 | MIT | An 809M-parameter Whisper Large v3 with the decoder cut from 32 layers to 4. Error rates vary widely by language, and long-tail languages are much less accurate than English. |
| Sortformer 4spk v2.1 | [`nvidia/diar_streaming_sortformer_4spk-v2.1`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | Oct 2025 | NVIDIA Open Model License | Streaming speaker diarization for up to four speakers. |
| Silero VAD v6.2 | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) | | MIT | Finds the speech in a recording. |
| VoxLingua107 ECAPA-TDNN | [`speechbrain/lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | 2021 | Apache-2.0 | Spoken language identification for 107 languages, with a 6.7% error rate on the VoxLingua107 development set. |
