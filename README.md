# local-transcribe

Transcribes recordings on an Apple silicon Mac, without sending them anywhere.

It works out which languages are spoken, picks a speech model that handles them, and warns you when that model is likely to do badly. It can label speakers, and it handles recordings that switch between languages. The speech engine is [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp).

```console
$ local-transcribe -y -d -l en -o - recording.mp3 2>/dev/null | jq -r '.chunks[] | "\(.speaker): \(.text)"'
A: Good morning, and thank you for coming. Today we need to decide which trees to plant along the north wall.
B: I looked at the prices yesterday, the apple trees are cheaper than I expected, but the fence has to be repaired first.
A: Then let us repair the fence in March and plant the trees in April.
```

## Install

```bash
brew install uv ffmpeg
uv tool install git+https://github.com/kam-hak/local-transcribe.git
uv tool update-shell
```

Then open a new terminal. You need an Apple silicon Mac. The first run downloads the models it needs: about 760 MB for English, 139 MB more for speaker labels, and 740 to 890 MB more for other languages.

## Use

```bash
local-transcribe --plan recording.mp3          # show languages, model and warnings only
local-transcribe -d -l en recording.mp3        # write recording.mp3.transcript.jsonl
local-transcribe -d -l en,es interview.m4a     # a recording in two languages
```

It reads audio and video files that ffmpeg can decode. `-d` labels speakers. **Name the languages with `-l` whenever you know them**, because detection makes mistakes.

## Privacy

Nothing is uploaded unless you pass `--engine cloud`, or set an ElevenLabs key and choose `c` when it asks. Either one sends the whole file to ElevenLabs. For confidential recordings, pass `--engine local`, which never asks. [A test](tests/test_privacy.py) checks this for every combination of options and answers.

## Known limits

- **Four speakers at most.** With more, two people share a label and nothing warns you.
- **Few languages are reliable.** Only English, Spanish, Italian, Portuguese and Japanese have a published error rate of 5% or less, and the plan warns about every other language. For 17 of them, including Burmese, Georgian and Uzbek, the rate is 90% or more.
- **Quick changes of language.** Sentences less than a third of a second apart can be lost. A change within a sentence is not separated.
- **Invented text.** Whisper, used for most languages, can invent a sentence over music or unclear speech. Its word times and speaker labels are approximate.
- **Tested on synthetic voices only.** The error rates are the engine author's, for read speech. Check passages that matter against the recording.

## More

- [How it works](docs/how-it-works.md): finding the languages, choosing a model, the models and their licenses
- [Reference](docs/reference.md): options, output, exit codes, cloud setup
- [Contributing](CONTRIBUTING.md) and [changelog](CHANGELOG.md)

## License

MIT, see [LICENSE](LICENSE). The speech models have their own licenses.
