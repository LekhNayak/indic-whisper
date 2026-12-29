# Indian speech to text: fine-tuning Whisper for Hindi, Marathi and Gujarati

One multilingual Whisper model, fine-tuned to write Hindi, Marathi and Gujarati speech more accurately, in the native script. It trains on Kaggle's free GPUs, and the before/after demo runs on a normal PC.

On 3,333 unseen clips, average word error rate fell from **63.6% to 22.1%** for Whisper Turbo and from **93.5% to 23.6%** for Whisper Small.

**Version 1.** These are the results of the first round of fine-tuning, and more rounds are planned.

[Demo](#demo) · [Results](#results) · [Models](#models) · [Architecture](#architecture) · [Quick start](#quick-start) · [Docs](#documentation)

## Demo

![Demo page with a Gujarati clip: original Whisper answers in the wrong script, the fine-tuned model answers in Gujarati](docs/screenshots/demo-gu.png)

<table>
<tr>
<td><img src="docs/screenshots/demo-hi.png" alt="Demo page comparing both transcripts of a Hindi clip"></td>
<td><img src="docs/screenshots/demo-mr.png" alt="Demo page comparing both transcripts of a Marathi clip"></td>
</tr>
</table>

The local demo with the 8-bit Whisper Small models, before and after, on CPU. The clips are test recordings from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), never used in training. The fine-tuned model still makes mistakes.

## Features

- **Transcribe and compare:** upload or record audio, pick the language, and see the original and fine-tuned answers side by side.
- **Train:** notebooks prepare the data, run a pilot, fine-tune Whisper Small or Turbo, back up to a private Hugging Face repo and resume after a stop.
- **Evaluate:** word and character error rates with a scoring rule made for Indian scripts, confidence intervals, examples and error types.
- **Benchmark:** score Sarvam and Gnani speech-to-text on the same clips.

## Results

Word error rate in percent on the final test, run once per model. Lower is better.

| Language | Speech | Clips | Small | Fine-tuned Small | Turbo | Fine-tuned Turbo |
|---|---|---|---|---|---|---|
| Hindi | Read aloud | 418 | 57.0 | 19.3 | 30.1 | **18.2** |
| Hindi | Natural | 300 | 74.3 | 20.2 | 34.8 | **18.1** |
| Marathi | Read aloud | 1015 | 105.8 | 27.1 | 78.5 | **25.6** |
| Marathi | Natural | 300 | 110.3 | 24.7 | 85.9 | **23.9** |
| Gujarati | Read aloud | 1000 | 106.9 | 25.6 | 71.1 | **23.2** |
| Gujarati | Natural | 300 | 106.7 | 24.8 | 81.1 | **23.5** |
| **Average** | | 3333 | 93.5 | 23.6 | 63.6 | **22.1** |

Error rates can pass 100% when a model adds words that nobody said.

### Compared with Sarvam and Gnani

Six models on the same 1,711 test clips with the same scoring rule: the original Whisper models, the fine-tuned ones, Gnani (`prisma-v3.0`) and Sarvam (`saaras:v4`). Each cell is **word error rate / character error rate** in percent. Lower is better, and the best in each row is bold. Whisper numbers differ slightly from the table above, which uses all 3,333 clips.

| Language | Speech | Clips | Original Small | Original Turbo | Fine-tuned Small | Fine-tuned Turbo | Gnani | Sarvam |
|---|---|---|---|---|---|---|---|---|
| Hindi | Read aloud | 270 | 57.1 / 24.2 | 30.4 / 10.7 | 19.5 / 7.1 | 18.4 / 6.3 | 11.1 / 4.5 | **8.2 / 2.9** |
| Hindi | Natural | 300 | 74.3 / 44.5 | 34.8 / 16.8 | 20.2 / 8.4 | 18.1 / 7.5 | 13.5 / 5.4 | **11.2 / 4.3** |
| Marathi | Read aloud | 271 | 104.4 / 42.9 | 76.7 / 22.3 | 25.9 / 7.2 | 24.6 / 6.4 | 17.6 / 5.2 | **12.5 / 3.0** |
| Marathi | Natural | 300 | 110.3 / 58.3 | 85.9 / 37.3 | 24.7 / 8.9 | 23.9 / 7.9 | 15.4 / 5.1 | **12.3 / 3.9** |
| Gujarati | Read aloud | 270 | 107.3 / 90.4 | 70.9 / 37.4 | 26.2 / 7.2 | 23.8 / 6.4 | 17.8 / 5.3 | **12.6 / 3.0** |
| Gujarati | Natural | 300 | 106.7 / 90.3 | 81.1 / 50.3 | 24.8 / 9.0 | 23.5 / 8.5 | 17.4 / 5.9 | **16.1 / 5.2** |
| **Average of the six** |  | 1711 | 93.4 / 58.4 | 63.3 / 29.1 | 23.5 / 8.0 | 22.0 / 7.2 | 15.5 / 5.2 | **12.2 / 3.7** |

Both services are still clearly more accurate than the fine-tuned models. [Full tables and intervals](docs/results.md).


## Models

| Model | Based on | Average WER before | After |
|---|---|---|---|
| [indic-whisper-small](https://huggingface.co/LekhNayak/indic-whisper-small) | Whisper Small | 93.5% | 23.6% |
| [indic-whisper-turbo](https://huggingface.co/LekhNayak/indic-whisper-turbo) | Whisper Large v3 Turbo | 63.6% | 22.1% |

**Hindi, Marathi and Gujarati only.** English speech comes out in Devanagari script. Other languages are untested.

To use one in your own code, install `transformers` and `torch`, and [FFmpeg](https://ffmpeg.org) to read audio files:

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="LekhNayak/indic-whisper-turbo", chunk_length_s=30)  # use 12 for Gujarati
print(asr("audio.wav", generate_kwargs={"language": "hindi", "task": "transcribe"})["text"])
```

## Architecture

The scripts hold the logic. `kaggle/build_notebooks.py` packs them into notebooks, so Kaggle needs no other copy of the code. Validation data makes every choice; the test sets score the originals and each finished model.

```mermaid
flowchart TB
    D["FLEURS, IndicVoices,<br/>Kathbath"] --> P["Prepare data<br/>unseen speakers and sentences"]
    P --> T["Train and validation sets"]
    P --> X["Fixed test sets"]
    T --> F["Fine-tune on 2 GPUs"]
    F <-->|"back up, resume"| H[("Private<br/>Hugging Face repo")]
    F --> B["Best model on validation"]
    B --> E["Final test: before vs after"]
    X --> E
    B --> Q["8-bit copy for the PC demo"]
```

How the demo handles one recording:

```mermaid
flowchart TB
    A["Upload or recording"] --> V["Skip silence, cut at pauses<br/>30 s, or 12 s for Gujarati"]
    A -->|"unreadable or empty"| Err["Show an error"]
    V --> W["Whisper decodes a piece"]
    W -->|"not stuck"| O["Show the text"]
    W -->|"stuck repeating: retry, up to 5 times"| W
```

The demo runs both models this way, one after the other. [Design choices](docs/how-it-works.md).

## Tech stack

| Part | Used |
|---|---|
| Models | Whisper Small and Large v3 Turbo |
| Training | PyTorch, Transformers, Accelerate, PEFT (LoRA tests) |
| PC inference | CTranslate2 and faster-whisper, 8-bit |
| Demo | Gradio |
| Scoring | jiwer, rapidfuzz |
| Tests | pytest |

## Quick start

You need Windows, [uv](https://docs.astral.sh/uv/) and an internet connection for the first run.

```
git clone https://github.com/LekhNayak/indic-whisper.git
cd indic-whisper
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --index-strategy unsafe-best-match -r requirements-local.txt
.venv/Scripts/python scripts/app.py
```

Open http://127.0.0.1:7860.

Without a fine-tuned model, the "after" box stays empty. To fill it, download the published Small model and make the 8-bit copy, then start the demo again:

```
.venv/Scripts/python scripts/export.py --model LekhNayak/indic-whisper-small --out models/after
```

Run the tests:

```
.venv/Scripts/python -m pytest -q
```

The Sarvam and Gnani scripts need API keys: copy `.env.example` to `.env` and fill them in.

## Documentation

| Guide | Contents |
|---|---|
| [Results](docs/results.md) | All tables, confidence intervals and the service comparison |
| [Kaggle](docs/kaggle.md) | One-time setup, notebook order and the full-model demo |
| [How it works](docs/how-it-works.md) | What each file does and why it was built that way |

## Good to know

- The fine-tuned models no longer work for English. On 100 English clips from FLEURS, word error rate rose from 6.3% with the original Small to 99.3% with the fine-tuned one.
- Background noise for training is generated, not recorded.
- The training data has little punctuation, so the fine-tuned model may write less of it than the original.
- Given silence or noise, the fine-tuned models still invent a few words, like the originals. The PC demo removes silence first; the Kaggle demo does not.
- The 8-bit PC models have not been scored on the test sets.
- The Sarvam and Gnani comparison covers 1,711 of the 3,333 test clips.

## Data and licences

| Source | Use | Licence |
|---|---|---|
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) | Test, read speech | CC BY 4.0 |
| [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | Training, validation, test, natural speech | CC BY 4.0 |
| [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | Training, validation | CC BY 4.0 |
| [whisper-small](https://huggingface.co/openai/whisper-small), [whisper-medium](https://huggingface.co/openai/whisper-medium) | Base models | Apache 2.0 |
| [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Base model | MIT |

## Author and license

[Lekh Nayak](https://github.com/LekhNayak). The code is under the [MIT License](LICENSE); datasets and base models keep their own licences.
