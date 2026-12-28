"""Local demo: the original and the fine-tuned model side by side.

    .venv\\Scripts\\python scripts\\app.py      then open http://127.0.0.1:7860

models/before and models/after come from the training notebook (demo_models.zip).
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from audio import RATE, to_16k_mono
from compressed import load_compressed, speech_pieces, transcribe_piece

LANGUAGES = {"Hindi (हिन्दी)": "hi", "Marathi (मराठी)": "mr", "Gujarati (ગુજરાતી)": "gu"}
NOT_TRAINED = "No fine-tuned model found yet. Unzip demo_models.zip from the training notebook into the models folder, then restart."
_loaded = {}


def model(path):
    if path not in _loaded:
        _loaded[path] = load_compressed(path)
    return _loaded[path]


def read(audio):
    try:
        wav = to_16k_mono(Path(audio).read_bytes())
    except Exception:
        raise gr.Error("This file could not be read as audio. Try a WAV, MP3, M4A or FLAC file.") from None
    if len(wav) < RATE // 10:
        raise gr.Error("This recording is empty. Please record again.")
    return wav


def transcribe(path, wav, lang):
    """Same settings for both models. Voice activity detection skips silence and splits long audio."""
    start = time.time()
    text = " ".join(transcribe_piece(model(path), piece, lang, beam_size=5) for piece in speech_pieces(wav, lang)).strip()
    return text or "(no speech found)", f"{time.time() - start:.1f} s for {len(wav) / RATE:.1f} s of audio"


def build(before, after):
    def run(audio, language):
        if not audio:
            raise gr.Error("Upload or record some audio first.")
        lang, wav = LANGUAGES[language], read(audio)
        yield "Working…", "", "Waiting for the first model…", ""
        first = transcribe(before, wav, lang)
        yield *first, "Working…" if after else NOT_TRAINED, ""
        if after:
            yield *first, *transcribe(after, wav, lang)

    with gr.Blocks(title="Indian speech to text: before and after") as demo:
        gr.Markdown("# Indian speech to text: before and after fine-tuning\nUpload or record audio, pick the language, and compare.")
        with gr.Row():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            with gr.Column():
                language = gr.Dropdown(list(LANGUAGES), value=list(LANGUAGES)[0], label="Language spoken")
                button = gr.Button("Transcribe with both models", variant="primary")
        with gr.Row():
            with gr.Column():
                before_text = gr.Textbox(label="BEFORE: original Whisper", lines=8, interactive=False)
                before_time = gr.Markdown()
            with gr.Column():
                after_text = gr.Textbox(label="AFTER: fine-tuned", lines=8, interactive=False, value="" if after else NOT_TRAINED)
                after_time = gr.Markdown()
        button.click(run, [audio, language], [before_text, before_time, after_text, after_time], api_name="transcribe")
    return demo


def pick_models(folder):
    """The original from the zip if present, otherwise the public Small model. Never pretend 'before' is 'after'."""
    before, after = Path(folder) / "before", Path(folder) / "after"
    return (str(before) if (before / "model.bin").exists() else "small"), (str(after) if (after / "model.bin").exists() else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=str(Path(__file__).parents[1] / "models"))
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    before, after = pick_models(a.models)
    print(f"Before: {before}\nAfter:  {after or 'not available yet'}", flush=True)
    build(before, after).launch(server_name="127.0.0.1", server_port=a.port)
