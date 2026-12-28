# Before/after demo with the full trained model. Used by 6_demo.ipynb. Inside a training notebook, run ONLY this cell.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "datasets==5.2.0", "gradio==6.34.0"], check=True)

import glob, io, json, math, os, random, time, zlib
import gradio as gr, numpy as np, soundfile, torch
from datasets import Dataset
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROUND = "small-round1"   # which trained model to load from your private Hugging Face backup; for Turbo: "turbo-round1"
LANGS = {"Hindi": "hi", "Marathi": "mr", "Gujarati": "gu"}
DEVICE, DTYPE = ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)

trained = "/kaggle/working/model"
if not os.path.exists(f"{trained}/model.safetensors"):   # otherwise take it from your private backup
    from huggingface_hub import HfApi, snapshot_download
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
    user = HfApi(token=token).whoami()["name"]
    trained = snapshot_download(f"{user}/indic-whisper-{ROUND}", allow_patterns="best/*", token=token) + "/best"
size = json.load(open(f"{trained}/config.json"))["d_model"]
ORIGINAL = {768: "openai/whisper-small", 1280: "openai/whisper-large-v3-turbo"}[size]

def load(path):
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=DTYPE).to(DEVICE).eval()
    model.config.forced_decoder_ids = None
    for key in ("forced_decoder_ids", "language", "task"):
        setattr(model.generation_config, key, None)
    return model, WhisperProcessor.from_pretrained(path)

BEFORE, AFTER = load(ORIGINAL), load(trained)

def stuck(text):
    words, raw = text.split(), text.encode()
    runs = [tuple(words[i:i + 6]) for i in range(len(words) - 5)]
    return len(set(runs)) < len(runs) or len(raw) / len(zlib.compress(raw)) > 3.5

def split(wav, longest):   # cut long audio at a quiet moment, never in the middle of a word
    if len(wav) <= longest:
        return [wav]
    lo, hi = int(len(wav) * 0.3), int(len(wav) * 0.7)
    cut = min(range(lo, hi - 1600, 800), key=lambda i: float(np.square(wav[i:i + 1600]).sum())) + 800
    return split(wav[:cut], longest) + split(wav[cut:], longest)

@torch.no_grad()
def write(pair, wav, lang):   # same rules for both models: if one gets stuck in a loop, it may try again
    (model, processor), began, texts = pair, time.time(), []
    torch.manual_seed(0)   # the same recording always gives the same answer
    for piece in split(wav, 16000 * (12 if lang == "gu" else 30)):
        x = processor(piece, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE, DTYPE)
        tries = []
        for heat in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
            how = dict(do_sample=True, temperature=heat) if heat else dict(do_sample=False)
            ids = model.generate(x, language=lang, task="transcribe", num_beams=1, **how)
            tries.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
            if not stuck(tries[-1]):
                break
        texts.append(tries[0] if stuck(tries[-1]) else tries[-1])
    return " ".join(texts), f"{time.time() - began:.1f} s"

KNOWN = {}   # the sound of every random clip that was shown -> its correct text and language

CLIPS = {l: glob.glob(f"/kaggle/input/**/val_{code}.arrow", recursive=True) for l, code in LANGS.items()}   # from 1-prepare-data

def random_clip(language):   # validation clips: never used as training examples
    clips = Dataset.from_file(CLIPS[language][0])
    clip = clips[random.randrange(len(clips))]
    wav, rate = soundfile.read(io.BytesIO(clip["audio"]), dtype="int16")
    KNOWN[wav.tobytes()] = clip["text"], language
    return rate, wav

def compare(audio, language):
    """Fills every box from the one recording it receives, so the sound, the correct text and both results always match."""
    if audio is None:
        raise gr.Error("Record or upload something first, or click the random clip button.")
    rate, wav = audio
    text, language = KNOWN.get(wav.tobytes(), ("(your own audio, so there is no correct text to show)", language))
    shown = [f"{language}, {len(wav) / rate:.1f} seconds", text]
    yield *shown, "Working...", "", "", ""
    wav = wav.astype(np.float32) / (np.iinfo(wav.dtype).max if wav.dtype.kind == "i" else 1)
    wav = wav.mean(axis=1) if wav.ndim == 2 else wav
    g = math.gcd(rate, 16000)
    wav = resample_poly(wav, 16000 // g, rate // g).astype(np.float32)
    first = write(BEFORE, wav, LANGS[language])
    yield *shown, *first, "Working...", ""
    yield *shown, *first, *write(AFTER, wav, LANGS[language])

EMPTY = [""] * 6
def buttons(on):
    return [gr.update(interactive=on)] * 3

def new_language(audio):   # a random clip belongs to the old language, but your own recording may stay
    own = audio is not None and audio[1].tobytes() not in KNOWN
    return [gr.update() if own else None, *EMPTY]

with gr.Blocks(title="Before and after") as demo:
    gr.Markdown(f"## Before and after fine-tuning: {ORIGINAL} ({DEVICE})")
    language = gr.Radio(list(LANGS), value="Hindi", label="1. Language spoken")
    audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="2. Record or upload, then click Compare")
    with gr.Row():
        go, pick = gr.Button("Compare", variant="primary"), gr.Button("Or: try a random clip", visible=all(CLIPS.values()))   # hidden when 1-prepare-data is not attached
    about = gr.Textbox(label="Audio that was transcribed")
    correct = gr.Textbox(label="Correct text")
    with gr.Row():
        before, after = gr.Textbox(label="BEFORE: original Whisper", lines=4), gr.Textbox(label="AFTER: fine-tuned", lines=4)
    with gr.Row():
        before_time, after_time = gr.Textbox(label="Time (before)"), gr.Textbox(label="Time (after)")

    controls, results = [language, pick, go], [about, correct, before, before_time, after, after_time]
    start = lambda: buttons(False) + EMPTY   # empty all boxes, and allow no new clip or language until this one is done
    picked = pick.click(start, None, controls + results).then(random_clip, language, audio)
    picked.failure(lambda: buttons(True), None, controls)
    run_clip = picked.success(compare, [audio, language], results)
    run_own = go.click(start, None, controls + results).then(compare, [audio, language], results)
    for run in (run_clip, run_own):
        run.then(lambda: buttons(True), None, controls)
        run.failure(lambda: buttons(True), None, controls)   # this Gradio version skips "then" after an error
    language.input(new_language, audio, [audio, *results])
    audio.input(lambda: buttons(True) + EMPTY, None, controls + results, cancels=[run_clip, run_own])   # new audio: drop the old results
gr.close_all()   # if this cell is run again, the old page must not stay open
demo.launch(share=True)
