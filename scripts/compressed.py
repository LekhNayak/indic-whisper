"""The small 8-bit models used by the demo and by the compressed-model scoring."""
import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

from audio import MAX_SECONDS
from normalize import RETRIES, is_stuck


def load_compressed(path, device="cpu"):
    model = WhisperModel(path, device=device, compute_type="int8" if device == "cpu" else "int8_float16")
    # The engine only uses half of this number for new text. The default of 448 would cut Gujarati off at 224 tokens;
    # 888 allows 444, which with the 4 control tokens is exactly Whisper's real limit of 448.
    model.max_length = 888
    ctranslate2.set_random_seed(1)  # retries use randomness; this makes scoring repeatable
    return model


def transcribe_piece(model, wav, lang, beam_size):
    """One piece of audio that already fits MAX_SECONDS. Same retry rule as asr.transcribe."""
    first = None
    for temperature in (0.0, *RETRIES):
        parts, _ = model.transcribe(wav, language=lang, task="transcribe", beam_size=beam_size, temperature=temperature,
                                    without_timestamps=True, condition_on_previous_text=False,
                                    # The built-in checks were tuned on English; is_stuck replaces them.
                                    compression_ratio_threshold=None, log_prob_threshold=None, no_speech_threshold=None)
        text = " ".join(p.text.strip() for p in parts)
        if not is_stuck(text):
            return text
        first = first or text
    return first  # nothing helped: keep the most likely answer


def speech_pieces(wav, lang):
    """Voice activity detection: drop silence and cut long audio at pauses."""
    options = VadOptions(max_speech_duration_s=MAX_SECONDS[lang], min_silence_duration_ms=160)
    speech = get_speech_timestamps(wav, options)
    return collect_chunks(wav, speech, max_duration=MAX_SECONDS[lang])[0] if speech else []
