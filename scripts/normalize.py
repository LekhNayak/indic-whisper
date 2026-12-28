"""The one scoring rule. Used for every model, before and after training.

1. Unicode NFC, invisible joiners removed, Latin letters lower-cased.
2. Native digits become 0-9, thousands commas are dropped, then whole numbers become words in that
   language, so "10", "१०" and "दस" all count as the same answer.
3. Punctuation and symbols (including the danda) become spaces. Vowel signs, virama, anusvara and
   nukta are Unicode "marks", not punctuation, so they always stay.

NFC already makes letters that look the same but are stored differently identical (for example the two
ways to store क़). We do not use indic-nlp-library: for these three languages its only extra steps are
turning ॲ into ए, which hides real Marathi errors, and turning a colon into a visarga.

Known limit: a number read in an unusual way (1950 as "nineteen fifty") can still count as wrong.
"""
import re
import unicodedata
import zlib
from functools import lru_cache

from indic_numtowords import num2words
from rapidfuzz.distance import Levenshtein

LANGS = ("hi", "mr", "gu")
RETRIES = (0.2, 0.4, 0.6, 0.8, 1.0)  # randomness for each new attempt when a model is stuck, as in original Whisper
JOINERS = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")


@lru_cache(maxsize=10000)
def _number(digits, lang):
    if len(digits) > 9:  # phone numbers or IDs, not quantities; both sides keep them as digits
        return digits
    words = num2words(int(digits), lang=lang)
    # The library spells the Marathi "thousand" the Hindi way, with a nukta.
    return unicodedata.normalize("NFC", words).replace("\u091c\u093c", "\u091c") if lang == "mr" else words


def normalize(text, lang):
    text = JOINERS.sub("", unicodedata.normalize("NFC", text)).lower()
    text = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\d+", lambda m: f" {_number(m.group(), lang)} ", text)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(unicodedata.normalize("NFC", text).split())


def is_stuck(text):
    """True for a loop: the same six words in a row appear twice, or the text is extremely repetitive (no spaces needed).

    Measured on 2,363 real sentences: one is flagged by mistake and every looped version is caught
    (results/local_checks/loop_check_accuracy.txt). Whisper's own check flags up to 8% of normal sentences here.
    """
    words, raw = text.split(), text.encode()
    runs = [tuple(words[i:i + 6]) for i in range(len(words) - 5)]
    return len(set(runs)) < len(runs) or len(raw) / len(zlib.compress(raw)) > 3.5


def error_counts(reference, prediction):
    """Edit counts for one clip. Sum them over clips to get WER and CER."""
    ref, hyp = reference.split(), prediction.split()
    return dict(word_errors=Levenshtein.distance(ref, hyp), ref_words=len(ref),
                char_errors=Levenshtein.distance(reference, prediction), ref_chars=len(reference))
