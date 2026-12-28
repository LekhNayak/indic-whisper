"""Proves the scoring rule does not damage Indian-language text."""
import unicodedata

import pytest
from normalize import is_stuck, normalize

MATRAS = {
    "hi": "का कि की कु कू कृ के कै को कौ कं कँ कः क् ड़ ढ़ क़ ज़ फ़ ऑ कॉ",
    "mr": "का कि की कु कू कृ के कै को कौ कं कः क् ळ ऱ ॲ कॅ कॉ",
    "gu": "કા કિ કી કુ કૂ કૃ કે કૈ કો કૌ કં કઃ ક્ ળ ઑ કૉ કૅ",
}


@pytest.mark.parametrize("lang", MATRAS)
def test_every_vowel_sign_survives(lang):
    before = unicodedata.normalize("NFC", MATRAS[lang])
    assert normalize(before, lang) == before


@pytest.mark.parametrize("lang,text", [
    ("hi", "विद्यार्थियों ने हिंदी में प्रश्न पूछे"),
    ("mr", "मुलांनी शाळेत मराठी पुस्तके वाचली"),
    ("gu", "વિદ્યાર્થીઓએ ગુજરાતીમાં પ્રશ્નો પૂછ્યા"),
])
def test_clean_sentences_are_unchanged(lang, text):
    assert normalize(text, lang) == unicodedata.normalize("NFC", text)


def test_whisper_basic_normalizer_would_break_words():
    """The reason we do not use it."""
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    assert BasicTextNormalizer()("हिंदी") != "हिंदी"
    assert normalize("हिंदी", "hi") == "हिंदी"


def test_punctuation_danda_and_spaces_go():
    assert normalize("  नमस्ते,  दुनिया।  कैसे-हो? ॥ | “ठीक” ", "hi") == "नमस्ते दुनिया कैसे हो ठीक"


def test_colon_does_not_become_visarga():
    assert normalize("उसने कहा: चलो", "hi") == "उसने कहा चलो"


def test_two_spellings_of_nukta_letters_match():
    assert normalize("\u0958लम", "hi") == normalize("\u0915\u093cलम", "hi")


def test_invisible_joiners_are_ignored():
    assert normalize("क्\u200dष", "hi") == normalize("क्ष", "hi")


@pytest.mark.parametrize("lang,digits,native,words", [
    ("hi", "10", "१०", "दस"), ("mr", "10", "१०", "दहा"), ("gu", "10", "૧૦", "દસ"),
])
def test_digits_and_number_words_match(lang, digits, native, words):
    assert normalize(digits, lang) == normalize(native, lang) == words


def test_marathi_thousand_uses_marathi_spelling():
    assert normalize("2011", "mr") == "दोन हजार अकरा"


def test_thousands_comma_is_one_number():
    assert normalize("1,000", "hi") == normalize("1000", "hi")


def test_running_twice_changes_nothing():
    for lang, text in MATRAS.items():
        once = normalize(text + " 25, 3.5।", lang)
        assert normalize(once, lang) == once


def test_loops_are_recognised_and_normal_text_is_not():
    for text in ("अगर " * 100, "આ એક વાક્ય છે " * 20, "खानपुर चरखारी झाँसी की कमान " * 12):
        assert is_stuck(text)
    sentence = "कानपुर चरखारी झाँसी और कोंच की लड़ाइयों की कमान तात्या टोपे के हाथ में थी"
    assert is_stuck(f"{sentence} {sentence}") and not is_stuck(sentence)
    for text in MATRAS.values():
        assert not is_stuck(text)
    assert not is_stuck("राज्य सरकारे आ तमाम") and not is_stuck("")


def test_error_counts_agree_with_jiwer():
    import jiwer
    from normalize import error_counts
    ref, hyp = "यह एक छोटा वाक्य है", "यह छोटी वाक्य है जी"
    e = error_counts(ref, hyp)
    assert e["word_errors"] / e["ref_words"] == pytest.approx(jiwer.wer(ref, hyp))
    assert e["char_errors"] / e["ref_chars"] == pytest.approx(jiwer.cer(ref, hyp))
