"""Checks the training labels, using the tokenizer and rules of a real Whisper model."""
import pytest
from transformers import GenerationConfig, WhisperTokenizerFast

import asr
from normalize import normalize

NAME = "openai/whisper-tiny"
HARD = {
    "hi": "उसने कहा: \"यह (शायद) सही है\" - 'हाँ'; 50% लोग, पूर्व-पश्चिम / उत्तर ~ [ठीक]।",
    "mr": "लहान मांजरी आहेत (स्वैर पाळीव मांजरींसह) “ॲप” : उंदीर — सरडे!",
    "gu": "તેણે કહ્યું: \"હા (ચોક્કસ)\" - અને ‘ના’?",
}


@pytest.fixture(scope="module")
def tok():
    return WhisperTokenizerFast.from_pretrained(NAME)


@pytest.mark.parametrize("lang", HARD)
def test_labels_never_need_a_forbidden_token(tok, lang):
    forbidden = set(GenerationConfig.from_pretrained(NAME).suppress_tokens)
    raw = set(tok(HARD[lang], add_special_tokens=False).input_ids)
    assert raw & forbidden, "the example should be a hard one"
    assert not set(asr.label_ids(tok, HARD[lang], lang)[3:]) & forbidden  # the first 3 are control tokens we supply ourselves


@pytest.mark.parametrize("lang", HARD)
def test_cleaning_labels_never_changes_the_scored_words(lang):
    assert normalize(asr.writable(HARD[lang]), lang) == normalize(HARD[lang], lang)


@pytest.mark.parametrize("lang", HARD)
def test_each_label_starts_with_its_own_language(tok, lang):
    ids = asr.label_ids(tok, "ક", lang)
    assert tok.convert_ids_to_tokens(ids[:3]) == [f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"]
    assert tok.convert_ids_to_tokens(ids[-1:]) == ["<|endoftext|>"]
    assert tok.convert_tokens_to_ids("<|startoftranscript|>") not in ids  # Whisper adds it itself
