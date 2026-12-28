# How it works

[Back to the README](../README.md)

| File | Job |
|---|---|
| `scripts/normalize.py` | The one scoring rule, used for every model |
| `scripts/audio.py` | Reading, converting and splitting audio |
| `scripts/prepare_data.py` | Fixed test sets, validation set and training clips |
| `scripts/asr.py` | Loading Whisper and decoding, shared by training and scoring |
| `scripts/train.py` | Fine-tuning, with backups, resume and a time limit |
| `scripts/evaluate.py` | Scores a model and saves every prediction |
| `scripts/compare.py` | Before/after table, confidence intervals, examples, error types |
| `scripts/export.py` | Small 8-bit version for the demo |
| `scripts/compressed.py` | Loads the 8-bit models without cutting long Gujarati text |
| `scripts/app.py` | The demo |
| `scripts/api_eval.py`, `scripts/api_compare.py` | Scores for Sarvam and Gnani, and the comparison. Keys are read from `.env` |
| `kaggle/build_notebooks.py` | Rebuilds the notebooks after a script changes |

## Choices worth explaining

- **Fair test sets.** IndicVoices test clips come from its official `valid` split. Every speaker and every sentence in the test or validation sets is kept out of training, and the data script stops if one slips through. FLEURS has no speaker IDs, so that check is not possible for it.
- **Scoring that respects Indian scripts.** Whisper's own normalizer deletes vowel signs, which breaks words. Ours removes only punctuation, and it treats `10`, `१०` and `दस` as the same answer. We also avoid `indic-nlp-library`, because it turns the Marathi ॲ into ए. Unit tests cover both.
- **Gujarati needs shorter pieces.** Whisper writes at most 448 tokens per piece of audio, and Gujarati uses far more tokens per second than Hindi or Marathi. Gujarati audio longer than 12 seconds is therefore cut at a quiet moment, for "before" and "after" alike. In training, clips above the limit are dropped and counted.
- **A fair "before".** Original Whisper often gets stuck repeating a word. Whisper normally notices this and tries again, so we let both models do that. Scoring without retries would make the original look far worse than it is. Whisper's standard loop check misfires on Indian scripts, so ours looks for a repeated run of six words; it was measured on 2,363 real sentences.
- **Validation for decisions, test only once.** Learning rate, best checkpoint and the comparison between rounds all use the validation set. The test sets are used for the "before" scores and once at the very end.

## Known limits

- Background noise for training is generated, not recorded.
- Both main datasets give text with little punctuation, so the fine-tuned model may write less punctuation than the original.
- Given silence or plain noise, both fine-tuned models still invent a few words, like the originals. The PC demo removes silence first; the Kaggle demo does not.
- The 8-bit PC version has not been scored on the test sets yet.
- The comparison with Sarvam and Gnani covers 1,711 of the 3,333 test clips.
