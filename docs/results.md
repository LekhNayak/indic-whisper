# Full results

[Back to the README](../README.md)

The per-clip transcripts behind the Sarvam and Gnani comparison are not published, because they repeat the dataset text. `scripts/api_eval.py` rebuilds them with your own API keys.

## Before training: the original Whisper models

All numbers are percentages, and lower is better. **WER** counts wrong words, **CER** counts wrong characters. Both can pass 100% when a model adds words that nobody said. The best score in each row is bold.

| Language | Speech | Clips | Small WER | Small CER | Medium WER | Medium CER | Turbo WER | Turbo CER |
|---|---|---|---|---|---|---|---|---|
| Hindi | Read aloud | 418 | 57.0 | 24.8 | 39.4 | 15.1 | **30.1** | **10.9** |
| Hindi | Natural | 300 | 74.3 | 44.5 | 53.9 | 30.2 | **34.8** | **16.8** |
| Marathi | Read aloud | 1015 | 105.8 | 42.8 | 94.6 | 44.9 | **78.5** | **22.8** |
| Marathi | Natural | 300 | 110.3 | 58.3 | 94.0 | 51.0 | **85.9** | **37.3** |
| Gujarati | Read aloud | 1000 | 106.9 | 90.3 | 107.8 | 89.7 | **71.1** | **36.6** |
| Gujarati | Natural | 300 | 106.7 | 90.3 | 104.9 | 90.5 | **81.1** | **50.3** |

Read-aloud clips come from FLEURS, natural speech from IndicVoices. Sample errors and more detail: [results/phase2_baseline.md](../results/phase2_baseline.md).

## Official result: Whisper Small, before and after fine-tuning

The final test, run once on 3,333 clips that were never used to train this model or to choose its settings or checkpoint. Percentages, lower is better.

| Language | Speech | Clips | WER before | WER after | Fewer word errors | WER change in points, 95% interval | CER before | CER after |
|---|---|---|---|---|---|---|---|---|
| Hindi | Read aloud | 418 | 57.0 | **19.3** | 66% | -39.8 to -35.8 | 24.8 | **7.0** |
| Hindi | Natural | 300 | 74.3 | **20.2** | 73% | -58.9 to -49.9 | 44.5 | **8.4** |
| Marathi | Read aloud | 1015 | 105.8 | **27.1** | 74% | -80.7 to -76.8 | 42.8 | **7.6** |
| Marathi | Natural | 300 | 110.3 | **24.7** | 78% | -92.5 to -79.1 | 58.3 | **8.9** |
| Gujarati | Read aloud | 1000 | 106.9 | **25.6** | 76% | -82.9 to -79.7 | 90.3 | **7.2** |
| Gujarati | Natural | 300 | 106.7 | **24.8** | 77% | -84.9 to -78.8 | 90.3 | **9.0** |
| **Average of the six** | | 3333 | 93.5 | **23.6** | 75% | | 58.5 | **8.0** |

The fine-tuned Small also beats the original Turbo, a model more than three times its size, on all six test sets. Examples, including failures, and error types: [results/phase6_final_small.md](../results/phase6_final_small.md).

## Official result: Whisper Turbo, before and after fine-tuning

The same final test, run once on the same 3,333 clips. This is the most accurate model of the project. Percentages, lower is better.

| Language | Speech | Clips | WER before | WER after | Fewer word errors | WER change in points, 95% interval | CER before | CER after |
|---|---|---|---|---|---|---|---|---|
| Hindi | Read aloud | 418 | 30.1 | **18.2** | 39% | -13.1 to -10.6 | 10.9 | **6.2** |
| Hindi | Natural | 300 | 34.8 | **18.1** | 48% | -18.8 to -14.8 | 16.8 | **7.5** |
| Marathi | Read aloud | 1015 | 78.5 | **25.6** | 67% | -54.6 to -51.2 | 22.8 | **6.8** |
| Marathi | Natural | 300 | 85.9 | **23.9** | 72% | -64.7 to -59.1 | 37.3 | **7.9** |
| Gujarati | Read aloud | 1000 | 71.1 | **23.2** | 67% | -50.1 to -45.7 | 36.6 | **6.2** |
| Gujarati | Natural | 300 | 81.1 | **23.5** | 71% | -60.8 to -54.5 | 50.3 | **8.5** |
| **Average of the six** | | 3333 | 63.6 | **22.1** | 65% | | 29.1 | **7.2** |

Examples, including failures, and error types: [results/phase6_final_turbo.md](../results/phase6_final_turbo.md).

## Fine-tuned Turbo against fine-tuned Small

| Language | Speech | Fine-tuned Small WER | Fine-tuned Turbo WER | Difference in points, 95% interval |
|---|---|---|---|---|
| Hindi | Read aloud | 19.3 | **18.2** | -1.8 to -0.4 |
| Hindi | Natural | 20.2 | **18.1** | -3.1 to -1.1 |
| Marathi | Read aloud | 27.1 | **25.6** | -2.3 to -0.7 |
| Marathi | Natural | 24.7 | **23.9** | -2.2 to 0.5 (not a clear difference) |
| Gujarati | Read aloud | 25.6 | **23.2** | -3.0 to -1.8 |
| Gujarati | Natural | 24.8 | **23.5** | -2.5 to -0.04 (only just clear) |
| **Average of the six** | | 23.6 | **22.1** | |

Turbo makes 6% fewer word errors on average, but it is more than three times bigger.

## All seven models, including two commercial Indian speech services

Sarvam (`saaras:v4`) and Gnani (`prisma-v3.0`) next to the three original and the two fine-tuned Whisper models, on 1,711 of the same test clips and with the same scoring rule. All columns use exactly these clips, so the Whisper numbers differ slightly from the full test above. Percentages, lower is better.

Each cell shows **WER / CER**. The best result in each row is bold.

| Language | Speech | Clips | Original Small | Original Medium | Original Turbo | Fine-tuned Small | Fine-tuned Turbo | Gnani | Sarvam |
|---|---|---|---|---|---|---|---|---|---|
| Hindi | Read aloud | 270 | 57.1 / 24.2 | 39.4 / 15.0 | 30.4 / 10.7 | 19.5 / 7.1 | 18.4 / 6.3 | 11.1 / 4.5 | **8.2 / 2.9** |
| Hindi | Natural | 300 | 74.3 / 44.5 | 53.9 / 30.2 | 34.8 / 16.8 | 20.2 / 8.4 | 18.1 / 7.5 | 13.5 / 5.4 | **11.2 / 4.3** |
| Marathi | Read aloud | 271 | 104.4 / 42.9 | 93.0 / 43.9 | 76.7 / 22.3 | 25.9 / 7.2 | 24.6 / 6.4 | 17.6 / 5.2 | **12.5 / 3.0** |
| Marathi | Natural | 300 | 110.3 / 58.3 | 94.0 / 51.0 | 85.9 / 37.3 | 24.7 / 8.9 | 23.9 / 7.9 | 15.4 / 5.1 | **12.3 / 3.9** |
| Gujarati | Read aloud | 270 | 107.3 / 90.4 | 106.5 / 89.1 | 70.9 / 37.4 | 26.2 / 7.2 | 23.8 / 6.4 | 17.8 / 5.3 | **12.6 / 3.0** |
| Gujarati | Natural | 300 | 106.7 / 90.3 | 104.9 / 90.5 | 81.1 / 50.3 | 24.8 / 9.0 | 23.5 / 8.5 | 17.4 / 5.9 | **16.1 / 5.2** |
| **Average of the six** |  | 1711 | 93.4 / 58.4 | 81.9 / 53.3 | 63.3 / 29.1 | 23.5 / 8.0 | 22.0 / 7.2 | 15.5 / 5.2 | **12.2 / 3.7** |

Both services are clearly more accurate than the fine-tuned Turbo on all six tests (95% intervals in [results/api/comparison.md](../results/api/comparison.md)). Read-aloud clips were taken in a fixed random order; 811 is where the Sarvam credit ended. Each service used its better output setting, chosen on separate validation clips. It is not known whether either service trained on these public datasets.

## Validation scores

Validation scores during training, which are slightly flattering because they were used to pick the best checkpoint: average WER 95.6 before, 21.4 after ([details](../results/phase5_small_round1.md)). Turbo, round 1, on the same validation clips: 64.4 before, 20.5 after ([details](../results/phase5_turbo_round1.md)).

