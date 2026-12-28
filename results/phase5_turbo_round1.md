# Turbo, training round 1

Made from the notebook output pasted on 2026-12-28 ([turbo-round1_pasted_output.txt](turbo-round1_pasted_output.txt)), because the results zip was not downloaded. These are **validation** scores (200 clips per language, used to pick the best checkpoint), not the final test. They must not be compared with the test-set tables in the README. The final test is in [phase6_final_turbo.md](phase6_final_turbo.md). Percentages, lower is better.

| Language | WER before | WER after | CER before | CER after | Fine-tuned Small, same clips: WER | CER |
|---|---|---|---|---|---|---|
| Hindi | 36.5 | **18.5** | 15.7 | **6.8** | 20.0 | 7.5 |
| Marathi | 85.5 | **23.1** | 33.5 | **6.7** | 23.8 | 7.2 |
| Gujarati | 71.2 | **19.8** | 37.4 | **5.7** | 20.5 | 6.4 |
| Average | 64.4 | **20.5** | 28.9 | **6.4** | 21.4 | 7.0 |

- 3950 steps of 16 windows, 1.79 passes over the data (Small had 3.2). That number of passes only fits joined clips, so the notebook's own test chose joining.
- Training took 8.64 hours and at most 12.34 GiB per GPU, so the memory fix works on Kaggle's GPUs.
- Not known yet: the learning rate and the three short tests. The learning rate is in `plan.json` in the Hugging Face backup. The short tests were only in the zip.

On 2026-12-28, before any test score of this model was seen, this round was chosen as the final Turbo model.

## Every check during training

| Step | Hindi WER | Marathi WER | Gujarati WER | Average WER | Validation loss |
|---|---|---|---|---|---|
| 0 | 36.54 | 85.53 | 71.18 | 64.42 | 0.57 |
| 395 | 35.12 | 57.18 | 44.83 | 45.71 | 0.29 |
| 790 | 31.35 | 43.41 | 36.24 | 37.00 | 0.22 |
| 1185 | 28.48 | 37.53 | 32.93 | 32.98 | 0.20 |
| 1580 | 25.55 | 33.25 | 28.79 | 29.20 | 0.17 |
| 1975 | 23.40 | 32.80 | 25.35 | 27.18 | 0.16 |
| 2370 | 22.90 | 28.87 | 24.57 | 25.45 | 0.15 |
| 2765 | 20.92 | 27.37 | 23.97 | 24.09 | 0.13 |
| 3160 | 21.09 | 25.89 | 21.14 | 22.71 | 0.13 |
| 3555 | 18.80 | 23.86 | 20.54 | 21.07 | 0.12 |
| 3950 | 18.49 | 23.06 | 19.83 | 20.46 | 0.11 |

The last check was the best one, and both the error rate and the validation loss were still falling when training ended.
