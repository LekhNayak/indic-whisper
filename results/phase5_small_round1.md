# Small, training round 1

Made from `results_4_small-round1.zip`. These are **validation** scores (200 clips per language, used to pick the best checkpoint), not the final test. They must not be compared with the test-set table in the README. Percentages, lower is better.

| Language | WER before | WER after | CER before | CER after |
|---|---|---|---|---|
| Hindi | 67.8 | 20.0 | 35.4 | 7.5 |
| Marathi | 110.8 | 23.8 | 53.5 | 7.2 |
| Gujarati | 108.2 | 20.5 | 90.2 | 6.4 |
| Average | 95.6 | 21.4 | | |

- Data: 65,735 clips joined into 35,264 windows, 3.2 passes, 3542 steps, learning rate 0.0001.
- Joining clips was tested first: 31.7 average WER, against 36.1 for the same steps in the pilot. It was therefore used.
- Training took 3.791 hours and at most 9.29 GiB per GPU.

## Every check during training

| Step | Hindi WER | Marathi WER | Gujarati WER | Average WER | Validation loss |
|---|---|---|---|---|---|
| 0 | 67.8 | 110.8 | 108.2 | 95.6 | 1.217 |
| 355 | 34.9 | 48.7 | 44.8 | 42.8 | 0.248 |
| 710 | 28.9 | 38.9 | 33.2 | 33.7 | 0.193 |
| 1065 | 27.4 | 34.4 | 32.9 | 31.6 | 0.167 |
| 1420 | 26.3 | 33.2 | 27.4 | 29.0 | 0.154 |
| 1775 | 23.7 | 28.8 | 25.2 | 25.9 | 0.142 |
| 2130 | 22.6 | 27.7 | 24.0 | 24.8 | 0.130 |
| 2485 | 21.1 | 26.1 | 23.0 | 23.4 | 0.128 |
| 2840 | 21.3 | 25.2 | 22.5 | 23.0 | 0.124 |
| 3195 | 20.1 | 24.0 | 21.5 | 21.9 | 0.118 |
| 3542 | 20.0 | 23.8 | 20.5 | 21.4 | 0.121 |

The last check was the best one, but the gains had become small and the validation loss had stopped falling.
