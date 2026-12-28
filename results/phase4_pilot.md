# Phase 4: pilot results

Made from `results_3_pilot.zip` (two Tesla T4 GPUs). WER on the 600 validation clips, lower is better. The test sets were not used.

## Learning rate: Whisper Small, 5 hours per language, 2 passes, 516 steps

| Learning rate | Average | Hindi | Marathi | Gujarati |
|---|---|---|---|---|
| Before training | 95.6 | 67.8 | 110.8 | 108.2 |
| 1e-5 | 48.9 | 39.6 | 57.0 | 50.2 |
| 5e-5 | 37.7 | 30.6 | 44.1 | 38.5 |
| 2e-4 | 36.1 | 30.3 | 41.9 | 36.2 |

## Turbo: does it fit, and how fast is it? (30 steps only)

| Run | WER before | WER after 30 steps | Seconds per step | Clips per step | Peak memory per GPU (GiB, PyTorch) | Hours for one pass of 65,735 clips |
|---|---|---|---|---|---|---|
| Small, for comparison (516 steps) | 95.6 | 36.1 | 3.055 | 32 | 9.29 | 1.74 |
| Turbo, all weights | 64.4 | 57.4 | 6.485 | 16 | 12.94 | 7.40 |
| Turbo, LoRA | 64.4 | 57.0 | 7.443 | 16 | 7.61 | 8.49 |

## Checks

- Bug check: 21 clips memorised, loss 0.0001, WER 0.0%.
- Stop and resume: stopped at step 5, continued from the Hugging Face backup to step 40 of 40.
- Average GPU use: {'0': 82.0, '1': 85.0} percent.
- Highest memory in use on one GPU, from the GPU log: 14,687 of 15,360 MB (Turbo, all weights).

The validation set is small (200 clips per language), so differences of a point or two between learning rates are not certain.
