300 clips. Percentages, lower is better.

## WER

| Language | Test set | Clips | Original Turbo | My Small | My Turbo | sarvam_transcribe |
|---|---|---|---|---|---|---|
| Hindi | FLEURS (read) | 100 | 30.3 | 21.5 | 19.8 | 8.8 |
| Marathi | FLEURS (read) | 100 | 78.5 | 26.5 | 25.4 | 11.7 |
| Gujarati | FLEURS (read) | 100 | 68.8 | 25.5 | 21.9 | 10.9 |
| **Average** | | 300 | 59.2 | 24.5 | 22.4 | 10.4 |

## CER

| Language | Test set | Clips | Original Turbo | My Small | My Turbo | sarvam_transcribe |
|---|---|---|---|---|---|---|
| Hindi | FLEURS (read) | 100 | 11.1 | 8.6 | 7.4 | 3.6 |
| Marathi | FLEURS (read) | 100 | 22.9 | 7.4 | 6.6 | 2.8 |
| Gujarati | FLEURS (read) | 100 | 35.0 | 7.3 | 6.2 | 2.9 |
| **Average** | | 300 | 23.0 | 7.8 | 6.7 | 3.1 |

## My Turbo minus each service: WER in points, 95% interval (below 0 means My Turbo is better)

| Language | Test set | sarvam_transcribe |
|---|---|---|
| Hindi | FLEURS (read) | +9.0 to +13.1 (service better) |
| Marathi | FLEURS (read) | +11.5 to +15.9 (service better) |
| Gujarati | FLEURS (read) | +8.9 to +13.3 (service better) |
