1711 clips. Percentages, lower is better.

## WER

| Language | Test set | Clips | Original Small | Original Medium | Original Turbo | My Small | My Turbo | Gnani Prisma v3.0 | Sarvam Saaras v4 |
|---|---|---|---|---|---|---|---|---|---|
| Hindi | FLEURS (read) | 270 | 57.1 | 39.4 | 30.4 | 19.5 | 18.4 | 11.1 | 8.2 |
| Hindi | IndicVoices (natural) | 300 | 74.3 | 53.9 | 34.8 | 20.2 | 18.1 | 13.5 | 11.2 |
| Marathi | FLEURS (read) | 271 | 104.4 | 93.0 | 76.7 | 25.9 | 24.6 | 17.6 | 12.5 |
| Marathi | IndicVoices (natural) | 300 | 110.3 | 94.0 | 85.9 | 24.7 | 23.9 | 15.4 | 12.3 |
| Gujarati | FLEURS (read) | 270 | 107.3 | 106.5 | 70.9 | 26.2 | 23.8 | 17.8 | 12.6 |
| Gujarati | IndicVoices (natural) | 300 | 106.7 | 104.9 | 81.1 | 24.8 | 23.5 | 17.4 | 16.1 |
| **Average** | | 1711 | 93.4 | 81.9 | 63.3 | 23.5 | 22.0 | 15.5 | 12.2 |

## CER

| Language | Test set | Clips | Original Small | Original Medium | Original Turbo | My Small | My Turbo | Gnani Prisma v3.0 | Sarvam Saaras v4 |
|---|---|---|---|---|---|---|---|---|---|
| Hindi | FLEURS (read) | 270 | 24.2 | 15.0 | 10.7 | 7.1 | 6.3 | 4.5 | 2.9 |
| Hindi | IndicVoices (natural) | 300 | 44.5 | 30.2 | 16.8 | 8.4 | 7.5 | 5.4 | 4.3 |
| Marathi | FLEURS (read) | 271 | 42.9 | 43.9 | 22.3 | 7.2 | 6.4 | 5.2 | 3.0 |
| Marathi | IndicVoices (natural) | 300 | 58.3 | 51.0 | 37.3 | 8.9 | 7.9 | 5.1 | 3.9 |
| Gujarati | FLEURS (read) | 270 | 90.4 | 89.1 | 37.4 | 7.2 | 6.4 | 5.3 | 3.0 |
| Gujarati | IndicVoices (natural) | 300 | 90.3 | 90.5 | 50.3 | 9.0 | 8.5 | 5.9 | 5.2 |
| **Average** | | 1711 | 58.4 | 53.3 | 29.1 | 8.0 | 7.2 | 5.2 | 3.7 |

## My Turbo minus each service: WER in points, 95% interval (below 0 means My Turbo is better)

| Language | Test set | Gnani Prisma v3.0 | Sarvam Saaras v4 |
|---|---|---|---|
| Hindi | FLEURS (read) | +6.1 to +8.4 (service better) | +9.0 to +11.5 (service better) |
| Hindi | IndicVoices (natural) | +3.4 to +6.0 (service better) | +5.6 to +8.2 (service better) |
| Marathi | FLEURS (read) | +5.8 to +8.3 (service better) | +10.7 to +13.6 (service better) |
| Marathi | IndicVoices (natural) | +6.5 to +10.7 (service better) | +9.6 to +13.6 (service better) |
| Gujarati | FLEURS (read) | +4.8 to +7.2 (service better) | +9.8 to +12.7 (service better) |
| Gujarati | IndicVoices (natural) | +4.7 to +7.5 (service better) | +5.9 to +8.9 (service better) |
