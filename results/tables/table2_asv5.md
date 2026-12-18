| System | Condition | minDCF | EER % | actDCF (raw → calibrated) | Cllr | Spoof miss @ dev 1% bona fide FAR |
|---|---|---|---|---|---|---|
| Official baseline B02, AASIST | closed (published) | 0.7106 | 29.12 | 0.9298 | 4.0014 | — |
| Official baseline B01, RawNet2 | closed (published) | 0.8266 | 36.04 | 0.9922 | 4.0935 | — |
| Best closed submission | closed (published) | 0.2436 | 8.61 | — | — | — |
| Best open submission (fused) | open (published) | 0.0750 | 2.59 | — | — | — |
| R3 WavLM-base + AASIST, no aug | open (ours) | 0.2446 (0.2422–0.2470) | 9.78 (9.71–9.87) | 0.4680 → 0.2481 | 0.5360 | 11.31 |
| R4 + telephony aug + RawBoost | open (ours) | 0.1887 (0.1865–0.1908) | 7.57 (7.49–7.64) | 0.5611 → 0.1960 | 0.2791 | 16.29 |
| R5 telephony aug, no RawBoost | open (ours) | 0.1679 (0.1659–0.1699) | 6.51 (6.44–6.58) | 0.4854 → 0.1772 | 0.2785 | 9.94 |
| **R4d = R4 + 2019 LA train (headline)** | open (ours) | 0.2010 (0.1984–0.2032) | 7.24 (7.17–7.32) | 0.3403 → 0.2041 | 0.3662 | 6.54 |
| R4d = R4 + 2019 LA train, 3-crop test-time average | open (ours) | 0.1708 (0.1683–0.1729) | 5.99 (5.91–6.06) | 0.3272 → 0.1731 | 0.3229 | 3.73 |
| R4d + 1 epoch PGD fine-tune | open (ours) | 0.4803 (0.4770–0.4831) | 18.32 (18.22–18.44) | 0.7735 → 0.5610 | 0.7475 | 86.94 |

Ours: 138,688 bona fide / 542,086 spoof eval trials. Published rows from the ASVspoof 5 paper; the baselines are closed-condition and are not the comparison. R4 over seeds 0-2: EER 6.76-8.92%.
