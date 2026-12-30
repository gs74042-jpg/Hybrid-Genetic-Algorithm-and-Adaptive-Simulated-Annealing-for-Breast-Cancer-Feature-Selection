# CCS5608 Plan B — Final Acceptance Report

## 1. Acceptance checklist
- [x] audit/missing.csv only header
- [x] extension convergence files 0-100 generations and non-decreasing best (60/60)
- [x] GA_a098: 30 unique SVM seeds
- [x] GA-SA-Ad_a098: 30 unique SVM seeds
- [x] GA-SA-Ad_a099: 30 unique SVM seeds

## 2. Extension (SVM seeds 10–29, n = 20) — primary comparison
| candidate | control | n | acc % | ctrl acc % | Δ acc (pp) | k | ctrl k | Δk | recall % | ctrl recall % | Δ recall (pp) | win/tie/loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GA-SA-Ad_a098 | GA_a098 | 20 | 96.6667 | 96.6082 | 0.0585 | 8.7 | 8.45 | 0.25 | 94.0625 | 93.9062 | 0.1562 | 5/11/4 |

## 3. Extension — secondary comparison (alpha = 0.99 scheduling)
- `GA-SA-Ad_a099` vs `GA-SA`: Δ acc = -0.3216 pp, Δk = -0.95, Δ recall = -0.9375 pp, win/tie/loss = 3/10/7
- Local proposals: 74.2 vs 500 → reduction 85.15% (1 − mean_calls/control_calls = 0.8515)
- Ablation `GA-SA-Ad_a099` vs `GA`: Δ acc = -0.2632 pp, win/tie/loss = 3/9/8

## 4. Exploratory Wilcoxon family (Holm corrected, two-sided, zsplit, no continuity correction)
| family | metric | n_nonzero | mean Δ | z | raw p | Holm p | sig |
|---|---|---:|---:|---:|---:|---:|---|
| Primary: adaptive vs GA (alpha=0.98) | accuracy_pp | 9 | 0.0585 | 0.2993 | 0.764679 | 1.000000 | No |
| Primary: adaptive vs GA (alpha=0.98) | features | 12 | 0.25 | 0.7002 | 0.483818 | 1.000000 | No |
| Primary: adaptive vs GA (alpha=0.98) | recall_pp | 8 | 0.1562 | 0.3015 | 0.763025 | 1.000000 | No |
| Secondary: adaptive vs fixed SA (alpha=0.99) | accuracy_pp | 10 | -0.3216 | -1.3989 | 0.161829 | 0.647318 | No |
| Secondary: adaptive vs fixed SA (alpha=0.99) | features | 15 | -0.95 | -1.6775 | 0.093452 | 0.467259 | No |
| Secondary: adaptive vs fixed SA (alpha=0.99) | recall_pp | 14 | -0.9375 | -2.2943 | 0.021775 | 0.130649 | No |

Descriptive only (outside the 6-test family):
- GA-SA-Ad_a099 vs GA_a099 · accuracy_pp: mean Δ = -0.2632, z = -1.3919, p = 0.163940
- GA-SA-Ad_a099 vs GA_a099 · features: mean Δ = 0.2, z = 0.362, p = 0.717381
- GA-SA-Ad_a099 vs GA_a099 · recall_pp: mean Δ = -0.3125, z = -1.1547, p = 0.248213

## 5. Pilot / pooled reference (do not mix with extension)
- pilot (0–9): Δ acc = 0.3509 pp, Δk = 0.3, Δ recall = 0.7812 pp, win/tie/loss = 3/6/1
- pooled (0–29, descriptive): Δ acc = 0.1559 pp, Δk = 0.2667, Δ recall = 0.3646 pp, win/tie/loss = 8/17/5

## 6. SVM full 30-seed method comparison
| Method | n | Accuracy % | SD | Mean features | Malignant recall % |
|---|---:|---:|---:|---:|---:|
| ALL | 30 | 97.43 | 1.23 | 30.00 | 95.05 |
| MI | 30 | 96.92 | 1.80 | 22.73 | 94.32 |
| RFE | 30 | 96.82 | 1.14 | 11.47 | 94.48 |
| DE | 30 | 96.74 | 1.14 | 16.23 | 93.85 |
| GA | 30 | 96.43 | 1.10 | 9.33 | 93.18 |
| GA-SA | 30 | 96.28 | 1.22 | 9.67 | 93.23 |
| GA_a098 | 30 | 96.30 | 1.23 | 8.40 | 93.02 |
| GA-SA-Ad_a098 | 30 | 96.45 | 1.18 | 8.67 | 93.39 |
| GA-SA-Ad_a099 | 30 | 96.06 | 0.98 | 9.43 | 92.50 |

Note: GA_a098 / GA-SA-Ad_a098 / GA-SA-Ad_a099 rows pool pilot (0–9) + extension (10–29), but the alpha=0.98 selection was based on the pilot; interpret them as within-dataset sensitivity, not independent validation.
