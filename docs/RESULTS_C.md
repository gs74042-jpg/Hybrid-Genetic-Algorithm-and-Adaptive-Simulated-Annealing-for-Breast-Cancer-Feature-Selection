# Experiment C. When should GA call simulated annealing?

**Lead: Wang Lele**  
**Contribution:** Implementation of the stagnation trigger and evaluation of adaptive GA-SA on WDBC.

Adaptive GA-SA retained **8.67 of 30 features** and achieved **96.45% mean SVM accuracy** at α = 0.98. A separate comparison at α = 0.99 found that adaptive scheduling cut local search proposals by **85.15%**. These findings answer different questions.

## Why change the schedule?

[Experiment A](RESULTS_A.md) ran a five-step simulated annealing (SA) chain in every generation. With SVM, GA and fixed GA-SA finished at mean fitness values of 0.9820 and 0.9821. Fixed GA-SA tested 500 extra neighbours per run and achieved 96.28% test accuracy against 96.43% for GA. We therefore tested whether SA could wait until GA stopped improving.

## Adaptive search

Each 30-bit mask selects a subset of the 30 measurements. For a mask with k selected features, the search maximizes

$$F = α A_{CV} + (1-α)(1-k/30).$$

Here, A is mean five-fold accuracy on the 398 training cases. The classifier uses the selected mask to predict the 171 held-out cases. Malignant cases form the positive class. Moving from α = 0.99 to 0.98 doubles the weight on feature reduction from 1% to 2%.

1. Evolve the population of 30 masks for one generation. Reset the stagnation counter on a new best fitness, otherwise increment it.
2. Skip SA until five consecutive generations pass without improvement. Keep the temperature unchanged when skipping.
3. Start at the current elite and propose five single-bit flips. Accept improvements and allow a fitness loss of d percentage points with probability exp(−d/T). Track the best mask visited.
4. If the chain improves on the elite, replace the weakest individual. Multiply T by 0.95 and reset the counter. Start with T = 1 and stop after 100 generations.

The [implementation](../src/ga_sa_opt.py) cools only after a call. Changing the schedule changes both the proposal count and the temperature trajectory.

## Which splits support each finding?

We screened settings on SVM and KNN seeds 0–9 and RF seeds 0–4. The pilot informed the choice of α = 0.98. We then ran three configurations on SVM seeds 10–29 and paired them with matching controls. The 30-split means include pilot observations. All splits reuse one dataset.

### Feature count and prediction quality

| SVM method | α | Mean features | Accuracy | Malignant recall |
|---|---:|---:|---:|---:|
| All features | N/A | 30.00 | 97.43% | 95.05% |
| GA | 0.98 | 8.40 | 96.30% | 93.02% |
| **Adaptive GA-SA** | **0.98** | **8.67** | **96.45%** | **93.39%** |
| GA | 0.99 | 9.33 | 96.43% | 93.18% |
| Fixed GA-SA | 0.99 | 9.67 | 96.28% | 93.23% |
| Adaptive GA-SA | 0.99 | 9.43 | 96.06% | 92.50% |

Using the unrounded mean of 8.6667 features, the reduction from 30 was **71.11%**. Accuracy fell by about 0.98 percentage points compared with all features. Among these GA configurations, adaptive GA-SA at α = 0.98 had the highest mean accuracy. Plain GA at that weight used fewer features. [Experiment B](RESULTS_B.md) also found higher SVM accuracy for MI, RFE and DE with larger subsets.

At α = 0.98, adaptive GA-SA won 8 accuracy comparisons, tied 17 and lost 5 against GA. Across the 20 extension splits alone, it won 5, tied 11 and lost 4. The extension gain was only 0.0585 percentage points.

### Local search effort

For the 20 extension splits at α = 0.99, each SA call tested five neighbours.

| Mean per SVM run | Fixed | Adaptive | Change |
|---|---:|---:|---:|
| SA calls | 100 | 14.85 | −85.15% |
| Neighbour proposals | 500 | 74.25 | −425.75 |
| Features | 10.05 | 9.10 | −0.95 |
| Accuracy | 96.6667% | 96.3450% | −0.3216 pp |
| Malignant recall | 94.2969% | 93.3594% | −0.9375 pp |

The proposal reduction equals (500 − 74.25) / 500 = **85.15%**. GA still runs for 100 generations. Caching can avoid repeated evaluations, so this count cannot establish an equivalent reduction in runtime or model fits. Differences use unrounded observations. Here pp means percentage points.

## Statistical evidence and limits

We used two-sided paired Wilcoxon signed-rank tests with split zero ranks and Holm correction across six extension tests.

| Adaptive comparison | Adjusted p for accuracy | Features | Recall |
|---|---:|---:|---:|
| Against GA at α = 0.98 | 1.0000 | 1.0000 | 1.0000 |
| Against fixed GA-SA at α = 0.99 | 0.6473 | 0.4673 | 0.1306 |

None reached 0.05. The overlapping splits make these tests exploratory. The results establish fewer local proposals under this schedule. They do not establish predictive superiority or equivalent recall. Future comparisons should match evaluation budgets, measure wall time under controlled loads and test the trigger on additional datasets.

## Reproduce the comparison

Run from the repository root after [installation](../README.md). These commands read the archived runs without retraining.

```bash
python adaptive/audit_results.py
python adaptive/report.py
```

[Paired differences](../adaptive/audit/paired.csv) · [Summary by split group](../adaptive/audit/summary.csv) · [Holm tests](../adaptive/final/holm_tests.csv) · [All SVM configurations](../adaptive/final/svm_30seed_comparison.csv)

To repeat the extension from scratch, work in a separate copy with an empty results_opt directory. Retain the original benchmark files. Regenerate the pilot first using the commands in the README. The runner skips existing records.

```bash
python src/run_opt_parallel.py --clf svm --seeds 10-29 --group weights --only GA_a098 GA-SA-Ad_a098 GA-SA-Ad_a099 --workers 3
```


