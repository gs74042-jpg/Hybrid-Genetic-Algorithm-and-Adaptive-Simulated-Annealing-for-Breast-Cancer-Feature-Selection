# Adaptive GA-SA for breast cancer feature selection

How many of the 30 WDBC measurements does an SVM need, and how often should a genetic algorithm call simulated annealing?

| Finding | Evidence | Comparison |
|---|---|---|
| **71.11% fewer features** | 8.67 of 30 retained on average | Adaptive GA-SA, α = 0.98, 30 SVM splits |
| **96.45% accuracy** | 93.39% malignant recall | Same configuration, versus 97.43% accuracy with all features |
| **85.15% fewer local proposals** | 500 down to 74.25 per run | Fixed vs adaptive SA, α = 0.99, 20 extension splits |

The second experiment traded 0.32 percentage points of accuracy and 0.94 points of recall for fewer proposals. The study did not establish an overall runtime reduction or a significant accuracy gain over GA.

## Experiments and contributors

| Report | Lead | Scope |
|---|---|---|
| [A. Genetic algorithms](docs/RESULTS_A.md) | Li Meng | GA and fixed GA-SA, 180 runs |
| [B. Benchmark methods](docs/RESULTS_B.md) | Chen Yixun | DE, ALL, MI and RFE, 360 runs |
| [C. Adaptive local search](docs/RESULTS_C.md) | Wang Lele | Stagnation trigger, fitness weights and paired SVM evaluation |

## Installation

Use Python 3.10 or later in a virtual environment. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python adaptive/audit_results.py
python adaptive/report.py
```

The audit rebuilds [paired summaries](adaptive/audit/summary.csv) from the archived CSVs. The [report](adaptive/final/plan_b_final_report.md) checks the 60 extension histories and reports corrected tests. See [Experiment C](docs/RESULTS_C.md) for interpretation.

## Repeating the adaptive pilot

Use a separate working copy with an empty results_opt directory. Keep the benchmark results in place. The archive includes exploratory settings, so rerunning every preset can create additional records. Use the archived runs for exact reported comparisons.

```bash
python src/run_opt_parallel.py --clf svm knn --seeds 0-9 --group all --workers 3
python src/run_opt_parallel.py --clf rf --seeds 0-4 --group all --workers 3
python src/run_opt_parallel.py --clf svm --seeds 10-29 --group weights --only GA_a098 GA-SA-Ad_a098 GA-SA-Ad_a099 --workers 3
```

## Original benchmark

A reproducible research project for **wrapper-based feature selection** on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. It compares three evolutionary-computation search strategies against three conventional baselines, under an identical, paired evaluation protocol (same data splits, same fitness, same classifiers).

- **Dataset:** `sklearn.datasets.load_breast_cancer` (569 samples, 30 features). Label convention is flipped so that **1 = malignant (positive)** and 0 = benign.
- **Search methods:** Genetic Algorithm (GA), Genetic Algorithm + Simulated Annealing (GA-SA), Differential Evolution (DE).
- **Baselines:** ALL (no selection), Mutual Information (MI), Recursive Feature Elimination (RFE).
- **Classifiers:** SVM (RBF), KNN (k = 5), Random Forest (RF).
- **Runs:** every method x classifier is evaluated over 30 seeds (0-29), i.e. 6 x 3 x 30 = 540 completed runs in total.

---

## Repository guide

| Directory | Contents |
|---|---|
| [src](src/) | Benchmark methods and adaptive runner |
| [docs](docs/) | Three experiment reports |
| [results](results/) | Benchmark metrics and convergence histories |
| [results_opt](results_opt/) | Adaptive and weight sensitivity runs and histories |
| [adaptive](adaptive/) | Audit scripts, paired differences and statistical tests |
| [analysis](analysis/) and [figures](figures/) | Original tables and plots |

## Benchmark protocol

Shared benchmark settings live in `src/common.py` and are shared by every method, which makes the comparison paired and fair:

| Item | Setting |
| --- | --- |
| Label encoding | 1 = malignant (positive), 0 = benign (the sklearn target is flipped in `load_data()`) |
| Split | stratified 70/30 (398 train / 171 test), `random_state = seed`, seeds 0-29 |
| Normalization | MinMaxScaler inside a Pipeline, fitted on training folds only |
| Fitness (maximize) | `0.99 x 5-fold CV accuracy + 0.01 x (1 - n_selected / 30)` |
| Population / generations | 30 individuals, 100 generations (GA, GA-SA, DE) |
| Test set | never used during search; used once for the final evaluation |
| Random Forest | 20 trees during search (speed), 100 trees for the final test evaluation |

### Method details

- **GA** (`ga.py`): 30-bit binary individual (1 = feature selected); tournament selection (k = 3), uniform crossover (p = 0.8, per-gene swap p = 0.5), bit-flip mutation (p = 1/30), elitism.
- **GA-SA** (`ga_sa.py`): standard GA generation followed by 5 simulated-annealing bit-flip steps on the generation's best individual; initial temperature 1.0, cooled by 0.95 per generation. If SA finds a better solution, it replaces the worst individual in the population.
- **DE** (`de.py`): DE/rand/1/bin implemented in NumPy; F = 0.5, CR = 0.9, genes initialized from U(0,1) and binarized with a sigmoid rule; greedy one-to-one selection. DE proposes 30 initial candidates and 3,000 trials. Actual model fits depend on caching and the search method.
- **ALL** (`baselines.py`): all 30 features, lower-bound control.
- **MI** (`baselines.py`): `mutual_info_classif` ranking; the number of kept features k is chosen by the same 5-fold CV fitness over k = 1..30.
- **RFE** (`baselines.py`): recursive feature elimination with a linear SVM, min-max scaled; k is chosen by the same CV fitness rule.

MI and RFE have no evolutionary process, so they write only to `results/runs/` (no convergence files).

---

## Running the original benchmark

Run the following benchmark commands from inside `src/`:

```bash
cd src

# One method at a time (3 classifiers x 30 seeds)
python ga.py
python ga_sa.py
python de.py
python baselines.py            # runs ALL, MI and RFE in sequence

# Restrict to specific classifiers / seeds
python ga.py --clf svm knn
python ga.py --clf rf --seeds 0-9
python ga.py --clf rf --seeds 10-19     # split RF across terminals to run in parallel
python ga.py --clf rf --seeds 20-29
```

Each terminal writes its own result file (the filename encodes the `--clf` / `--seeds` arguments), so parallel runs never overwrite each other. Re-running the same command **resumes automatically**: completed (classifier, seed) pairs are skipped.

Approximate runtime per run: SVM and KNN about 1 minute; Random Forest about 5-8 minutes.

### Aggregating results

Once all runs are in `results/`:

```bash
cd src
python analysis.py
```

This regenerates `analysis/summary.csv`, `analysis/summary.md`, `analysis/wilcoxon.csv`, `analysis/feature_freq.csv` and all figures in `figures/`. The script merges every CSV under `results/runs/` and de-duplicates by (method, classifier, seed), so split and re-run files are combined automatically.

---

## Output file formats

- `results/runs/*.csv` columns: `method, classifier, seed, accuracy, recall, specificity, precision, f1, auc, n_features, runtime_s, mask`.
  `mask` is a 30-character 0/1 string (1 = feature selected), in sklearn `feature_names` order.
- `results/convergence/*.csv` columns: `method, classifier, seed, generation, best_fitness` - one row per generation (0-100).
- `analysis/wilcoxon.csv` compares the best method per classifier with each other method (paired by seed, on accuracy and feature count).
- The filename suffix (e.g. `__rf_0-14`) only records which terminal produced the file; `analysis.py` merges them automatically.

---

## Headline results (test set, mean over 30 runs)

| Method | SVM accuracy | KNN accuracy | RF accuracy | Avg. # features |
| --- | --- | --- | --- | --- |
| GA | 0.9643 | 0.9612 | 0.9606 | 9.3 / 12.5 / 11.4 |
| GA-SA | 0.9628 | 0.9589 | 0.9616 | 9.7 / 12.3 / 11.5 |
| DE | 0.9674 | 0.9589 | 0.9565 | 16.2 / 17.4 / 15.3 |
| ALL | 0.9743 | 0.9649 | 0.9573 | 30 (all) |
| MI | 0.9692 | 0.9618 | 0.9571 | 22.7 / 22.0 / 21.5 |
| RFE | 0.9682 | 0.9618 | 0.9589 | 11.5 / 10.5 / 13.6 |

Key findings:

- Feature selection cuts the feature set by roughly 60-70% while keeping test accuracy near 96%.
- GA-SA does **not** significantly outperform GA (all paired Wilcoxon p-values > 0.05).
- DE converges fastest but to a lower plateau, and selects noticeably larger subsets.
- On this 30-feature dataset, the main benefit of selection is **fewer features**, not higher accuracy: ALL is highest on SVM/KNN, while RFE reaches nearly the same accuracy with about 11 features in 1-7 seconds.
- Recall (~92-95%) is consistently below specificity (~97-99%); missing a malignant case is more common than a false alarm, which matters clinically.
- "worst"-type features (worst texture, radius, smoothness, area) are selected most often; error-type features are selected least often.

Full tables, significance tests, figures and caveats are in `analysis/` and `docs/RESULTS_A.md` / `docs/RESULTS_B.md`.


