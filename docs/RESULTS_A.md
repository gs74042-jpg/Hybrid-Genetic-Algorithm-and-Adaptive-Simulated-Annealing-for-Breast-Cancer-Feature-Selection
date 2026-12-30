# Experiment A. Does simulated annealing improve a genetic algorithm?

**Lead: Li Meng** · 11 December 2026

Across 180 runs, adding simulated annealing (SA) to the genetic algorithm (GA) changed mean accuracy by less than a quarter of a percentage point for each classifier. Random forest had the highest mean accuracy among the six RF methods with fixed GA-SA (96.16%). The paired comparisons did not establish a reliable improvement over GA.

## Design

Both methods used the same 30 stratified splits per classifier (398 training and 171 test samples). Five-fold training accuracy contributed 99% of fitness and the fraction of excluded features contributed 1%. The GA used 30 individuals, 100 generations, tournaments of three, uniform crossover with probability 0.8, per-bit mutation probability 1/30 and one elite.

After each generation, [fixed GA-SA](../src/ga_sa.py) tried five one-bit changes from the elite and replaced the worst individual only if the best visited mask improved on the elite. Temperature started at 1 and fell by 5% after each chain. Expressing losses in percentage points gives a 60.65% acceptance probability for a 0.5-point loss at temperature 1. RF used 20 trees during search instead of the proposed 50 to reduce cost, then 100 for testing.

## Test results

Each row summarizes 30 splits. Scores are proportions, SD is the sample standard deviation and recall measures sensitivity to malignant cases.

| Method | Classifier | Accuracy ± SD | Recall | Specificity | F1 | AUC | Features | Median seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GA | KNN | 0.9612 ± 0.0141 | 0.9260 | 0.9822 | 0.9469 | 0.9805 | 12.5333 | 50.2975 |
| GA | RF | 0.9606 ± 0.0138 | 0.9349 | 0.9760 | 0.9466 | 0.9914 | 11.4333 | 481.3385 |
| GA | SVM | 0.9643 ± 0.0110 | 0.9318 | 0.9838 | 0.9512 | 0.9923 | 9.3333 | 51.3665 |
| GA-SA | KNN | 0.9589 ± 0.0136 | 0.9203 | 0.9819 | 0.9435 | 0.9800 | 12.3333 | 50.6675 |
| GA-SA | RF | 0.9616 ± 0.0108 | 0.9313 | 0.9798 | 0.9477 | 0.9907 | 11.4667 | 379.6370 |
| GA-SA | SVM | 0.9628 ± 0.0122 | 0.9323 | 0.9810 | 0.9491 | 0.9924 | 9.6667 | 51.7175 |


Two runs included computer sleep (GA/KNN run 8 and GA-SA/KNN run 5). We report median time to limit their influence.

| Paired Wilcoxon test | Accuracy p | Feature count p |
|---|---:|---:|
| SVM | 0.60 | 0.56 |
| KNN | 0.26 | 0.72 |
| RF | 0.73 | 0.89 |

The 500 local proposals per run motivated [Experiment C](RESULTS_C.md). See the [run records](../results/runs/), [fitness histories](../results/convergence/) and [full benchmark](../analysis/summary.csv).
