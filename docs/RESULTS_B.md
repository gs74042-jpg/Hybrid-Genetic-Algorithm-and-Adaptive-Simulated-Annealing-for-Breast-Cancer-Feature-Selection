# Experiment B. Differential evolution and conventional baselines

**Lead: Chen Yixun** · 15 December 2026

The four methods below contributed 360 runs to the 540-run benchmark. Each used the same 30 seeds across SVM, five-neighbour KNN and random forest as [Experiment A](RESULTS_A.md).

## Methods

- **ALL** uses all 30 features and provides the reference for predictive performance.
- **MI** ranks individual features by mutual information with the training labels.
- **RFE** repeatedly removes the least important feature from a linear SVM after min-max scaling. All three classifiers share this ranking.
- **DE** uses NumPy to implement DE/rand/1/bin with 30 candidates, 100 generations, differential weight 0.5 and crossover probability 0.9. A sigmoid converts each continuous coordinate into a selection probability. Each trial inherits at least one mutant coordinate and replaces its parent only on strict improvement.

MI and RFE select the prefix length from 1 to 30 by five-fold training fitness. Ranking precedes the inner folds, which can bias the internal estimates. The held-out test cases never enter ranking or selection. RF uses 20 trees during search and 100 at test time.

## Test results

Each row summarizes 30 runs. Scores are proportions. Recall refers to malignant cases.

| Method | Classifier | Accuracy ± SD | Recall | Specificity | F1 | AUC | Features | Median seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | KNN | 0.9649 ± 0.0134 | 0.9313 | 0.9850 | 0.9520 | 0.9852 | 30.0000 | 0.0000 |
| ALL | RF | 0.9573 ± 0.0174 | 0.9349 | 0.9707 | 0.9424 | 0.9891 | 30.0000 | 0.0000 |
| ALL | SVM | 0.9743 ± 0.0123 | 0.9505 | 0.9885 | 0.9650 | 0.9948 | 30.0000 | 0.0000 |
| DE | KNN | 0.9589 ± 0.0145 | 0.9240 | 0.9798 | 0.9436 | 0.9830 | 17.3667 | 141.7655 |
| DE | RF | 0.9565 ± 0.0159 | 0.9313 | 0.9717 | 0.9413 | 0.9897 | 15.3333 | 711.8005 |
| DE | SVM | 0.9674 ± 0.0114 | 0.9385 | 0.9847 | 0.9555 | 0.9938 | 16.2333 | 103.9975 |
| MI | KNN | 0.9618 ± 0.0157 | 0.9318 | 0.9798 | 0.9479 | 0.9854 | 22.0333 | 1.3205 |
| MI | RF | 0.9571 ± 0.0168 | 0.9323 | 0.9720 | 0.9420 | 0.9886 | 21.4667 | 7.2785 |
| MI | SVM | 0.9692 ± 0.0180 | 0.9432 | 0.9847 | 0.9581 | 0.9943 | 22.7333 | 1.2070 |
| RFE | KNN | 0.9618 ± 0.0113 | 0.9307 | 0.9804 | 0.9480 | 0.9833 | 10.5000 | 1.3070 |
| RFE | RF | 0.9589 ± 0.0167 | 0.9328 | 0.9745 | 0.9443 | 0.9887 | 13.5667 | 7.5070 |
| RFE | SVM | 0.9682 ± 0.0114 | 0.9448 | 0.9822 | 0.9569 | 0.9935 | 11.4667 | 1.0695 |


## Interpretation

ALL achieved the highest mean SVM and KNN accuracy. RFE used about 11 features for both classifiers. DE retained larger subsets than GA and fixed GA-SA. Its initial coordinates in [0, 1] favour inclusion, so reaching 99% of its own final fitness early says little about comparative efficiency. Concurrent jobs affected timing. A controlled runtime comparison would require matched workloads.

See [DE](../src/de.py), [baseline implementations](../src/baselines.py), [feature frequencies](../analysis/feature_freq.csv), [benchmark tests](../analysis/wilcoxon.csv) and [adaptive results](RESULTS_C.md).
