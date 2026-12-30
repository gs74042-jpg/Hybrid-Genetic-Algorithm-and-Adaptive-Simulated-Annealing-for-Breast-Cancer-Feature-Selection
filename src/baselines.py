"""
baselines.py — 三个非进化的对照方法（ALL、MI、RFE）。

运行：
    python baselines.py                      # ALL、MI、RFE × 3 个分类器 × 30 个种子
    python baselines.py --clf svm --seeds 0  # 试跑一次

三个对照方法都没有进化过程，history 返回 None，所以只写 results/runs/，不写 results/convergence/：
    ALL  用全部 30 个特征，不做选择（下限对照）
    MI   互信息筛选：mutual_info_classif 给特征排序，保留排在前 k 个的特征
    RFE  递归特征消除：每一步用线性 SVM 的系数去掉最不重要的特征，
         最后按"活到最后"的顺序给 30 个特征排序，保留前 k 个

k 怎么定：MI 和 RFE 都只给出排序，还要决定保留几个特征。
这里用和 EC 方法完全相同的准则——常见 fitness()，在训练集上做 5 折 CV 挑最优的 k
（k = 1..30）。所以三个方法的"选几个特征"是同一条标准，测试集从头到尾没有参与。
"""

import numpy as np
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from common import N_FEATURES, fitness, run_experiment


def best_prefix(order, clf_name, X_tr, y_tr, seed):
    """Keep the first k features of `order`; k is chosen by the same 5-fold CV fitness as the EC methods."""
    best_mask, best_fit = None, -np.inf
    for k in range(1, N_FEATURES + 1):
        mask = np.zeros(N_FEATURES, dtype=int)
        mask[order[:k]] = 1
        f = fitness(mask, clf_name, X_tr, y_tr, seed)
        if f > best_fit:
            best_mask, best_fit = mask, f
    return best_mask


def all_search(X_tr, y_tr, clf_name, seed):
    """Baseline 1: no feature selection, all 30 features."""
    return np.ones(N_FEATURES, dtype=int), None


def mi_search(X_tr, y_tr, clf_name, seed):
    """Baseline 2: mutual information filter (higher MI = kept earlier)."""
    mi = mutual_info_classif(X_tr, y_tr, random_state=seed)
    return best_prefix(np.argsort(-mi, kind="stable"), clf_name, X_tr, y_tr, seed), None


def rfe_search(X_tr, y_tr, clf_name, seed):
    """Baseline 3: recursive feature elimination with a linear SVM (ranking 1 = kept longest)."""
    X_scaled = MinMaxScaler().fit_transform(X_tr)
    rfe = RFE(SVC(kernel="linear", random_state=seed), n_features_to_select=1, step=1)
    rfe.fit(X_scaled, y_tr)
    return best_prefix(np.argsort(rfe.ranking_, kind="stable"), clf_name, X_tr, y_tr, seed), None


if __name__ == "__main__":
    for name, search in (("ALL", all_search), ("MI", mi_search), ("RFE", rfe_search)):
        run_experiment(name, search)

