"""
de.py — Differential Evolution (DE/rand/1/bin) wrapper feature selection.

运行：
    python de.py                         # 3 个分类器 × 30 个种子
    python de.py --clf svm --seeds 0     # 试跑一次
    python de.py --clf rf --seeds 0-9    # 随机森林较慢，和 GA 一样可以开几个终端分段跑

DE 设置（与提案一致）：
    个体     30 个实数，用 sigmoid 二值化成 30 位 0/1 掩码（1 = 选中该特征）
    种群     30，进化 100 代
    初始化   每个基因取 U(0, 1)
    变异     DE/rand/1：v = x_r1 + F (x_r2 − x_r3)，F = 0.5，r1/r2/r3 互不相同且都不等于 i
    交叉     二项交叉：每一位以 CR = 0.9 的概率取变异向量，否则取目标向量；
             另外强制至少一位来自变异向量（否则试验向量可能等于目标向量，等于白算一次）
    选择     一对一贪心：试验向量的适应度严格高于目标向量才替换（DE 的标准选择方式）
    二值化   b_j = 1 当且仅当 U(0, 1) < sigmoid(u_j)，
             也就是 sigmoid(u_j) 是这一位被选中的概率，u_j 越大越可能选这个特征

每代评估 POP_SIZE = 30 个个体、共 30 × (1 + 100) 次适应度计算，
和 GA、GA-SA 完全一样，比较是公平的。

大概耗时（和 GA 同量级，因为适应度计算次数相同）：
    SVM、KNN：约 1 分钟 / 次；随机森林：约 5–8 分钟 / 次
"""

import numpy as np

from common import N_FEATURES, N_GEN, POP_SIZE, fitness, run_experiment

F = 0.5         # mutation factor
CR = 0.9        # crossover rate


def decode(u, rng):
    """Sigmoid binarisation: feature j is selected with probability sigmoid(u_j)."""
    prob = 1.0 / (1.0 + np.exp(-u))
    return (rng.random(N_FEATURES) < prob).astype(int)


def de_search(X_tr, y_tr, clf_name, seed):
    rng = np.random.default_rng(seed)
    pop = rng.random((POP_SIZE, N_FEATURES))               # real-valued vectors
    masks = np.array([decode(u, rng) for u in pop])        # the masks actually evaluated
    fit = np.array([fitness(m, clf_name, X_tr, y_tr, seed) for m in masks])

    history = [fit.max()]                                  # generation 0
    for _ in range(N_GEN):
        for i in range(POP_SIZE):
            r1, r2, r3 = rng.choice([j for j in range(POP_SIZE) if j != i], 3, replace=False)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            cross = rng.random(N_FEATURES) < CR
            cross[rng.integers(N_FEATURES)] = True         # at least one gene from the mutant
            trial = np.where(cross, mutant, pop[i])
            mask = decode(trial, rng)
            trial_fit = fitness(mask, clf_name, X_tr, y_tr, seed)
            if trial_fit > fit[i]:                         # greedy one-to-one selection
                pop[i], masks[i], fit[i] = trial, mask, trial_fit
        history.append(fit.max())

    return masks[int(np.argmax(fit))], history


if __name__ == "__main__":
    run_experiment("DE", de_search)

