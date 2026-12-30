"""
run_opt_parallel.py — parallel driver for ga_sa_opt.py.

One worker handles one (classifier, seed) and runs all configured methods in the
same process so common._cache is shared across configurations.
Run from src/:
    python run_opt_parallel.py --clf svm knn --seeds 0-9 --group all --workers 8
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import ga_sa_opt as opt
from common import evaluate, split


def run_one(task):
    clf, seed, configs = task
    os.makedirs(opt.RUNS_DIR, exist_ok=True)
    os.makedirs(opt.CONV_DIR, exist_ok=True)
    X_tr, X_te, y_tr, y_te = split(seed)
    results = []

    for method, kind, alpha, sa_kw in configs:
        run_path = os.path.join(opt.RUNS_DIR, f"{method}__{clf}_s{seed}.csv")
        conv_path = os.path.join(opt.CONV_DIR, f"{method}__{clf}_s{seed}.csv")
        if os.path.exists(run_path):
            with open(run_path, encoding="utf-8") as f:
                if sum(1 for _ in f) > 1:
                    results.append((method, clf, seed, "cached"))
                    continue

        opt.EVAL.update(fitness=0, cv=0, sa_triggers=0)
        t0 = time.perf_counter()
        if kind == "ga":
            mask, history = opt.ga_search(X_tr, y_tr, clf, seed, alpha)
        else:
            mask, history = opt.ga_sa_search(X_tr, y_tr, clf, seed, alpha, **sa_kw)
        runtime = time.perf_counter() - t0
        mask = np.asarray(mask, dtype=int)
        if mask.sum() == 0:
            mask[:] = 1
        row = evaluate(mask, clf, X_tr, y_tr, X_te, y_te, seed)
        row.update(method=method, classifier=clf, seed=seed,
                   runtime_s=round(runtime, 3),
                   fitness_evals=opt.EVAL["fitness"], cv_evals=opt.EVAL["cv"],
                   sa_triggers=opt.EVAL["sa_triggers"],
                   mask="".join(map(str, mask)))

        with open(run_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=opt.FIELDS)
            w.writeheader()
            w.writerow(row)
        with open(conv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["method", "classifier", "seed", "generation", "best_fitness"])
            for g, val in enumerate(history):
                w.writerow([method, clf, seed, g, round(float(val), 6)])
        results.append((method, clf, seed,
                        f"acc={row['accuracy']:.4f} k={row['n_features']:2d} "
                        f"cv={opt.EVAL['cv']:4d} sa={opt.EVAL['sa_triggers']:2d} "
                        f"{runtime:.1f}s"))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clf", nargs="+", default=["svm", "knn"],
                   choices=["svm", "knn", "rf"])
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--group", default="all", choices=["weights", "sa", "all"])
    p.add_argument("--only", nargs="+", default=None, help="restrict to specific method names")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    configs = opt.build_configs(args.group)
    if args.only:
        configs = [c for c in configs if c[0] in args.only]
    tasks = [(clf, seed, configs) for clf in args.clf for seed in opt.parse_seeds(args.seeds)]
    print(f"tasks={len(tasks)} configs={len(configs)} workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one, t) for t in tasks]
        for fut in as_completed(futures):
            for line in fut.result():
                print(" ".join(map(str, line)), flush=True)
