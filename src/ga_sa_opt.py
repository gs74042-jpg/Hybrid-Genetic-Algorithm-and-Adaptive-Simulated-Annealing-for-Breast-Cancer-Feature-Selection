"""
ga_sa_opt.py — optimised GA-SA experiments (fitness weights, SA parameters, adaptive trigger).

Results go to ../results_opt/ so the original 540 runs in ../results/ stay untouched.
Run from src/:
    python ga_sa_opt.py --clf svm knn --seeds 0-9 --group all
    python ga_sa_opt.py --clf svm --seeds 0 --group all      # quick check
"""

import argparse
import csv
import glob
import math
import os
import random
import re
import time

import numpy as np
from deap import base, creator, tools

import common
from common import (ALPHA, CLASSIFIERS, METRIC_COLUMNS, N_FEATURES, N_GEN,
                    POP_SIZE, evaluate, split)
from ga import (CX_INDPB, CX_PROB, MUT_INDPB, TOURN_SIZE,
                evaluate_invalid, ga_generation)

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT_DIR = os.path.join(ROOT, "results_opt")
RUNS_DIR = os.path.join(OUT_DIR, "runs")
CONV_DIR = os.path.join(OUT_DIR, "convergence")

PATIENCE = 5            # adaptive trigger: N generations without improvement
ALPHAS = {"a099": 0.99, "a098": 0.98, "a095": 0.95, "a090": 0.90}
SA_PARAMS = {
    "orig": dict(sa_steps=5, t0=1.0, cooling=0.95, patience=PATIENCE),
    "candA": dict(sa_steps=10, t0=0.5, cooling=0.98, patience=PATIENCE),
    "candB": dict(sa_steps=20, t0=1.0, cooling=0.99, patience=PATIENCE),
}

# counters for one search call
EVAL = {"fitness": 0, "cv": 0, "sa_triggers": 0}


def counted_fitness(mask, clf_name, X_tr, y_tr, seed, alpha):
    EVAL["fitness"] += 1
    before = len(common._cache)
    val = common.fitness(mask, clf_name, X_tr, y_tr, seed, alpha=alpha)
    if len(common._cache) > before:
        EVAL["cv"] += 1
    return val


def make_toolbox(X_tr, y_tr, clf_name, seed, alpha):
    tb = base.Toolbox()
    tb.register("attr_bit", random.randint, 0, 1)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.attr_bit, n=N_FEATURES)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate",
                lambda ind: (counted_fitness(ind, clf_name, X_tr, y_tr, seed, alpha),))
    tb.register("mate", tools.cxUniform, indpb=CX_INDPB)
    tb.register("mutate", tools.mutFlipBit, indpb=MUT_INDPB)
    tb.register("select", tools.selTournament, tournsize=TOURN_SIZE)
    return tb


def simulated_annealing(start, start_fit, T, sa_steps, clf_name, X_tr, y_tr, seed, alpha):
    current, cur_fit = list(start), start_fit
    best, best_fit = list(start), start_fit
    for _ in range(sa_steps):
        neighbour = list(current)
        i = random.randrange(len(neighbour))
        neighbour[i] = 1 - neighbour[i]
        nb_fit = counted_fitness(neighbour, clf_name, X_tr, y_tr, seed, alpha)
        delta = (nb_fit - cur_fit) * 100
        if delta >= 0 or random.random() < math.exp(delta / T):
            current, cur_fit = neighbour, nb_fit
            if cur_fit > best_fit:
                best, best_fit = list(current), cur_fit
    return best, best_fit


def ga_search(X_tr, y_tr, clf_name, seed, alpha):
    """Plain GA under a custom fitness weight (for paired weight comparison)."""
    random.seed(seed)
    np.random.seed(seed)
    tb = make_toolbox(X_tr, y_tr, clf_name, seed, alpha)
    pop = tb.population(n=POP_SIZE)
    evaluate_invalid(tb, pop)
    history = [tools.selBest(pop, 1)[0].fitness.values[0]]
    for _ in range(N_GEN):
        pop = ga_generation(tb, pop)
        history.append(tools.selBest(pop, 1)[0].fitness.values[0])
    best = tools.selBest(pop, 1)[0]
    return np.array(best, dtype=int), history


def ga_sa_search(X_tr, y_tr, clf_name, seed, alpha,
                 sa_steps=5, t0=1.0, cooling=0.95, patience=PATIENCE):
    """Adaptive GA-SA: run SA only when GA stagnates for `patience` generations."""
    random.seed(seed)
    np.random.seed(seed)
    tb = make_toolbox(X_tr, y_tr, clf_name, seed, alpha)
    pop = tb.population(n=POP_SIZE)
    evaluate_invalid(tb, pop)

    T = t0
    stagnation = 0
    best_so_far = tools.selBest(pop, 1)[0].fitness.values[0]
    history = [best_so_far]

    for _ in range(N_GEN):
        pop = ga_generation(tb, pop)
        elite = tools.selBest(pop, 1)[0]
        elite_fit = elite.fitness.values[0]
        if elite_fit > best_so_far + 1e-12:
            best_so_far = elite_fit
            stagnation = 0
        else:
            stagnation += 1

        if stagnation >= patience:
            EVAL["sa_triggers"] += 1
            sa_best, sa_fit = simulated_annealing(
                elite, elite_fit, T, sa_steps, clf_name, X_tr, y_tr, seed, alpha)
            if sa_fit > elite_fit:
                worst = tools.selWorst(pop, 1)[0]
                worst[:] = sa_best
                worst.fitness.values = (sa_fit,)
                best_so_far = max(best_so_far, sa_fit)
            T *= cooling
            stagnation = 0

        history.append(tools.selBest(pop, 1)[0].fitness.values[0])

    best = tools.selBest(pop, 1)[0]
    return np.array(best, dtype=int), history


def build_configs(group):
    """(method_name, kind, alpha, sa_kwargs)."""
    cfgs = []
    if group in ("weights", "all"):
        for tag, alpha in ALPHAS.items():
            if tag != "a099":                       # GA at 0.99 is the existing baseline
                cfgs.append((f"GA_{tag}", "ga", alpha, {}))
            cfgs.append((f"GA-SA-Ad_{tag}", "adaptive", alpha, SA_PARAMS["orig"]))
    if group in ("sa", "all"):
        for tag in ("candA", "candB"):
            cfgs.append((f"GA-SA-Ad_{tag}", "adaptive", ALPHA, SA_PARAMS[tag]))
    return cfgs


def done_runs():
    done = set()
    for path in glob.glob(os.path.join(RUNS_DIR, "*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            done |= {(r["method"], r["classifier"], int(r["seed"]))
                     for r in csv.DictReader(f)}
    return done


FIELDS = ["method", "classifier", "seed"] + METRIC_COLUMNS + [
    "fitness_evals", "cv_evals", "sa_triggers", "mask"]


def run_configs(configs, classifiers, seeds):
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(CONV_DIR, exist_ok=True)
    done = done_runs()
    for method, kind, alpha, sa_kw in configs:
        run_path = os.path.join(RUNS_DIR, f"{method}.csv")
        conv_path = os.path.join(CONV_DIR, f"{method}.csv")
        for clf_name in classifiers:
            for seed in seeds:
                if (method, clf_name, seed) in done:
                    continue
                X_tr, X_te, y_tr, y_te = split(seed)
                EVAL.update(fitness=0, cv=0, sa_triggers=0)
                t0 = time.perf_counter()
                if kind == "ga":
                    mask, history = ga_search(X_tr, y_tr, clf_name, seed, alpha)
                else:
                    mask, history = ga_sa_search(
                        X_tr, y_tr, clf_name, seed, alpha, **sa_kw)
                runtime = time.perf_counter() - t0
                mask = np.asarray(mask, dtype=int)
                if mask.sum() == 0:
                    mask[:] = 1
                row = evaluate(mask, clf_name, X_tr, y_tr, X_te, y_te, seed)
                row.update(method=method, classifier=clf_name, seed=seed,
                           runtime_s=round(runtime, 3),
                           fitness_evals=EVAL["fitness"], cv_evals=EVAL["cv"],
                           sa_triggers=EVAL["sa_triggers"],
                           mask="".join(map(str, mask)))

                new_file = not os.path.exists(run_path)
                with open(run_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new_file:
                        w.writeheader()
                    w.writerow(row)
                new_file = not os.path.exists(conv_path)
                with open(conv_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new_file:
                        w.writerow(["method", "classifier", "seed", "generation", "best_fitness"])
                    for g, val in enumerate(history):
                        w.writerow([method, clf_name, seed, g, round(float(val), 6)])
                done.add((method, clf_name, seed))
                print(f"[{method}] {clf_name} s{seed:2d}: acc={row['accuracy']:.4f} "
                      f"k={row['n_features']:2d} cv={EVAL['cv']:4d} "
                      f"sa={EVAL['sa_triggers']:2d} {runtime:.1f}s", flush=True)


def parse_seeds(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clf", nargs="+", default=list(CLASSIFIERS), choices=list(CLASSIFIERS))
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--group", default="all", choices=["weights", "sa", "all"])
    args = p.parse_args()
    cfgs = build_configs(args.group)
    print(f"configs={len(cfgs)} clf={args.clf} seeds={args.seeds}", flush=True)
    run_configs(cfgs, args.clf, parse_seeds(args.seeds))
