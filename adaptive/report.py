"""Plan B acceptance summary and exploratory statistical checks.

Read-only with respect to experiment results; outputs go to adaptive/final/.
Run audit_results.py first.
"""
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "final")
os.makedirs(OUT, exist_ok=True)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, cols):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def wilcoxon_zsplit(d):
    """Two-sided Wilcoxon signed-rank, asymptotic, average split ranks, no continuity correction."""
    d = np.asarray([float(x) for x in d if float(x) != 0.0])
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0
    order = np.argsort(np.abs(d), kind="mergesort")
    absd = np.abs(d[order])
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and absd[j] == absd[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2.0
        i = j
    w_plus = float(ranks[d[order] > 0].sum())
    var = n * (n + 1) * (2 * n + 1) / 24.0
    _, counts = np.unique(absd, return_counts=True)
    var -= float(np.sum(counts ** 3 - counts)) / 48.0
    z = (w_plus - n * (n + 1) / 4.0) / math.sqrt(var) if var > 0 else 0.0
    p = 2.0 * stats.norm.sf(abs(z))
    return z, min(p, 1.0), n


def holm(items):
    """items: list of dicts with 'p'; attach holm_p and holm_sig in place."""
    order = sorted(range(len(items)), key=lambda i: items[i]["p"])
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * items[idx]["p"]
        running = max(running, adj)
        items[idx]["holm_p"] = min(running, 1.0)
    for it in items:
        it["holm_sig"] = "Yes" if it["holm_p"] < 0.05 else "No"
    return items


def main():
    summary = read_csv(os.path.join(HERE, "audit", "summary.csv"))
    paired = read_csv(os.path.join(HERE, "audit", "paired.csv"))
    missing = read_csv(os.path.join(HERE, "audit", "missing.csv"))

    # ---- Acceptance checks ----
    checks = []
    checks.append(("audit/missing.csv only header", len(missing) == 0))
    conv = glob.glob(os.path.join(ROOT, "results_opt", "convergence", "*__svm_s*.csv"))
    ext_conv = [p for p in conv if 10 <= int(os.path.basename(p).split("_s")[-1][:-4]) <= 29]
    ok_conv = 0
    for p in ext_conv:
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 101:
            first, last = float(rows[0]["best_fitness"]), float(rows[-1]["best_fitness"])
            if last >= first - 1e-9:
                ok_conv += 1
    checks.append((f"extension convergence files 0-100 generations and non-decreasing best ({ok_conv}/60)", ok_conv == 60))
    for m in ("GA_a098", "GA-SA-Ad_a098", "GA-SA-Ad_a099"):
        seeds = set()
        for p in glob.glob(os.path.join(ROOT, "results_opt", "runs", f"{m}__svm_s*.csv")):
            with open(p, encoding="utf-8") as f:
                if sum(1 for _ in f) > 1:
                    seeds.add(int(os.path.basename(p).split("_s")[-1][:-4]))
        checks.append((f"{m}: 30 unique SVM seeds", len(seeds) == 30 and min(seeds) == 0 and max(seeds) == 29))

    # ---- Key summary rows ----
    def find(block, cand, ctrl):
        for r in summary:
            if r["block"] == block and r["candidate"] == cand and r["control"] == ctrl:
                return r
        return None

    ext_main = find("extension", "GA-SA-Ad_a098", "GA_a098")
    ext_sa = find("extension", "GA-SA-Ad_a099", "GA-SA")
    ext_ab = find("extension", "GA-SA-Ad_a099", "GA")
    pilot_main = find("pilot", "GA-SA-Ad_a098", "GA_a098")
    pooled_main = find("pooled", "GA-SA-Ad_a098", "GA_a098")

    # ---- Exploratory Wilcoxon family (6 items), Holm corrected ----
    def pair_diffs(block, cand, ctrl, col):
        return [float(r[col]) for r in paired
                if r["block"] == block and r["candidate"] == cand and r["control"] == ctrl]

    tests = []
    for label, block, cand, ctrl in [
        ("Primary: adaptive vs GA (alpha=0.98)", "extension", "GA-SA-Ad_a098", "GA_a098"),
        ("Secondary: adaptive vs fixed SA (alpha=0.99)", "extension", "GA-SA-Ad_a099", "GA-SA"),
    ]:
        for col, metric in [("delta_accuracy_pp", "accuracy_pp"),
                            ("delta_features", "features"),
                            ("delta_recall_pp", "recall_pp")]:
            d = pair_diffs(block, cand, ctrl, col)
            z, p, n = wilcoxon_zsplit(d)
            tests.append({"family": label, "block": block, "candidate": cand, "control": ctrl,
                          "metric": metric, "n_nonzero": n, "mean_delta": round(float(np.mean(d)), 4),
                          "z": round(z, 4), "p": p})
    holm(tests)
    # Third comparison (adaptive vs GA at 0.99): descriptive only, outside correction family
    desc = []
    for col, metric in [("delta_accuracy_pp", "accuracy_pp"),
                        ("delta_features", "features"),
                        ("delta_recall_pp", "recall_pp")]:
        d = pair_diffs("extension", "GA-SA-Ad_a099", "GA", col)
        z, p, n = wilcoxon_zsplit(d)
        desc.append({"comparison": "GA-SA-Ad_a099 vs GA_a099", "metric": metric,
                     "n_nonzero": n, "mean_delta": round(float(np.mean(d)), 4),
                     "z": round(z, 4), "p": round(p, 6)})

    write_csv("holm_tests.csv", tests,
              ["family", "block", "candidate", "control", "metric", "n_nonzero", "mean_delta",
               "z", "p", "holm_p", "holm_sig"])
    write_csv("descriptive_tests.csv", desc,
              ["comparison", "metric", "n_nonzero", "mean_delta", "z", "p"])

    # ---- Full 30-seed SVM baseline vs adaptive comparison ----
    keep = {"ALL", "MI", "RFE", "DE", "GA", "GA-SA", "GA_a098",
            "GA-SA-Ad_a098", "GA-SA-Ad_a099"}
    all_runs = defaultdict(dict)
    for folder, priority in [("results", 0), ("results_opt", 1)]:
        for p in glob.glob(os.path.join(ROOT, folder, "runs", "*.csv")):
            b = os.path.basename(p)
            method = b.split("__")[0].removesuffix(".csv")
            if method not in keep:
                continue
            with open(p, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["classifier"] == "svm":
                        seed = int(r["seed"])
                        if priority == 1 or seed not in all_runs[method]:
                            all_runs[method][seed] = r

    comp = []
    for m in ["ALL", "MI", "RFE", "DE", "GA", "GA-SA", "GA_a098",
              "GA-SA-Ad_a098", "GA-SA-Ad_a099"]:
        if m not in all_runs:
            continue
        rows = all_runs[m]
        acc = [float(r["accuracy"]) * 100 for r in rows.values()]
        k = [float(r["n_features"]) for r in rows.values()]
        rec = [float(r["recall"]) * 100 for r in rows.values()]
        comp.append({"method": m, "n": len(rows),
                     "accuracy_pct": round(float(np.mean(acc)), 4),
                     "accuracy_sd": round(float(np.std(acc, ddof=1)), 4),
                     "mean_features": round(float(np.mean(k)), 4),
                     "malignant_recall_pct": round(float(np.mean(rec)), 4)})
    write_csv("svm_30seed_comparison.csv", comp,
              ["method", "n", "accuracy_pct", "accuracy_sd", "mean_features", "malignant_recall_pct"])

    # ---- Markdown deliverable ----
    lines = ["# CCS5608 Plan B — Final Acceptance Report", ""]
    lines.append("## 1. Acceptance checklist")
    for name, ok in checks:
        lines.append(f"- [{'x' if ok else ' '}] {name}")
    lines.append("")
    lines.append("## 2. Extension (SVM seeds 10–29, n = 20) — primary comparison")
    if ext_main:
        lines.append("| candidate | control | n | acc % | ctrl acc % | Δ acc (pp) | k | ctrl k | Δk | recall % | ctrl recall % | Δ recall (pp) | win/tie/loss |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        lines.append(f"| {ext_main['candidate']} | {ext_main['control']} | {ext_main['n']} | {ext_main['accuracy_pct']} | "
                     f"{ext_main['control_acc_pct']} | {ext_main['delta_pp']} | {ext_main['features']} | "
                     f"{ext_main['control_k']} | {ext_main['delta_k']} | {ext_main['recall_pct']} | "
                     f"{ext_main['control_recall_pct']} | {ext_main['delta_recall_pp']} | "
                     f"{ext_main['win']}/{ext_main['tie']}/{ext_main['loss']} |")
        saving = 1 - float(ext_sa["mean_calls"]) / float(ext_sa["control_calls"])
        lines.append("")
        lines.append("## 3. Extension — secondary comparison (alpha = 0.99 scheduling)")
        lines.append(f"- `{ext_sa['candidate']}` vs `{ext_sa['control']}`: Δ acc = {ext_sa['delta_pp']} pp, "
                     f"Δk = {ext_sa['delta_k']}, Δ recall = {ext_sa['delta_recall_pp']} pp, "
                     f"win/tie/loss = {ext_sa['win']}/{ext_sa['tie']}/{ext_sa['loss']}")
        lines.append(f"- Local proposals: {5 * float(ext_sa['mean_calls']):.1f} vs "
                     f"{5 * float(ext_sa['control_calls']):.0f} → reduction "
                     f"{saving * 100:.2f}% (1 − mean_calls/control_calls = {saving:.4f})")
        lines.append(f"- Ablation `{ext_ab['candidate']}` vs `{ext_ab['control']}`: Δ acc = "
                     f"{ext_ab['delta_pp']} pp, win/tie/loss = {ext_ab['win']}/{ext_ab['tie']}/{ext_ab['loss']}")
    lines.append("")
    lines.append("## 4. Exploratory Wilcoxon family (Holm corrected, two-sided, zsplit, no continuity correction)")
    lines.append("| family | metric | n_nonzero | mean Δ | z | raw p | Holm p | sig |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for t in tests:
        lines.append(f"| {t['family']} | {t['metric']} | {t['n_nonzero']} | {t['mean_delta']} | "
                     f"{t['z']} | {t['p']:.6f} | {t['holm_p']:.6f} | {t['holm_sig']} |")
    lines.append("")
    lines.append("Descriptive only (outside the 6-test family):")
    for d in desc:
        lines.append(f"- {d['comparison']} · {d['metric']}: mean Δ = {d['mean_delta']}, z = {d['z']}, p = {d['p']:.6f}")
    lines.append("")
    lines.append("## 5. Pilot / pooled reference (do not mix with extension)")
    for label, r in [("pilot (0–9)", pilot_main), ("pooled (0–29, descriptive)", pooled_main)]:
        if r:
            lines.append(f"- {label}: Δ acc = {r['delta_pp']} pp, Δk = {r['delta_k']}, "
                         f"Δ recall = {r['delta_recall_pp']} pp, win/tie/loss = {r['win']}/{r['tie']}/{r['loss']}")
    lines.append("")
    lines.append("## 6. SVM full 30-seed method comparison")
    lines.append("| Method | n | Accuracy % | SD | Mean features | Malignant recall % |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in comp:
        lines.append(f"| {c['method']} | {c['n']} | {c['accuracy_pct']:.2f} | {c['accuracy_sd']:.2f} | "
                     f"{c['mean_features']:.2f} | {c['malignant_recall_pct']:.2f} |")
    lines.append("")
    lines.append("Note: GA_a098 / GA-SA-Ad_a098 / GA-SA-Ad_a099 rows pool pilot (0–9) + extension (10–29), "
                 "but the alpha=0.98 selection was based on the pilot; interpret them as within-dataset sensitivity, "
                 "not independent validation.")
    report = os.path.join(OUT, "plan_b_final_report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # ---- Scatter plot: per-seed accuracy & feature deltas (extension) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d_acc = pair_diffs("extension", "GA-SA-Ad_a098", "GA_a098", "delta_accuracy_pp")
        d_k = pair_diffs("extension", "GA-SA-Ad_a098", "GA_a098", "delta_features")
        seeds = [int(r["seed"]) for r in paired
                 if r["block"] == "extension" and r["candidate"] == "GA-SA-Ad_a098"
                 and r["control"] == "GA_a098"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, vals, ylab, title in zip(
            axes, [d_acc, d_k],
            ["Accuracy difference (pp)", "Feature-count difference"],
            ["SVM extension: adaptive GA-SA minus GA (alpha=0.98)",
             "SVM extension: subset-size change (alpha=0.98)"]):
            ax.axhline(0, color="0.35", linewidth=1, linestyle="--")
            colors = ["#c0392b" if v > 0 else ("#2471a3" if v < 0 else "#7f8c8d") for v in vals]
            ax.scatter(seeds, vals, c=colors, s=45, edgecolors="white", linewidths=0.6, zorder=3)
            ax.set_xlabel("Seed")
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(10, 30, 2))
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "extension_paired_scatter.png"), dpi=180)
        plt.close(fig)
    except Exception as e:
        print("plot skipped:", e)

    print(report)
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    print("\n=== EXTENSION PRIMARY ===")
    if ext_main:
        print({k: ext_main[k] for k in ["delta_pp", "delta_k", "delta_recall_pp", "win", "tie", "loss"]})
    print("=== HOLM ===")
    for t in tests:
        print(t["metric"], t["family"][:12], "meanΔ=", t["mean_delta"], "z=", t["z"],
              "p=", round(t["p"], 6), "holm=", round(t["holm_p"], 6), t["holm_sig"])


if __name__ == "__main__":
    main()
