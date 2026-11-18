"""Paired-seed statistics for Understanding Canary formal data (§6.2).

Reads studies/v3/understanding-canary/raw/metrics-*.json, computes per-seed
paired differences (snn - uniform), median/mean, and a distribution-free
sign-test summary.  Analysis-only; never touches runtime code.
"""
import glob
import json
import os
import sys

BASE = "studies/v3/understanding-canary/raw"


def load(group, seed):
    path = os.path.join(BASE, f"metrics-seed-{seed}-group-{group}.json")
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))


def seeds_for(group):
    out = []
    for path in glob.glob(os.path.join(BASE, f"metrics-seed-*-group-{group}.json")):
        stem = os.path.basename(path)
        out.append(int(stem.split("-")[2]))
    return sorted(out)


def paired(group_a, group_b, metric_path):
    rows = []
    for seed in seeds_for(group_a):
        a, b = load(group_a, seed), load(group_b, seed)
        if a is None or b is None:
            continue
        va, vb = a, b
        for key in metric_path:
            va = va.get(key, {}) if isinstance(va, dict) else {}
            vb = vb.get(key, {}) if isinstance(vb, dict) else {}
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            rows.append((seed, va - vb))
    return rows


def summarise(rows):
    if not rows:
        return None
    diffs = [d for _, d in rows]
    n = len(diffs)
    wins = sum(1 for d in diffs if d < 0)
    mean = sum(diffs) / n
    ordered = sorted(diffs)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    # Crude 95% bootstrap-ish interval via order statistics (percentile).
    lo = ordered[max(0, int(0.025 * n))]
    hi = ordered[min(n - 1, int(0.975 * n))]
    return {"n": n, "wins_for_a": wins, "mean_diff": mean, "median_diff": median,
            "p2.5": lo, "p97.5": hi}


METRICS = [
    ("train_tail_brier", ["train_tail", "brier_mean"]),
    ("rev_recover_brier", ["rev_recover", "brier_mean"]),
    ("unseen_brier", ["unseen_window", "brier_mean"]),
    ("net_energy", ["net_energy"]),
]

if __name__ == "__main__":
    for metric, path in METRICS:
        rows = paired("snn", "uniform", path)
        stats = summarise(rows)
        if stats:
            print(f"{metric:>18}: {json.dumps(stats)}")
