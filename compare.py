"""Summarize complete, seed-paired DayPhase and Fremer TEST evaluations."""

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

from prepare import CONFIG, DATASETS

METRICS = ("mse", "mae", "smape")
FAMILIES = {"bytedance": ("iaas", "faas", "paas", "rds"), "materna": ("mt1", "mt2", "mt3")}


def sign_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def holm(values):
    result = np.zeros(len(values))
    largest = 0.0
    for i, k in enumerate(np.argsort(values)):
        largest = max(largest, min(1.0, (len(values) - i) * values[k]))
        result[k] = largest
    return result


def panel(records):
    seeds = CONFIG["seeds"]
    table = {}
    for r in records:
        key = r["dataset"], r["model"].lower(), int(r["seed"])
        ds, model, seed = key
        if ds not in DATASETS or model not in ("dayphase", "fremer") or seed not in seeds:
            raise ValueError(f"Unexpected record {key}")
        if key in table:
            raise ValueError(f"Duplicate record {key}")
        if (
            r["split"] != "test"
            or r.get("probe")
            or int(r["windows"]) != DATASETS[ds]["test_windows"]
        ):
            raise ValueError(f"Expected a complete TEST evaluation for {key}")
        scores = np.array([float(r[k]) for k in METRICS])
        if not np.isfinite(scores).all() or np.any(scores < 0) or scores[2] > 200:
            raise ValueError(f"Invalid metrics for {key}")
        table[key] = scores
    if len(table) != 2 * len(DATASETS) * len(seeds):
        raise ValueError("Both models need a complete panel of 32 seeds on all seven traces")
    return table


def compare(records):
    table = panel(records)
    out = []
    for group, datasets in FAMILIES.items():
        family = []
        for ds in datasets:
            a, b = [
                np.stack([table[ds, model, s] for s in CONFIG["seeds"]])
                for model in ("dayphase", "fremer")
            ]
            for i, metric in enumerate(METRICS):
                x, y = a[:, i], b[:, i]
                if y.mean() == 0:
                    raise ValueError(f"Undefined relative difference for {ds} {metric}")
                wins, losses = int((x < y).sum()), int((x > y).sum())
                family.append(
                    {
                        "group": group,
                        "dataset": ds,
                        "metric": metric,
                        "dayphase_mean": x.mean(),
                        "dayphase_sd": x.std(ddof=1),
                        "fremer_mean": y.mean(),
                        "fremer_sd": y.std(ddof=1),
                        "gain_pct": 100 * (1 - x.mean() / y.mean()),
                        "wins": wins,
                        "losses": losses,
                        "p": sign_p(wins, losses),
                    }
                )
        for row, p in zip(family, holm([r["p"] for r in family])):
            row.update(holm=p, sensitivity_15=min(1.0, 15 * p))
        out.extend(family)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="One JSON record per line")
    args = parser.parse_args()
    rows = compare(
        json.loads(line) for path in args.files for line in path.read_text().splitlines()
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
