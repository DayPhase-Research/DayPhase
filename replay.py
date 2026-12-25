"""FaaS simulation with native and matched, time-varying pod budgets."""

import argparse
import csv
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from prepare import CONFIG, DATASETS, load_data
from run import BATCH, configure, load_model


def positive_scale(train):
    return np.array([np.quantile(v[v > 0], 0.95) if (v > 0).any() else 1.0 for v in train.T])


def rates(values, scale):
    r = np.floor(np.maximum(values, 0.0) / scale * 20.0)
    if not np.isfinite(r).all() or (r > 100000).any():
        raise ValueError("Invalid or out-of-range request rate")
    return r.astype(np.int32)


@torch.inference_mode()
def forecasts(net, series, start, mu, sd, q):
    out = []
    for j in range(start, len(series), BATCH):
        group = range(j, min(j + BATCH, len(series)))
        x = torch.stack([series[t - 720 : t] for t in group])
        pred = net(x)[:, 0].double().cpu().numpy()
        out.append(rates(pred * sd + mu, q))
    return np.concatenate(out)


def simulate(executable, demand, pred, start):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "inputs"
        path.mkdir()
        for filename, a in (("demand", demand), ("refresh", pred)):
            if a.dtype != np.int32 or a.shape[1:] != (226,):
                raise ValueError("Expected int32 [intervals, 226] rates")
            (path / f"{filename}.bin").write_bytes(a.tobytes())
        text = subprocess.check_output(
            [str(Path(executable).resolve()), str(len(pred)), str(start)],
            cwd=folder,
            text=True,
            timeout=1200,
        )
    rows = list(csv.DictReader(io.StringIO(text)))
    out = {}
    n = len(pred) - 144 + 1
    expected = np.array([600 * demand[j + 1 : j + 145].sum() for j in range(n)])
    if (expected == 0).any():
        raise ValueError("An origin has no requests")
    for policy, label in (("refresh", "native70"), ("refresh_delay", "equal_budget")):
        records = [r for r in rows if r["policy"] == policy]

        def column(key, records=records):
            return np.array([int(r[key]) for r in records], dtype=np.int64)

        if not np.array_equal(column("origin"), np.arange(start, start + n)):
            raise ValueError("Unexpected replay origins")
        if not np.array_equal(column("requests"), expected):
            raise ValueError("Request count does not match demand")
        if not np.array_equal(
            column("excess_seconds"), column("served_wait") + 9 * column("timeouts")
        ):
            raise ValueError("Inconsistent waiting time")
        delay = 1000 * column("excess_seconds") / expected
        out[label] = {
            "origins": n,
            "delay_ms": float(delay.mean()),
            "response_ms": float((1000 + delay).mean()),
            "timeout_pct": float((100 * column("timeouts") / expected).mean()),
            "avg_pods": float((column("pod_seconds") / (600 * 144)).mean()),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("dayphase", "persistence", "observed_next"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--exe", type=Path, default=Path("refresh"))
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=CONFIG["seeds"][0], choices=CONFIG["seeds"])
    args = parser.parse_args()
    if args.split == "test" and args.model != "dayphase":
        parser.error("The two queue controls are development diagnostics")
    spec = DATASETS["faas"]
    tr = spec["train_end"]
    start = tr if args.split == "dev" else spec["dev_end"]
    x, mu, sd = load_data(args.data, "faas", args.split)
    q = positive_scale(x[:tr])
    demand = rates(x[start - 1 :], q)
    if args.model == "dayphase":
        configure(args.seed)
        path = args.weights / f"faas_dayphase_{args.seed}.pt"
        net = load_model(path, 144, "dayphase", args.device)
        series = torch.tensor((x - mu) / sd, dtype=torch.float32, device=args.device)
        pred = forecasts(net, series, start, mu, sd, q)
    else:
        pred = demand[:-1] if args.model == "persistence" else demand[1:]
    stats = simulate(args.exe, demand, pred, start)
    print(json.dumps({"model": args.model, "split": args.split, "stats": stats}))


if __name__ == "__main__":
    main()
