"""DayPhase training, development diagnostics and frozen evaluation."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from dayphase import PROBES, DayPhase
from prepare import CONFIG, DATASETS, load_data

BATCH = 32
EPOCHS = 20
VARIANTS = ("dayphase", "pointwise", "static")
CONTROLS = ("yesterday", "mean5", "median5")


def configure(seed):
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def windows(series, h, start, end):
    """Every target lies in [start, end). History may cross the left boundary."""
    if not (5 * h <= start <= end - h and end <= len(series) and h > 0):
        raise ValueError("Invalid forecast interval")
    return series[start - 5 * h : end].unfold(0, 6 * h, 1).transpose(1, 2)


def reuse(x, rule):
    days = x.double().reshape(len(x), 5, x.size(1) // 5, x.size(2))
    if rule == "yesterday":
        return days[:, -1]
    if rule == "mean5":
        return days.mean(1)
    if rule == "median5":
        return days.median(1).values
    raise ValueError(rule)


def metric_sums(pred, target, mu, sd):
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("Prediction and target must have equal [B, H, C] shape")
    e = pred.double() - target.double()
    pr, yr = pred.double() * sd + mu, target.double() * sd + mu
    den = pr.abs() + yr.abs()
    sm = torch.where(den == 0, torch.zeros_like(den), 200 * (pr - yr).abs() / den.clamp_min(1e-300))
    return torch.stack([e.square().sum(), e.abs().sum(), sm.sum()])


@torch.inference_mode()
def evaluate(net, samples, h, mu, sd, *, probe=None):
    if isinstance(net, str) and probe is not None:
        raise ValueError("Controls do not accept probes")
    if not isinstance(net, str):
        net.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=samples.device)
    for block in samples.split(BATCH):
        x, y = block[:, : 5 * h].contiguous(), block[:, 5 * h :]
        pred = reuse(x, net) if isinstance(net, str) else net(x, probe=probe)
        totals += metric_sums(pred, y, mu, sd)
    values = (totals / (len(samples) * h * samples.size(2))).tolist()
    if not all(map(math.isfinite, values)):
        raise FloatingPointError("Nonfinite evaluation metric")
    return {"windows": len(samples), "mse": values[0], "mae": values[1], "smape": values[2]}


def learning_rate(epoch):
    return 1e-3 * 0.9 ** max(0, epoch - 4)


def fit(net, train, dev, mu, sd, seed):
    """Select on development MSE. The first epoch wins exact ties."""
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=learning_rate(1))
    best, best_epoch, state = math.inf, 0, None
    for epoch in range(1, EPOCHS + 1):
        for group in opt.param_groups:
            group["lr"] = learning_rate(epoch)
        net.train()
        order = torch.randperm(len(train), generator=rng)
        for idx in order.split(BATCH):
            batch = train.index_select(0, idx.to(train.device))
            x, y = batch[:, : 5 * net.h].contiguous(), batch[:, 5 * net.h :]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            for name, param in net.named_parameters():
                if param.grad is None or not torch.isfinite(param.grad).all():
                    raise FloatingPointError(f"Invalid gradient in {name}")
            opt.step()
        score = evaluate(net, dev, net.h, mu, sd)
        print(json.dumps({"epoch": epoch, "dev": score}), flush=True)
        if score["mse"] < best:
            best, best_epoch = score["mse"], epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state, strict=True)
    return state, best_epoch


def load_model(path, h, variant, device):
    net = DayPhase(h, variant).to(device)
    params = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(params, strict=True)
    return net.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate", "controls"))
    parser.add_argument("dataset", choices=list(DATASETS))
    parser.add_argument("--variant", choices=VARIANTS, default="dayphase")
    parser.add_argument("--seed", choices=CONFIG["seeds"], type=int, default=CONFIG["seeds"][0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--probe", choices=PROBES)
    args = parser.parse_args()
    if args.split == "test" and (args.action != "evaluate" or args.probe):
        parser.error("TEST requires an explicit frozen evaluation without probes")
    if args.probe and (args.action != "evaluate" or args.variant != "dayphase"):
        parser.error("Probes require the full DayPhase model and frozen evaluation")
    if args.action == "controls" and args.variant != "dayphase":
        parser.error("Controls use no trained variant")
    name = args.dataset
    spec = DATASETS[name]
    h, tr, tv = spec["H"], spec["train_end"], spec["dev_end"]
    configure(args.seed)
    raw, mu, sd = load_data(args.data, name, args.split)
    series = torch.tensor((raw - mu) / sd, dtype=torch.float32, device=args.device)
    mu, sd = [torch.tensor(a, dtype=torch.float64, device=args.device) for a in (mu, sd)]
    start = tv if args.split == "test" else tr
    samples = windows(series, h, start, len(series))
    if len(samples) != spec[args.split + "_windows"]:
        raise ValueError("Unexpected number of forecast origins")
    path = args.weights / f"{name}_{args.variant}_{args.seed}.pt"
    if args.action == "controls":
        print(json.dumps({k: evaluate(k, samples, h, mu, sd) for k in CONTROLS}))
        return
    if args.action == "fit":
        if path.exists():
            raise FileExistsError(f"{path} exists. Choose a new weights directory.")
        net = DayPhase(h, args.variant).to(args.device)
        state, epoch = fit(net, windows(series, h, 5 * h, tr), samples, mu, sd, args.seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            torch.save(state, out)
        print(json.dumps({"selected_epoch": epoch, "weights": str(path)}))
        return
    net = load_model(path, h, args.variant, args.device)
    result = evaluate(net, samples, h, mu, sd, probe=args.probe)
    print(
        json.dumps(
            dict(
                dataset=name,
                seed=args.seed,
                model=args.variant,
                split=args.split,
                probe=args.probe,
                **result,
            )
        )
    )


if __name__ == "__main__":
    main()
