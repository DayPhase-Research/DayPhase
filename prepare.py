"""Build local chronological DayPhase inputs from the original public measurements."""

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
DATASETS = CONFIG["datasets"]
START = {"mt1": "2015-11-05", "mt2": "2015-12-04", "mt3": "2016-01-04"}


def decimal_values(values):
    """Match the original CSV parser's accumulation of up to 17 significant places."""
    s = np.array(values, dtype="S")
    chars = s.view(np.uint8).reshape(len(s), -1)
    acc = np.zeros(len(s), np.float64)
    count = np.zeros(len(s), int)
    exponent = np.zeros(len(s), int)
    point = np.zeros(len(s), bool)
    for i, char in enumerate(chars.T):
        digit = (char >= 48) & (char <= 57)
        take = digit & (count < 17)
        allowed = digit | ((char == 46) & ~point) | ((char == 45) & (i == 0)) | (char == 0)
        if not allowed.all() or (digit & ~take & ~point).any():
            raise ValueError("Unexpected numeric format in the workload column")
        acc = np.where(take, acc * 10.0 + (char.astype(float) - 48.0), acc)
        exponent += take & point
        point |= char == 46
        count += take
    if (count == 0).any():
        raise ValueError("A workload value has no digits")
    return np.where(chars[:, 0] == 45, -acc, acc) / np.power(10.0, exponent)


def bytedance(path, spec):
    frame = pd.read_csv(path, usecols=["cols", "date", "data"], dtype={"data": str})
    shape = spec["channels"], spec["length"]
    if len(frame) != np.prod(shape) or frame["cols"].nunique() != shape[0]:
        raise ValueError(f"{path} has unexpected dimensions")
    ids = frame["cols"].to_numpy().reshape(shape)
    times = frame["date"].to_numpy().reshape(shape)
    if not (ids == ids[:, :1]).all() or not (times == times[:1]).all():
        raise ValueError("Channel blocks or time grids do not align")
    if not (np.diff(pd.to_datetime(times[0])) == np.timedelta64(10, "m")).all():
        raise ValueError("Expected consecutive ten-minute observations")
    return decimal_values(frame["data"].to_numpy()).reshape(shape).T.copy()


def materna(path, name, spec):
    index = pd.date_range(START[name], periods=spec["length"], freq="5min")
    grid = index.strftime("%d.%m.%Y %H:%M:%S")
    folder = "Materna-Trace-" + name[-1]
    tr = spec["train_end"]
    retained = []
    with ZipFile(path) as archive:
        paths = [PurePosixPath(s) for s in archive.namelist()]
        paths = [p for p in paths if p.parent.name == folder and p.suffix == ".csv"]
        if not paths or len({int(p.stem) for p in paths}) != len(paths):
            raise ValueError(f"Missing or duplicate VM identifiers in {folder}")
        for p in sorted(paths, key=lambda p: int(p.stem)):
            with archive.open(str(p)) as stream:
                vm = pd.read_csv(stream, sep=";", decimal=",", usecols=[0, 3], index_col=0)
            if vm.columns[0] != "CPU usage [MHZ]":
                raise ValueError(f"Unexpected usage column in {p}")
            series = vm.iloc[:, 0].groupby(level=0, sort=False).mean().reindex(grid)
            if np.isfinite(series.iloc[0]) and series.iloc[:tr].isna().sum() <= 0.02 * tr:
                retained.append(series.ffill().to_numpy(dtype=np.float64))
    print(f"{name} retained {len(retained)} of {len(paths)} VMs")
    if len(retained) != spec["channels"]:
        raise ValueError("Unexpected Materna cohort size")
    return np.stack(retained, axis=1)


def scale(x, train_end):
    if not 0 < train_end <= len(x) or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid observations or training boundary")
    fitted = StandardScaler().fit(x[:train_end])
    return fitted.mean_, fitted.scale_


def load_data(directory, name, split):
    """Load only the development prefix unless test evaluation is explicit."""
    if split not in ("dev", "test"):
        raise ValueError(split)
    spec = DATASETS[name]
    end = spec["length"] if split == "test" else spec["dev_end"]
    x = np.load(Path(directory) / f"{name}_{split}.npy", allow_pickle=False)
    if x.shape != (end, spec["channels"]) or x.dtype != np.float64:
        raise ValueError(f"Unexpected {name} array shape or dtype")
    mu, sd = scale(x, spec["train_end"])
    return x, mu, sd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="+", choices=list(DATASETS))
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.dataset:
        spec = DATASETS[name]
        if name in START:
            x = materna(args.raw / "materna.zip", name, spec)
        else:
            x = bytedance(args.raw / f"{name}.csv", spec)
        if x.shape != (spec["length"], spec["channels"]) or not np.isfinite(x).all():
            raise ValueError(f"Invalid data for {name}")
        for split in ("dev", "test") if args.include_test else ("dev",):
            a = x if split == "test" else x[: spec["dev_end"]]
            dest = args.out / f"{name}_{split}.npy"
            if dest.exists():
                if not np.array_equal(np.load(dest, allow_pickle=False), a):
                    raise FileExistsError(f"{dest} differs from the source")
            else:
                with dest.open("xb") as out:
                    np.save(out, a, allow_pickle=False)
            print(dest, a.shape)


if __name__ == "__main__":
    main()
