# DayPhase: A Lead-Dependent Mixture of Recent Days for Cloud Workload Forecasting

DayPhase forecasts a full day from five aligned days of workload measurements.
The model assigns separate signed weights to the smooth level and the detail of
each day. A local gate uses neighboring lead positions and fleet statistics to
adjust these weights. A rank-48 map covers the full history, and a decaying
correction accounts for mismatch near the forecast origin. Position is measured
from that origin. The model needs no wall-clock input.

## Quick start

The CPU checks use Python 3.11 and the packages in `requirements.txt`. The FaaS
simulation additionally requires a C++17 compiler.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

```python
import torch
from dayphase import DayPhase

model = DayPhase(h=144).eval()
with torch.inference_mode():
    history = torch.randn(2, 720, 7)
    forecast, level, detail = model(history, return_weights=True)
print(forecast.shape, level.shape, detail.shape)
# [2, 144, 7], [2, 7, 5, 144], [2, 7, 5, 144]
```

This example checks shapes at initialization. Load trained parameters for
forecasting. The channel axis must contain the complete fleet at a common origin.
Day indices run from oldest to newest. The 144-step model has 45,113 parameters.
The 288-step model has 86,729.

## Data and splits

Obtain the measurements from their providers and put the source files under
`raw/`. This release contains the model, protocol, evaluation programs and tests.
It excludes raw traces, pretrained weights, private run logs and third-party model
implementations.

| Source | Local files | Steps per day | Channels in order |
| --- | --- | ---: | --- |
| [ByteDance CloudTimeSeriesData](https://huggingface.co/datasets/ByteDance/CloudTimeSeriesData/tree/main/Datasets) | `iaas.csv`, `faas.csv`, `paas.csv`, `rds.csv` | 144 | 93, 226, 426, 1,113 |
| [Materna workload traces](https://www.kaggle.com/datasets/kpiyush04/maternaworkloadtraces) | `materna.zip` containing Materna-Trace-1 through Materna-Trace-3 | 288 | 433, 436, 417 |

`prepare.py` validates the ByteDance time grid and preserves the channel order.
It averages duplicate Materna timestamps, retains VMs observed at the first step
with at most 2% missing training samples, and carries the last observation forward.
Scoring includes these filled targets.

The development prefix ends at floor(4T/5). The training prefix contains the
first floor(7/8 × development prefix length) samples. Target windows stay wholly
inside the scored period. Histories may extend into the preceding period. Windows
advance by one step. The converter reads the raw trace and writes only the
development prefix by default. Training fits channel statistics on the training
prefix and never opens the separate TEST array.

## Reproduce a run

Run commands from the repository root. The default seed is 593641931.
`config.json` lists all 32 seeds, trace dimensions, split boundaries and window counts.
Pass `--device cpu` or `--device cuda` to choose a device. The script uses CUDA when available.

```bash
python prepare.py faas
python run.py controls faas
python run.py fit faas --seed 593641931
python run.py evaluate faas --seed 593641931
python run.py evaluate faas --seed 593641931 --probe no_fleet
```

The 88 FaaS development origins give MSE 0.38117027 for yesterday, 0.31527000
for the five-day mean and 0.34715830 for the five-day median.

For all seven datasets, use `python prepare.py iaas faas paas rds mt1 mt2 mt3`.
Train each selected dataset and seed separately. Adam minimizes normalized MSE
in FP32 for 20 epochs with batches of 32 windows. TF32 is disabled. The learning
rate is 0.001 for four epochs and falls by a factor of 0.9 per epoch thereafter.
The earliest epoch attaining the lowest development MSE is saved as a state
dictionary under `weights/`. Use a different `--weights` directory for a repeat run.
Random seeds fix the initialization and shuffle sequence within the reference
implementation. Numerical results can vary across devices and library versions.

The two separately trained alternatives use `--variant pointwise` (one 32-unit
layer per center) and `--variant static` (48 centers, static weights, no origin
correction). The paper compares those designs on ByteDance. For frozen
development diagnostics with the full model, choose one of `mean_update`,
`no_update`, `tied`, `no_global`, `no_fleet`, `no_residual`, or `no_origin`.
Each probe changes inference while preserving the selected checkpoint.

## Frozen scoring and paired analysis

After fixing the model and seed panel, enable the test inputs explicitly.

```bash
python prepare.py faas --include-test
python run.py evaluate faas --split test --seed 593641931
```

MSE and MAE pool all normalized target elements. SMAPE uses the original units,
with zero contribution when both values are zero. Each evaluation emits a JSON
record. To recompute the paired comparison, collect one record per dataset,
model and seed for DayPhase and for a matching independent Fremer run. Use the
same fields for Fremer with `model` set to `fremer`. Every record includes
`dataset`, `split`, `model`, `seed`, `windows`, `mse`, `mae` and `smape`.

```bash
python compare.py dayphase.jsonl fremer.jsonl > paired.csv
```

The script requires 448 records, pairs by seed, reports sample standard
deviations and computes two-sided exact sign tests after dropping exact ties.
Holm corrections cover 12 ByteDance cells and nine Materna cells separately.
The factor-15 sensitivity column accounts for the number of known evaluations
on the reused periods. These tests describe seed variation on the observed
periods and channels.

The archived comparison with Fremer has higher DayPhase MSE on PaaS (0.79%)
and RDS (2.30%). On MT2, the MSE reduction of 62.73% falls to 2.26% when
the single channel with the largest development error contribution is excluded.

## FaaS queue simulation

```bash
c++ -O3 -std=c++17 refresh.cpp -o refresh
python replay.py persistence
python replay.py observed_next
python replay.py dayphase --seed 593641931
```

The first two commands after compilation use development controls. The
`observed_next` control sees the future load. DayPhase uses the first step of
each updated forecast and supports `--split test` for a frozen run.
The simulator converts each nonnegative load to requests per second by dividing
by the training 95th percentile among positive samples, multiplying by 20 and
rounding down. It averages per-origin measurements over 88 development or 318
test replays, each spanning 24 hours.

The native policy targets 70% utilization. The matched policy recomputes a
common fleet budget from the preceding demand at each ten-minute refresh and
allocates it by predicted load per pod. In the simulation each pod serves five
requests per second in FIFO order. Delay measures time beyond the one-second
service time. Timeouts contribute nine seconds of excess delay. The output also
reports the mean number of active pods over time.
