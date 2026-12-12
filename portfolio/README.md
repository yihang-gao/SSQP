# Portfolio allocation

SSQP, averaged PSGD, and M-estimation for four Fama–French portfolio models.

## Installation

Use Python 3.8 and install the dependencies from this directory:

```bash
python -m pip install -r requirements.txt
```

## Run

Choose a model (`GMV`, `MV`, `EXP`, `LOG`) and a method (`SSQP`, `PSGD`, `M-est`):

```bash
python run_experiment.py --model LOG --method SSQP
python run_experiment.py --model LOG --method PSGD
python run_experiment.py --model LOG --method M-est
```

Each command fits one model/method across January 2021–June 2023 (30 months).
Defaults are seed `3` and `15` CPU workers; adjust with `--seed` and `--workers`.
No GPU is required.

The program prints cumulative return, maximum drawdown, Sharpe ratio, and Sortino
ratio, and saves results to `results/MODEL_METHOD/`. Use `--output NEW_DIRECTORY`
to change the destination; existing directories are not overwritten.
In `metrics.csv`, return is a percentage and drawdown is a fraction.

## Key settings

- **Data:** first 30 portfolios, with 300 preceding trading days per monthly fit.
  The five-factor data file supplies only the risk-free rate for evaluation.
- **Optimization:** SSQP and PSGD use 100,000 updates, including 2,000 warmup
  updates. SSQP reports the last iterate; PSGD averages all post-update iterates.
  M-estimation stops at a KKT tolerance of `1e-7`.
- **Constraints:** weights sum to 1 and gross exposure is at most 3; short positions
  are allowed. LOG uses a shift of 50, with returns in percentage units.
- **Hessian safeguard:** SSQP applies structured modification with spectral-clipping
  fallback in the full variable space at every update; QPs use ProxQP. See
  [hessian_modification.py](optimizers/hessian_modification.py) for details.
- **Evaluation:** daily returns are compounded, with daily rebalancing to each
  month's target weights; transaction and borrowing costs are omitted.
