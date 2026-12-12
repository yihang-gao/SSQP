# Constrained regression

Compare SSQP and averaged PSGD on linear and logistic regression with probability simplex constraints.

## Install

Use Python 3.8 and run all commands from this directory.

```bash
python -m pip install -r requirements.txt
```

## Run one experiment

```bash
python run_experiment.py --method SSQP --model linear --dim 10 --cov Toeplitz --r 0.6
python run_experiment.py --method PSGD --model logistic --dim 10 --cov EquiCorr --r 0.3
```

- `--dim` sets the number of regression coefficients (5, 10, 20, or 30).
- `--repeat` sets the number of repetitions (default 200, minimum 2). `--seed` sets the random seed (default 3).
- `--out` specifies a new output directory. By default, each case is saved under `results/<method>/<case>/`.

| `--cov` | Covariate correlation | `--r` |
| --- | --- | --- |
| `Identity` (default) | Zero between distinct covariates | Omit |
| `Toeplitz` | Decays by a factor of `r` per index step | 0.4, 0.5, 0.6 |
| `EquiCorr` | Same $r$ for every distinct pair | 0.1, 0.2, 0.3 |

## Run all 56 settings

```bash
python run_all.py --method both --workers 8 --out results/all
```

Use `--method SSQP` or `--method PSGD` to run one method. `--workers` controls how many cases run in parallel.

## Results

`summary.csv` reports 95% confidence interval coverage, mean and standard deviation of interval length, and mean runtime at each checkpoint. For the paper's regression tables, select `iterations = 100000` for both methods.
