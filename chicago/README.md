# Chicago air-pollution experiments

Fit Poisson regression models to the Chicago air-pollution data using constrained
SSQP and unconstrained GLM.

## Installation

Use Python 3.8. Run the following commands from this directory:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python poisson_ssqp.py --sample-size 5        # Constrained SSQP
python poisson_ssqp_refit.py --sample-size 5  # Remove only O3 and refit
python poisson_glm.py                        # Unconstrained GLM
```

`--sample-size` sets the number of iid draws with replacement per update
(default: 1). SSQP saves estimates, confidence intervals and p-values under
`results/`; use `--output-dir PATH` to choose another destination. GLM prints
its summary. The refit uses the same complete-case rows and standardization
as the full model, and saves both fits under `results/batch_<size>/drop_o3/`
(`results/drop_o3/` for sample size 1).

## Experiment notes

- Rows with missing values are removed, and covariates are standardized.
- Pollutant coefficients are nonnegative; Time and Intercept are unconstrained.
- SSQP uses seed 6, 10,000 updates and an active-bound tolerance of `1e-4`.
- SSQP inference is conditional on the fixed dataset. Active coefficients have
  no Wald interval or p-value.
