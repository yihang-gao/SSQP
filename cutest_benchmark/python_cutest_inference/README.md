# SSQP inference on CUTEst

Follow the [shared setup instructions](../README.md), then run from this directory.

## Run

```sh
python prepare_references.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_inference.py --problem HS41 --noise t3 --resume
```

The reported problems are `HS41`, `HS65`, `HS71` and `HS81`.
Noise settings: `t3`, `t4`, `t5`, `t9`, `gaussian0`, `gaussian-1`,
`gaussian-2`, `gaussian-4`. Use `--noise gaussian` or `--noise t_distribution`
to run all four settings in that family.

Defaults: 100,000 iterations, 200 replications per setting and master seed 6.
Results are saved under `results/`. `--resume` reuses matching saved outcomes,
including failures. Use `--help` for options.

## Coverage

```sh
python draw_cutest_HS.py
```

Reports nominal 95% confidence-interval coverage over valid intervals, with
missing, failed and invalid runs counted separately. No length-based filtering
is applied. The target is the mean of the original decision variables, excluding
slack variables. HS41 uses its analytical solution; the other problems use the
saved numerical references. The CI active-set tolerance is `atol=1e-6`,
`rtol=1e-8`.
