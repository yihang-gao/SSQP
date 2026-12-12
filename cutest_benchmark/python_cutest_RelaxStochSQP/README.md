# SSQP on CUTEst

Follow the [shared setup instructions](../README.md), then run from this directory.

## Performance

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_performance.py --noise t3 --output results/performance
```

Noise settings: `t3`, `t4`, `t5`, `t9` (Student-t degrees of freedom), and
`gaussian0`, `gaussian-1`, `gaussian-2`, `gaussian-4` (Gaussian noise levels
1, 0.1, 0.01, 0.0001). Run each setting separately.

Defaults: 20 problems, five repetitions, 100,000 iterations, 10,000 warm-up
iterations and master seed 6. Use `--help` for options.

## Gradient averaging

```sh
python run_performance.py --noise gaussian0 --problems HS32 FCCU --repeat 1 \
  --record-gradient-error --output results/gradient
```

Repeat for the other three Gaussian settings. Gradient errors are recorded
after warm-up.

Results include final iterates, KKT residuals, constraint violations and run
configurations. Completed runs are reused on restart; `--retry-failed` retries
failed runs. Use a new output directory when changing the configuration.
