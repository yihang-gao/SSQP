# Active-set SQP on CUTEst

Follow the [shared setup instructions](../README.md), then run from this directory:

```sh
python main_gaussian1.py
```

| Scripts | Noise settings, in suffix order 1–4 |
| --- | --- |
| `main_gaussian1.py` – `main_gaussian4.py` | Gaussian levels 1, 0.1, 0.01, 0.0001 |
| `main_t1.py` – `main_t4.py` | Student-t degrees of freedom 3, 4, 5, 9 |

Each script runs its fixed problem list with 5,000 iterations and five repetitions.
Scripts ending in `_Newton` use an augmented-Lagrangian Newton step when the
active-set direction is rejected; the others use a negative-gradient step.
Gaussian levels specify the gradient covariance scale before the adaptive
sampling adjustment, not its standard deviation.

Results are saved under `results/gaussian/std*/` or
`results/t_distribution/freedom*/`.
