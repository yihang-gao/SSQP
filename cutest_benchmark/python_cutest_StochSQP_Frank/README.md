# Biased-SSQP on CUTEst

Follow the [shared setup instructions](../README.md), then run from this directory:

```sh
python main_gaussian1.py
```

| Scripts | Noise settings, in suffix order 1–4 |
| --- | --- |
| `main_gaussian1.py` – `main_gaussian4.py` | Gaussian levels 1, 0.1, 0.01, 0.0001 |
| `main_student_t1.py` – `main_student_t4.py` | Student-t degrees of freedom 3, 4, 5, 9 |

Each script runs 20 problems with 100,000 iterations and five repetitions.
The SQP subproblem uses the identity Hessian. Gaussian levels specify the
gradient covariance scale, not its standard deviation.

Results are saved under `results/gaussian/std*/` or
`results/t_distribution/freedom*/`, as `{problem}-{replication}th.npy`.
