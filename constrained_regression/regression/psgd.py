"""Projected SGD and online overlapping batch means for averaged iterates."""
import numpy as np

from .batch_means import OnlineBatchMeans
from .problem import BM_EXPONENT, sample_derivatives, step_size


def project_simplex(v):
    """Euclidean projection onto x >= 0, sum(x) = 1 by sorting/thresholding."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or v.size == 0 or not np.isfinite(v).all():
        raise ValueError('Projection requires a finite, nonempty vector.')
    shifted = v-v.max()
    ordered = np.sort(shifted)[::-1]
    sums = np.cumsum(ordered)-1.
    counts = np.arange(1, v.size+1)
    rho = np.flatnonzero(ordered > sums/counts)[-1]
    threshold = sums[rho]/(rho+1)
    return np.maximum(shifted-threshold, 0.)


def solve(problem, iterations, checkpoints, checkpoint_callback):
    """Compute iterate averages and online batch means after warm-up."""
    checkpoint_set = set(checkpoints)
    x = np.full(problem.dim_n, 1. / problem.dim_n)
    x_avg = np.zeros(problem.dim_n)
    batch = OnlineBatchMeans(BM_EXPONENT, 1.)
    truth = float(problem.mean @ problem.x_star)
    n_avg = 0
    for iteration in range(iterations):
        gradient, _ = sample_derivatives(x, problem)
        alpha = step_size(iteration, problem)
        x = project_simplex(x-alpha*gradient)
        if iteration >= problem.warmup_steps:
            n_avg += 1
            x_avg += (x-x_avg)/n_avg
            batch.update(float(problem.mean @ x))
        completed = iteration+1
        if completed in checkpoint_set:
            summary = batch.snapshot(truth)
            checkpoint_callback(dict(
                iterations=completed, x=x.copy(), x_avg=x_avg.copy(),
                mean=problem.mean.copy(), x_star=problem.x_star.copy(),
                estimate=summary['estimate'], truth=truth,
                bm_variance=summary['variance'], bm_covered=summary['covered'],
                bm_base_blocks=summary['base_blocks'], n_avg=n_avg, last_alpha=alpha))
