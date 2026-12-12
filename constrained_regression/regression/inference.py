"""Confidence intervals and coverage summaries for constrained regression."""
import math

import numpy as np
from scipy.stats import norm

from .batch_means import NORMAL_975


def ssqp_interval(state, confidence=0.95, active_tol=1e-4):
   """Construct the last-iterate SSQP confidence interval with eta = 0.5."""
    if not 0 < confidence < 1 or not 0 < active_tol < 0.5:
        raise ValueError('Invalid confidence level or active tolerance.')
    x = np.asarray(state['x'], dtype=float).reshape(-1)
    n = len(x)
    c = np.asarray(state['mean'], dtype=float).reshape(n)
    truth = np.asarray(state['x_star'], dtype=float).reshape(n)
    g = np.asarray(state['avg_grad_cov'], dtype=float).reshape(n)
    second = np.asarray(state['avg_grad_cov2'], dtype=float).reshape(n, n)
    B = np.asarray(state['avg_hess_cov'], dtype=float).reshape(n, n)
    alpha = float(state['last_alpha'])
    if not all(np.isfinite(v).all() for v in (x, c, truth, g, second, B)):
        raise ValueError('Nonfinite inference inputs.')
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid final update step size.')
    equality_residual = float(abs(x.sum() - 1))
    if equality_residual > 1e-4 or x.min() < -1e-4 or x.max() > 1 + 1e-4:
        raise ValueError('Last iterate violates the simplex/box feasibility tolerance.')

    S = second - np.outer(g, g)
    S = (S + S.T) / 2
    eigen, vectors = np.linalg.eigh(S)
    if eigen.min() < -1e-10 * max(1., np.max(np.abs(eigen))):
        raise ValueError('Gradient covariance is not positive semidefinite.')
    # Clip small negative eigenvalues due to rounding errors.
    S = (vectors * np.maximum(eigen, 0)) @ vectors.T
    B = (B + B.T) / 2
    lower = np.abs(x) <= active_tol
    upper = np.abs(x - 1.) <= active_tol
    J = np.vstack((np.ones((1, n)), -np.eye(n)[lower], np.eye(n)[upper]))
    _, singular, vh = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(singular > 1e-10 * max(1., singular[0])))
    Z = vh[rank:].T
    if Z.shape[1] == 0:
        raise ValueError('Zero-dimensional tangent: no nondegenerate normal contrast CI.')
    reduced = Z.T @ B @ Z
    if np.linalg.eigvalsh(reduced).min() <= 0:
        raise ValueError('Nonpositive Hessian curvature on the active tangent.')
    # Compute the primal sensitivity matrix using a null-space basis.
    K = Z @ np.linalg.solve(reduced, Z.T)
    omega = K @ S @ K.T
    omega = (omega + omega.T) / 2
    tangent_contrast = Z.T @ c
    if np.linalg.norm(tangent_contrast) <= 1e-10 * max(1., np.linalg.norm(c)):
        raise ValueError('Contrast is fixed on the selected face; normal CI is degenerate.')
    variance = float(0.5 * alpha * (c @ omega @ c))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError('Nonpositive or nonfinite contrast variance.')
    estimate = float(c @ x)
    target = float(c @ truth)
    se = float(np.sqrt(variance))
    half_width = float(norm.ppf((1 + confidence) / 2) * se)
    lo, hi = estimate - half_width, estimate + half_width
    return dict(estimate=estimate, truth=target, standard_error=se,
                ci_lower=lo, ci_upper=hi, ci_length=hi-lo,
                covered=bool(lo <= target <= hi), last_alpha=alpha,
                active_lower=int(lower.sum()), active_upper=int(upper.sum()),
                tangent_dimension=int(Z.shape[1]), equality_residual=equality_residual,
                reduced_condition=float(np.linalg.cond(reduced)))


def psgd_interval(state):
    """95% CI for the post-warmup average, using only online batch means."""
    estimate, truth = float(state['estimate']), float(state['truth'])
    variance, n_avg = float(state['bm_variance']), int(state['n_avg'])
    if n_avg < 2 or not all(math.isfinite(v) for v in (estimate, truth, variance)) or variance < 0:
        raise ValueError('Invalid batch-means inference inputs.')
    if not np.isclose(estimate, state['mean'] @ state['x_avg'], rtol=0, atol=1e-11):
        raise ValueError('Batch-means estimate does not match the iterate average.')
    if not np.isclose(truth, state['mean'] @ state['x_star'], rtol=0, atol=1e-14):
        raise ValueError('Inconsistent ground-truth contrast.')
    se = math.sqrt(variance/n_avg)
    half_width = NORMAL_975*se
    covered = bool(abs(estimate-truth) <= half_width)
    if bool(state['bm_covered']) != covered:
        raise ValueError('Inconsistent batch-means coverage indicator.')
    lower, upper = estimate-half_width, estimate+half_width
    return dict(estimate=estimate, truth=truth, standard_error=se,
                ci_lower=lower, ci_upper=upper, ci_length=upper-lower, covered=covered)
