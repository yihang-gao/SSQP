"""Exact epigraph representation of gross exposure; z = (x, t, y)."""
import numpy as np


def constraint_matrices(hyper):
    n = hyper.dim_n
    A = np.zeros((2, 2 * n + 1))
    A[0, :n] = 1.0
    A[1, n:] = 1.0
    b = np.array([1.0, hyper.c])
    G = np.zeros((2 * n + 1, 2 * n + 1))
    G[:n, :n] = np.eye(n)
    G[n:2 * n, :n] = -np.eye(n)
    G[:n, n:2 * n] = -np.eye(n)
    G[n:2 * n, n:2 * n] = -np.eye(n)
    G[-1, -1] = -1.0  # y >= 0; t >= 0 follows from t >= +/- x.
    h = np.zeros(2 * n + 1)
    if hyper.prob_type == 'LOG' and not getattr(hyper, 'enforce_log_domain', True):
        # Exact minimum over sum(x)=1, ||x||_1<=c, for each training row.
        worst = (hyper.c+1)/2 * hyper.data.min(axis=1) - (hyper.c-1)/2 * hyper.data.max(axis=1)
        if np.min(hyper.log_shift + worst) < hyper.log_margin:
            raise ValueError("Cannot omit LOG domain constraints: training-domain bound is unsafe.")
    if hyper.prob_type == 'LOG' and getattr(hyper, 'enforce_log_domain', True):
        domain = np.zeros((len(hyper.data), 2 * n + 1))
        domain[:, :n] = -hyper.data
        G = np.vstack((G, domain))
        h = np.concatenate((h, np.full(len(hyper.data), hyper.log_shift - hyper.log_margin)))
    return A, b, G, h


def pack(variables):
    return np.concatenate((variables.x, variables.t, variables.y))


def active_constraint_jacobian(variables, hyper):
    """J at the current iterate: equalities and near-active Gz <= h rows.

    No activity decision is made from the magnitude/sign of x alone.
    """
    z = pack(variables)
    slack = hyper.h - hyper.G @ z
    if not np.isfinite(slack).all() or np.min(slack) < -hyper.feasibility_tol:
        raise ValueError("Cannot form the active Jacobian at an infeasible iterate.")
    active = slack <= hyper.active_tol
    return np.vstack((hyper.A, hyper.G[active])), active, slack


def constraint_diagnostics(variables, hyper):
    z = pack(variables)
    out = {
        'budget_residual': float(abs(np.sum(variables.x) - 1.0)),
        'gross_exposure': float(np.sum(np.abs(variables.x))),
        'exposure_violation': float(max(np.sum(np.abs(variables.x)) - hyper.c, 0.0)),
        'slack_equality_residual': float(abs(np.sum(variables.t) + variables.y[0] - hyper.c)),
        'linear_inequality_violation': float(max(np.max(hyper.G @ z - hyper.h), 0.0)),
    }
    if hyper.prob_type == 'LOG':
        out['min_training_log_margin'] = float(np.min(hyper.log_shift + hyper.data @ variables.x))
    return out


def assert_feasible(variables, hyper):
    if not np.isfinite(pack(variables)).all():
        raise ValueError('Nonfinite portfolio state.')
    stats = constraint_diagnostics(variables, hyper)
    keys = ('budget_residual', 'exposure_violation', 'slack_equality_residual',
            'linear_inequality_violation')
    if max(stats[key] for key in keys) > hyper.feasibility_tol:
        raise ValueError('Portfolio is not feasible: {}'.format(stats))
    if hyper.prob_type == 'LOG' and stats['min_training_log_margin'] <= 0.0:
        raise ValueError('LOG is undefined at this portfolio.')
    return stats
