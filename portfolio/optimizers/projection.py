"""Exact Euclidean projection onto the budget and gross-exposure constraints.
Used by averaged PSGD; the optimization loop is in run_experiment.py.
"""
import numpy as np

def simplex_threshold(v, mass):
    u = np.sort(v)[::-1]
    cumsum = np.cumsum(u)
    counts = np.arange(1, len(v) + 1)
    rho = np.where(u > (cumsum - mass) / counts)[0][-1]
    return (cumsum[rho] - mass) / (rho + 1)

def project_portfolio(v, c):
    v = np.asarray(v, dtype=float).reshape(-1)
    if c < 1.0:
        raise ValueError("The portfolio set is empty when c < 1.")

    if c == 1.0:
        return np.maximum(v - simplex_threshold(v, 1.0), 0.0)

    d = v.size
    x = v - (np.sum(v) - 1.0) / d
    if np.sum(np.abs(x)) <= c:
        return x

    a = simplex_threshold(v, 0.5 * (c + 1.0))
    b = -simplex_threshold(-v, 0.5 * (c - 1.0))
    return np.maximum(v - a, 0.0) - np.maximum(b - v, 0.0)
