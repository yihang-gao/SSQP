"""Deterministic empirical-risk minimization on the shared linear feasible set.

GMV/MV are QPs. EXP/LOG use feasible damped Newton steps, each computed by
ProxQP. Auxiliary variables have zero objective curvature and zero penalties.
There is no stochastic sampling, gradient averaging, or iterate averaging.
"""
import time

import numpy as np
from qpsolvers import Problem, solve_problem

from .linear_constraints import pack, assert_feasible
from utils.setup_parameters import Variables


class EmpiricalRisk:
    def __init__(self, data, model, log_shift=15.0):
        self.data = np.asarray(data, dtype=float)
        if (self.data.ndim != 2 or min(self.data.shape) == 0
                or not np.isfinite(self.data).all()):
            raise ValueError('Training returns must be a finite nonempty matrix.')
        if model not in ('GMV', 'MV', 'EXP', 'LOG'):
            raise ValueError('Unknown model: ' + str(model))
        self.model = model
        self.log_shift = log_shift
        self.mean = self.data.mean(axis=0)
        centered = self.data - self.mean

        self.cov = centered.T @ centered / len(self.data)

    def evaluate(self, x, derivatives=True):
        if self.model in ('GMV', 'MV'):
            grad = self.cov @ x
            value = 0.5 * float(x @ grad)
            if self.model == 'MV':
                value -= float(self.mean @ x)
                grad = grad - self.mean
            return (value, grad, self.cov) if derivatives else value
        returns = self.data @ x
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            if self.model == 'EXP':
                utility = np.exp(-0.1 * returns)
                value = float(utility.mean())
                first, second = -0.1 * utility, 0.01 * utility
            else:
                margin = self.log_shift + returns
                if np.any(margin <= 0.0):
                    raise ValueError('LOG objective evaluated outside its domain.')
                value = float(-np.log(margin).mean())
                first, second = -1.0 / margin, 1.0 / margin ** 2
            if not derivatives:
                return value
            grad = self.data.T @ first / len(self.data)
            hess = self.data.T @ (second[:, None] * self.data) / len(self.data)
        if not np.isfinite(value) or not np.isfinite(grad).all() or not np.isfinite(hess).all():
            raise FloatingPointError('Nonfinite empirical objective or derivatives.')
        return value, grad, (hess + hess.T) / 2.0


def kkt_residuals(z, gradient, eq, ine, hyper):
    g = np.zeros_like(z)
    g[:hyper.dim_n] = gradient
    gap = hyper.G @ z - hyper.h
    return {
        'equality': float(np.max(np.abs(hyper.A @ z - hyper.b))),
        'inequality': float(max(np.max(gap), 0.0)),
        'stationarity': float(np.max(np.abs(g + hyper.A.T @ eq + hyper.G.T @ ine))),
        'dual_feasibility': float(max(-np.min(ine), 0.0)),
        'complementarity': float(np.max(np.abs(ine * gap))),
    }


def newton_direction(z, gradient, hessian, hyper):
    n = hyper.dim_n
    P = np.zeros((len(z), len(z)))
    P[:n, :n] = hessian
    q = np.zeros_like(z)
    q[:n] = gradient
    problem = Problem(P=P, q=q, A=hyper.A, b=hyper.b-hyper.A@z,
                      G=hyper.G, h=hyper.h-hyper.G@z)
    last = None
    for rho in (hyper.qp_rho, 100 * hyper.qp_rho):
        solution = solve_problem(problem, solver='proxqp', eps_abs=hyper.qp_eps_abs,
                                 eps_rel=0.0, rho=rho, max_iter=10000)
        if solution is None or not solution.found:
            continue
        d, eq, ine = solution.x, solution.y, solution.z
        if any(v is None or not np.isfinite(v).all() for v in (d, eq, ine)):
            continue
        last = kkt_residuals(z+d, gradient+hessian@d[:n], eq, ine, hyper)
        if max(last.values()) <= 1e-7:
            return d, eq, ine
    raise RuntimeError('M-estimator Newton QP failed its residual check: {}'.format(last))


def solve_m_estimator(hyper, max_iter=10000, tolerance=1e-7):
    """Solve the empirical problem to the specified KKT tolerance."""
    if max_iter < 1 or tolerance < 1e-8 or not np.isfinite(tolerance):
        raise ValueError('Require max_iter >= 1 and finite tolerance >= 1e-8.')
    began = time.perf_counter()
    v = Variables(hyper)
    assert_feasible(v, hyper)
    z = pack(v)
    n = hyper.dim_n
    risk = EmpiricalRisk(hyper.data, hyper.prob_type, hyper.log_shift)
    value, grad, hess = risk.evaluate(z[:n])
    history = [value]
    evaluations, derivative_evaluations, qp_solves, backtracks = 1, 1, 0, 0
    for iteration in range(1, max_iter+1):
        d, eq, ine = newton_direction(z, grad, hess, hyper)
        qp_solves += 1
        # This also handles an already optimal initial portfolio.
        residuals = kkt_residuals(z, grad, eq, ine, hyper)
        if max(residuals.values()) <= tolerance:
            updates = iteration-1
            break
        slope = float(grad @ d[:n])
        if slope >= 0.0:
            raise RuntimeError('Non-descent Newton direction before convergence.')
        alpha = 1.0
        roundoff = 10 * np.finfo(float).eps * max(1.0, abs(value))
        for _ in range(60):
            candidate = z + alpha*d
            try:
                trial = risk.evaluate(candidate[:n], derivatives=False)
            except (ValueError, FloatingPointError):
                trial = float('inf')
            evaluations += 1
            if np.isfinite(trial) and trial <= value + 1e-4*alpha*slope + roundoff:
                break
            alpha *= 0.5
            backtracks += 1
        else:
            raise RuntimeError('M-estimator line search failed.')
        z = candidate
        value, grad, hess = risk.evaluate(z[:n])
        evaluations += 1
        derivative_evaluations += 1
        history.append(value)
        residuals = kkt_residuals(z, grad, eq, ine, hyper)
        if max(residuals.values()) <= tolerance:
            updates = iteration
            break
    else:
        raise RuntimeError('M-estimator did not converge in {} updates: {}'.format(max_iter, residuals))
    v.x, v.t, v.y = z[:n], z[n:2*n], z[2*n:]
    diagnostics = assert_feasible(v, hyper)
    return dict(x=v.x.copy(), t=v.t.copy(), y=v.y.copy(),
                dual_eq=eq.copy(), dual_ineq=ine.copy(), objective=value,
                kkt_residuals=residuals, diagnostics=diagnostics,
                converged=True, iterations=updates, qp_solves=qp_solves,
                objective_evaluations=evaluations, derivative_evaluations=derivative_evaluations,
                backtracks=backtracks, objective_history=history,
                runtime_sec=time.perf_counter()-began)
