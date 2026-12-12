"""SSQP with averaged derivatives and native quadprog main subproblems."""
from functools import lru_cache

import numpy as np
import quadprog
from qpsolvers import solve_qp

from .problem import sample_derivatives, step_size


class SSQPState:
    def __init__(self, dimension):
        self.x = np.full(dimension, 1. / dimension)
        self.avg_grad = np.zeros(dimension)
        self.avg_hess = np.identity(dimension)
        self.avg_grad_cov = np.zeros(dimension)
        self.avg_grad_cov2 = np.identity(dimension)
        self.avg_hess_cov = np.identity(dimension)


def relaxation_factor(x, problem):
    """The feasibility QP and relaxation loop used in the experiment."""
    relax = 1.
    const = np.sum(x) - 1.
    P = np.ones((problem.dim_n, problem.dim_n))
    q = const*np.ones(problem.dim_n)
    while relax > problem.tol_relax_param:
        w = solve_qp(P=P, q=relax*q, G=None, h=None, A=None, b=None,
                     lb=-x, ub=np.ones(problem.dim_n)-x, solver='proxqp')
        if w is None or not np.isfinite(w).all():
            raise RuntimeError('The feasibility QP failed.')
        loss = relax*const + np.sum(w)
        if abs(loss) < problem.tol_relax_loss:
            return relax
        relax *= problem.decay_relax
    raise RuntimeError('No acceptable relaxation parameter.')


def update_moments(state, problem, iteration):
    gradient, hessian = sample_derivatives(state.x, problem, with_hessian=True)
    if iteration < problem.warmup_steps:
        beta = .05
    else:
        beta = min(.05, 1. / (iteration-problem.warmup_steps+1)**problem.decay_grad)
    if iteration == problem.warmup_steps:
        state.avg_hess = np.eye(problem.dim_n)
    gamma = beta if iteration < problem.warmup_steps else 1. / (iteration-problem.warmup_steps+2)
    state.avg_grad = (1-beta)*state.avg_grad + beta*gradient
    state.avg_hess = (1-gamma)*state.avg_hess + gamma*hessian
    if iteration >= problem.inference_start:
        weight = 1 / (iteration-problem.inference_start+1)
        state.avg_grad_cov = (1-weight)*state.avg_grad_cov + weight*gradient
        state.avg_grad_cov2 = (1-weight)*state.avg_grad_cov2 + weight*np.outer(gradient, gradient)
        n_hess = iteration-problem.inference_start+2
        state.avg_hess_cov = (1-1/n_hess)*state.avg_hess_cov + (1/n_hess)*hessian
    return beta


def modified_hessian(average, problem):
    H = (average + np.transpose(average)) / 2
    eigen, vectors = np.linalg.eigh(a=H)
    eigen = np.maximum(np.minimum(eigen, problem.max_eig), problem.min_eig)
    eigen = np.tile(np.reshape(eigen, (len(eigen), 1)), len(eigen))
    B = np.matmul(vectors, np.multiply(eigen, np.transpose(vectors)))
    return (B + np.transpose(B)) / 2


@lru_cache(maxsize=None)
def constraint_matrix(dimension):
    return np.column_stack((np.ones(dimension), np.eye(dimension), -np.eye(dimension)))


def native_direction(B, state, relax):
    dimension = len(state.x)
    equality = -np.reshape(relax*(np.sum(state.x)-1.), newshape=(1,))
    lower, upper = -state.x, np.ones(dimension)-state.x
    direction = quadprog.solve_qp(
        B, -state.avg_grad, constraint_matrix(dimension),
        np.concatenate((equality, lower, -upper)), meq=1)[0]
    if not np.isfinite(direction).all():
        raise RuntimeError('quadprog returned a nonfinite direction.')
    return direction


def qp_direction(B, state, problem, relax):
    try:
        return native_direction(B, state, relax)
    except Exception:
        #  Retry with a positive definite Hessian.
        corrected = modified_hessian(state.avg_hess, problem)
        try:
            return native_direction(corrected, state, relax)
        except Exception:
            direction = solve_qp(
                P=corrected, q=state.avg_grad, A=np.ones((1, problem.dim_n)),
                b=np.array([-relax*(state.x.sum()-1.)]),
                lb=-state.x, ub=1.-state.x, solver='proxqp')
            if direction is None or not np.isfinite(direction).all():
                raise RuntimeError('Both main-QP solvers failed.')
            return direction


def solve(problem, iterations, checkpoints, checkpoint_callback):
    """Run one trajectory; the caller owns the RNG and checkpoint output."""
    state = SSQPState(problem.dim_n)
    checkpoint_set = set(checkpoints)
    for iteration in range(iterations):
        relax = relaxation_factor(state.x, problem)
        beta = update_moments(state, problem, iteration)
        if iteration < problem.hess_modification_steps:
            B = modified_hessian(state.avg_hess, problem)
        else:
            B = (state.avg_hess + np.transpose(state.avg_hess)) / 2
        direction = qp_direction(B, state, problem, relax)
        alpha = step_size(iteration, problem)
        state.x = state.x + alpha*direction
        if not np.isfinite(state.x).all():
            raise RuntimeError('Nonfinite SSQP iterate.')
        completed = iteration+1
        if completed in checkpoint_set:
            checkpoint_callback(dict(
                iterations=completed, x=state.x.copy(), mean=problem.mean.copy(),
                x_star=problem.x_star.copy(), avg_grad=state.avg_grad.copy(),
                avg_hess=state.avg_hess.copy(), avg_hess_cov=state.avg_hess_cov.copy(),
                avg_grad_cov=state.avg_grad_cov.copy(), avg_grad_cov2=state.avg_grad_cov2.copy(),
                last_alpha=alpha, last_beta=beta,
                inference_samples=completed-problem.inference_start))
