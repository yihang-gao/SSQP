import numpy as np
from qpsolvers import solve_qp, Problem, solve_problem
from .linear_constraints import pack, constraint_diagnostics, assert_feasible, active_constraint_jacobian
from .hessian_modification import select_hessian


def get_const_bio(variables, hyper):
    return hyper.A @ pack(variables) - hyper.b


def get_const_jac(variables, hyper):
    return hyper.A


def find_relaxing_param(variables, hyper):
    variables.relax = 1.0
    try:
        z = pack(variables)
        const = get_const_bio(variables, hyper)
        rhs = hyper.h - hyper.G @ z
        # w=0 is already a witness when the current state is feasible.
        if np.linalg.norm(const) < hyper.tol_relax_loss and np.min(rhs) >= -hyper.qp_eps_abs:
            return False
        P = hyper.A.T @ hyper.A
        q = hyper.A.T @ const
        while variables.relax > hyper.tol_relax_param:
            w = solve_qp(P=P, q=variables.relax * q, G=hyper.G, h=rhs,
                         solver="proxqp", eps_abs=hyper.qp_eps_abs, eps_rel=0.0,
                         rho=hyper.qp_rho, max_iter=10000)
            if w is None or not np.isfinite(w).all():
                raise RuntimeError("Feasibility QP failed.")
            loss = np.linalg.norm(variables.relax * const + hyper.A @ w)
            if loss < hyper.tol_relax_loss and np.max(hyper.G @ w - rhs) <= hyper.feasibility_tol:
                return False
            variables.relax *= hyper.decay_relax
        raise RuntimeError("No suitable relaxation parameter.")
    except Exception as exc:
        print("Feasibility check failed:", exc)
        return True


def get_stepsize_grad(variables, hyper):
    if variables.iter < hyper.buffer_size:
        return 1e-2
    else:
        return 1.0 / (variables.iter - hyper.buffer_size + 2) ** (hyper.decay_grad)


def step_size_var(variables, hyper):
    if variables.iter < hyper.buffer_size:
        alpha_k = getattr(hyper, "warmup_lr", 1e-2)
    else:
        alpha_k = min(1.0 / (1 + variables.iter - hyper.buffer_size) ** hyper.decay_var, 1e-2)
    return alpha_k


def get_grad_hess(variables, hyper):
    if hyper.random:
        indx = np.random.randint(low=0, high=hyper.data_size, size=(hyper.sample_size,))
        sub_sample = hyper.data[indx, :]
        if hyper.prob_type == "GMV":
            sub_sample = sub_sample - hyper.data_mean
            Sigma = np.outer(sub_sample, sub_sample)
            return np.matmul(Sigma, variables.x), np.outer(sub_sample, sub_sample)
        elif hyper.prob_type == "MV":
            sub_sample2 = sub_sample - hyper.data_mean
            Sigma = np.outer(sub_sample2, sub_sample2)
            return -sub_sample + np.matmul(Sigma, variables.x), Sigma
        elif hyper.prob_type == "EXP":
            a = 0.1
            eta = 0.0
            w_x = np.sum(variables.x * sub_sample)
            grad = -a * np.exp(-a * (w_x + eta)) * sub_sample
            hess = a ** 2 * np.exp(-a * (w_x + eta)) * np.outer(sub_sample, sub_sample)
            return grad, hess
        else:
            w_x = np.sum(variables.x * sub_sample)
            hyper.eta = hyper.log_shift
            if np.any(w_x + hyper.eta <= 0.0):
                raise ValueError("LOG gradient requested outside its domain.")
            grad = - 1.0 / (w_x + hyper.eta) * sub_sample
            hess = 1.0 / (w_x + hyper.eta) ** 2 * np.outer(sub_sample, sub_sample)
            return grad, hess
    else:
        raise ValueError("SSQP uses stochastic derivatives; use solve_m_estimator for full-data optimization.")


def get_update_grad_hess(variables, hyper):
    grad, hess = get_grad_hess(variables, hyper)

    if variables.iter < hyper.buffer_size:
        beta_k = get_stepsize_grad(variables, hyper)
        variables.avg_grad = (1 - beta_k) * variables.avg_grad + beta_k * grad
        variables.avg_hess = (1 - beta_k) * variables.avg_hess + beta_k * hess
    else:
        beta_k = get_stepsize_grad(variables, hyper)
        variables.avg_grad = (1 - beta_k) * variables.avg_grad + beta_k * grad
        if variables.iter == hyper.buffer_size:
            variables.avg_hess = np.identity(n=hyper.dim_n)
        n_hess = variables.iter - hyper.buffer_size + 2
        variables.avg_hess = (1 - 1 / n_hess) * variables.avg_hess + (1 / n_hess) * hess

    buffer_size2 = hyper.buffer_size * 2
    if variables.iter >= buffer_size2:
        step_size = 1 / (variables.iter - buffer_size2 + 1)
        variables.avg_grad_cov = (1 - step_size) * variables.avg_grad_cov + step_size * grad
        variables.avg_grad_cov2 = (1 - step_size) * variables.avg_grad_cov2 + step_size * np.outer(grad, grad)
        variables.avg_hess_cov = (1 - step_size) * variables.avg_hess_cov + step_size * hess

    return False


def make_hess_pd(variables, hyper):
    """Apply structured Hessian modification with spectral safeguards."""
    try:
        n = hyper.dim_n
        H0 = np.zeros((2*n+1, 2*n+1))
        H0[:n, :n] = (variables.avg_hess + variables.avg_hess.T) / 2
        J, active, slack = active_constraint_jacobian(variables, hyper)
        B, info = select_hessian(H0, J if variables.relax == 1.0 else None,
                                 variables.relax, hyper)
        eigenvalues = np.linalg.eigvalsh(B)
        tolerance = 128*np.finfo(float).eps*max(1., np.linalg.norm(B, ord=np.inf))
        if (not np.isfinite(B).all() or eigenvalues[0] < hyper.min_eig-tolerance
                or eigenvalues[-1] > hyper.max_eig+tolerance):
            raise ValueError("Modified full-space Hessian fails its spectral bounds.")
        info.update(iter=variables.iter+1, theta=float(variables.relax),
                    lambda_min=float(eigenvalues[0]), lambda_max=float(eigenvalues[-1]),
                    active_inequalities=int(active.sum()))
        variables.last_hessian_info = info
        variables.last_hessian_unmodified = H0
        variables.last_hessian_used = B.copy()
        variables.last_hessian_modification = B-H0
        variables.last_active_jacobian = J.copy()
        variables.last_active_inequalities = active.copy()
        variables.last_hessian_point = pack(variables).copy()
        for counts, key in ((variables.hessian_mode_counts, 'mode'),
                            (variables.hessian_reason_counts, 'reason')):
            counts[info[key]] = counts.get(info[key], 0)+1
        variables.hessian_lambda_min_seen = min(variables.hessian_lambda_min_seen, info['lambda_min'])
        variables.hessian_lambda_max_seen = max(variables.hessian_lambda_max_seen, info['lambda_max'])
        return False, B
    except Exception as exc:
        print("An error occurred when modifying the full Hessian:", exc)
        return True, None


def build_direction_problem(B, variables, hyper):
    n = hyper.dim_n
    z = pack(variables)
    if B.shape != (2*n+1, 2*n+1) or not np.isfinite(B).all():
        raise ValueError("Main QP requires the safeguarded full-space Hessian.")
    # Keep all blocks, including auxiliary and cross terms from kappa J.T J.
    # H0 has zero auxiliary curvature; the safeguarded QP matrix need not.
    P = (B + B.T) / 2
    q = np.concatenate((np.ravel(variables.avg_grad), np.zeros(n + 1)))
    return Problem(P=P, q=q, G=hyper.G, h=hyper.h - hyper.G @ z,
                   A=hyper.A, b=-variables.relax * get_const_bio(variables, hyper))


def solve_relax_sqp_subprob(B, variables, hyper, announce=True):
    try:
        problem = build_direction_problem(B, variables, hyper)
        # Retry the same QP on solver failure or failed residual check.
        last_error = "Direction QP failed."
        for rho in (hyper.qp_rho, 100 * hyper.qp_rho):
            solution = solve_problem(problem, solver="proxqp", eps_abs=hyper.qp_eps_abs,
                                     eps_rel=0.0, rho=rho, max_iter=10000)
            if solution is None or not solution.found or solution.x is None:
                continue
            d, eq, ine = solution.x, solution.y, solution.z
            if any(v is None or not np.isfinite(v).all() for v in (d, eq, ine)):
                last_error = "Nonfinite QP solution."
                continue
            gap = problem.G @ d - problem.h
            residuals = {
                'equality': float(np.linalg.norm(problem.A @ d - problem.b, np.inf)),
                'inequality': float(max(np.max(gap), 0.0)),
                'stationarity': float(np.linalg.norm(problem.P @ d + problem.q + problem.A.T @ eq + problem.G.T @ ine, np.inf)),
                'dual_feasibility': float(max(-np.min(ine), 0.0)),
                'complementarity': float(np.max(np.abs(ine * gap))),
            }
            variables.last_qp_residuals = residuals
            if max(residuals.values()) > hyper.feasibility_tol:
                last_error = "QP residual check failed: {}".format(residuals)
                continue
            return False, d, eq, ine
        raise RuntimeError(last_error)
    except Exception as exc:
        if announce:
            print("Direction QP failed:", exc)
        return True, None, None, None


def get_step_size(dx, B, variables, hyper):
    # Selected experiments use the fixed, decaying schedule only.
    if hyper.adaptive:
        raise ValueError("Adaptive step sizes are not supported.")
    return False, step_size_var(variables, hyper)


def update_vars(direction, dual_eq, dual_ineq, step_size, variables, hyper):
    if not 0.0 <= step_size <= 1.0:
        raise ValueError("Linear-feasibility preservation requires a step in [0, 1].")
    n = hyper.dim_n
    variables.x = variables.x + step_size * direction[:n]
    variables.t = variables.t + step_size * direction[n:2*n]
    variables.y = variables.y + step_size * direction[-1:]
    if variables.iter < hyper.buffer_size:
        variables.dual_eq = dual_eq.copy()
        variables.dual_ineq = dual_ineq.copy()
    else:
        variables.dual_eq = (1-step_size)*variables.dual_eq + step_size*dual_eq
        variables.dual_ineq = (1-step_size)*variables.dual_ineq + step_size*dual_ineq
    variables.dual_bound = variables.dual_ineq[2*n:2*n+1].copy()
    if not np.isfinite(pack(variables)).all():
        print("Nonfinite iterate.")
        return True
    return False


def cal_kkt(variables, hyper):
    # Estimated KKT residual: objective gradient is the running stochastic mean.
    q = np.concatenate((np.ravel(variables.avg_grad), np.zeros(hyper.dim_n+1)))
    gap = hyper.G @ pack(variables) - hyper.h
    stationarity = q + hyper.A.T @ variables.dual_eq + hyper.G.T @ variables.dual_ineq
    return max(float(np.linalg.norm(stationarity, np.inf)),
               float(np.linalg.norm(get_const_bio(variables, hyper), np.inf)),
               float(max(np.max(gap), 0.0)),
               float(max(-np.min(variables.dual_ineq), 0.0)),
               float(np.max(np.abs(variables.dual_ineq * gap))))
