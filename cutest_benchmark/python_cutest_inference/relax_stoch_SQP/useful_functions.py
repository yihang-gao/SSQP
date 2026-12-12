import numpy as np
from qpsolvers import solve_qp, Problem, solve_problem
from .hessian_modification import select_hessian


def evaluate_jacobian_x(prob, prop_prob, variables):
    [_, J] = prob.lagjac(variables.x)
    Jac = np.zeros(shape=(prop_prob.mc, prop_prob.dim_n))
    Jac[0:prop_prob.mce, :] = J[prop_prob.ice, :]
    Jac[prop_prob.mce:prop_prob.mce + prop_prob.mcl, :] = J[prop_prob.icl, :]
    Jac[prop_prob.mce + prop_prob.mcl:, :] = J[prop_prob.icu, :]
    return Jac


def evaluate_jacobian(prob, prop_prob, variables):
    [_, J] = prob.lagjac(variables.x)
    Jac = np.zeros(shape=(prop_prob.mc, prop_prob.new_dim))
    if prop_prob.mce > 0:
        Jac[0:prop_prob.mce, 0:prop_prob.dim_n] = J[prop_prob.ice, :]
    if prop_prob.mcl > 0:
        Jac[prop_prob.mce:(prop_prob.mce + prop_prob.mcl), 0:prop_prob.dim_n] = J[prop_prob.icl, :]
    if prop_prob.mcu > 0:
        Jac[(prop_prob.mce + prop_prob.mcl):, 0:prop_prob.dim_n] = J[prop_prob.icu, :]

    if prop_prob.mcl + prop_prob.mcu > 0:
        Jac[prop_prob.mce:, prop_prob.dim_n:] = np.identity(n=prop_prob.mcl + prop_prob.mcu)
    return Jac


def evaluate_constraint_violation(prob, prop_prob, variables):
    const = prob.cons(variables.x)
    const_eq = const[prop_prob.ice] - prop_prob.cl[prop_prob.ice]
    const_ieql = const[prop_prob.icl] + variables.y - prop_prob.cl[prop_prob.icl]
    const_iequ = const[prop_prob.icu] + variables.z - prop_prob.cu[prop_prob.icu]
    return np.append(const_eq, np.append(const_ieql, const_iequ))


def evaluate_constraint_violation_eq_ieq(prob, prop_prob, variables):
    const = prob.cons(variables.x)
    const_eq = const[prop_prob.ice] - prop_prob.cl[prop_prob.ice]
    const_ieql = np.minimum(const[prop_prob.icl] - prop_prob.cl[prop_prob.icl], 0.0)
    const_iequ = np.maximum(const[prop_prob.icu] - prop_prob.cu[prop_prob.icu], 0.0)
    return np.append(const_eq, np.append(const_ieql, const_iequ))


def initialize_cutest_at_exact_solution(prob, prop_prob, variables, exact_sol):
    """Initialize the reference point and slacks with the CUTEst sign convention.

    Lower constraints use c(x) + y - cl = 0 with y <= 0; upper constraints
    use c(x) + z - cu = 0 with z >= 0. 
    """
    nx = int(prop_prob.dim_n)
    n_lower = int(prop_prob.mcl)
    n_upper = int(prop_prob.mcu)
    n_total = int(prop_prob.new_dim)

    x0 = np.asarray(exact_sol, dtype=float).reshape(-1).copy()
    if x0.size != nx or not np.all(np.isfinite(x0)):
        raise ValueError("exact_sol must be a finite vector of length prop_prob.dim_n")
    if nx + n_lower + n_upper != n_total:
        raise ValueError("Inconsistent dimensions in CUTEst augmented variables")

    lower_indices = np.asarray(prop_prob.icl, dtype=int).reshape(-1)
    upper_indices = np.asarray(prop_prob.icu, dtype=int).reshape(-1)
    if lower_indices.size != n_lower or upper_indices.size != n_upper:
        raise ValueError("Nonlinear bound index counts do not match slack dimensions")

    if n_lower or n_upper:
        c0 = np.asarray(prob.cons(x0), dtype=float).reshape(-1)
        if not np.all(np.isfinite(c0)):
            raise ValueError("Nonfinite CUTEst constraints at exact_sol")
        # Lower nonlinear bounds, c_i(x) >= cl_i: y <= 0.
        y0 = np.minimum(
            np.asarray(prop_prob.cl, dtype=float)[lower_indices] - c0[lower_indices],
            0.0,
        )
        # Upper nonlinear bounds, c_i(x) <= cu_i: z >= 0.
        z0 = np.maximum(
            np.asarray(prop_prob.cu, dtype=float)[upper_indices] - c0[upper_indices],
            0.0,
        )
    else:
        y0 = np.empty(0, dtype=float)
        z0 = np.empty(0, dtype=float)

    xyz0 = np.concatenate((x0, y0, z0))
    if xyz0.shape != (n_total,):
        raise ValueError("Unexpected augmented initialization shape")

    # Keep all representations of the augmented iterate synchronized; Synchronize the original and augmented iterates.
    variables.xyz = xyz0.copy()
    variables.x = variables.xyz[:nx]
    variables.y = variables.xyz[nx:nx + n_lower]
    variables.z = variables.xyz[nx + n_lower:]

    variables.initial_xyz = variables.xyz.copy()
    variables.initial_augmented_residual = np.asarray(
        evaluate_constraint_violation(prob, prop_prob, variables), dtype=float
    ).copy()
    lower_bounds = np.asarray(prop_prob.xyzl, dtype=float)
    upper_bounds = np.asarray(prop_prob.xyzu, dtype=float)
    variables.initial_max_bound_violation = float(max(
        0.0,
        np.max(np.maximum(lower_bounds - variables.xyz, 0.0), initial=0.0),
        np.max(np.maximum(variables.xyz - upper_bounds, 0.0), initial=0.0),
    ))


def evaluate_est_grad(prob, prop_prob, variables, hyper, noise=True):

    _, g = prob.obj(variables.x, gradient=True)
    if noise:
        if hyper.noise_type == "gaussian":
            omega = np.identity(n=prop_prob.dim_n) + 1.0
            g = g + np.sqrt(hyper.noi_std_grad_hess[0]) *                np.random.multivariate_normal(mean=np.zeros(shape=np.shape(g)), cov=omega, size=1)[0]
            return g
        elif hyper.noise_type == "t_distribution":
            return g + np.random.standard_t(df=hyper.noi_stu_t_freed[0], size=np.shape(g))
    else:
        return g


def evaluate_hessian_terms(prob, prop_prob, variables, hyper):
    objective_hess = prob.ihess(variables.x)
    dual_e_orig = np.zeros(prop_prob.dim_m)
    dual_l_orig = np.zeros(prop_prob.dim_m)
    dual_u_orig = np.zeros(prop_prob.dim_m)
    dual_e_orig[prop_prob.ice] = variables.dual_eq[0:prop_prob.mce]
    dual_l_orig[prop_prob.icl] = variables.dual_eq[prop_prob.mce:prop_prob.mce + prop_prob.mcl]
    dual_u_orig[prop_prob.icu] = variables.dual_eq[prop_prob.mce + prop_prob.mcl:]
    if prop_prob.dim_m:
        multipliers = dual_e_orig + dual_l_orig + dual_u_orig
        constraint_curvature = prob.hess(variables.x, multipliers) - objective_hess
    else:
        constraint_curvature = np.zeros_like(objective_hess)

    if hyper.noise_type == "gaussian":
        noise = np.random.normal(0.0, hyper.noi_std_grad_hess[1], size=objective_hess.shape)
    elif hyper.noise_type == "t_distribution":
        noise = np.random.standard_t(hyper.noi_stu_t_freed[1], size=objective_hess.shape)
    else:
        return objective_hess, constraint_curvature

    return objective_hess + (noise + noise.T) / 2, constraint_curvature


def step_size_grad(variables, hyper):
    origin = 0 if getattr(hyper, "average_from_start", False) else hyper.buffer_size
    beta_k = 1. / (1 + variables.iter - origin) ** hyper.decay_grad
    return beta_k


def step_size_var(variables, hyper):
    if getattr(hyper, "average_from_start", False):
        return min(1.0 / (1 + variables.iter) ** hyper.decay_var, 1e-1)
    if variables.iter < hyper.buffer_size:

        alpha_k = 1e-1
    else:

        alpha_k = min(1.0 / (1 + variables.iter - hyper.buffer_size) ** hyper.decay_var, 1e-1)

    return alpha_k


def find_relaxing_param(prob, prop_prob, variables, hyper):
    variables.relax = 1.0

    try:
        Jac = evaluate_jacobian(prob, prop_prob, variables)
        P = np.matmul(np.transpose(Jac), Jac)

        cont_vio = evaluate_constraint_violation(prob, prop_prob, variables)
        variables.cont = cont_vio
        q = np.matmul(cont_vio, Jac)

        lb = prop_prob.xyzl - variables.xyz
        ub = prop_prob.xyzu - variables.xyz

        while variables.relax > hyper.tol_relax_param:
            q_prime = variables.relax * q
            w = solve_qp(P=P, q=q_prime, G=None, h=None, A=None, b=None, lb=lb, ub=ub, solver="proxqp")
            if w is None:
                print("An error occured, cannot find suitable relaxing parameters, {:.3e}.".format(variables.relax))
                return True
            loss = variables.relax * cont_vio + np.matmul(Jac, w)
            loss = np.sqrt(np.sum(loss ** 2))
            if loss < hyper.tol_relax_loss:
                return False
            else:
                variables.relax = variables.relax * hyper.decay_relax

        print("exceed tolerance, cannot find suitable relaxing parameters, {:.3e}.".format(variables.relax))

        return True
    except Exception as e:
        print("An error occurred when finding the proper relaxing parameters.")
        print(e)
        return True


def get_update_grad_hess(prob, prop_prob, variables, hyper):
    try:
        est_grad = evaluate_est_grad(prob, prop_prob, variables, hyper, noise=True)
        objective_sample, constraint_curvature = evaluate_hessian_terms(prob, prop_prob, variables, hyper)
        if getattr(hyper, "average_from_start", False):
            beta_k = step_size_grad(variables, hyper)
            variables.avg_grad = beta_k * est_grad + (1 - beta_k) * variables.avg_grad
            step_s_hess = 1.0 / (variables.iter + 1)
        elif variables.iter < hyper.buffer_size:
            step_s_hess = 1.0 / (variables.iter + 2)
            variables.avg_grad = est_grad
        else:
            beta_k = step_size_grad(variables, hyper)
            if variables.iter == hyper.buffer_size:
                variables.avg_obj_hess = np.identity(n=prop_prob.dim_n)
            step_s_hess = 1.0 / (variables.iter - hyper.buffer_size + 2)
            variables.avg_grad = beta_k * est_grad + (1 - beta_k) * variables.avg_grad
        variables.avg_obj_hess = (1 - step_s_hess) * variables.avg_obj_hess + step_s_hess * objective_sample
        variables.avg_hess = variables.avg_obj_hess + constraint_curvature

        if variables.iter >= 2 * hyper.buffer_size:
            variables.cov_sample_count += 1
            step_s_cov = 1.0 / variables.cov_sample_count
            variables.avg_grad_cov = step_s_cov * est_grad + (1 - step_s_cov) * variables.avg_grad_cov
            variables.avg_hess_cov = step_s_cov * (objective_sample + constraint_curvature) + (1 - step_s_cov) * variables.avg_hess_cov
            est_grad2 = np.matmul(np.expand_dims(est_grad, axis=1), np.expand_dims(est_grad, axis=0))
            variables.avg_grad_cov2 = step_s_cov * est_grad2 + (1 - step_s_cov) * variables.avg_grad_cov2

        return False
    except:
        print("An error occurred when updating grad and hess.")
        return True


def make_hess_pd(prob, prop_prob, variables, hyper):
    """Modify the Hessian in the full (x, y, z) space."""
    try:
        H0 = np.zeros((prop_prob.new_dim, prop_prob.new_dim))
        H0[:prop_prob.dim_n, :prop_prob.dim_n] = variables.avg_hess
        active_jacobian = None
        if variables.relax == 1.0:
            A = evaluate_jacobian(prob, prop_prob, variables)
            active_lower = ((prop_prob.xyzl > -1e15)
                            & (variables.xyz - prop_prob.xyzl <= hyper.active_tol))
            active_upper = ((prop_prob.xyzu < 1e15)
                            & (prop_prob.xyzu - variables.xyz <= hyper.active_tol))
            identity = np.eye(prop_prob.new_dim)
            active_jacobian = np.vstack((A, -identity[active_lower], identity[active_upper]))

        B, info = select_hessian(H0, active_jacobian, variables.relax, hyper)
        info.update(iter=variables.iter + 1, theta=float(variables.relax))
        variables.store_hessian.append(info)
        return False, B
    except Exception as e:
        print("An error occurred when making hess pd.")
        print(e)
        return True, None


def solve_relax_sqp_subprob(B, prob, prop_prob, variables, hyper):
    """Return the QP directions and the Hessian used for the solve.

    Retry failed QPs with a clipped Hessian. Accept a finite primal-dual
    result after retry and record its status; configured bounds remain fixed.
    """
    def attempt(matrix):
        try:
            solution = solve_problem(Problem(P=matrix, q=q, A=A, b=b, lb=lb, ub=ub),
                                     solver="proxqp")
            info = (getattr(solution, "extras", None) or {}).get("info")
            status = str(getattr(info, "status", "SOLVED" if getattr(solution, "found", False)
                                 else "NO_SOLUTION"))
            usable = solution is not None and all(
                value is not None and np.shape(value) == (size,) and np.isfinite(value).all()
                for value, size in ((getattr(solution, "x", None), prop_prob.new_dim),
                                    (getattr(solution, "y", None), prop_prob.mc),
                                    (getattr(solution, "z_box", None), prop_prob.new_dim)))
            return solution, bool(usable), status
        except Exception as error:
            return None, False, "EXCEPTION: " + repr(error)

    try:
        q = np.zeros(shape=(prop_prob.new_dim,))
        q[0:prop_prob.dim_n] = variables.avg_grad
        A = evaluate_jacobian(prob, prop_prob, variables)
        b = - variables.relax * variables.cont
        lb = prop_prob.xyzl - variables.xyz
        ub = prop_prob.xyzu - variables.xyz
        solution, usable, initial_status = attempt(B)
        usable_initial = bool(usable and solution.found)
        if not usable_initial:
            eigenvalues, eigenvectors = np.linalg.eigh((B + B.T) / 2)
            retry_floor = max(hyper.min_eig, hyper.qp_retry_min_eig)
            clipped = np.clip(eigenvalues, retry_floor, hyper.max_eig)
            B = (eigenvectors * clipped) @ eigenvectors.T
            B = (B + B.T) / 2
            solution, usable, retry_status = attempt(B)
            accepted_unsolved = bool(usable and not solution.found)
            event = dict(iter=variables.iter + 1, initial_status=initial_status,
                         retry_status=retry_status, retry_min_eig=retry_floor,
                         original_lambda_min=float(eigenvalues[0]),
                         lambda_min=float(clipped[0]), lambda_max=float(clipped[-1]),
                         continued=usable, accepted_unsolved=accepted_unsolved)
            if usable:
                event["primal_residual"] = float(max(
                    np.max(np.abs(A @ solution.x - b)) if len(b) else 0.,
                    np.max(lb - solution.x), np.max(solution.x - ub), 0.))
                event["stationarity_residual"] = float(np.max(np.abs(
                    B @ solution.x + q + A.T @ solution.y + solution.z_box)))
                for key in ("primal_residual", "stationarity_residual"):
                    if not np.isfinite(event[key]):
                        event[key] = None
            if not hasattr(variables, "store_qp_failures"):
                variables.store_qp_failures = []
            variables.store_qp_failures.append(event)
            if variables.store_hessian:
                info = variables.store_hessian[-1]
                info["before_qp_retry"] = info.copy()
                info.update(mode="qp_retry_clipped", reason="qp_failure", kappa=None,
                            lambda_min=float(clipped[0]), lambda_max=float(clipped[-1]),
                            qp_retry_status=retry_status, qp_accepted_unsolved=accepted_unsolved)
            print("QP retry at iteration {}: {} -> {}; floor={:g}, accepted_unsolved={}.".format(
                variables.iter + 1, initial_status, retry_status, retry_floor, accepted_unsolved))
            if not usable:
                raise RuntimeError("QP retry did not return finite primal-dual arrays of the expected sizes.")

        variables.last_qp_found = bool(solution.found)
        variables.last_qp_status = retry_status if not usable_initial else initial_status
        d_xyz = solution.x
        d_dual_eq = solution.y
        d_dual_bound = solution.z_box
    except Exception as e:
        print("An error occurred when solving SQP subproblem.")
        print(e)
        return True, None, None, None, B

    return False, d_xyz, d_dual_eq, d_dual_bound, B


def get_step_size(d_xyz, B, variables, hyper):
    try:
        if hyper.adaptive:
            g_pk = np.sum(variables.avg_grad * d_xyz[:len(variables.avg_grad)])
            pk_B_pk = np.sum(d_xyz * np.matmul(B, d_xyz))
            if g_pk + pk_B_pk <= 0.0:
                pen_trial = 0.0
            else:
                pen_trial = (g_pk + pk_B_pk) / (
                        (1 - hyper.sig) * variables.relax * np.sqrt(np.sum(variables.cont ** 2)) + 1e-4)
            if pen_trial > variables.pen:
                variables.pen = (1 + hyper.ratio_pen) * pen_trial

            delta_q = - g_pk - pk_B_pk / 2 + variables.pen * variables.relax * np.sqrt(np.sum(variables.cont ** 2))
            xi_trial = delta_q / (np.sum(d_xyz ** 2) + 1e-4)

            if xi_trial < variables.xi:
                variables.xi = min(xi_trial, (1 - hyper.ratio_xi) * variables.xi)

            gamma_k = step_size_var(variables, hyper)
            alpha_k_min = variables.xi * gamma_k / (hyper.lip_gradf + variables.pen * hyper.lip_gradc)
            alpha_k_max = alpha_k_min + hyper.varrho * gamma_k ** 2
            alph_k_trial = xi_trial * gamma_k / (hyper.lip_gradf + variables.pen * hyper.lip_gradc)

            if alph_k_trial <= alpha_k_max:
                return False, min(alph_k_trial, 1.0)
            else:
                return False, min(alpha_k_max, 1.0)
        else:
            alpha_k = step_size_var(variables, hyper)
            return False, alpha_k
    except:
        print("An error occurred when calculating step size.")
        return True, None


def update_vars(d_xyz, d_dual_eq, d_dual_bound, alpha_k, prop_prob, variables, hyper):
    variables.xyz = variables.xyz + alpha_k * d_xyz
    variables.xyz = np.maximum(np.minimum(variables.xyz, prop_prob.xyzu), prop_prob.xyzl)

    if variables.iter < hyper.buffer_size:
        variables.dual_eq = d_dual_eq
    else:
        variables.dual_eq = (1 - alpha_k) * variables.dual_eq + alpha_k * d_dual_eq

    d_dual_bound_l = -np.minimum(d_dual_bound, 0.0)
    d_dual_bound_u = np.maximum(d_dual_bound, 0.0)
    d_dual_bound_ = np.zeros(shape=np.shape(variables.dual_bound))
    if prop_prob.nxl > 0:
        d_dual_bound_[0: prop_prob.nxl] = d_dual_bound_l[prop_prob.ixl]
    if prop_prob.nxu > 0:
        d_dual_bound_[prop_prob.nxl: (prop_prob.nxl + prop_prob.nxu)] = d_dual_bound_u[prop_prob.ixu]
    if prop_prob.mcl > 0:
        d_dual_bound_[(prop_prob.nxl + prop_prob.nxu):(prop_prob.nxl + prop_prob.nxu + prop_prob.mcl)] = d_dual_bound_u[
                                                                                                         prop_prob.dim_n: (
                                                                                                                 prop_prob.dim_n + prop_prob.mcl)]
    if prop_prob.mcu > 0:
        d_dual_bound_[-prop_prob.mcu:] = d_dual_bound_l[-prop_prob.mcu:]

    if variables.iter < hyper.buffer_size:
        variables.dual_bound = d_dual_bound_
    else:
        variables.dual_bound = (1 - alpha_k) * variables.dual_bound + alpha_k * d_dual_bound_
    variables.x = variables.xyz[0:prop_prob.dim_n]
    variables.y = variables.xyz[prop_prob.dim_n: prop_prob.dim_n + prop_prob.mcl]
    variables.z = variables.xyz[prop_prob.dim_n + prop_prob.mcl:]

    if not all(np.isfinite(value).all() for value in (variables.xyz, variables.dual_eq, variables.dual_bound)):
        print("Nonfinite values exist in variables.")
        return True
    else:
        return False


def cal_kkt_res_cont(prob, prop_prob, variables, hyper):
    g = evaluate_est_grad(prob, prop_prob, variables, hyper, noise=False)
    Jac = evaluate_jacobian_x(prob, prop_prob, variables)
    dual_bound_l = np.zeros(shape=(prop_prob.dim_n,))
    dual_bound_u = np.zeros(shape=(prop_prob.dim_n,))
    dual_bound_l[prop_prob.ixl] = variables.dual_bound[0:prop_prob.nxl]
    dual_bound_u[prop_prob.ixu] = variables.dual_bound[prop_prob.nxl:(prop_prob.nxl + prop_prob.nxu)]
    kkt = g + np.matmul(np.transpose(Jac), variables.dual_eq) - dual_bound_l + dual_bound_u
    cont = evaluate_constraint_violation_eq_ieq(prob, prop_prob, variables)

    if not np.isfinite(kkt).all() or not np.isfinite(cont).all():
        print("Nonfinite values exist in KKT / feasibility evaluation.")
        return True, None, None
    else:
        return False, np.sqrt(np.sum(kkt ** 2)), np.sqrt(np.sum(cont ** 2))
