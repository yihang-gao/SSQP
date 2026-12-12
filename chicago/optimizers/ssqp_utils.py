import numpy as np
from qpsolvers import solve_qp, Problem, solve_problem
from scipy import sparse
import scipy.sparse.linalg as scipyla


def get_const_bio(variables, hyper):
    const = np.zeros(shape=(2,))
    const[0] = np.sum(variables.x) - 1.0
    const[1] = np.sum(np.abs(variables.x)) + variables.y - hyper.c
    return const


def get_const_jac(variables, hyper):
    Jac = np.zeros(shape=(2, hyper.dim_n + 1,))
    Jac[0, 0:hyper.dim_n] = np.ones(shape=(hyper.dim_n,))
    vec = np.ones(shape=(hyper.dim_n,))
    indx = np.where(variables.x < 0)
    vec[indx] = -1.0
    Jac[1, 0:hyper.dim_n] = vec
    Jac[1, hyper.dim_n] = 1.0

    return Jac


def find_relaxing_param(variables, hyper):
    variables.relax = 1.0
    try:
        const = get_const_bio(variables, hyper)
        Jac = get_const_jac(variables, hyper)
        P = np.matmul(np.transpose(Jac), Jac)
        q = np.matmul(const, Jac)
        lb = np.concatenate((-1e15 - variables.x, -variables.y), axis=None)
        ub = np.concatenate((1e15 - variables.x, 1e15 - variables.y), axis=None)

        while variables.relax > hyper.tol_relax_param:
            q_prime = variables.relax * q
            w = solve_qp(P=P, q=q_prime, G=None, h=None, A=None, b=None, lb=lb, ub=ub, solver="proxqp")
            if w is None:
                print("An error occured, cannot find suitable relaxing parameters, {:.3e}.".format(variables.relax))
                return True
            loss = variables.relax * const + np.matmul(Jac, w)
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


def get_stepsize_grad(variables, hyper):
    if variables.iter < hyper.buffer_size:
        return 1e-2
    else:
        return 1.0 / (variables.iter - hyper.buffer_size + 1) ** (hyper.decay_grad)


def step_size_var(variables, hyper):
    if variables.iter < hyper.buffer_size:
        alpha_k = 1e-2
    else:
        alpha_k = min(1.0 / (1 + variables.iter - hyper.buffer_size) ** hyper.decay_var, 1e-2)
    return alpha_k


def get_grad_hess(variables, hyper):
    # Fresh iid draws with replacement, evaluated at the same current iterate.
    indx = np.random.randint(low=0, high=hyper.data_size, size=(hyper.sample_size,))
    sub_sample = hyper.data[indx, :]
    data_w = np.sum(sub_sample * variables.x, axis=1)
    mean = np.exp(data_w)
    sample_grad = (mean[:, None] * sub_sample
                   - hyper.target[indx, None] * sub_sample)
    sample_hess = mean[:, None, None] * (
        sub_sample[:, :, None] * sub_sample[:, None, :])
    grad = np.mean(sample_grad, axis=0)
    hess = np.mean(sample_hess, axis=0)

    return grad, hess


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
        # Estimate covariance across batch-mean gradients. Its noise reduction
        # is already included;
        step_size = 1 / (variables.iter - buffer_size2 + 1)
        variables.avg_grad_cov = (1 - step_size) * variables.avg_grad_cov + step_size * grad
        variables.avg_grad_cov2 = (1 - step_size) * variables.avg_grad_cov2 + step_size * np.outer(grad, grad)
        variables.avg_hess_cov = (1 - step_size) * variables.avg_hess_cov + step_size * hess
        variables.n_cov += 1

    return False


def make_hess_pd(variables, hyper):
    try:
        H = (variables.avg_hess + np.transpose(variables.avg_hess)) / 2
        D, U = np.linalg.eigh(a=H)
        D = np.clip(D, hyper.min_eig, hyper.max_eig)
        D = np.tile(np.reshape(D, (len(D), 1)), len(D))
        B = np.matmul(U, np.multiply(D, np.transpose(U)))
        return False, (B + np.transpose(B)) / 2
    except:
        print("An error occurred when making hess pd.")
        return True, None


def solve_relax_sqp_subprob(B, variables, hyper, announce=True):
    try:
        P = B
        q = variables.avg_grad
        lb = hyper.lb - variables.x
        ub = hyper.ub - variables.x

        sqp_subproblem = Problem(P=P, q=q, G=None, h=None, A=None, b=None, lb=lb, ub=ub)
        solution = solve_problem(sqp_subproblem, solver="quadprog")
        if solution is None or solution.x is None or not solution.found:
            if announce:
                print("An error occurred, cannot solve SQP subproblem.")
            return True, None, None

        d_x = solution.x

        d_dual_bound = solution.z_box
        return False, d_x, d_dual_bound
    except:
        if announce:
            print("An error occurred when solving SQP subproblem.")
        return True, None, None


def get_step_size(dx, B, variables, hyper):
    try:
        if hyper.adaptive:
            const = get_const_bio(variables, hyper)
            g_pk = np.sum(variables.avg_grad * dx)
            pk_B_pk = np.sum(dx * np.matmul(B, dx))
            if g_pk + pk_B_pk <= 0.0:
                pen_trial = 0.0
            else:
                pen_trial = (g_pk + pk_B_pk) / (
                        (1 - hyper.sig) * variables.relax * np.sqrt(np.sum(const ** 2)) + 1e-6)
            if pen_trial > variables.pen:
                variables.pen = (1 + hyper.ratio_pen) * pen_trial

            delta_q = - g_pk - pk_B_pk / 2 + variables.pen * variables.relax * np.sqrt(np.sum(const ** 2))
            xi_trial = delta_q / (np.sum(dx ** 2) + 1e-6)

            if xi_trial < variables.xi:
                variables.xi = min(xi_trial, (1 - hyper.ratio_xi) * variables.xi)

            gamma_k = step_size_var(variables, hyper)
            alpha_k_min = variables.xi * gamma_k / (hyper.lip_gradf + variables.pen * hyper.lip_gradc)
            alpha_k_max = alpha_k_min + hyper.varrho * gamma_k ** 2
            alph_k_trial = xi_trial * gamma_k / (hyper.lip_gradf + variables.pen * hyper.lip_gradc)

            if alph_k_trial <= alpha_k_max:
                return False, alph_k_trial
            else:
                return False, alpha_k_max
        else:
            alpha_k = step_size_var(variables, hyper)
            return False, alpha_k
    except:
        print("An error occurred when calculating step size.")
        return True, None


def update_vars(d_x, d_dual_bound, step_size, variables, hyper):
    variables.x = variables.x + step_size * d_x
    variables.x = np.minimum(np.maximum(variables.x, hyper.lb), hyper.ub)
    d_dual_bound_ = -np.minimum(d_dual_bound, 0.0)

    if variables.iter < hyper.buffer_size:
        variables.dual_bound = d_dual_bound_
    else:
        variables.dual_bound = (1 - step_size) * variables.dual_bound + step_size * d_dual_bound_


    if np.isnan(variables.x).any():
        print("Nan values exist in variables.")
        return True

    return False


def cal_kkt(variables, hyper):
    grad = variables.avg_grad - variables.dual_bound
    return np.sqrt(np.sum(grad ** 2))
