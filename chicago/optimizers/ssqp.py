import numpy as np
from .ssqp_utils import *
import os


def solve_relax_stoch_SQP(variables, hyper):
    for j in range(hyper.max_iter):

        err = get_update_grad_hess(variables, hyper)
        if err:
            return err

        if variables.iter < hyper.max_iter - hyper.max_iter // 4:
            err, B = make_hess_pd(variables, hyper)
            if err:
                return err
            err, d_x, d_dual_bound = solve_relax_sqp_subprob(B, variables, hyper)
            if err:
                return err
        else:
            B = (variables.avg_hess + np.transpose(variables.avg_hess)) / 2
            err, d_x, d_dual_bound = solve_relax_sqp_subprob(B, variables, hyper, announce=False)
            if err:
                err, B = make_hess_pd(variables, hyper)
                if err:
                    return err
                err, d_x, d_dual_bound = solve_relax_sqp_subprob(B, variables, hyper)
                if err:
                    return err

        err, step_size = get_step_size(d_x, B, variables, hyper)
        if err:
            return err

        endpoint = variables.x + d_x
        lower_active = np.isclose(endpoint, hyper.lb, atol=hyper.active_tol, rtol=0.0)
        upper_active = np.isclose(endpoint, hyper.ub, atol=hyper.active_tol, rtol=0.0)
        eye = np.eye(hyper.dim_n)
        variables.last_active_jacobian = np.vstack((-eye[lower_active], eye[upper_active]))
        variables.last_lower_active = lower_active
        variables.last_upper_active = upper_active
        variables.last_hessian_used = B.copy()
        variables.last_step_size = float(step_size)
        variables.last_qp_endpoint = endpoint.copy()
        variables.last_qp_bound_dual = d_dual_bound.copy()
        variables.last_qp_stationarity_inf = float(np.linalg.norm(
            B @ d_x + np.ravel(variables.avg_grad) + d_dual_bound, ord=np.inf))
        if j >= hyper.max_iter - min(1000, hyper.max_iter):
            variables.active_set_history.append(np.concatenate((lower_active, upper_active)))

        err = update_vars(d_x, d_dual_bound, step_size, variables, hyper)
        if err:
            return err

        if (j + 1) % 100 == 0:
            kkt = cal_kkt(variables, hyper)
            const = np.maximum(np.maximum(variables.x - hyper.ub, 0.0), np.maximum(hyper.lb - variables.x, 0.0))
            const = np.sqrt(np.sum(const ** 2))

        variables.iter += 1

        if variables.iter == hyper.buffer_size:
            hyper.adaptive = False

    return False
