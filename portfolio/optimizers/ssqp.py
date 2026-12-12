import numpy as np
from .ssqp_utils import *


def solve_relax_stoch_SQP(variables, hyper):
    assert_feasible(variables, hyper)
    for j in range(hyper.max_iter):
        err = find_relaxing_param(variables, hyper)
        if err:
            return err

        err = get_update_grad_hess(variables, hyper)
        if err:
            return err

        err, B = make_hess_pd(variables, hyper)
        if err:
            return err
        err, d_x, d_dual_eq, d_dual_ineq = solve_relax_sqp_subprob(B, variables, hyper)
        if err:
            return err

        err, step_size = get_step_size(d_x[:hyper.dim_n], B, variables, hyper)
        if err:
            return err

        err = update_vars(d_x, d_dual_eq, d_dual_ineq, step_size, variables, hyper)
        if err:
            return err

        if (j + 1) % 100 == 0:
            const = np.zeros(shape=(2,))
            const[0] = np.sum(variables.x) - 1.0
            const[1] = np.maximum(np.sum(np.abs(variables.x)) - hyper.c, 0.0)
            kkt = cal_kkt(variables, hyper)
            print(
                "finish {:d}-th iteration, kkt is {:.3e}, constraints violation1 is {:.3e}, constraints violation2 is {:.3e}.".format(
                    j + 1, kkt, const[0], const[1]))

            print("linear constraint diagnostics:", constraint_diagnostics(variables, hyper))
            print("Hessian modification:", variables.last_hessian_info)

        variables.iter += 1

        if variables.iter == hyper.buffer_size:
            hyper.adaptive = False

    assert_feasible(variables, hyper)
    return False
