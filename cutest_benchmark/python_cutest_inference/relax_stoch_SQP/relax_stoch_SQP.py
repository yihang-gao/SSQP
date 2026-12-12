"""SSQP with the benchmark Hessian policy and local-inference statistics."""

from .useful_functions import *


def record_final_model(prob, prop_prob, variables, B, direction, step_size):
    """Keep the actual QP Hessian and its active set at the same iterate."""
    dim = prop_prob.new_dim
    nx = prop_prob.dim_n
    H0 = np.zeros((dim, dim))
    H0[:nx, :nx] = (variables.avg_hess + variables.avg_hess.T) / 2
    A = evaluate_jacobian(prob, prop_prob, variables)
    qp_point = variables.xyz + direction
    lower = np.flatnonzero((prop_prob.xyzl > -1e15) & np.isclose(
        qp_point, prop_prob.xyzl, atol=1e-6, rtol=1e-8))
    upper = np.flatnonzero((prop_prob.xyzu < 1e15) & np.isclose(
        qp_point, prop_prob.xyzu, atol=1e-6, rtol=1e-8))
    identity = np.eye(dim)
    variables.last_active_jacobian = np.vstack((A, -identity[lower], identity[upper]))
    variables.last_augmented_eq_jacobian = A.copy()
    variables.last_active_lower = lower
    variables.last_active_upper = upper
    variables.last_active_set_from_qp = True
    variables.last_qp_point = qp_point.copy()
    variables.last_hessian_unmodified = H0
    variables.last_hessian_used = B.copy()
    variables.last_hessian_modification = B - H0
    variables.last_hessian_iterate_x = variables.x.copy()
    variables.last_hessian_iteration = int(variables.iter)
    variables.last_hessian_info = variables.store_hessian[-1].copy()
    variables.last_sqp_branch = variables.last_hessian_info["mode"]
    variables.last_step_size = float(step_size)


def solve_relax_stoch_SQP(prob, prop_prob, variables, hyper):
    variables.result_schema_version = 2
    variables.requested_iterations = hyper.max_iter
    variables.decay_var = hyper.decay_var
    variables.covariance_start_iteration = 2 * hyper.buffer_size

    for j in range(hyper.max_iter):
        if find_relaxing_param(prob, prop_prob, variables, hyper):
            return True
        if get_update_grad_hess(prob, prop_prob, variables, hyper):
            return True

        err, B = make_hess_pd(prob, prop_prob, variables, hyper)
        if err:
            return True
        err, d_xyz, d_dual_eq, d_dual_bound, B = solve_relax_sqp_subprob(
            B, prob, prop_prob, variables, hyper)
        if err:
            return True
        err, step_size = get_step_size(d_xyz, B, variables, hyper)
        if err:
            return True

        record_final_model(prob, prop_prob, variables, B, d_xyz, step_size)
        mode = variables.last_sqp_branch
        variables.hessian_mode_counts[mode] = variables.hessian_mode_counts.get(mode, 0) + 1
        # Only the latest model and scalar diagnostics every 100 steps are saved.
        variables.store_hessian[:] = variables.store_hessian[-1:]
        if update_vars(d_xyz, d_dual_eq, d_dual_bound, step_size, prop_prob, variables, hyper):
            return True

        variables.iter += 1
        if (j + 1) % 100 == 0:
            err, kkt, cont = cal_kkt_res_cont(prob, prop_prob, variables, hyper)
            if err:
                return True
            distance = np.linalg.norm(variables.x - variables.exact_sol)
            variables.store_kkt.append([kkt, cont, distance])
            info = variables.last_hessian_info
            variables.store_sqp_diagnostics.append([
                variables.iter, variables.relax,
                info["kappa"] if info["kappa"] is not None else np.nan,
                info["lambda_min"], info["lambda_max"], info["trials"],
                len(variables.store_qp_failures), float(variables.last_qp_found),
            ])
            print("finish {:d}-th iteration, KKT Residual is {:.3e}, feasibility is {:.3e}, "
                  "x_distance is {:.3e}, Hessian mode is {}.".format(
                      variables.iter, kkt, cont, distance, mode))

        if variables.iter == hyper.buffer_size:
            hyper.adaptive = False

    return False
