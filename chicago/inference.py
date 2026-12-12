import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm


FEATURE_NAMES = ("PM10", "PM2.5", "O3", "SO2", "Time", "Intercept")


def compute_inference(variables, hyper, names=FEATURE_NAMES, confidence=0.95,
                      active_threshold=None):
    """Local last-iterate inference conditional on the fixed fitting dataset.

    The target is the constrained empirical optimum.   """
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must lie between zero and one.")
    if not 0.5 < hyper.decay_grad < hyper.decay_var < 1.0:
        raise ValueError("This implementation uses eta=0.5 and requires 0.5 < b2 < b1 < 1.")
    required = ("last_hessian_used", "last_active_jacobian", "last_step_size",
                "last_lower_active", "last_upper_active", "n_cov")
    if any(not hasattr(variables, name) for name in required):
        raise ValueError("Missing inference statistics; rerun the Chicago fit.")
    if variables.n_cov < 2:
        raise ValueError("At least two gradient samples are required for covariance estimation.")

    x = np.asarray(variables.x, dtype=float).reshape(-1)
    n = len(x)
    if len(names) != n:
        raise ValueError("Coefficient names do not match the parameter dimension.")
    mean = np.asarray(variables.avg_grad_cov, dtype=float).reshape(n)
    second = np.asarray(variables.avg_grad_cov2, dtype=float).reshape(n, n)
    # Each accumulated observation is a batch mean, so this already estimates
    # the noise covariance for the chosen sample_size.
    grad_cov = second - np.outer(mean, mean)
    grad_cov = (grad_cov + grad_cov.T) / 2
    hessian = np.asarray(variables.last_hessian_used, dtype=float).reshape(n, n)
    hessian = (hessian + hessian.T) / 2
    jacobian = np.asarray(variables.last_active_jacobian, dtype=float).reshape(-1, n)
    lower = np.asarray(variables.last_lower_active, dtype=bool)
    upper = np.asarray(variables.last_upper_active, dtype=bool)
    expected_jacobian = np.vstack((-np.eye(n)[lower], np.eye(n)[upper]))
    if jacobian.shape != expected_jacobian.shape or not np.array_equal(jacobian, expected_jacobian):
        raise ValueError("Saved active bounds and the KKT Jacobian disagree.")
    if active_threshold is not None:
        if not np.isfinite(active_threshold) or active_threshold <= 0:
            raise ValueError("The final-iterate active threshold must be positive and finite.")
        lower = np.isclose(x, hyper.lb, atol=active_threshold, rtol=0.0)
        upper = np.isclose(x, hyper.ub, atol=active_threshold, rtol=0.0)
        jacobian = np.vstack((-np.eye(n)[lower], np.eye(n)[upper]))
    alpha = float(variables.last_step_size)
    if not all(np.isfinite(a).all() for a in (x, grad_cov, hessian, jacobian)):
        raise ValueError("Nonfinite estimates or covariance inputs.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("The actual final stepsize must be positive and finite.")
    tolerance = 1e-10 * max(1.0, np.linalg.norm(grad_cov, ord=2))
    if np.linalg.eigvalsh(grad_cov).min() < -tolerance:
        raise ValueError("The estimated gradient covariance is not positive semidefinite.")

    m = jacobian.shape[0]
    kkt = np.block([[hessian, jacobian.T], [jacobian, np.zeros((m, m))]])
    # Only the objective-gradient block carries noise. Solving against this
    # block avoids explicitly forming an inverse of the KKT matrix.
    sensitivity = np.linalg.solve(kkt, np.vstack((np.eye(n), np.zeros((m, n)))))
    omega = sensitivity @ grad_cov @ sensitivity.T
    omega = (omega + omega.T) / 2
    covariance = 0.5 * alpha * omega[:n, :n]
    if not np.isfinite(omega).all():
        raise ValueError("The KKT sandwich covariance contains nonfinite values.")

    active = lower | upper
    variances = np.diag(covariance)
    if np.any(variances[~active] <= 0):
        raise ValueError("A non-active coefficient has nonpositive estimated variance.")
    quantile = float(norm.ppf((1.0 + confidence) / 2.0))
    rows = []
    for j, name in enumerate(names):
        row = dict(variable=name, estimate=float(x[j]), standard_error=None,
                   ci_lower=None, ci_upper=None, p_value=None, log_p_value=None,
                   status="active_lower" if lower[j] else "active_upper" if upper[j] else "free")
        if not active[j]:
            se = float(np.sqrt(variances[j]))
            z = abs(x[j] / se)
            row.update(standard_error=se, ci_lower=float(x[j] - quantile * se),
                       ci_upper=float(x[j] + quantile * se),
                       p_value=float(2.0 * norm.sf(z)),
                       log_p_value=float(np.log(2.0) + norm.logsf(z)))
        rows.append(row)

    history = np.asarray(variables.active_set_history, dtype=bool).reshape(-1, 2 * n)
    # These diagnostics always describe actual QP active sets, even when the
    # requested inference rule uses a threshold on the final iterate instead.
    last_mask = np.concatenate((variables.last_lower_active, variables.last_upper_active))
    diagnostics = {
        "last_qp_stationarity_inf": variables.last_qp_stationarity_inf,
        "last_qp_endpoint": variables.last_qp_endpoint.tolist(),
        "last_qp_bound_dual": variables.last_qp_bound_dual.tolist(),
        "kkt_condition_number": float(np.linalg.cond(kkt)),
        "active_tolerance": hyper.active_tol,
        "active_history_length": len(history),
        "final_active_set_fraction": float(np.mean(np.all(history == last_mask, axis=1))),
        "active_set_changes": int(np.sum(np.any(history[1:] != history[:-1], axis=1))),
        "lower_active_frequencies": dict(zip(names, np.mean(history[:, :n], axis=0).tolist())),
    }
    return {
        "inference_target": "constrained empirical optimum conditional on the fixed dataset",
        "method": "last-iterate KKT sandwich; local asymptotic normal approximation",
        "p_value_method": "two-sided local Wald approximation for H0: coefficient = 0",
        "boundary_note": "Active coordinates have no ordinary Wald CI or p-value. Inactive-bound Wald tests are local approximations, not boundary-null-calibrated tests.",
        "coefficient_scale": "standardized covariates; unscaled intercept",
        "active_set_rule": "final QP endpoint" if active_threshold is None else "final-iterate distance to bound",
        "final_iterate_active_threshold": active_threshold,
        "confidence_level": confidence, "eta": 0.5, "actual_step_size": alpha,
        "iterations": variables.iter, "data_size": hyper.data_size,
        "sample_size": hyper.sample_size,
        "sampling_scheme": "iid uniform draws with replacement each iteration",
        "data_draws": variables.iter * hyper.sample_size,
        "gradient_covariance_samples": variables.n_cov,
        "gradient_covariance_unit": "batch-mean gradient",
        "gradient_covariance_data_draws": variables.n_cov * hyper.sample_size,
        "gradient_covariance": grad_cov.tolist(), "hessian_used": hessian.tolist(),
        "active_jacobian": jacobian.tolist(), "asymptotic_covariance": omega.tolist(),
        "coefficient_covariance": covariance.tolist(), "rows": rows,
        "diagnostics": diagnostics,
    }


def save_report(report, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    # Serialize first so nonfinite metadata cannot leave a partial JSON file.
    metadata = json.dumps(report, indent=2, allow_nan=False)
    with (directory / "full_sample_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    (directory / "full_sample_inference.json").write_text(metadata + "\n")


def print_report(report):
    print("\nSSQP last-iterate estimates (standardized covariates)")
    print("Target: constrained empirical optimum, conditional on the fixed dataset.")
    print("Local asymptotic inference; original-data sampling uncertainty is excluded.")
    if report.get("final_iterate_active_threshold") is not None:
        print("Inference active rule: final-iterate distance to bound <= {:g}.".format(
            report["final_iterate_active_threshold"]))
    print("n = {}, iterations = {}, eta = {}, actual stepsize = {:.9g}".format(
        report["data_size"], report["iterations"], report["eta"], report["actual_step_size"]))
    print("sample_size = {}, iid draws with replacement; {} total data draws.".format(
        report["sample_size"], report["data_draws"]))
    print("{:<12} {:>12} {:>12} {:>25} {:>13}  {}".format(
        "Variable", "Estimate", "SE", "{:.0%} CI".format(report["confidence_level"]),
        "Wald p (2s)", "Status"))
    for row in report["rows"]:
        if row["standard_error"] is None:
            se, interval, p_value = "--", "--", "--"
        else:
            se = "{:.6g}".format(row["standard_error"])
            interval = "[{:.6g}, {:.6g}]".format(row["ci_lower"], row["ci_upper"])
            p_value = "<1e-300" if row["p_value"] < 1e-300 else "{:.6g}".format(row["p_value"])
        print("{:<12} {:>12.6g} {:>12} {:>25} {:>13}  {}".format(
            row["variable"], row["estimate"], se, interval, p_value, row["status"]))
    d = report["diagnostics"]
    print("QP active-set diagnostic: final QP set appears in {:.1%} of the last {} QPs; {} changes.".format(
        d["final_active_set_fraction"], d["active_history_length"], d["active_set_changes"]))
    if d["active_set_changes"]:
        print("The active set changed in this tail; local-regime stabilization is not established.")
    print("Active-bound coefficients retain their actual last-iterate values; no Wald CI/p-value is reported.")

