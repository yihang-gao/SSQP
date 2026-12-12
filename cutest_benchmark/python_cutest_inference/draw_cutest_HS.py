"""Report confidence-interval coverage and account for incomplete runs."""

import argparse
from pathlib import Path

import numpy as np


def interval_half_width(run):
    if getattr(run, "result_schema_version", None) != 2:
        raise ValueError("Old result format; regenerate with the full-space Hessian policy.")
    if not getattr(run, "completed", False) or run.iter != run.requested_iterations:
        raise ValueError("Incomplete replication.")
    if not getattr(run, "last_active_set_from_qp", False):
        raise ValueError("Missing final QP active set.")
    if run.cov_sample_count < 2:
        raise ValueError("Insufficient covariance samples.")

    n = run.x.size
    jacobian = np.asarray(run.last_active_jacobian, dtype=float)
    rows, dim = jacobian.shape
    hessian = np.asarray(run.last_hessian_used, dtype=float)
    if hessian.shape != (dim, dim) or n > dim:
        raise ValueError("Expected the full (x, slack) QP Hessian.")
    if not np.isfinite(hessian).all() or not np.isfinite(jacobian).all():
        raise ValueError("Nonfinite final QP model.")
    kkt = np.zeros((dim + rows, dim + rows))
    kkt[:dim, :dim] = hessian
    kkt[:dim, dim:] = jacobian.T
    kkt[dim:, :dim] = jacobian

    contrast = np.zeros(dim + rows)
    contrast[:n] = 1.0 / n
    sensitivity = np.linalg.solve(kkt, contrast)[:n]
    covariance = run.avg_grad_cov2 - np.outer(run.avg_grad_cov, run.avg_grad_cov)
    variance = float(sensitivity @ covariance @ sensitivity)
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("Invalid plug-in variance.")
    if not np.isfinite(run.last_step_size) or not 0 < run.last_step_size <= 1:
        raise ValueError("Invalid final stepsize.")
    if 0.5 < run.decay_var < 1:
        eta = 0.5
    elif run.decay_var == 1:
        eta = 1.0  # This implementation has stepsize coefficient iota_1 = 1.
    else:
        raise ValueError("Unsupported stepsize exponent for the normality formula.")
    return 1.96 * np.sqrt(eta * variance * run.last_step_size)


def summarize(folder, reference, repeat=200, max_iter=100000, seed=6):
    covered = []
    missing = failed = invalid = final_qp_unsolved = 0
    for i in range(1, repeat + 1):
        path = Path(folder) / (str(i) + "th.npy")
        if not path.exists():
            missing += 1
            continue
        run = np.load(path, allow_pickle=True).item()
        if not getattr(run, "completed", False):
            failed += 1
            continue
        try:
            if (getattr(run, "master_seed", None) != seed
                    or getattr(run, "requested_iterations", None) != max_iter):
                raise ValueError("Saved seed or iteration count does not match the requested table.")
            width = interval_half_width(run)
        except (ValueError, np.linalg.LinAlgError) as exc:
            invalid += 1
            print("{}: {}".format(path, exc))
            continue
        covered.append(abs(np.mean(run.x - reference.x)) <= width)
        final_qp_unsolved += int(not run.last_qp_found)

    return dict(requested=repeat, valid=len(covered), missing=missing, failed=failed,
                invalid_intervals=invalid, final_qp_unsolved=final_qp_unsolved,
                covrate_valid=float(np.mean(covered)) if covered else None)


def main():
    from run_inference import ROOT, TABLE_PROBLEMS, NOISES, result_folder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--problems", nargs="+", choices=TABLE_PROBLEMS, default=TABLE_PROBLEMS)
    args = parser.parse_args()
    for problem in args.problems:
        reference = np.load(ROOT / "exact_solution_cutest" / problem / "variables.npy", allow_pickle=True).item()
        if problem == "HS41":
            reference.x = np.array([2 / 3, 1 / 3, 1 / 3, 2.0])
        for noise in NOISES:
            result = summarize(result_folder(args.results, problem, noise), reference,
                               args.repeat, args.max_iter, args.seed)
            print(problem, noise, result)


if __name__ == "__main__":
    main()
