"""Run CUTEst performance experiments for one noise setting."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import gzip
import json
from pathlib import Path
import time
import traceback

import numpy as np

from utilts.setup_parameters import DEFAULT_RANDOM_SEED, HyperParameters, Variables


PROBLEMS = [
    "HS32", "HS41", "HS65", "HS68", "HS71", "HS81", "HS107", "BT13",
    "HS113", "GENHS28", "GOULDQP1", "HAIFAS", "FCCU", "DISC2", "GOFFIN",
    "HIMMELBK", "POLAK3", "ZECEVIC3", "ZY2", "MISTAKE",
]

NOISES = {
    "t3": ("t_distribution", 3), "t4": ("t_distribution", 4),
    "t5": ("t_distribution", 5), "t9": ("t_distribution", 9),
    "gaussian0": ("gaussian", 1.), "gaussian-1": ("gaussian", .1),
    "gaussian-2": ("gaussian", .01), "gaussian-4": ("gaussian", .0001),
}


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_seed(master, noise, problem, replication):
    return int(np.random.SeedSequence([
        master, list(NOISES).index(noise), PROBLEMS.index(problem), replication,
    ]).generate_state(1)[0])


def finite_float(value):
    return float(value) if value is not None and np.isfinite(value) else None


def run_one(args, problem, replication, directory):
    import pycutest
    from utilts.check import CheckRequirement, PropertyProblem, check
    from relax_stoch_SQP.relax_stoch_SQP import solve_relax_stoch_SQP
    from relax_stoch_SQP.useful_functions import cal_kkt_res_cont

    stem = "{}-{}th".format(problem, replication)
    summary_path = directory / (stem + ".json")
    result_path = directory / (stem + ".npy.gz")
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous["status"] == "completed" and result_path.exists():
            return previous
        if not args.retry_failed:
            return previous

    kind, level = NOISES[args.noise]
    seed = run_seed(args.seed, args.noise, problem, replication)
    result = dict(noise=args.noise, noise_type=kind, noise_parameter=level,
                  problem=problem, replication=replication, master_seed=args.seed,
                  seed=seed, requested_iterations=args.max_iter,
                  min_eig=args.min_eig, max_eig=args.max_eig,
                  kappa_max=args.kappa_max, qp_retry_min_eig=args.qp_retry_min_eig,
                  qp_failure_policy="retry_current_hessian_then_accept_finite", status="failed")
    variables = None
    start = time.monotonic()
    with (directory / (stem + ".log")).open("w") as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                prob = pycutest.import_problem(problem, drop_fixed_variables=True)
                # Keep the problem-screening random stream separate from the solver.
                np.random.seed(seed)
                if not check(prob, CheckRequirement(200, 200)):
                    raise RuntimeError("CUTEst problem failed the original eligibility checks")
                prop = PropertyProblem(prob, seed=seed)
                hyper = HyperParameters(
                    200, 200, noise_type=kind,
                    noi_std_grad_hess=[level, level] if kind == "gaussian" else [.1, .1],
                    noi_stu_t_freed=[level, level] if kind == "t_distribution" else [4, 4],
                    decay_var=.751, decay_relax=.5, adaptive=True,
                    repeat=args.repeat, max_iter=args.max_iter,
                    min_eig=args.min_eig, max_eig=args.max_eig,
                    hess_kappa_max=args.kappa_max,
                    qp_retry_min_eig=args.qp_retry_min_eig,
                    record_gradient_error=getattr(args, "record_gradient_error", False),
                )
                np.random.seed(seed)
                variables = Variables(prob, prop)
                failed = solve_relax_stoch_SQP(prob, prop, variables, hyper)
                metric_error, kkt, feasibility = cal_kkt_res_cont(prob, prop, variables, hyper)
                history = np.asarray(variables.store_kkt, dtype=float).reshape(-1, 2)
                hess = variables.store_hessian
                spectral_ok = bool(hess) and all(
                    args.min_eig - 1e-9 <= h["lambda_min"]
                    and h["lambda_max"] <= args.max_eig + 1e-9
                    and h["trials"] <= hyper.hess_max_trials
                    and (h["kappa"] is None or 0 <= h["kappa"] <= args.kappa_max)
                    for h in hess
                )
                state_ok = all(np.isfinite(getattr(variables, key)).all()
                               for key in ("xyz", "dual_eq", "dual_bound"))
                completed = bool(
                    not failed and not metric_error and state_ok and spectral_ok
                    and variables.iter == args.max_iter
                    and len(history) == args.max_iter // 100
                    and np.isfinite(history).all()
                    and kkt is not None and feasibility is not None
                    and np.isfinite([kkt, feasibility]).all()
                )
                if hyper.record_gradient_error:
                    errors = np.asarray(variables.err_grad[1:], dtype=float)
                    gradient_ok = bool(len(errors) == args.max_iter - hyper.buffer_size
                                       and np.isfinite(errors).all())
                    completed = completed and gradient_ok
                    result.update(gradient_records=len(errors),
                                  gradient_recording_checks_passed=gradient_ok,
                                  warmup_iterations=hyper.buffer_size,
                                  decay_grad=hyper.decay_grad, decay_var=hyper.decay_var)
                result.update(
                    status="completed" if completed else "failed", iterations=variables.iter,
                    n=int(prob.n), m=int(prob.m), final_kkt=finite_float(kkt),
                    final_feasibility=finite_float(feasibility),
                    min_recorded_kkt=finite_float(history[:, 0].min()) if len(history) else None,
                    min_recorded_feasibility=finite_float(history[:, 1].min()) if len(history) else None,
                    metric_records=len(history), spectral_checks_passed=spectral_ok,
                    hessian_modes=dict(Counter(h["mode"] for h in hess)),
                    hessian_reasons=dict(Counter(h["reason"] for h in hess)),
                    final_box_violation=float(np.linalg.norm(
                        np.maximum(prop.xl - variables.x, 0.)
                        + np.maximum(variables.x - prop.xu, 0.))),
                )
                if not completed:
                    result["error"] = "Solver or completion/finite-value/spectral checks failed; see log"
                # Plain CSV enables metric analysis without importing pickled classes.
                np.savetxt(directory / (stem + "-metrics.csv"),
                           np.column_stack((100 * np.arange(1, len(history) + 1), history)),
                           delimiter=",", header="iteration,kkt,feasibility", comments="",
                           fmt=["%d", "%.17g", "%.17g"])
            except Exception as error:
                traceback.print_exc()
                result["error"] = repr(error)
                if variables is not None:
                    result["iterations"] = variables.iter
            finally:
                if variables is not None:
                    if getattr(args, "record_gradient_error", False):
                        errors = np.asarray(variables.err_grad[1:], dtype=float)
                        first = args.max_iter // 10
                        # Record zero-based post-warmup indices;
                        # also retain the corresponding one-based solver iteration.
                        with gzip.open(directory / (stem + "-gradient-error.csv.gz"), "wt") as stream:
                            np.savetxt(stream, np.column_stack((
                                first + 1 + np.arange(len(errors)),
                                np.arange(len(errors)), errors)), delimiter=",",
                                header="iteration,post_warmup_index,gradient_error", comments="",
                                fmt=["%d", "%d", "%.17g"])
                    events = getattr(variables, "store_qp_failures", [])
                    result.update(qp_retries=len(events),
                                  qp_unsolved_accepted=sum(e["accepted_unsolved"] for e in events),
                                  qp_retry_without_usable_arrays=sum(not e["continued"] for e in events))
                    write_json(directory / (stem + "-qp-failures.json"), events)
                    # Preserve all final variables and both histories;
                    # Compress Hessian histories to reduce output size.
                    tmp = result_path.with_suffix(".gz.tmp")
                    with gzip.open(tmp, "wb", compresslevel=3) as stream:
                        np.save(stream, variables)
                    tmp.replace(result_path)
    result["elapsed_seconds"] = time.monotonic() - start
    write_json(summary_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", required=True, choices=NOISES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=PROBLEMS)
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--min-eig", type=float, default=.001)
    parser.add_argument("--max-eig", type=float, default=1000.)
    parser.add_argument("--kappa-max", type=float, default=20.)
    parser.add_argument("--qp-retry-min-eig", type=float, default=.1)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--record-gradient-error", action="store_true",
                        help="Record every post-warmup averaged-gradient error for the trajectory plots")
    args = parser.parse_args()
    if args.max_iter < 100 or args.repeat < 1 or args.seed < 0:
        parser.error("Require max-iter >= 100, repeat >= 1 and seed >= 0")
    directory = args.output / args.noise
    directory.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items()
              if key not in ("output", "retry_failed")}
    config.update(metric_interval=100,
                  qp_failure_policy="retry_current_hessian_then_accept_finite",
                  seed_protocol="SeedSequence([master_seed, noise_index, problem_index, replication_1based])",
                  metric_definition="Exact original-x Lagrangian gradient norm; original nonlinear constraint violation norm",
                  boxplot_statistics=["final", "minimum_of_recorded_metrics_separately"])
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Existing configuration differs; use a new output directory")
    write_json(config_path, config)
    results = []
    for problem in args.problems:
        for replication in range(1, args.repeat + 1):
            write_json(directory / "progress.json", dict(
                status="running", current_problem=problem, current_replication=replication,
                processed=len(results), total=len(args.problems) * args.repeat))
            result = run_one(args, problem, replication, directory)
            results.append(result)
            write_json(directory / "summary.json", results)
            print(json.dumps(result, allow_nan=False), flush=True)
    failed = sum(row["status"] != "completed" for row in results)
    write_json(directory / "progress.json", dict(
        status="completed" if not failed else "completed_with_failures",
        processed=len(results), total=len(results), failed=failed))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
