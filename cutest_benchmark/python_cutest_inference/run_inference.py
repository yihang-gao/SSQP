"""Run local CUTEst confidence-interval experiments with reproducible seeds."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

from utilts.setup_parameters import DEFAULT_RANDOM_SEED, HyperParameters, Variables


ROOT = Path(__file__).resolve().parent
TABLE_PROBLEMS = ("HS41", "HS65", "HS71", "HS81")

PROBLEM_SEED_INDICES = {'HS41': 1, 'HS65': 2, 'HS71': 4, 'HS81': 5}
NOISES = {
    "t3": ("t_distribution", 3), "t4": ("t_distribution", 4),
    "t5": ("t_distribution", 5), "t9": ("t_distribution", 9),
    "gaussian0": ("gaussian", 1.), "gaussian-1": ("gaussian", .1),
    "gaussian-2": ("gaussian", .01), "gaussian-4": ("gaussian", .0001),
}


def run_seed(master, noise, problem, replication):
    return int(np.random.SeedSequence([
        master, list(NOISES).index(noise), PROBLEM_SEED_INDICES[problem], replication,
    ]).generate_state(1)[0])


def result_folder(output, problem, noise):
    kind, level = NOISES[noise]
    suffix = "std{}".format(int(np.log10(level))) if kind == "gaussian" else "freedom{}".format(level)
    return Path(output) / problem / kind / suffix


def write_summary(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_diagnostics(path, variables):
    if not hasattr(variables, "last_hessian_used"):
        return
    np.savez_compressed(
        path,
        result_schema_version=variables.result_schema_version,
        hessian_unmodified=variables.last_hessian_unmodified,
        hessian_used=variables.last_hessian_used,
        hessian_modification=variables.last_hessian_modification,
        hessian_iterate_x=variables.last_hessian_iterate_x,
        hessian_iteration=variables.last_hessian_iteration,
        active_jacobian=variables.last_active_jacobian,
        augmented_eq_jacobian=variables.last_augmented_eq_jacobian,
        active_lower_indices=variables.last_active_lower,
        active_upper_indices=variables.last_active_upper,
        last_sqp_branch=variables.last_sqp_branch,
        last_qp_found=variables.last_qp_found,
        last_step_size=variables.last_step_size,
        seed=variables.seed,
        master_seed=variables.master_seed,
        initial_xyz=variables.initial_xyz,
        initial_augmented_residual=variables.initial_augmented_residual,
        initial_max_bound_violation=variables.initial_max_bound_violation,
        avg_grad_cov=variables.avg_grad_cov,
        avg_grad_cov2=variables.avg_grad_cov2,
        avg_hess_cov=variables.avg_hess_cov,
        covariance_sample_count=variables.cov_sample_count,
        diagnostics_every_100=np.asarray(variables.store_sqp_diagnostics, dtype=float).reshape(-1, 8),
    )


def run_experiment(problem, noise, max_iter=100000, repeat=200,
                   seed=DEFAULT_RANDOM_SEED, output=None, replication=None, resume=False):
    """Use a fresh process per replication; an explicit replication runs locally."""
    if max_iter < 100 or repeat < 1 or seed < 0:
        raise ValueError("Require max_iter >= 100, repeat >= 1 and seed >= 0.")
    if replication is not None and not 1 <= replication <= repeat:
        raise ValueError("replication must be between 1 and repeat.")
    noises = [noise] if noise in NOISES else [key for key, value in NOISES.items() if value[0] == noise]
    if not noises or problem not in TABLE_PROBLEMS:
        raise ValueError("Unknown inference problem or noise setting.")
    output = Path(output).resolve() if output is not None else ROOT / "results"
    if replication is None:
        return run_isolated_replications(problem, noises, max_iter, repeat, seed, output, resume)

    import pycutest
    from utilts.check import CheckRequirement, PropertyProblem, check
    from relax_stoch_SQP.relax_stoch_SQP import solve_relax_stoch_SQP
    from relax_stoch_SQP.useful_functions import initialize_cutest_at_exact_solution, cal_kkt_res_cont
    from draw_cutest_HS import interval_half_width

    prob = pycutest.import_problem(problem, drop_fixed_variables=True)
    np.random.seed(seed)
    if not check(prob, CheckRequirement(200, 200)):
        raise ValueError("CUTEst problem failed eligibility checks.")
    reference = np.load(ROOT / "exact_solution_cutest" / problem / "variables.npy", allow_pickle=True).item().x
    summaries = []

    for noise_key in noises:
        kind, level = NOISES[noise_key]
        folder = result_folder(output, problem, noise_key)
        folder.mkdir(parents=True, exist_ok=True)
        for replication in (replication,):
            started = time.monotonic()
            replication_seed = run_seed(seed, noise_key, problem, replication)
            prop = PropertyProblem(prob, seed=replication_seed)
            hyper = HyperParameters(
                200, 200, noise_type=kind,
                noi_std_grad_hess=[level, level] if kind == "gaussian" else [.1, .1],
                noi_stu_t_freed=[level, level] if kind == "t_distribution" else [4, 4],
                repeat=repeat, max_iter=max_iter, adaptive=False, average_from_start=True,
            )
            variables = Variables(prob, prop)
            variables.exact_sol = reference.copy()
            variables.seed = replication_seed
            variables.master_seed = seed
            variables.replication = replication
            variables.experiment_parameters = vars(hyper).copy()
            variables.completed = False
            summary = dict(problem=problem, noise=noise_key, replication=replication,
                           master_seed=seed, seed=replication_seed, status="failed",
                           requested_iterations=max_iter, parameters=vars(hyper).copy(),
                           inference_status="unavailable")
            stem = folder / (str(replication) + "th")
            with stem.with_suffix(".log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
                try:
                    # Screening and other replications cannot consume this run's stream.
                    np.random.seed(replication_seed)
                    initialize_cutest_at_exact_solution(prob, prop, variables, reference)
                    failed = solve_relax_stoch_SQP(prob, prop, variables, hyper)
                    metric_error, kkt, feasibility = cal_kkt_res_cont(prob, prop, variables, hyper)
                    if failed or metric_error or variables.iter != max_iter:
                        raise RuntimeError("SSQP did not complete the requested iterations with finite metrics.")
                    variables.completed = True
                    summary.update(status="completed", kkt=float(kkt), feasibility=float(feasibility))
                    try:
                        width = interval_half_width(variables)
                        summary.update(inference_status="valid", interval_length=2 * width,
                                       covered=bool(abs(np.mean(variables.x - reference)) <= width))
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        summary.update(inference_status="invalid", inference_error=str(exc))
                except Exception as exc:
                    summary["error"] = str(exc)
                    traceback.print_exc()
                finally:
                    summary.update(iterations=variables.iter,
                                   elapsed_seconds=time.monotonic() - started,
                                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                   (1 if sys.platform == "darwin" else 1024),
                                   covariance_sample_count=variables.cov_sample_count,
                                   hessian_mode_counts=variables.hessian_mode_counts,
                                   qp_retries=len(variables.store_qp_failures),
                                   qp_accepted_unsolved=sum(e["accepted_unsolved"] for e in variables.store_qp_failures),
                                   last_qp_found=getattr(variables, "last_qp_found", None))
                    np.save(stem.with_suffix(".npy"), variables)
                    save_diagnostics(str(stem) + "_sqp_diagnostics.npz", variables)
                    write_summary(stem.with_suffix(".json"), summary)
            summaries.append(summary)
            print("{} {} repetition {}/{}: {}, inference={}".format(
                problem, noise_key, replication, repeat, summary["status"], summary["inference_status"]), flush=True)
    return summaries


def run_isolated_replications(problem, noises, max_iter, repeat, seed, output, resume):
    """Bound native-library memory lifetime and reuse completed on-disk outcomes."""
    summaries = []
    for noise in noises:
        folder = result_folder(output, problem, noise)
        folder.mkdir(parents=True, exist_ok=True)
        kind, level = NOISES[noise]
        parameters = vars(HyperParameters(
            200, 200, noise_type=kind,
            noi_std_grad_hess=[level, level] if kind == "gaussian" else [.1, .1],
            noi_stu_t_freed=[level, level] if kind == "t_distribution" else [4, 4],
            repeat=repeat, max_iter=max_iter, adaptive=False, average_from_start=True,
        ))
        for replication in range(1, repeat + 1):
            stem = folder / (str(replication) + "th")
            summary_path = stem.with_suffix(".json")
            expected_seed = run_seed(seed, noise, problem, replication)
            previous = None
            if resume and summary_path.exists():
                previous = json.loads(summary_path.read_text())
                if (previous.get("seed") != expected_seed
                        or previous.get("master_seed") != seed
                        or previous.get("requested_iterations") != max_iter
                        or previous.get("parameters") != parameters):
                    raise ValueError("Existing result has a different configuration: " + str(summary_path))
                if previous.get("status") == "completed":
                    if (previous.get("iterations") != max_iter or not stem.with_suffix(".npy").exists()
                            or not Path(str(stem) + "_sqp_diagnostics.npz").exists()):
                        raise ValueError("Incomplete artifacts for completed result: " + str(summary_path))
                elif previous.get("status") != "failed":
                    raise ValueError("Unknown saved run status: " + str(summary_path))
               
                summaries.append(previous)
                print("REUSED {} {} repetition {}/{}: {}".format(
                    problem, noise, replication, repeat, previous["status"]), flush=True)
                continue

            command = [sys.executable, str(Path(__file__).resolve()),
                       "--problem", problem, "--noise", noise, "--repeat", str(repeat),
                       "--max-iter", str(max_iter), "--seed", str(seed), "--output", str(output),
                       "--replication", str(replication)]
            with Path(str(stem) + "_worker.log").open("w") as log:
                worker = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if worker.returncode == 0 and summary_path.exists():
                result = json.loads(summary_path.read_text())
            else:
                # A native crash may prevent the child from writing its normal failure record.
                result = dict(problem=problem, noise=noise, replication=replication,
                              master_seed=seed, seed=expected_seed, status="failed",
                              requested_iterations=max_iter, parameters=parameters,
                              inference_status="unavailable", iterations=0,
                              error="Replication process exited with code {} without a committed result".format(worker.returncode),
                              worker_exit_code=worker.returncode, qp_retries=0,
                              qp_accepted_unsolved=0, qp_event_counts_available=False)
                try:
                    partial = np.load(stem.with_suffix(".npy"), allow_pickle=True).item()
                except Exception:
                    partial = SimpleNamespace()
                partial.completed = False
                np.save(stem.with_suffix(".npy"), partial)
                write_summary(summary_path, result)
            summaries.append(result)
            print("{} {} repetition {}/{}: {}, inference={}".format(
                problem, noise, replication, repeat, result["status"], result["inference_status"]), flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=TABLE_PROBLEMS)
    parser.add_argument("--noise", required=True, choices=list(NOISES) + ["gaussian", "t_distribution"])
    parser.add_argument("--max-iter", type=int, default=100000)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--replication", type=int, help="Run only this 1-based replication in the current process")
    parser.add_argument("--resume", action="store_true", help="Reuse matching saved outcomes and run only missing replications")
    args = parser.parse_args()
    run_experiment(args.problem, args.noise, args.max_iter, args.repeat, args.seed, args.output,
                   replication=args.replication, resume=args.resume)


if __name__ == "__main__":
    main()
