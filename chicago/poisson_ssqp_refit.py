"""Fit full and O3-excluded models on the same complete-case sample."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path

import numpy as np

from inference import FEATURE_NAMES, compute_inference, print_report, save_report
from optimizers.ssqp import solve_relax_stoch_SQP
from utils.setup_parameters import HyperParameters, Variables


SEED = 6
MAX_ITER = 10000
ACTIVE_THRESHOLD = 1e-4


def fit(features, target, names, sample_size=1):
    # Resetting the seed gives both models the same sampled row sequence.
    np.random.seed(SEED)
    hyper = HyperParameters(
        dim=features.shape[1], data=features, target=target,
        sample_size=sample_size, decay_grad=0.501, decay_var=0.751, decay_relax=0.5,
        adaptive=False, max_iter=MAX_ITER, random=False, repeat=1,
    )
    variables = Variables(hyper)
    if solve_relax_stoch_SQP(variables, hyper):
        raise RuntimeError("Chicago SSQP refit experiment failed.")
    report = compute_inference(variables, hyper, names=names,
                               active_threshold=ACTIVE_THRESHOLD)
    return variables, report


def run(sample_size=1, output_dir=None):
    os.chdir(Path(__file__).resolve().parent)
    raw = np.genfromtxt("data/chicago.csv", delimiter=",", skip_header=1)[:, 1:]
    data = raw[~np.isnan(raw).any(axis=1)]
    target = data[:, 0]
    features = data[:, 1:6]
    mean, std = features.mean(axis=0), features.std(axis=0)
    features = np.column_stack(((features - mean) / std, np.ones(len(data))))

    full_variables, full_report = fit(features, target, FEATURE_NAMES, sample_size)
    # The reduced model excludes only O3, regardless of the fitted active set.
    removed = [FEATURE_NAMES.index("O3")]
    keep = [j for j in range(len(FEATURE_NAMES)) if j not in removed]
    names = tuple(FEATURE_NAMES[j] for j in keep)
    reduced_variables, reduced_report = fit(features[:, keep], target, names, sample_size)

    if output_dir is None:
        output_dir = (Path("results/drop_o3") if sample_size == 1
                      else Path("results") / "batch_{}".format(sample_size) / "drop_o3")
    output = Path(output_dir)
    removed_names = [FEATURE_NAMES[j] for j in removed]
    specification = {
        "seed": SEED, "iterations_per_fit": MAX_ITER,
        "sample_size": full_report["sample_size"],
        "sampling_scheme": "iid uniform draws with replacement each iteration",
        "inference_active_threshold": ACTIVE_THRESHOLD,
        "model_rule": "exclude only O3; retain all other variables",
        "removed_variables": removed_names, "retained_variables": list(names),
        "complete_case_rows": len(data), "original_rows": len(raw),
        "same_sampled_rows_in_both_fits": True, "refit_count": 1,
        "inference_note": "Fixed-dataset inference.",
    }
    for stage, variables, report, columns in (
            ("full_model", full_variables, full_report, list(range(6))),
            ("reduced_model", reduced_variables, reduced_report, keep)):
        covariates = [j for j in columns if j < 5]
        report["preprocessing"] = {
            "missing_values": "rows with any missing value removed before either fit",
            "feature_order": [FEATURE_NAMES[j] for j in covariates],
            "feature_mean": mean[covariates].tolist(),
            "feature_std": std[covariates].tolist(),
            "random_seed": SEED, "solver": "quadprog",
        }
        report["model_specification"] = specification
        folder = output / stage
        save_report(report, folder)
        np.save(folder / "full_sample.npy", variables)
        print("\n{}: {}".format(stage, ", ".join(FEATURE_NAMES[j] for j in columns)))
        print_report(report)
    (output / "model_specification.json").write_text(json.dumps(specification, indent=2, allow_nan=False) + "\n")
    print("\nRemoved: {}. Refit performed once.".format(
        ", ".join(removed_names) if removed_names else "none"))
    print(specification["inference_note"])
    print("Saved both model reports and model specification under {}.".format(output))


def main():
    parser = argparse.ArgumentParser(description="Fit the full model and refit SSQP without O3.")
    parser.add_argument("--sample-size", type=int, default=1,
                        help="iid draws with replacement per update (default: 1)")
    parser.add_argument("--output-dir", type=Path,
                        help="directory for both model reports and model specification")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be a positive integer")
    run(sample_size=args.sample_size, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
