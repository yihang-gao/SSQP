import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path

import numpy as np

from inference import compute_inference, print_report, save_report
from optimizers.ssqp import solve_relax_stoch_SQP
from utils.setup_parameters import HyperParameters, Variables


def run(sample_size=1, output_dir=None):
    os.chdir(Path(__file__).resolve().parent)
    np.random.seed(6)
    data = np.genfromtxt("./data/chicago.csv", delimiter=",", skip_header=1)[:, 1:]
    data = data[~np.isnan(data).any(axis=1)]
    death = data[:, 0]
    features = data[:, [1, 2, 3, 4, 5]]
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0)
    features = (features - feature_mean) / feature_std
    n = len(features)
    features = np.column_stack((features, np.ones(n)))

    hyper = HyperParameters(
        dim=features.shape[1], data=features, target=death,
        sample_size=sample_size, decay_grad=0.501, decay_var=0.751, decay_relax=0.5,
        adaptive=False, max_iter=10000, random=False, repeat=1,
    )
    variables = Variables(hyper)
    if solve_relax_stoch_SQP(variables, hyper):
        raise RuntimeError("Full-sample Chicago SSQP fit failed.")

    report = compute_inference(variables, hyper, active_threshold=1e-4)
    report["preprocessing"] = {
        "missing_values": "rows with any missing value removed before standardization",
        "feature_order": ["PM10", "PM2.5", "O3", "SO2", "Time"],
        "feature_mean": feature_mean.tolist(), "feature_std": feature_std.tolist(),
        "random_seed": 6, "solver": "quadprog",
    }
    if output_dir is None:
        output_dir = (Path("results/full_model") if sample_size == 1
                      else Path("results") / "batch_{}".format(sample_size) / "full_model")
    output = Path(output_dir) / "full_sample.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, variables)
    save_report(report, output.parent)
    print_report(report)
    print("\nSaved full_sample.npy, full_sample_summary.csv, and full_sample_inference.json under {}.".format(output.parent))


def main():
    parser = argparse.ArgumentParser(description="Fit the Chicago model with SSQP.")
    parser.add_argument("--sample-size", type=int, default=1,
                        help="iid draws with replacement per update (default: 1)")
    parser.add_argument("--output-dir", type=Path,
                        help="directory for this fit's reports")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be a positive integer")
    run(sample_size=args.sample_size, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
