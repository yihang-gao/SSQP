"""Create the fixed reference inputs used by the inference runner."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "exact_solution_cutest")
    args = parser.parse_args()
    points = json.loads((ROOT / "reference_points.json").read_text())
    for problem, values in points.items():
        reference = np.asarray(values, dtype=float)
        path = args.output / problem / "variables.npy"
        if path.exists():
            existing = np.load(path, allow_pickle=True).item().x
            if not np.array_equal(existing, reference):
                raise ValueError("Existing reference differs from the fixed input: " + str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, SimpleNamespace(x=reference))
        print(problem, "reference ready")


if __name__ == "__main__":
    main()
