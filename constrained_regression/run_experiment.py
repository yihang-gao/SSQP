"""Run one regression case and report confidence intervals and coverage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from importlib.metadata import version

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import numpy as np

from regression.problem import (BM_EXPONENT, CHECKPOINTS, HORIZONS, RegressionProblem,
                                experiment_cases)
from regression.reporting import print_summary, save_case_reports, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['SSQP', 'PSGD'], required=True)
    parser.add_argument('--model', choices=['linear', 'logistic'], required=True)
    parser.add_argument('--dim', type=int, choices=[5, 10, 20, 30], required=True)
    parser.add_argument('--cov', choices=['Identity', 'Toeplitz', 'EquiCorr'], default='Identity')
    parser.add_argument('--r', type=float, default=None, help='Required for Toeplitz/EquiCorr; omitted for Identity.')
    parser.add_argument('--repeat', type=int, default=200)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeat < 2:
        parser.error('--repeat must be at least two for the CI-length sample standard deviation.')
    if not 0 <= args.seed <= 2**32-1:
        parser.error('--seed must be an integer in [0, 2**32-1].')
    if args.cov != 'Identity' and args.r is None:
        parser.error('--r is required for Toeplitz and EquiCorr.')
    r = .1 if args.cov == 'Identity' else args.r
    if args.cov == 'Identity' and args.r is not None:
        parser.error('Identity has no correlation parameter; omit --r.')
    try:
        problem = RegressionProblem(args.model, args.dim, args.cov, r,
                                    cached_sampling=args.method == 'PSGD')
    except ValueError as exc:
        parser.error(str(exc))
    if args.method == 'SSQP':
        from regression.ssqp import solve
    else:
        from regression.psgd import solve
    case = next(c['case'] for c in experiment_cases() if
                (c['model'], c['dim'], c['covariance'], c['r']) ==
                (args.model, args.dim, args.cov, r))
    source = Path(__file__).resolve().parent
    output = (args.out or source/'results'/args.method/case).resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Output directory exists; choose a new --out directory.')
    horizon, checkpoints = HORIZONS[args.method], CHECKPOINTS[args.method]
    source_files = list(source.glob('*.py')) + list((source/'regression').glob('*.py'))
    config = dict(
        method=args.method, model=args.model, dimension=args.dim,
        covariance=args.cov, correlation=None if args.cov == 'Identity' else r,
        repetitions=args.repeat, seed=args.seed, iterations=horizon, checkpoints=list(checkpoints),
        seed_policy='MT19937 seeded once per case; continuous stream across repetitions',
        initialization='1/d', regularization=0., constraints='0 <= x <= 1; sum(x)=1',
        contrast=problem.mean.tolist(), x_star=problem.x_star.tolist(),
        covariate_mean=problem.mean.tolist(), noise_std=1.,
        warmup_steps=problem.warmup_steps, inference_start=problem.inference_start if args.method == 'SSQP' else problem.warmup_steps,
        stepsize='0.01 during warmup; min(0.01, (k-25000)**(-0.751)) afterward',
        confidence=.95, blas_threads=1,
        timing='cumulative seconds per repetition; excludes checkpoint writing/reporting and final CI summaries',
        sampler='cached NumPy SVD' if args.method == 'PSGD' else 'numpy.random.multivariate_normal',
        python_version=sys.version,
        package_versions={name: version(name) for name in ('numpy', 'scipy', 'quadprog', 'qpsolvers', 'proxsuite')},
        source_sha256={str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(source_files)})
    if args.method == 'SSQP':
        config.update(gradient_weight='0.05 during warmup; min(0.05, (k-25000)**(-0.501)) afterward',
                      gradient_transition='retain average', hessian_transition='reset to I after warmup',
                      hessian_modification_stop=problem.hess_modification_steps,
                      hessian_eigenvalue_bounds=[problem.min_eig, problem.max_eig],
                      inference_hessian='avg_hess_cov', active_tolerance=1e-4,
                      main_qp='native quadprog; corrected-Hessian retry then ProxQP on failure',
                      feasibility_qp='ProxQP', inference='last iterate; eta=0.5')
    else:
        config.update(inference='post-warmup average; online overlapping batch means',
                      bm_exponent=BM_EXPONENT, bm_constant=1.,
                      bm_boundaries='a_1=1; a_m=floor(m**p), m>=2')
    write_json(output/'config.json', config)
    folders = {k: output/('checkpoint_%d' % k) for k in checkpoints}
    for folder in folders.values():
        folder.mkdir()
    saved = {k: 0 for k in checkpoints}
    np.random.seed(args.seed)
    started = time.perf_counter()
    for rep in range(1, args.repeat+1):
        rep_started, io_seconds = time.perf_counter(), 0.

        def checkpoint_callback(state):
            nonlocal io_seconds
            timestamp = time.perf_counter()
            seconds = timestamp-rep_started-io_seconds
            k = state['iterations']
            path = folders[k]/('rep_%03d.npz' % rep)
            temporary = path.with_suffix('.npz.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, **state, replication=rep, method=args.method,
                                    seed=args.seed, seconds=seconds)
            temporary.replace(path)
            saved[k] += 1
            io_seconds += time.perf_counter()-timestamp

        try:
            solve(problem, horizon, checkpoints, checkpoint_callback)
        except Exception as exc:
            write_json(output/'failure.json', dict(status='failed', replication=rep,
                       error=repr(exc), saved_per_checkpoint=saved))
            raise
        print(json.dumps(dict(case=case, method=args.method, replication=rep,
                              repetitions=args.repeat, status='complete')), flush=True)
    if any(n != args.repeat for n in saved.values()):
        raise RuntimeError('Missing output checkpoints.')
    write_json(output/'completion.json', dict(status='complete', saved=args.repeat,
               failures=0, saved_per_checkpoint=saved, seconds=time.perf_counter()-started))
    summaries = save_case_reports(output)
    print_summary(summaries)
    print('Reports:', output)


if __name__ == '__main__':
    main()
