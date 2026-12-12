"""Run the 56 cases for either method, or 112 method/case combinations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

from regression.problem import experiment_cases
from regression.reporting import write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['SSQP', 'PSGD', 'both'], required=True)
    parser.add_argument('--workers', type=int, default=1, help='Concurrent case processes, one BLAS thread each.')
    parser.add_argument('--repeat', type=int, default=200)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.repeat < 2 or not 0 <= args.seed <= 2**32-1:
        parser.error('Require workers >= 1, repeat >= 2, and a 32-bit unsigned seed.')
    methods = ('SSQP', 'PSGD') if args.method == 'both' else (args.method,)
    root = args.out.resolve()
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Batch output directory exists; choose a new --out directory.')
    (root/'logs').mkdir()
    runner = Path(__file__).resolve().with_name('run_experiment.py')
    jobs = []
    for method in methods:
        for case in experiment_cases():
            relative = method + '/' + case['case']
            command = [sys.executable, '-u', str(runner), '--method', method,
                       '--model', case['model'], '--dim', str(case['dim']),
                       '--cov', case['covariance'], '--repeat', str(args.repeat),
                       '--seed', str(args.seed), '--out', str(root/relative)]
            if case['covariance'] != 'Identity':
                command += ['--r', str(case['r'])]
            jobs.append(dict(directory=relative, command=command))
    write_json(root/'batch.json', dict(methods=list(methods), repetitions=args.repeat,
               seed=args.seed, workers=args.workers, cases=[job['directory'] for job in jobs]))

    def run_job(job):
        log = root/'logs'/(job['directory'].replace('/', '_') + '.log')
        try:
            with log.open('w') as stream:
                result = subprocess.run(job['command'], stdout=stream, stderr=subprocess.STDOUT)
            return dict(case=job['directory'], returncode=result.returncode)
        except OSError as exc:
            return dict(case=job['directory'], returncode=-1, error=repr(exc))

    statuses = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            status = future.result()
            statuses.append(status)
            write_json(root/'progress.json', sorted(statuses, key=lambda s: s['case']))
            print(json.dumps(status), flush=True)
    failures = sum(s['returncode'] != 0 for s in statuses)
    write_json(root/'completion.json', dict(status='failed' if failures else 'complete',
               cases=len(jobs), failures=failures))
    if failures:
        raise SystemExit('Some cases failed; inspect the case logs. No combined report was produced.')
    rows = []
    for job in jobs:
        with (root/job['directory']/'summary.csv').open(newline='') as stream:
            rows.extend(csv.DictReader(stream))
    write_csv(root/'summary.csv', rows)
    print('Combined report:', root/'summary.csv')


if __name__ == '__main__':
    main()
