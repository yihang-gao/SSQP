"""Recompute CI endpoints, coverage and length summaries without rerunning optimization."""
import argparse
import json
import os
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

from regression.reporting import print_summary, save_case_reports, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+', help='Completed case directories or run_all.py output roots.')
    args = parser.parse_args()
    for root in args.folders:
        if (root/'batch.json').exists():
            manifest = json.loads((root/'batch.json').read_text())
            rows = []
            for relative in manifest['cases']:
                rows.extend(save_case_reports(root/relative))
            write_csv(root/'summary.csv', rows)
        else:
            rows = save_case_reports(root)
        print_summary(rows)


if __name__ == '__main__':
    main()
