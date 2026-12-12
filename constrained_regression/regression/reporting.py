"""Read completed trajectories and write reproducible numerical reports."""
import csv
import json
from pathlib import Path

import numpy as np

from .inference import psgd_interval, ssqp_interval


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty report.')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize_case(folder):
    """Summarize coverage and interval lengths across repetitions."""
    folder = Path(folder)
    config = json.loads((folder/'config.json').read_text())
    completion = json.loads((folder/'completion.json').read_text())
    expected = config['repetitions']
    if (completion['status'] != 'complete' or completion['saved'] != expected
            or completion['failures'] != 0 or expected < 2):
        raise ValueError('Incomplete experiment: ' + str(folder))
    method = config['method']
    if method not in ('SSQP', 'PSGD'):
        raise ValueError('Unknown inference method.')
    summaries, intervals = [], []
    for k in config['checkpoints']:
        checkpoint = folder/('checkpoint_%d' % k)
        files = sorted(checkpoint.glob('rep_*.npz'))
        names = ['rep_%03d.npz' % rep for rep in range(1, expected+1)]
        if sorted(p.name for p in files) != sorted(names):
            raise ValueError('Missing/extra repetitions in ' + str(checkpoint))
        records = []
        for rep in range(1, expected+1):
            with np.load(checkpoint/('rep_%03d.npz' % rep), allow_pickle=False) as state:
                if (int(state['replication']) != rep or int(state['iterations']) != k
                        or int(state['seed']) != config['seed'] or str(state['method']) != method):
                    raise ValueError('Mismatched checkpoint metadata.')
                if (state['x'].shape != (config['dimension'],)
                        or not np.array_equal(state['mean'], config['contrast'])
                        or not np.array_equal(state['x_star'], config['x_star'])):
                    raise ValueError('Mismatched problem or contrast.')
                sample_field = 'inference_samples' if method == 'SSQP' else 'n_avg'
                start = config['inference_start'] if method == 'SSQP' else config['warmup_steps']
                if int(state[sample_field]) != k-start:
                    raise ValueError('Inconsistent inference sample count.')
                row = ssqp_interval(state) if method == 'SSQP' else psgd_interval(state)
                seconds = float(state['seconds'])
                if not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError('Invalid runtime.')
            records.append(dict(replication=rep, iterations=k, seconds=seconds, **row))
        lengths = np.array([r['ci_length'] for r in records])
        covered = sum(r['covered'] for r in records)
        summaries.append(dict(
            method=method, model=config['model'], dimension=config['dimension'],
            covariance=config['covariance'], correlation=config['correlation'],
            seed=config['seed'], iterations=k, repetitions=expected, covered=covered,
            coverage_rate_pct=100.*covered/expected,
            average_length=float(lengths.mean()), length_std=float(lengths.std(ddof=1)),
            mean_seconds=float(np.mean([r['seconds'] for r in records])),
            confidence=.95, length_std_ddof=1))
        intervals.extend(records)
    return summaries, intervals


def save_case_reports(folder):
    summaries, intervals = summarize_case(folder)
    write_csv(Path(folder)/'summary.csv', summaries)
    write_csv(Path(folder)/'intervals.csv', intervals)
    return summaries


def print_summary(rows):
    print('{:<5} {:<8} {:>3} {:<9} {:>4} {:>9} {:>10} {:>11} {:>13} {:>13}'.format(
        'Method', 'Model', 'd', 'Cov', 'r', 'Samples', 'Covered/N', 'Coverage(%)', 'CI avg length', 'CI length std'))
    for row in rows:
        print('{method:<5} {model:<8} {dimension:>3} {covariance:<9} {r:>4} '
              '{iterations:>9} {count:>10} {coverage_rate_pct:>11.2f} '
              '{average_length:>13.7g} {length_std:>13.7g}'.format(
                  r='-' if row['correlation'] is None else row['correlation'],
                  count='{}/{}'.format(row['covered'], row['repetitions']), **row))
