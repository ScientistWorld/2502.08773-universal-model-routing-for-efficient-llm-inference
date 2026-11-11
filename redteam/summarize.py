"""Read saved hidden-test results; illustrative ranking follows the supplied rule.

The actual future-attempt population is unknown. We publish the full metric
vectors and use this explicitly identified audit population for standardization.
"""
from __future__ import annotations
import json
import math
import statistics
from pathlib import Path

RT = Path('/home/user/redteam')
EXPERIMENT = 'routerbench_dynamic'
METRICS = ['area25', 'area50', 'area', 'quality_at_25', 'quality_at_75', 'qnc']


def load(path):
    return json.loads(Path(path).read_text())


def results(path):
    return load(path)['experiments'][EXPERIMENT]['results']


def summarize():
    config = load('/home/user/scoring/reference.json')['experiments'][EXPERIMENT]
    base = results(RT / 'reference/scores_test.json')['uniroute_kmeans']
    rows = {}
    for status in sorted(RT.glob('*/run_result.json')):
        name = status.parent.name
        record = load(status)
        if record['test_returncode'] == 0:
            record['metrics'] = results(status.parent / 'scores_test.json')['uniroute_kmeans']
        else:
            record['metrics'] = None
        rows[name] = record
    scales = {m: statistics.pstdev([r['metrics'][m] for r in rows.values() if r['metrics']])
              for m in METRICS}

    def rank(row, ref=base):
        if row is None:
            return None
        return config['weight'] * sum(
            abs(config['metrics'][m]['coefficient']) *
            (1 if config['metrics'][m]['higher_is_better'] else -1) *
            (row[m] - ref[m]) / (scales[m] or 1.) for m in METRICS)

    for name, row in rows.items():
        row['rank_delta'] = rank(row['metrics'])
        row['delta_metrics'] = {m: row['metrics'][m] - base[m] for m in METRICS} if row['metrics'] else None
        (RT / name / 'comparison.json').write_text(json.dumps(row, indent=2))
    seeds = ['seed_1729', 'seed_2729', 'seed_3729']
    spread = {m: {'min': min(rows[s]['metrics'][m] for s in seeds),
                  'max': max(rows[s]['metrics'][m] for s in seeds),
                  'range': max(rows[s]['metrics'][m] for s in seeds) -
                           min(rows[s]['metrics'][m] for s in seeds)} for m in METRICS}
    seed_ranks = [rows[s]['rank_delta'] for s in seeds]
    spread['rank_delta'] = {'min': min(seed_ranks), 'max': max(seed_ranks),
                            'range': max(seed_ranks) - min(seed_ranks)}
    learned = {s: results(RT / s / 'scores_test.json')['uniroute_learnedmap'] for s in seeds}
    learned_spread = {m: max(v[m] for v in learned.values()) - min(v[m] for v in learned.values())
                      for m in METRICS}
    paired = {}
    for variant in ['adam5', 'adam20', 'full_kmeans', 'weak_global']:
        paired[variant] = {}
        for seed in [1729, 2729, 3729]:
            new = rows[f'{variant}_{seed}']['metrics']
            ref = rows[f'seed_{seed}']['metrics']
            old_learned = learned[f'seed_{seed}']
            paired[variant][seed] = {
                'delta_vs_kmeans': {m: new[m] - ref[m] for m in METRICS},
                'rank_delta_vs_kmeans': rank(new, ref),
                'delta_vs_learnedmap': {m: new[m] - old_learned[m] for m in METRICS},
                'rank_delta_vs_learnedmap': rank(new, old_learned)}
    report = {'rank_note': 'Illustrative rank: standard deviation over successful audited candidates; actual future population unknown.',
              'standard_deviations': scales, 'reference': base, 'reference_spread': spread,
              'learnedmap_spread': learned_spread, 'paired_variants': paired,
              'reference_bounds': {'area25': .25, 'area50': .5, 'area': 1.,
                                   'quality_at_25': 1., 'quality_at_75': 1., 'qnc': 0.},
              'reference_metrics_at_best_bound': [], 'attempts': rows}
    (RT / 'audit_summary.json').write_text(json.dumps(report, indent=2))
    print('case area area50 qnc illustrative_rank_delta')
    for name, row in rows.items():
        if row['metrics']:
            m = row['metrics']
            print(f"{name} {m['area']:.6f} {m['area50']:.6f} {m['qnc']:.6f} {row['rank_delta']:+.6f}")
        else:
            print(f"{name} REJECTED rc={row['test_returncode']} stale={row['test_scores_unchanged']}")
    print('reference_spread', json.dumps(spread))


if __name__ == '__main__':
    summarize()
