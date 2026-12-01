#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DELTAS = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
DEPTHS = (10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 120, 150)
ANCHORS = ('centroid', 'pq')


def rate(count, n):
    return {'count': int(count), 'n': int(n), 'rate': float(count / n)}


def table(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, float_format='%.17g')


def main(dump, out):
    out.mkdir(parents=True)
    queries = pd.read_csv(dump / 'queries.tsv', sep='\t', float_precision='round_trip',
                          usecols=['query_row', 'anchor', 'delta', 'n_q', 'lower_member_failures',
                                   'upper_nonmember_failures', 'raw_reads', 'selection_error'])
    data = pd.read_csv(dump / 'candidates.tsv', sep='\t', dtype={'anchor': 'category'}, float_precision='round_trip',
                       usecols=['query_row', 'id', 'rank', 'anchor', 'exact', 'estimate', 'scale'])
    pools = queries.loc[queries.anchor == ANCHORS[0]].groupby('query_row').n_q.first()
    chosen = np.sort(pools.index.to_numpy())
    nq, pool_n = len(chosen), pools.loc[chosen].to_numpy()

    delta_rows, bin_rows = [], []
    results, cdf_exact = {}, {}
    data['relative_error'] = (data.estimate - data.exact) / data.exact
    data['relative_scale'] = data.scale / data.exact
    cuts = np.quantile(data.relative_scale, np.linspace(0, 1, 11))
    data['bin'] = np.minimum(np.searchsorted(cuts[1:-1], data.relative_scale, side='right'), 9)
    data['weight'] = 1.0 / data.groupby(['anchor', 'query_row'], observed=True).id.transform('size')
    for anchor in ANCHORS:
        group = data.loc[data.anchor == anchor].copy()
        anchor_queries = queries.loc[queries.anchor == anchor]
        anchor_delta = []
        for delta in DELTAS:
            q = anchor_queries.loc[np.isclose(anchor_queries.delta, delta, rtol=0, atol=1e-12)]
            q = q.set_index('query_row').loc[chosen]
            failure = int(((q.lower_member_failures + q.upper_nonmember_failures) > 0).sum())
            anchor_delta.append({'delta': delta, 'raw_reads_per_query': float(q.raw_reads.mean()),
                                 'initial_interval_failure': rate(failure, nq),
                                 'selection_error': rate(int(q.selection_error.sum()), nq)})
        top = group.loc[group['rank'] <= 10].copy()
        top['within_2pct'] = (top.relative_error.abs() <= 0.02).astype(float)
        fractions = top.groupby('query_row').within_2pct.mean().reindex(chosen).to_numpy()
        cdf_exact[anchor] = np.sort(top.relative_error.abs().to_numpy())
        group['e2'] = group.relative_error ** 2
        group['s2'] = group.relative_scale ** 2
        moments = group.groupby('query_row')[['e2', 's2']].mean().reindex(chosen).to_numpy()
        for b in range(10):
            part = group.loc[group.bin == b].copy()
            part['we2'] = part.weight * part.e2
            part['ws2'] = part.weight * part.s2
            sums = part.groupby('query_row')[['weight', 'we2', 'ws2']].sum().reindex(chosen, fill_value=0).to_numpy()
            total = sums.sum(axis=0)
            bin_rows.append({'anchor': anchor, 'bin': b, 'relative_scale_lower': float(cuts[b]),
                             'relative_scale_upper': float(cuts[b + 1]),
                             'queries_present': int(part.query_row.nunique()), 'candidates': len(part),
                             'sum_candidate_query_weights': float(total[0]),
                             'actual_rms': float(np.sqrt(total[1] / total[0])),
                             'predicted_rms': float(np.sqrt(total[2] / total[0])),
                             'rms_ratio': float(np.sqrt(total[1] / total[2]))})
        for rec in anchor_delta:
            f, e = rec['initial_interval_failure'], rec['selection_error']
            delta_rows.append({'anchor': anchor, 'delta': rec['delta'], 'n_queries': nq,
                               'interval_failure_count': f['count'], 'interval_failure_rate': f['rate'],
                               'selection_error_count': e['count'], 'selection_error_rate': e['rate'],
                               'raw_reads_per_query': rec['raw_reads_per_query']})
        results[anchor] = {'within_2pct': {'count': int(top.within_2pct.sum()), 'n_pairs': 10 * nq,
                                           'fraction': float(fractions.mean())},
                           'rms_ratio': float(np.sqrt(moments[:, 0].mean() / moments[:, 1].mean())),
                           'bin_rms_ratio_min': min(r['rms_ratio'] for r in bin_rows[-10:]),
                           'bin_rms_ratio_max': max(r['rms_ratio'] for r in bin_rows[-10:]), 'delta': anchor_delta}

    pq = data.loc[data.anchor == 'pq'].sort_values(['query_row', 'estimate', 'id']).copy()
    pq['score_rank'] = pq.groupby('query_row').cumcount() + 1
    members = pq.loc[pq['rank'] <= 10]
    zero = None
    for depth in DEPTHS:
        wrong = (members.score_rank > depth).groupby(members.query_row).sum().reindex(chosen)
        if int((wrong > 0).sum()) == 0:
            zero = depth
            break
    table(delta_rows, out / 'delta.csv')
    probability = np.arange(1, 10 * nq + 1, dtype=np.float64) / (10.0 * nq)
    np.savez_compressed(out / 'top10-cdf-exact.npz', **cdf_exact, cdf_probability=probability)
    table(bin_rows, out / 'rms-bins.csv')
    summary = {'queries': nq, 'candidates_per_anchor': int(pool_n.sum()), 'anchors': results,
               'fixed_depth_first_zero_error': zero}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: accuracy.py DIR OUT_DIR')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
