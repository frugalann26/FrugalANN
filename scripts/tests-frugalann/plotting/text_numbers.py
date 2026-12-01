#!/usr/bin/env python3
import json

from style import args, rows, value

data, out = args('plotting/text_numbers.py')
text = []
if (data / 'dims.tsv').exists():
    for r in sorted(rows(data / 'dims.tsv', config='odinann'), key=lambda r: int(r['dataset'].split('-d')[1])):
        text.append('Dimension %s: %.0f query/s at L %s (n %s)' % (r['dataset'].split('-d')[1], float(r['qps']), r['L'], r['n']))
if (data / 'query.tsv').exists() and rows(data / 'query.tsv', config='separate'):
    a, b = (value(data / 'query.tsv', 'qps', dataset='qwen3-100m', config=c, workers=64, delta='') for c in ('frugalann', 'separate'))
    text.append('Code placement: %.0f query/s with the codes in the records, %.0f with a separate file (%.1f%% less)'
                % (a, b, 100 * (1 - b / a)))
if (data / 'accuracy' / 'summary.json').exists():
    s = json.loads((data / 'accuracy' / 'summary.json').read_text())
    c, q = s['anchors']['centroid'], s['anchors']['pq']
    text.append('Distance error within 2%% over the exact top ten: %.1f%% of the candidates with the centroid anchor, %.1f%% '
                'with the PQ anchor' % (100 * c['within_2pct']['fraction'], 100 * q['within_2pct']['fraction']))
    text.append('Measured RMS error over the predicted scale in the ten bins: %.2f to %.2f with the centroid anchor, %.2f to '
                '%.2f with the PQ anchor' % (c['bin_rms_ratio_min'], c['bin_rms_ratio_max'], q['bin_rms_ratio_min'],
                                             q['bin_rms_ratio_max']))
    pq = {float(r['delta']): r for r in rows(data / 'accuracy' / 'delta.csv', anchor='pq')}[0.001]
    depth = s['fixed_depth_first_zero_error']
    reads = float(pq['raw_reads_per_query'])
    text.append('Fixed depth: zero selection errors first at depth %s; Top-k Resolution reads %.1f raw vectors per query '
                '(%.1f%% fewer), %s selection errors' % (depth, reads, 100 * (1 - reads / depth), pq['selection_error_count']))
    text.append('Initial interval failures at delta 1e-3: %s of %s queries (%.2f%%), %s of them selection errors'
                % (pq['interval_failure_count'], pq['n_queries'], 100 * float(pq['interval_failure_rate']),
                   pq['selection_error_count']))
out.mkdir(parents=True, exist_ok=True)
(out / 'text-numbers.txt').write_text('\n'.join(text) + '\n')
print('\n'.join(text))
