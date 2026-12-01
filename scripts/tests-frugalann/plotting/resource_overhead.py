#!/usr/bin/env python3
from style import args, value

data, out = args('plotting/resource_overhead.py')
QUERY = ('odinann', 'gps', 'sep', 'frugalann')
MIXED = ('odinann', 'frugalann')


def runs(column):
    return ([value(data / 'query.tsv', column, dataset='qwen3-100m', config=s, workers=64, delta='') for s in QUERY] +
            [value(data / 'mixed.tsv', column, config=s, insert_workers=16, query_workers=64) for s in MIXED])


ssd = ([value(data / 'footprint-qwen3-100m.tsv', 'gib', system=s) for s in QUERY] +
       [value(data / 'footprint-qwen3-50m.tsv', 'gib', system=s) for s in MIXED])
lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & \multicolumn{4}{c}{Query-only (100M)} & \multicolumn{2}{c}{Mixed (50M)} \\',
         r'\cmidrule(lr){2-5} \cmidrule(lr){6-7}', r' & Odin & GPS & Sep & \textbf{Ours} & Odin & \textbf{Ours} \\', r'\midrule',
         'Memory (GiB) & ' + ' & '.join('%.1f' % v for v in runs('rss_gib')) + r' \\',
         'SSD usage (GiB) & ' + ' & '.join('{:,.0f}'.format(v) for v in ssd) + r' \\',
         r'CPU usage (\%) & ' + ' & '.join('%.1f' % v for v in runs('cpu_util_pct')) + r' \\',
         r'\bottomrule', r'\end{tabular}']
out.mkdir(parents=True, exist_ok=True)
(out / 'table-resource-overhead.tex').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
