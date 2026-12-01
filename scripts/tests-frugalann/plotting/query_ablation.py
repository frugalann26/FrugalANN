#!/usr/bin/env python3
from style import STAGES, args, axes, bars, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/query_ablation.py')
CELLS = ('odinann', 'vd', 'vd', 'cp', 'tkr', 'frugalann')
fig = figure(194, 82)
for left, name, column, label, top, step, scale in ((33, 'query.tsv', 'qps', 'Throughput\n(OP/s)', 6000, 2000, 1),
                                                     (123, 'query-io.tsv', 'kib_per_query', 'Volume (MiB)', 3, 1, 1 / 1024)):
    ax = axes(fig, left, 21, 62, 36)
    values = [value(data / name, column, dataset='qwen3-100m', config=c, workers=64, delta='') * scale for c in CELLS]
    bars(ax, values, [c for _, c in STAGES])
    yaxis(ax, fit(top, step, values), step, short=step >= 1000)
    ax.set_ylabel(label, labelpad=2)
legend(fig, patches((c for _, c in STAGES), .5), [n for n, _ in STAGES], x=(33 + 185) / 2 / 194, ncol=3, handlelength=1.5,
       columnspacing=1.5)
save(fig, out / 'fig-query-ablation.pdf')
