#!/usr/bin/env python3
from style import args, axes, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/baseline_io.py')
COLOCATED, ADJACENCY, RERANK = '#009644', '#002060', '#FFC000'
systems = ('odinann', 'gps', 'sep')


def io(s, column):
    return value(data / 'query-io.tsv', column, dataset='qwen3-100m', config=s, workers=64, delta='')


fig = figure(240, 64)
for left, unit, label, top, step, scale in ((23, 'requests', 'I/O requests / OP', 300, 100, 1),
                                            (104, 'kib', 'MiB / OP', 3, 1, 1 / 1024)):
    ax = axes(fig, left, 12, 53, 35)
    tops = []
    for x, s in enumerate(systems):
        if s == 'odinann':
            parts = ((io(s, unit + '_per_query'), COLOCATED),)
        else:
            parts = ((io(s, 'graph_%s_per_query' % unit), COLOCATED if s == 'gps' else ADJACENCY),
                     (io(s, 'rerank_%s_per_query' % unit), RERANK))
        bottom = 0
        for v, color in parts:
            ax.bar(x, v * scale, bottom=bottom, width=.6, color=color)
            bottom += v * scale
        tops.append(bottom)
    ax.set_xlim(-.6, 2.6)
    ax.set_xticks(range(3), ('Odin.', 'GPS', 'Sep'))
    ax.tick_params(axis='x', length=0, pad=4)
    yaxis(ax, fit(top, step, tops), step)
    ax.set_ylabel(label, labelpad=1)
ax = axes(fig, 185, 12, 53, 35)
qps = [value(data / 'query.tsv', 'qps', dataset='qwen3-100m', config=s, workers=64, delta='') for s in systems]
ax.bar(range(3), qps, width=.6, color='#A5A5A5')
ax.set_xlim(-.6, 2.6)
ax.set_xticks(range(3), ('Odin.', 'GPS', 'Sep'))
ax.tick_params(axis='x', length=0, pad=4)
yaxis(ax, fit(4000, 2000, qps), 2000, short=True)
ax.set_ylabel('query/s', labelpad=1)
legend(fig, patches((COLOCATED, ADJACENCY, RERANK), .5), ['Co-location', 'Adjacency-only', 'Reranking'], y=1 - 2 / 64,
       handlelength=1.4, columnspacing=1)
save(fig, out / 'fig-baseline-io.pdf', height=64)
