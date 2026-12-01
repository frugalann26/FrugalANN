#!/usr/bin/env python3
from style import SYSTEMS, args, axes, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/query_performance.py')
workers = (8, 16, 32, 64, 128)
x = range(5)
fig = figure(176, 81)
for left, column, label, top, step in ((32, 'qps', 'Throughput\n(OP/s)', 6000, 2000), (115, 'latency_ms', 'Latency (ms)', 60, 20)):
    ax = axes(fig, left, 34, 57, 34)
    ax.tick_params(pad=2)
    tops = []
    for j, s in enumerate(SYSTEMS):
        ys = [value(data / 'query.tsv', column, dataset='qwen3-100m', config=s, workers=w, delta='') for w in workers]
        ax.bar([p + (j - 1.5) * .22 for p in x], ys, width=.22, color=SYSTEMS[s][1], linewidth=.3)
        tops += ys
    ax.set_xlim(-.5, 4.5)
    ax.set_xticks(x, workers)
    ax.tick_params(axis='x', length=0)
    ax.set_xticks([(a + b) / 2 for a, b in zip(x, x[1:])], minor=True)
    ax.tick_params(axis='x', which='minor', length=2)
    ax.set_xlabel('Query workers', labelpad=1)
    ax.set_ylabel(label, labelpad=2)
    yaxis(ax, fit(top, step, tops), step, short=column == 'qps')
legend(fig, patches(c for _, c, _ in SYSTEMS.values()), [n for n, _, _ in SYSTEMS.values()], x=(32 + 172) / 2 / 176,
       fontsize=7, handlelength=1, handletextpad=.3, columnspacing=.6)
save(fig, out / 'fig-query-performance.pdf', height=67)
