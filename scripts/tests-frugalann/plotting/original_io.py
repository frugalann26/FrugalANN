#!/usr/bin/env python3
from style import SYSTEMS, args, axes, bars, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/original_io.py')
fig = figure(150, 55)
for left, column, label, top, step, scale in ((25, 'raw_reads_per_query', 'Vectors', 150, 50, 1),
                                              (78, 'requests_per_query', 'I/O requests', 300, 100, 1),
                                              (123, 'kib_per_query', 'Volume (MiB)', 3, 1, 1 / 1024)):
    ax = axes(fig, left, 6, 25, 36)
    values = [value(data / 'query-io.tsv', column, dataset='qwen3-100m', config=s, workers=64, delta='') * scale for s in SYSTEMS]
    bars(ax, values, [c for _, c, _ in SYSTEMS.values()])
    yaxis(ax, fit(top, step, values), step)
    ax.set_ylabel(label, labelpad=2)
legend(fig, patches((c for _, c, _ in SYSTEMS.values()), .5), [n for n, _, _ in SYSTEMS.values()], y=1 - 2 / 55,
       handlelength=1, handletextpad=2 / 7, columnspacing=.8)
save(fig, out / 'fig-original-io.pdf', height=55)
