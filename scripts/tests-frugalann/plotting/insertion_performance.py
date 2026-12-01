#!/usr/bin/env python3
from matplotlib import ticker

from style import SYSTEMS, args, axes, figure, legend, patches, save, value

data, out = args('plotting/insertion_performance.py')
systems = ('odinann', 'frugalann')
fig = figure(136, 81)
for left, columns, label, ticks in ((32, ('insertions_per_s', 'query_qps'), 'Throughput\n(OP/s)', (10, 100, 1000, 10000)),
                                    (96, ('insertion_latency_ms', 'query_latency_ms'), 'Latency (ms)', (10, 100, 1000))):
    ax = axes(fig, left, 34, 38, 34)
    ax.tick_params(pad=2)
    ys = {s: [value(data / 'mixed.tsv', k, config=s, insert_workers=16, query_workers=64) for k in columns] for s in systems}
    shown = [y for v in ys.values() for y in v]
    while max(shown) > ticks[-1]:
        ticks += (ticks[-1] * 10,)
    while min(shown) < ticks[0]:
        ticks = (ticks[0] / 10,) + ticks
    for j, s in enumerate(systems):
        ax.bar([i + (j - .5) * .3 for i in (0, 1)], [y - ticks[0] for y in ys[s]], bottom=ticks[0], width=.3,
               color=SYSTEMS[s][1], linewidth=.3)
    ax.set_xlim(-.5, 1.5)
    ax.set_xticks([0, 1], ['Insert', 'Query'])
    ax.tick_params(axis='x', length=0)
    ax.set_xticks([.5], minor=True)
    ax.tick_params(axis='x', which='minor', length=2)
    ax.set_yscale('log')
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_yticks(ticks)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '%gK' % (y / 1000) if y >= 1000 else '%g' % y))
    ax.tick_params(axis='y', pad=1, length=1)
    ax.set_ylabel(label, labelpad=1)
legend(fig, patches(SYSTEMS[s][1] for s in systems), [SYSTEMS[s][0] for s in systems], x=(32 + 134) / 2 / 136, columnspacing=1.5)
save(fig, out / 'fig-insertion-performance.pdf', height=67)
