#!/usr/bin/env python3
from style import args, axes, figure, fit, legend, lines, patches, rows, save, yaxis

data, out = args('plotting/dimension_cost.py')
pts = sorted(rows(data / 'dims.tsv', config='odinann'), key=lambda r: int(r['dataset'].split('-d')[1]))
x = range(len(pts))
qps = [float(r['qps']) for r in pts]
reads = [float(r['read_kib_per_expansion']) for r in pts]
line = dict(color='black', marker='o', markersize=3, markerfacecolor='white', markeredgewidth=.6)
fig = figure(240, 66)
ax = axes(fig, 34, 21, 178, 30)
ax.bar(x, qps, width=.6, color='#A6A6A6', linewidth=.3)
ax.set_xlim(-.5, len(pts) - .5)
ax.set_xticks(x, ['{:,}'.format(int(r['dataset'].split('-d')[1])) for r in pts])
ax.tick_params(axis='x', length=0, pad=2)
ax.tick_params(axis='y', pad=2)
ax.set_xlabel('Dimension', labelpad=1)
ax.set_ylabel('Throughput\n(OP/s)', labelpad=2)
yaxis(ax, fit(20000, 5000, qps), 5000, short=True)
right = ax.twinx()
right.plot(x, reads, **line)
right.tick_params(axis='y', pad=2)
right.set_ylabel('Read size\n(KiB)', labelpad=1)
yaxis(right, fit(25, 5, reads), 5)
for spine in right.spines.values():
    spine.set_visible(False)
legend(fig, patches(['#A6A6A6'], .3) + lines([line]), ['Throughput', 'Read size'], x=123 / 240, y=1 - 1 / 66, fontsize=7,
       handletextpad=.5, columnspacing=1.5)
save(fig, out / 'fig-dimension-cost.pdf', height=66)
