#!/usr/bin/env python3
from matplotlib import ticker

from style import args, axes, figure, fit, rows, save

data, out = args('plotting/pruning_comparison.py')
fig = figure(240, 74)
for left, target in ((31, '0.90'), (153, '0.95')):
    L = {(r['variant'], int(r['inserted'])): int(r['L']) for r in rows(data / 'growth.tsv', recall_target=target) if r['L']}
    x = sorted(i for v, i in L if v == 'Raw' and ('PQ', i) in L)
    y = [100 * (L['PQ', i] - L['Raw', i]) / L['Raw', i] for i in x]
    top = int(fit(5, 5, [abs(v) for v in y] or [0]))
    ax = axes(fig, left, 28, 82, 43, grid=False)
    ax.grid(axis='y', color='.85', linewidth=.4, linestyle=(0, (3, 2)))
    ax.axhline(0, color='.25', linewidth=.6, linestyle=(0, (3, 2)), zorder=2)
    ax.plot([i / 1e6 for i in x], y, color='#C00000', linewidth=.6, marker=None, zorder=3)
    ax.set(xlim=(0, 50), xticks=range(0, 51, 10), ylim=(-top - .5, top + .5), yticks=range(-top, top + 1, 5))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: '0' if v == 0 else ('%+.0f' % v).replace('-', '\N{MINUS SIGN}')))
    ax.set_xlabel('Inserted vectors (M)', labelpad=1.5)
    ax.set_ylabel('$L$ difference (%)', labelpad=2)
save(fig, out / 'fig-pruning-comparison.pdf')
