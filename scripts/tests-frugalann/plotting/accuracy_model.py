#!/usr/bin/env python3
import numpy as np

from style import args, axes, figure, legend, lines, rows, save, yaxis

data, out = args('plotting/accuracy_model.py')
ANCHORS = (('centroid', 'RaBitQ', '#00B0F0', '--', 's'), ('pq', 'PQ-Anchored Refiner', '#C00000', '-', 'o'))
cdf = np.load(data / 'accuracy' / 'top10-cdf-exact.npz')
fig = figure(160, 67)
ax = axes(fig, 26, 21, 49, 33)
for anchor, _, color, style, _ in ANCHORS:
    ax.plot(np.r_[0, cdf[anchor] * 100], np.r_[0, cdf['cdf_probability']], color=color, linestyle=style, marker=None)
ax.axvline(2, color='.6', linestyle=':', linewidth=.6)
ax.set_xlim(0, 8)
ax.set_xticks((0, 2, 4, 6, 8))
yaxis(ax, 1, .25)
fig.text(.25, 4 / 67, 'Distance error (%)', ha='center', va='bottom')
ax.set_ylabel('CDF', labelpad=2)
ax = axes(fig, 110, 21, 48, 33)
ax.plot((0, 4), (0, 4), '--', color='.4', marker=None)
ax.text(1.8, 3.1, r'$\boldsymbol{y}=\boldsymbol{x}$')
for anchor, _, color, style, marker in ANCHORS:
    b = rows(data / 'accuracy' / 'rms-bins.csv', anchor=anchor)
    ax.plot([100 * float(r['predicted_rms']) for r in b], [100 * float(r['actual_rms']) for r in b], color=color, linestyle=style,
            marker=marker, markerfacecolor='none' if anchor == 'centroid' else color)
ax.set_xlim(0, 4)
ax.set_xticks((0, 1, 2, 3, 4))
yaxis(ax, 4, 1)
fig.text(.75, 4 / 67, 'Predicted error (%)', ha='center', va='bottom')
ax.set_ylabel('Measured\nerror (%)', labelpad=2)
legend(fig, lines(dict(color=c, linestyle=s, marker=m, markerfacecolor='none' if a == 'centroid' else c)
                  for a, _, c, s, m in ANCHORS), [n for _, n, _, _, _ in ANCHORS], y=1 - 2 / 67,
       handlelength=1.5, handletextpad=.5, columnspacing=2)
save(fig, out / 'fig-accuracy-model.pdf', height=67)
