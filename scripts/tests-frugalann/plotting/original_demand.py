#!/usr/bin/env python3
from matplotlib import ticker

from style import args, axes, figure, lines, patches, rows, save, value

data, out = args('plotting/original_demand.py')
fig = figure(240, 64)
ax = axes(fig, 25, 22, 89, 26, grid=False)
ax.yaxis.grid(True, color='#d9d9d9', linewidth=.4)
pts = sorted((r for r in rows(data / 'candidates.tsv') if int(r['L']) in range(90, 191, 20)), key=lambda r: int(r['L']))
x = range(len(pts))
for key, color, offset in (('half', '#00B0F0', -.21), ('full', '#C00000', .21)):
    ax.bar([i + offset for i in x], [float(r[key + '_recall']) for r in pts], width=.26, color=color, linewidth=.3)
ax.axhline(.9, color='black', linestyle=(0, (3, 2)), linewidth=.7, zorder=3)
ax.set(xlim=(-.6, len(pts) - .4), ylim=(0, 1), yticks=[0, .5, 1])
ax.set_xticks(x, [r['L'] for r in pts])
ax.tick_params(axis='x', length=0, pad=4)
ax.set_xticks([i + .5 for i in range(len(pts) - 1)], minor=True)
ax.tick_params(axis='x', which='minor', length=2, width=.6)
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:g}'))
ax.set_xlabel(r'Search list size ($\boldsymbol{L}$)', labelpad=2)
ax.set_ylabel('Recall@10', labelpad=2)
fig.legend(patches(('#00B0F0', '#C00000')) + lines([dict(color='black', linestyle=(0, (3, 2)), linewidth=.7)]),
           [r'$\boldsymbol{\sigma}=0.5$', r'$\boldsymbol{\sigma}=1$', 'Recall 0.9'], loc='upper center', bbox_to_anchor=(59 / 240, 1),
           ncol=3, frameon=False, handlelength=1, handletextpad=.4, columnspacing=.6, borderpad=.2, borderaxespad=.2)
ax = axes(fig, 169, 17, 61, 33, grid=False)
shares = [100 * value(data / 'phases.tsv', c, config='vd') for c in ('time_share', 'volume_share')]
ax.barh([1, 0], shares, height=.75, color='#FFC000', linewidth=.5)
ax.barh([1, 0], [100 - v for v in shares], left=shares, height=.75, color='#D9D9D9', linewidth=.5)
for y, v in zip([1, 0], shares):
    ax.text(v / 2, y, '%.0f%%' % v, ha='center', va='center')
ax.set(xlim=(0, 100), ylim=(-.5, 1.5), xticks=[0, 50, 100])
ax.set_yticks([1, 0], ['Time', 'Read volume'])
ax.tick_params(axis='y', length=0, pad=3)
ax.tick_params(axis='x', pad=3)
ax.xaxis.set_major_formatter(ticker.PercentFormatter(100, decimals=0))
for spine in ('top', 'left', 'right'):
    ax.spines[spine].set_visible(False)
fig.legend(patches(('#FFC000', '#D9D9D9'), .5), ['Raw-vector reads', 'Other'], loc='upper center',
           bbox_to_anchor=(181 / 240, 1 - 3 / 64), ncol=2, frameon=False, borderpad=0, borderaxespad=0, handlelength=.8,
           handletextpad=.3, columnspacing=.7)
save(fig, out / 'fig-original-demand.pdf', height=64)
