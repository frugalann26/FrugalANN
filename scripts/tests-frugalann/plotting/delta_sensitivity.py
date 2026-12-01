#!/usr/bin/env python3
from style import args, axes, figure, fit, rows, save, value, yaxis

data, out = args('plotting/delta_sensitivity.py')
DELTAS = (0.0001, 0.001, 0.01, 0.1)
LABELS = (r'$10^{-4}$', r'$\mathbf{10^{-3}}$', r'$10^{-2}$', r'$10^{-1}$')


def query(column, d):
    return value(data / 'query.tsv', column, dataset='qwen3-100m', config='frugalann', workers=64, delta='' if d == 0.001 else d)


errors = {float(r['delta']): 100 * float(r['selection_error_rate']) for r in rows(data / 'accuracy' / 'delta.csv', anchor='pq')}
fig = figure(240, 52)
for left, width, edge, series, label, top, step, short in (
        (21, 53, .6, [query('qps', d) for d in DELTAS], 'query/s', 6000, 2000, True),
        (106, 48, .35, [query('raw_reads_per_query', d) for d in DELTAS], 'Raw vectors\n/ query', 40, 10, False),
        (193, 46, .35, [errors[d] for d in DELTAS], 'Selection\nerrors (%)', .12, .04, False)):
    ax = axes(fig, left, 19, width, 28)
    ax.bar(range(4), series, width=.55, color='#C00000')
    ax.set_xlim(-edge, 3 + edge)
    ax.set_xticks(range(4), LABELS, fontsize=6)
    ax.tick_params(axis='x', length=0, pad=3)
    top = fit(top, step, series)
    yaxis(ax, top, step, short)
    ax.set_xlabel(r'$\boldsymbol{\delta}$', labelpad=0)
    ax.set_ylabel(label, labelpad=1)
    if step < 1:
        for i, v in enumerate(series):
            if v == 0:
                ax.text(i, top * .02, '0', ha='center', va='bottom')
save(fig, out / 'fig-delta-sensitivity.pdf', height=52)
