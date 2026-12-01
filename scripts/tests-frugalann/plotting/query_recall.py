#!/usr/bin/env python3
from matplotlib import ticker

from style import SYSTEMS, args, axes, figure, fit, legend, lines, rows, save

data, out = args('plotting/query_recall.py')
style = dict(markersize=2.2, linewidth=.8, markeredgecolor='black', markeredgewidth=.4)
fig = figure(192, 81)
for left, ds, top in ((30, 'qwen3-100m', 8000), (118, 'harrier-10m', 10000)):
    ax = axes(fig, left, 34, 67, 34)
    shown = []
    for s, (_, color, marker) in SYSTEMS.items():
        r = sorted(rows(data / 'recall.tsv', dataset=ds, config=s), key=lambda r: int(r['L']))
        ax.plot([float(x['recall']) for x in r], [float(x['qps']) for x in r], color=color, marker=marker, **style)
        shown += [float(x['qps']) for x in r if float(x['recall']) >= .80]
    top = fit(top, top // 2, shown or [0])
    ax.set_xlabel('Recall@10', labelpad=1.5)
    if ds == 'qwen3-100m':
        ax.set_ylabel('Throughput\n(OP/s)', labelpad=2)
    ax.set(xlim=(.80, 1.00), ylim=(0, top), xticks=[.80, .90, 1.00], yticks=[0, top // 2, top])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '0' if y == 0 else '%gK' % (y / 1000)))
legend(fig, lines(dict(color=c, marker=m, **style) for _, c, m in SYSTEMS.values()), [n for n, _, _ in SYSTEMS.values()],
       x=(30 + 185) / 2 / 192, columnspacing=.8)
save(fig, out / 'fig-query-recall.pdf', height=67)
