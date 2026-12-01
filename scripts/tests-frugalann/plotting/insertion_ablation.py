#!/usr/bin/env python3
from style import STAGES, args, axes, bars, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/insertion_ablation.py')
CELLS = ('odinann', 'vd', 'pq', 'cp', 'tkr', 'frugalann')
fig = figure(311, 74)
for left, name, column, label, top, step in ((33, 'mixed.tsv', 'insertions_per_s', 'Throughput\n(OP/s)', 300, 100),
                                             (135, 'mixed.tsv', 'query_qps', 'Throughput\n(OP/s)', 6000, 2000),
                                             (224, 'mixed-io.tsv', 'insert_read_mib_per_insertion', 'Volume (MiB)', 6, 2)):
    ax = axes(fig, left, 21, 62, 36)
    values = [value(data / name, column, config=c, insert_workers=16, query_workers=64) for c in CELLS]
    bars(ax, values, [c for _, c in STAGES])
    yaxis(ax, fit(top, step, values), step, short=step >= 1000)
    ax.set_ylabel(label, labelpad=2)
legend(fig, patches((c for _, c in STAGES), .5), [n for n, _ in STAGES], x=(33 + 286) / 2 / 311, handlelength=1.5,
       columnspacing=1)
save(fig, out / 'fig-insertion-ablation.pdf')
