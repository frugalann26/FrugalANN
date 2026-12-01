#!/usr/bin/env python3
from style import SYSTEMS, args, axes, bars, figure, fit, legend, patches, save, value, yaxis

data, out = args('plotting/insertion_io.py')
systems = ('odinann', 'frugalann')
fig = figure(180, 55)
for left, column, label, top, step in ((25, 'insert_read_requests_per_insertion', 'I/O requests', 300, 100),
                                       (67, 'insert_read_mib_per_insertion', 'Volume (MiB)', 6, 2),
                                       (115, 'insert_write_requests_per_insertion', 'I/O requests', 240, 80),
                                       (157, 'insert_write_mib_per_insertion', 'Volume (MiB)', 6, 2)):
    ax = axes(fig, left, 6, 21, 36)
    values = [value(data / 'mixed-io.tsv', column, config=s, insert_workers=16, query_workers=64) for s in systems]
    bars(ax, values, [SYSTEMS[s][1] for s in systems])
    yaxis(ax, fit(top, step, values), step)
    ax.set_ylabel(label, labelpad=2)
legend(fig, patches((SYSTEMS[s][1] for s in systems), .5), [SYSTEMS[s][0] for s in systems], y=1 - 2 / 55,
       handlelength=1, handletextpad=2 / 7, columnspacing=.8)
save(fig, out / 'fig-insertion-io.pdf', height=55)
