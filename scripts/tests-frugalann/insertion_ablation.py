#!/usr/bin/env python3
# Insertion throughput, concurrent query throughput and read volume per insertion of the six stages, mixed workload.
from common import OUT, WORK, grow, plot, reps, summarize, unstage

for configs in (('odinann',), ('vd', 'pq', 'cp', 'tkr', 'frugalann')):
    for rep in reps(2):
        for config in configs:
            grow(config, 16, 64, rep)
            grow(config, 16, 64, rep, io=True)
unstage()
summarize('mixed', OUT / 'data' / 'mixed.tsv', WORK / 'runs' / 'mixed')
summarize('io', OUT / 'data' / 'mixed-io.tsv', WORK / 'runs' / 'mixed-io')
plot('insertion_ablation')
