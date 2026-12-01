#!/usr/bin/env python3
# Insertion and concurrent query throughput and latency of OdinANN and FrugalANN: 100,000 insertions into the 50M index.
from common import OUT, WORK, grow, plot, reps, summarize, unstage

for system in ('odinann', 'frugalann'):
    for rep in reps(2):
        grow(system, 16, 64, rep)
unstage()
summarize('mixed', OUT / 'data' / 'mixed.tsv', WORK / 'runs' / 'mixed')
plot('insertion_performance')
