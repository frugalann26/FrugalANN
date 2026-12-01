#!/usr/bin/env python3
# Read and write requests and volume per insertion of OdinANN and FrugalANN on the mixed workload.
from common import OUT, WORK, grow, plot, reps, summarize, unstage

for system in ('odinann', 'frugalann'):
    for rep in reps(2):
        grow(system, 16, 64, rep, io=True)
unstage()
summarize('io', OUT / 'data' / 'mixed-io.tsv', WORK / 'runs' / 'mixed-io')
plot('insertion_io')
