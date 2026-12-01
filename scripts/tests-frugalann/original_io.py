#!/usr/bin/env python3
# Raw-vector reads, read requests and read volume per query of the four systems on Qwen3 100M at 64 query workers.
from common import OUT, WORK, plot, query, reps, summarize, unstage

for system in ('odinann', 'gps', 'sep', 'frugalann'):
    for rep in reps(8):
        query(system, rep=rep, io=True)
unstage()
summarize('io', OUT / 'data' / 'query-io.tsv', WORK / 'runs' / 'query-io')
plot('original_io')
