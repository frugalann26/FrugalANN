#!/usr/bin/env python3
# Reads per query by kind and throughput of OdinANN, GPS and Sep on Qwen3 100M at 64 query workers.
from common import OUT, WORK, plot, query, reps, summarize, unstage

for system in ('odinann', 'gps', 'sep'):
    for rep in reps(8):
        query(system, rep=rep)
        query(system, rep=rep, io=True)
unstage()
summarize('query', OUT / 'data' / 'query.tsv', WORK / 'runs' / 'query')
summarize('io', OUT / 'data' / 'query-io.tsv', WORK / 'runs' / 'query-io')
plot('baseline_io')
