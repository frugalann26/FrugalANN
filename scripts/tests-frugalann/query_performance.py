#!/usr/bin/env python3
# Query throughput and mean latency of the four systems on Qwen3 100M at 8 to 128 query workers.
from common import OUT, WORK, plot, query, reps, summarize, unstage

for system in ('odinann', 'gps', 'sep', 'frugalann'):
    for rep in reps(8):
        for workers in (8, 16, 32, 64, 128):
            if rep in reps(8 if workers == 64 else 5):
                query(system, workers, rep)
unstage()
summarize('query', OUT / 'data' / 'query.tsv', WORK / 'runs' / 'query')
plot('query_performance')
