#!/usr/bin/env python3
# Throughput, raw-vector reads and selection errors of FrugalANN at delta 1e-4 to 1e-1 on Qwen3 100M, 64 query workers.
from common import OUT, WORK, diagnostic, plot, query, reps, summarize, unstage

for rep in reps(8):
    for delta in (0.0001, 0.001, 0.01, 0.1):
        query('frugalann', rep=rep, **({} if delta == 0.001 else {'delta': delta}))
diagnostic()
unstage()
summarize('query', OUT / 'data' / 'query.tsv', WORK / 'runs' / 'query')
plot('delta_sensitivity')
