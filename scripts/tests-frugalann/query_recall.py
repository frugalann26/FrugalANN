#!/usr/bin/env python3
# Throughput against Recall@10 of the four systems over an L sweep at 64 query workers, Qwen3 100M and Harrier 10M.
from common import OUT, WORK, plot, query, reps, summarize, unstage

LS = (*range(10, 101, 10), *range(120, 201, 20), *range(250, 401, 50))
FIRST = {('qwen3-100m', 'sep'): 60, ('harrier-10m', 'odinann'): 10, ('harrier-10m', 'sep'): 30}
MORE = {('harrier-10m', 'frugalann'): (150, 500, 800), ('harrier-10m', 'sep'): (240, 500, 800)}
for ds in ('qwen3-100m', 'harrier-10m'):
    for system in ('odinann', 'gps', 'sep', 'frugalann'):
        for rep in reps(5):
            for L in sorted({*LS, *MORE.get((ds, system), ())}):
                if L >= FIRST.get((ds, system), 30 if ds == 'qwen3-100m' else 20):
                    query(system, rep=rep, ds=ds, L=L, group='recall')
unstage()
summarize('query', OUT / 'data' / 'recall.tsv', WORK / 'runs' / 'recall')
plot('query_recall')
