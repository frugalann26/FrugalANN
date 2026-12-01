#!/usr/bin/env python3
# OdinANN's query throughput and read size per expansion on 10M vectors at 256 to 4,096 dimensions, 64 query workers, no burn-in.
from common import DIMS, OUT, WORK, plot, query, reps, selected, summarize, unstage

L = {dim: selected('query', 'dims-d%d' % dim, 'odinann', l) for dim, l in DIMS.items()}
for rep in reps(5):
    for dim, l in L.items():
        query('odinann', rep=rep, ds='dims-d%d' % dim, L=l, group='dims')
unstage()
summarize('query', OUT / 'data' / 'dims.tsv', WORK / 'runs' / 'dims')
plot('dimension_cost')
plot('text_numbers')
