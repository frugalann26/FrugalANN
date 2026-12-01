#!/usr/bin/env python3
# Query throughput and read volume of the six ablation stages and of the codes in a separate file, 64 query workers.
from common import OUT, WORK, plot, query, reps, summarize, unstage

for configs in (('odinann',), ('vd', 'cp', 'tkr', 'frugalann', 'separate')):
    for rep in reps(8):
        for config in configs:
            query(config, rep=rep)
            if config != 'separate':
                query(config, rep=rep, io=True)
unstage()
summarize('query', OUT / 'data' / 'query.tsv', WORK / 'runs' / 'query')
summarize('io', OUT / 'data' / 'query-io.tsv', WORK / 'runs' / 'query-io')
plot('query_ablation')
plot('text_numbers')
