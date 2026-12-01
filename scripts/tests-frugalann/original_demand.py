#!/usr/bin/env python3
# Sep's Recall@10 reranking half or all of its candidates; the raw-read share of insertions that prune with raw vectors.
from common import OUT, WORK, grow, plot, query, reps, summarize, unstage

for L in range(90, 201, 2):
    query('sep', L=L, trace=True, group='trace')
for rep in reps(2):
    grow('vd', 16, 0, rep, phases=True)
unstage()
summarize('candidates', OUT / 'data' / 'candidates.tsv', WORK / 'runs' / 'trace')
summarize('phases', OUT / 'data' / 'phases.tsv', WORK / 'runs' / 'phases')
plot('original_demand')
