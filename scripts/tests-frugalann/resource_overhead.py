#!/usr/bin/env python3
# Memory and CPU usage of the query and insertion runs at 64 query workers and the SSD usage of the indexes.
from common import OUT, WORK, plot, summarize

summarize('query', OUT / 'data' / 'query.tsv', WORK / 'runs' / 'query')
summarize('mixed', OUT / 'data' / 'mixed.tsv', WORK / 'runs' / 'mixed')
plot('resource_overhead')
