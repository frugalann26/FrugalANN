#!/usr/bin/env python3
# The L that PQ pruning needs relative to raw-vector pruning while 50M more vectors go into the 50M index.
import sys

from common import HERE, OUT, WORK, done, fresh, index, inp, ours, plot, run, summarize, tool, unstage

for variant, prune in (('Raw', 'raw'), ('PQ', 'pq')):
    d, pause = WORK / 'runs' / 'growth' / variant, WORK / 'runs' / 'growth' / (variant + '.pause')
    if done(d):
        continue
    fresh({'index': 'pq'})
    tool('rm', '-rf', pause)
    argv = [sys.executable, HERE / 'growth.py', '--gt-dir', inp('qwen3', 'growth'), '--out', d / 'out', '--',
            ours('pq', 'insert_frugalann'), 'grow', '--index', index('qwen3-50m', 'frugalann-pq') / 'index', '--queries',
            inp('qwen3', 'insert_queries.fbin'), '--source', inp('qwen3', 'base100m_vec.index'), '--begin', 50_000_000,
            '--count', 50_000_000, '--step', 100_000, '--checkpoint-every', 500, '--insert-workers', 64, '--query-workers', 0,
            '--eval-workers', 64, '--insert-L', 224, '--insert-width', 8, '--L', 100, '--width-cap', 32, '--prune', prune,
            '--pause-dir', pause, '--pause-steps', ','.join(str(10 * k) for k in range(1, 51)), '--output', d / 'grow']
    run('growth', variant, argv, {'variant': variant, 'prune': prune}, {'OMP_DYNAMIC': 'false'}, None)
unstage()
summarize('growth', OUT / 'data' / 'growth.tsv', WORK / 'runs' / 'growth')
plot('pruning_comparison')
