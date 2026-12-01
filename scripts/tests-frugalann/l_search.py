#!/usr/bin/env python3
# The L of every configuration by the paper's rule, written to $OUT/data/selected-l.tsv for the other run scripts.
import csv
import json
import struct
import sys
from fractions import Fraction

from common import (DIMS, DRY, HERE, MIXED, OUT, QUERY, SETS, WORK, base, depth, done, fresh, index, inp, ours, query, run,
                    unstage)

sys.path.append(str(HERE / 'summarize'))
from query import READ
from table import truth

_truth, _fresh = {}, [None]


def value(cell):
    return Fraction(sum(h for h, _ in cell.values()), 10 * sum(n for _, n in cell.values()))


def search(probe, t, L, step=10, runs=3):
    """Moves L in steps of STEP until its mean recall over RUNS runs reaches T and that of L - STEP does not. Where a
    three-run mean is within 0.0005 of T, that L gets two more runs."""
    cells, seen = {}, set()
    while True:
        if L in seen or L > 800:
            sys.exit('L search: no L up to 800 reaches %g, or the recall falls as L grows' % t)
        seen.add(L)
        xs = [x for x in (L - step, L) if x > 0]
        for rep in range(1, runs + 1):
            for x in xs:
                if rep not in cells.setdefault(x, {}):
                    cells[x][rep] = probe(x, rep)
        if any(None in cells[x].values() for x in xs):
            return None
        for rep in (4, 5) if runs == 3 else ():
            for x in xs:
                if rep not in cells[x] and abs(value({r: cells[x][r] for r in (1, 2, 3)}) - t) < Fraction(1, 2000):
                    cells[x][rep] = probe(x, rep)
        up = value(cells[L]) >= t
        if up and (L - step <= 0 or value(cells[L - step]) < t):
            return L, cells
        L += -step if up else step


def queried(ds, config):
    def probe(L, rep):
        over = {'depth': depth(L)} if 'depth' in QUERY.get(config, {}) else {}
        d = query(config, rep=rep, ds=ds, L=L, group='lsearch', warm=False, **over)
        if DRY:
            return None
        m = json.loads((d / 'meta.json').read_text())
        with open(m['gt'], 'rb') as f:
            n = struct.unpack('<I', f.read(4))[0]
        h = READ[m['system']](d, m)['recall'] * 10 * n
        return round(h), n
    return probe


def scored(o, gt):
    if json.loads((o / 'eval.json').read_text()).get('failed'):
        sys.exit('%s: failed queries' % o)
    if gt not in _truth:
        _truth[gt] = truth(gt)
    h = n = 0
    with open(o / 'returned_tags.tsv') as f:
        next(f)
        for line in f:
            row, tags = line.split('\t')[:2]
            h += len(_truth[gt][int(row)] & {int(x) for x in tags.split(';')[:10] if x.strip()})
            n += 1
    return h, n


def evaluated(config):
    c0 = dict(MIXED[config])
    c0.setdefault('system', 'frugalann')
    s = SETS['qwen3-50m']

    def probe(L, rep):
        c = dict(c0, L=L, **({'depth': depth(L)} if 'depth' in c0 else {}))
        d = WORK / 'runs' / 'lsearch-mixed' / ('%s-L%d-r%d' % (config, L, rep))
        if not done(d) and _fresh[0] != config:
            fresh(c)
            _fresh[0] = config
        q = inp('qwen3', s['queries'])
        if c['system'] == 'odinann':
            argv = [base('odinann-mixed', 'pipeann_growth'), 'eval', '--index', index('qwen3-50m', 'odinann') / 'index',
                    '--queries', q, '--search-L', L, '--search-W', 32, '--eval-threads', 64]
        else:
            argv = [ours(c.get('build', 'pq'), 'insert_frugalann'), 'eval', '--index',
                    index('qwen3-50m', 'frugalann-' + c['index']) / 'index', '--queries', q, '--L', L, '--width-cap', 32,
                    '--eval-workers', 64]
            if c['index'] == 'centroid':
                argv += ['--centroids', inp('qwen3', 'centroids16.fbin')]
            if c.get('rerank', 'resolver') != 'resolver':
                argv += ['--rerank', c['rerank'], '--depth', c['depth'], '--estimate', c['estimate']]
        run('lsearch-mixed', d.name, argv + ['--output', d / 'out'], dict(c, config=config, rep=rep), {'OMP_DYNAMIC': 'false'},
            None)
        return None if DRY else scored(d / 'out', inp('qwen3', s['gt']))
    return probe


def main():
    rows = []

    def add(workload, ds, config, target, found):
        if found:
            L, cells = found
            fixed = 'depth' in (MIXED if workload == 'mixed' else QUERY).get(config, {})
            rows.append({'workload': workload, 'dataset': ds, 'config': config, 'target': target, 'L': L,
                         'depth': depth(L) if fixed else '', 'recall': float(value(cells[L]))})

    for config in QUERY:
        add('query', 'qwen3-100m', config, '0.90', search(queried('qwen3-100m', config), Fraction('0.90'), QUERY[config]['L']))
    for dim, L in DIMS.items():
        ds = 'dims-d%d' % dim
        add('query', ds, 'odinann', '0.90', search(queried(ds, 'odinann'), Fraction('0.90'), L, 1, 1))
    unstage()
    for config in ('odinann', 'frugalann', 'vd', 'cp', 'tkr'):
        add('mixed', 'qwen3-50m', config, '0.90', search(evaluated(config), Fraction('0.90'), MIXED[config]['L']))
    rows += [dict(r, config='pq') for r in rows if r['workload'] == 'mixed' and r['config'] == 'vd']
    unstage()
    path = OUT / 'data' / 'selected-l.tsv'
    if DRY:
        print('  write %s' % path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('%s rows=%d' % (path, len(rows)))


if __name__ == '__main__':
    main()
