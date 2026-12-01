#!/usr/bin/env python3
import os
import sys
from pathlib import Path

STEPS = ('qwen3-100m', 'qwen3-50m', 'harrier-10m', 'dims', 'growth-gt', 'gt')
if __name__ == '__main__' and (len(sys.argv) < 2 or any(a not in STEPS for a in sys.argv[1:])):
    sys.exit('usage: scripts/tests-frugalann/index.py %s...' % '|'.join(STEPS))

from common import ARCHIVE, DATA, DRY, GORGEOUS, HERE, OUT, STORE, base, built, colocated, inp, lfs, ours, summarize, tool

THREADS = int(os.environ.get('THREADS', os.cpu_count()))
GIB = int(os.environ.get('GRAPH_GIB', '100'))
DIMS = (256, 512, 1024, 2048, 4096)


def todo(path):
    return DRY or not Path(path).exists()


def link(src, dst):
    tool('ln', '-sfn', os.path.abspath(src), dst)


def rows(vectors, n, dim, out):
    tool(ours('opt', 'prepare_insert'), 'rows-bin', '--source', vectors, '--dim', dim, '--count', n, '--out', out, '--tags',
         str(out) + '.tags')


def graph(ds, vectors, n, dim, pivots):
    g, rt = built(ds, 'graph') / 'graph', built(ds, 'routing') / 'index'
    fbin = g.parent / 'base.fbin'
    if todo(str(g) + '_disk.index') or todo(str(rt) + '_pq_compressed.bin'):
        tool('mkdir', '-p', g.parent, rt.parent)
        if todo(fbin):
            rows(vectors, n, dim, fbin)
        if todo(str(g) + '_disk.index'):
            tool(ours('opt', 'build_graph'), fbin, g, 192, 224, 256, GIB, THREADS)
        if todo(str(rt) + '_pq_compressed.bin'):
            tool('cp', pivots, str(rt) + '_pq_pivots.bin')
            tool(ours('opt', 'build_frugalann'), 'pq', fbin, str(rt) + '_pq_pivots.bin', str(rt) + '_pq_compressed.bin')
    tool('rm', '-f', fbin, str(fbin) + '.tags', str(g) + '_vec.index')
    return g, rt


def odinann(ds, g, rt, vectors, n, dim):
    p = built(ds, 'odinann') / 'index'
    if todo(str(p) + '_disk.index'):
        tool('mkdir', '-p', p.parent)
        tool(base('odinann-query', 'layout_pipeann'), str(g) + '_disk.index', vectors, str(p) + '_disk.index', n, dim, 192)
    for s in ('_pq_pivots.bin', '_pq_compressed.bin'):
        link(str(rt) + s, str(p) + s)
    link(str(g) + '_disk.index.tags', str(p) + '_disk.index.tags')


def gorgeous(ds, g, vectors, n, dim):
    for system in ('gps', 'sep'):
        p = built(ds, system) / 'index'
        if todo(str(p) + '_disk.index'):
            tool('mkdir', '-p', p.parent)
            tool(base(system, 'layout_builder'), '--graph', str(g) + '_disk.index', '--vectors', vectors, '--output', p, '--mode',
                 system, '--graph-block-bytes', GORGEOUS[system]['block'][ds], '--expected-n', n, '--expected-d', dim,
                 '--expected-r', 192, '--threads', 16)
        if todo(str(p) + '_disk_graph.index'):
            if ds in GORGEOUS[system]['nodes']:
                tool(base(system, 'compact_graph_builder'), str(g) + '_disk.index', p, n, dim, GORGEOUS[system]['nodes'][ds])
            else:
                link(str(built(ds, 'gps') / 'index') + '_disk_graph.index', str(p) + '_disk_graph.index')
    sep = built(ds, 'sep') / 'index'
    if dim == 4096:
        link(vectors, str(sep) + '_vec.index')
    elif todo(str(sep) + '_vectors.index'):
        tool(base('sep-harrier', 'slot_vectors'), vectors, str(sep) + '_vectors.index')


def frugalann(ds, g, rt, raw, anchor, slots=False, centroids='-'):
    p = built(ds, 'frugalann-' + anchor) / 'index'
    tool('mkdir', '-p', p.parent)
    for s in ('_pq_pivots.bin', '_pq_compressed.bin'):
        link(str(rt) + s, str(p) + s)
    if not slots:
        link(raw, str(p) + '_vec.index')
    elif todo(str(p) + '_vec.index'):
        tool(ours('opt', 'build_frugalann'), 'slots', raw, str(g) + '_disk.index', p)
    if todo(str(p) + '.frugalann.json'):
        tool(ours('opt', 'build_frugalann'), str(p) + '_vec.index', str(rt) + '_pq_pivots.bin', str(rt) + '_pq_compressed.bin',
             centroids, str(g) + '_disk.index', p, anchor, 1, 'code_first', THREADS)
    return p


def footprint(ds):
    out = OUT / 'data' / ('footprint-%s.tsv' % ds)
    if todo(out):
        summarize('footprint', out, STORE / ds)


def qwen3_100m():
    ds, vectors = 'qwen3-100m', inp('qwen3', 'base100m_vec.index')
    g, rt = graph(ds, vectors, 100_000_000, 4096, inp('qwen3', 'routing_pq_100m_pivots.bin'))
    odinann(ds, g, rt, vectors, 100_000_000, 4096)
    gorgeous(ds, g, vectors, 100_000_000, 4096)
    p = frugalann(ds, g, rt, vectors, 'pq')
    frugalann(ds, g, rt, vectors, 'centroid', centroids=inp('qwen3', 'centroids16.fbin'))
    sep = built(ds, 'frugalann-separate') / 'index'
    if todo(str(sep) + '.frugalann.json'):
        tool('mkdir', '-p', sep.parent)
        tool(ours('opt', 'build_frugalann'), 'codes', p, str(g) + '_disk.index', sep)
    footprint(ds)


def qwen3_50m():
    ds, vectors = 'qwen3-50m', inp('qwen3', 'base50m_vec.index')
    g, rt = graph(ds, vectors, 50_000_000, 4096, inp('qwen3', 'routing_pq_50m_pivots.bin'))
    d = built(ds, 'odinann')
    tool('mkdir', '-p', d)
    for s in ('_pq_pivots.bin', '_pq_compressed.bin'):
        link(str(rt) + s, d / ('index' + s))
    link(str(g) + '_disk.index.tags', d / 'index_disk.index.tags')
    if todo(d / 'index_disk.index'):
        colocated(d / 'index_disk.index')
    frugalann(ds, g, rt, vectors, 'pq')
    frugalann(ds, g, rt, vectors, 'centroid', centroids=inp('qwen3', 'centroids16.fbin'))
    footprint(ds)


def harrier_10m():
    ds, vectors = 'harrier-10m', inp('harrier', 'base10m_vec.index')
    g, rt = graph(ds, vectors, 10_000_000, 5376, inp('harrier', 'routing_pq_10m_pivots.bin'))
    odinann(ds, g, rt, vectors, 10_000_000, 5376)
    gorgeous(ds, g, vectors, 10_000_000, 5376)
    frugalann(ds, g, rt, vectors, 'pq', slots=True)


def dims():
    for d in DIMS:
        ds, out = 'dims-d%d' % d, DATA / ('dims-d%d' % d)
        g = built(ds, 'graph') / 'graph'
        fbin, q, gt, p = g.parent / 'base.fbin', out / 'queries.fbin', out / 'queries_gt.bin', built(ds, 'odinann') / 'index'
        tool('mkdir', '-p', out, g.parent)
        if todo(q):
            tool(sys.executable, HERE / 'data' / 'canonical.py', '--src', DATA / 'qwen3' / 'queries_1m.bf16', '--begin', 0,
                 '--count', 10_000, '--dim', d, '--layout', 'fbin', '--out', q)
        if todo(gt) or todo(str(p) + '_disk.index'):
            if todo(fbin):
                tool(sys.executable, HERE / 'data' / 'canonical.py', '--src', DATA / 'qwen3' / 'corpus.bf16', '--begin', 0,
                     '--count', 10_000_000, '--dim', d, '--layout', 'fbin', '--out', fbin)
            if todo(gt):
                tool(ours('opt', 'utils/compute_groundtruth'), 'float', 'l2', fbin, q, 100, gt, 'null')
            if todo(str(g) + '_disk.index'):
                tool(ours('opt', 'build_graph'), fbin, g, 192, 224, 256, GIB, THREADS)
        odinann(ds, g, g, str(g) + '_vec.index', 10_000_000, d)
        tool('rm', '-f', fbin, str(g) + '_vec.index')


def growth_gt():
    out = DATA / 'qwen3' / 'growth'
    tool('mkdir', '-p', out)
    tool('tar', '-xf', lfs(ARCHIVE / 'qwen3' / 'gt_growth.tar'), '-C', out)
    tool('cp', lfs(ARCHIVE / 'qwen3' / 'gt_50000000.bin'), out)


def exact(source, dim, queries, out, base_rows, step, steps, prev='none'):
    tool(ours('opt', 'prepare_insert'), 'gt', '--source', source, '--dim', dim, '--queries', queries, '--gt', prev, '--base',
         base_rows, '--step', step, '--steps', steps, '--out', out)


def gt():
    for model, n, dim in (('qwen3', 100_000_000, 4096), ('harrier', 10_000_000, 5376)):
        d = DATA / model
        source = d / ('base%dm_vec.index' % (n // 1_000_000))
        for name in ('queries', 'burnin'):
            if todo(d / (name + '_gt.bin')):
                tmp = d / ('gt-' + name)
                tool('rm', '-rf', tmp)
                tool('mkdir', '-p', tmp)
                exact(source, dim, d / (name + '.fbin'), tmp, 0, n, 1)
                tool('mv', tmp / ('gt_%d.bin' % n), d / (name + '_gt.bin'))
                tool('rmdir', tmp)
    q = DATA / 'qwen3'
    source, queries, first, growth = q / 'base100m_vec.index', q / 'insert_queries.fbin', q / 'gt_50000000.bin', q / 'growth'
    if todo(first):
        exact(source, 4096, queries, q, 0, 50_000_000, 1)
    if todo(q / 'gt_50100000.bin'):
        exact(source, 4096, queries, q, 50_000_000, 100_000, 1, first)
    if todo(growth / 'gt_100000000.bin'):
        tool('rm', '-rf', growth)
        tool('mkdir', '-p', growth)
        tool('cp', first, growth)
        exact(source, 4096, queries, growth, 50_000_000, 1_000_000, 50, first)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        {'qwen3-100m': qwen3_100m, 'qwen3-50m': qwen3_50m, 'harrier-10m': harrier_10m, 'dims': dims, 'growth-gt': growth_gt,
         'gt': gt}[a]()
