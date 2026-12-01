#!/usr/bin/env python3
import csv
import json
import statistics
import struct
import sys

from table import group, runs, truth, write

KEYS = ('dataset', 'config', 'system', 'L', 'workers', 'delta')
METRICS = ('qps', 'latency_ms', 'recall', 'raw_reads_per_query', 'kib_per_query', 'rss_gib', 'cpu_cores', 'cpu_util_pct',
           'read_kib_per_expansion')
_truth = {}


def frugalann(d, m):
    s = json.loads((d / 'out' / 'summary.json').read_text())
    if s['failed_queries']:
        sys.exit('%s: %d failed queries' % (d, s['failed_queries']))
    n = s['timed_queries']
    b = s['requested_bytes']
    return {'qps': s['qps'], 'latency_ms': s['latency_us']['mean'] / 1000, 'recall': s['recall10'],
            'raw_reads_per_query': s['raw_reads'] / n, 'kib_per_query': (b['traversal'] + b['fetch'] + b['raw']) / 1024 / n}


def odinann(d, m):
    s = json.loads((d / 'out' / 'summary.json').read_text())
    n = s['query_count']
    return {'qps': s['qps'], 'latency_ms': s['latency_us']['mean'] / 1000, 'recall': s['strict_recall_fraction'],
            'kib_per_query': s['requested_bytes'] / 1024 / n, 'read_kib_per_expansion': s['record_request_bytes'] / 1024}


def gorgeous(d, m):
    lines = (d / 'sampler' / 'output.log').read_text(errors='replace').splitlines()
    at = next(i for i, x in enumerate(lines) if x.split()[:3] == ['L', 'BW', 'QPS'])
    row = lines[at + 2].split()
    with open(d / 'out' / 'per-query.csv') as f:
        q = list(csv.DictReader(f))
    with open(d / 'out' / ('result_%d_idx_uint32.bin' % m['L']), 'rb') as f:
        n, k = struct.unpack('<II', f.read(8))
        ids = struct.unpack('<%dI' % (n * k), f.read(4 * n * k))
    gt = _truth.setdefault(m['gt'], truth(m['gt']))
    hits = sum(len(gt[i] & set(ids[i * k:i * k + 10])) for i in range(n))
    reads = [int(x['original_requests']) + (int(x['graph_requests']) if m['system'] == 'gps' else 0) for x in q]
    return {'qps': float(row[2]), 'latency_ms': statistics.fmean(float(x['latency_us']) for x in q) / 1000,
            'recall': hits / (10 * n), 'raw_reads_per_query': statistics.fmean(reads)}


READ = {'frugalann': frugalann, 'odinann': odinann, 'gps': gorgeous, 'sep': gorgeous}


def main(out, *dirs):
    rows = []
    for d, m in runs(*dirs):
        r = {k: m.get(k) for k in KEYS}
        r.update(READ[m['system']](d, m))
        s = json.loads((d / 'sampler' / 'summary.json').read_text()).get('search') or {}
        if s:
            r.update(rss_gib=s['rss_gib'], cpu_cores=s['cpu_cores'], cpu_util_pct=100 * s['cpu_cores'] / m['workers'])
        rows.append(r)
    write(out, sorted(group(rows, KEYS, METRICS), key=lambda r: [str(r[k]) for k in KEYS]))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/query.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
