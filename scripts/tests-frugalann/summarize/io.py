#!/usr/bin/env python3
import csv
import json
import sys

from table import group, runs, write

QUERY_KEYS = ('dataset', 'config', 'system', 'L', 'workers', 'delta')
QUERY = ('requests_per_query', 'kib_per_query', 'raw_reads_per_query', 'graph_requests_per_query', 'rerank_requests_per_query',
         'graph_kib_per_query', 'rerank_kib_per_query')
INSERT_KEYS = ('config', 'system', 'insert_workers', 'query_workers')
INSERT = ('insert_read_requests_per_insertion', 'insert_read_mib_per_insertion', 'insert_write_requests_per_insertion',
          'insert_write_mib_per_insertion', 'insert_read_raw_requests_per_insertion', 'insert_read_raw_mib_per_insertion')


def query(d, m):
    o = d / 'out'
    if m['system'] in ('gps', 'sep'):
        doc = json.loads((o / 'result_io.json').read_text())
        w, n = doc['windows'][0], doc['queries']
        raw = w['rerank_requests'] + (w['graph_requests'] if m['system'] == 'gps' else 0)
        return {'requests_per_query': w['requests'] / n, 'kib_per_query': w['bytes'] / 1024 / n, 'raw_reads_per_query': raw / n,
                'graph_requests_per_query': w['graph_requests'] / n, 'rerank_requests_per_query': w['rerank_requests'] / n,
                'graph_kib_per_query': w['graph_bytes'] / 1024 / n, 'rerank_kib_per_query': w['rerank_bytes'] / 1024 / n}
    doc = json.loads((o / 'io-query.json').read_text())
    w, n = (doc['windows'][0] if 'windows' in doc else doc), doc['queries']
    raw = w['query_read_requests'] if m['system'] == 'odinann' else w['query_read_vec_requests']
    return {'requests_per_query': w['query_read_requests'] / n, 'kib_per_query': w['query_read_bytes'] / 1024 / n,
            'raw_reads_per_query': raw / n}


def insert(d, m):
    o = d / 'out'
    n = json.loads((o / 'summary.json').read_text())['inserted']
    with open(o / 'io.tsv') as f:
        steps = [r for r in csv.DictReader(f, delimiter='\t') if r['phase'] == 'step']
    s = {k: sum(int(r[k]) for r in steps) for k in ('insert_read_requests', 'insert_read_bytes', 'insert_write_requests',
                                                     'insert_write_bytes', 'insert_read_vec_requests', 'insert_read_vec_bytes')}
    return {'insert_read_requests_per_insertion': s['insert_read_requests'] / n,
            'insert_read_mib_per_insertion': s['insert_read_bytes'] / n / 2 ** 20,
            'insert_write_requests_per_insertion': s['insert_write_requests'] / n,
            'insert_write_mib_per_insertion': s['insert_write_bytes'] / n / 2 ** 20,
            'insert_read_raw_requests_per_insertion': s['insert_read_vec_requests'] / n,
            'insert_read_raw_mib_per_insertion': s['insert_read_vec_bytes'] / n / 2 ** 20}


def main(out, *dirs):
    q, i = [], []
    for d, m in runs(*dirs):
        if 'insert_workers' in m:
            i.append(dict({k: m.get(k) for k in INSERT_KEYS}, **insert(d, m)))
        else:
            q.append(dict({k: m.get(k) for k in QUERY_KEYS}, **query(d, m)))
    rows = group(q, QUERY_KEYS, QUERY) + group(i, INSERT_KEYS, INSERT)
    write(out, sorted(rows, key=lambda r: [str(r.get(k)) for k in QUERY_KEYS + INSERT_KEYS]))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/io.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
