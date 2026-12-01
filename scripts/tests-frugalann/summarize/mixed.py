#!/usr/bin/env python3
import csv
import json
import math
import struct
import sys

from table import group, runs, truth, write

KEYS = ('config', 'system', 'insert_workers', 'query_workers')
METRICS = ('insertions_per_s', 'query_qps', 'insertion_latency_ms', 'query_latency_ms', 'recall_before', 'recall_after',
           'recall_after_inserted', 'rss_gib', 'cpu_cores', 'cpu_util_pct')
INSERT = struct.Struct('<QIIdd')
WINDOW = struct.Struct('<6Q2d')
_truth = {}


def tsv(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter='\t'))


def latencies(path):
    data = path.read_bytes()
    at, out = 8, []
    while at < len(data):
        count = WINDOW.unpack_from(data, at)[5]
        at += WINDOW.size
        out += struct.unpack_from('<%dd' % count, data, at)
        at += 8 * count
    return out


def recall(d, gt_path, inserted_from=None):
    gt = _truth.setdefault(gt_path, truth(gt_path))
    hits = n = 0
    for r in tsv(d / 'returned_tags.tsv'):
        g = gt[int(r['query_row'])]
        if inserted_from is not None and max(g) < inserted_from:
            continue
        hits += len(g & {int(x) for x in r['returned_tags'].split(';')[:10] if x})
        n += 1
    return hits / (10 * n) if n else None


def failed(o, m, marks):
    n = sum(json.loads((o / 'checkpoints' / str(k) / 'eval.json').read_text()).get('failed', 0) for k in marks)
    path = o / ('search_queries.bin' if m['system'] == 'odinann' else 'query_results.bin')
    if path.exists():
        with open(path, 'rb') as f:
            while head := f.read(16):
                n += sum(memoryview(f.read(80 * struct.unpack('<2Q', head)[1])).cast('I')[9::20])
    return n


def run(d, m):
    o = d / 'out'
    s = json.loads((o / 'summary.json').read_text())
    if s['status'] != 'COMPLETE':
        sys.exit('%s: status %s' % (d, s['status']))
    n = s['inserted']
    steps = tsv(o / 'steps.tsv')
    win = tsv(o / 'windows.tsv')
    path = o / ('search_latency.bin' if m['system'] == 'odinann' else 'query_latency.bin')
    lat = latencies(path) if path.exists() else []
    ins = [r[4] for r in INSERT.iter_unpack((o / 'inserts.bin').read_bytes())]
    marks = sorted(int(p.name) for p in (o / 'checkpoints').iterdir())
    bad = failed(o, m, marks)
    if bad:
        sys.exit('%s: %d failed queries' % (d, bad))
    r = {k: m.get(k) for k in KEYS}
    r.update(insertions_per_s=n / math.fsum(float(x['insert_wall_s']) for x in steps),
             query_qps=sum(int(w['queries']) for w in win) * 1e6 / math.fsum(float(w['end_us']) - float(w['start_us']) for w in win)
             if win else None,
             insertion_latency_ms=math.fsum(ins) / len(ins) / 1000, query_latency_ms=math.fsum(lat) / len(lat) if lat else None,
             recall_before=recall(o / 'checkpoints' / str(marks[0]), m['gt']),
             recall_after=recall(o / 'checkpoints' / str(marks[-1]), m['gt_after']),
             recall_after_inserted=recall(o / 'checkpoints' / str(marks[-1]), m['gt_after'], m['n0']))
    p = json.loads((d / 'sampler' / 'summary.json').read_text())
    r.update(rss_gib=p['rss_gib'], cpu_cores=p['cpu_cores'],
             cpu_util_pct=100 * p['cpu_cores'] / (m['insert_workers'] + m['query_workers']))
    return r


def main(out, *dirs):
    rows = [run(d, m) for d, m in runs(*dirs)]
    write(out, sorted(group(rows, KEYS, METRICS), key=lambda r: [str(r[k]) for k in KEYS]))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/mixed.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
