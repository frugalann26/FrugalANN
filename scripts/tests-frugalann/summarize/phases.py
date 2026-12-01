#!/usr/bin/env python3
import csv
import json
import sys

from table import group, runs, write

KEYS = ('config', 'system', 'insert_workers', 'query_workers')


def run(d, m):
    o = d / 'out'
    last = json.loads((o / 'phases.jsonl').read_text().splitlines()[-1])['engine_totals']
    with open(o / 'threads.tsv') as f:
        wall_ns = 1000 * sum(int(r['wall_us']) for r in csv.DictReader(f, delimiter='\t'))
    c = last['counts']
    raw = c['raw_read_bytes']
    return dict({k: m.get(k) for k in KEYS}, time_share=last['ns']['raw_read'] / wall_ns,
                volume_share=raw / (raw + c['search_dev_bytes'] + c['reread_dev_bytes']))


def main(out, *dirs):
    write(out, group([run(d, m) for d, m in runs(*dirs)], KEYS, ('time_share', 'volume_share')))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/phases.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
