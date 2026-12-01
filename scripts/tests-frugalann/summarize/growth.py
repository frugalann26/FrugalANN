#!/usr/bin/env python3
import json
import sys

from table import runs, write


def main(out, *dirs):
    rows = []
    for d, m in runs(*dirs):
        doc = json.loads((d / 'out' / 'growth.json').read_text())
        n0 = doc['checkpoints'][0]['points']
        for c in doc['checkpoints']:
            by_L = {e['L']: e for e in c['evaluations']}
            for target, r in c['lsearch'].items():
                e = by_L.get(r['L'], {})
                rows.append({'variant': m['variant'], 'inserted': c['points'] - n0, 'recall_target': target, 'L': r['L'],
                             'status': r['status'], 'hits': e.get('hits'), 'queries': e.get('queries'),
                             'recall': e.get('recall10')})
    write(out, rows)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/growth.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
