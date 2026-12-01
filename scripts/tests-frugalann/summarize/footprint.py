#!/usr/bin/env python3
import sys
from pathlib import Path

from table import write

SYSTEMS = {'odinann': 'odinann', 'gps': 'gps', 'sep': 'sep', 'frugalann-pq': 'frugalann'}


def main(out, root):
    rows = []
    for name, system in SYSTEMS.items():
        d = Path(root) / name
        if not d.is_dir():
            continue
        files = [p for p in d.iterdir() if p.is_file() and not p.name.endswith('.tags')]
        if name in ('gps', 'sep'):
            files += sorted((Path(root) / 'routing').glob('index_pq_*.bin'))
        size = sum(p.stat().st_size for p in files)
        rows.append({'system': system, 'files': len(files), 'bytes': size, 'gib': size / 2 ** 30})
    write(out, rows)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: summarize/footprint.py OUT_TSV INDEX_DIR')
    main(*sys.argv[1:])
