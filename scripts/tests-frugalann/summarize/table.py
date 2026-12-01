import csv
import json
import statistics
import struct
from pathlib import Path


def runs(*roots):
    for root in roots:
        for d in sorted(Path(root).iterdir()) if Path(root).is_dir() else ():
            if (d / 'meta.json').is_file() and (d / 'rc').is_file() and (d / 'rc').read_text().strip() == '0':
                meta = json.loads((d / 'meta.json').read_text())
                if not meta.get('burnin'):
                    yield d, meta


def truth(path, k=10):
    with open(path, 'rb') as f:
        n, m = struct.unpack('<II', f.read(8))
        ids = struct.unpack('<%dI' % (n * m), f.read(4 * n * m))
    return [set(ids[i * m:i * m + k]) for i in range(n)]


def group(rows, keys, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        row = dict(zip(keys, key), n=len(rs))
        for m in metrics:
            values = [r[m] for r in rs if r.get(m) is not None]
            if values:
                row[m] = statistics.fmean(values)
        out.append(row)
    return out


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows({k: '' if v is None else repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print('%s rows=%d' % (path, len(rows)))
