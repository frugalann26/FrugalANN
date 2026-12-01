import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]


def env(name, default=None):
    value = os.environ.get(name, default)
    if value is None:
        sys.exit('%s is not set' % name)
    return value


DRY = os.environ.get('DRY') == '1'
BUILD = Path(env('BUILD', str(TREE / 'build')))
DATA = Path(env('DATA'))
ARCHIVE = Path(env('ARCHIVE', str(DATA / 'archive')))
STORE = Path(env('STORE', str(DATA / 'index')))
WORK = Path(env('WORK'))
OUT = Path(env('OUT', str(WORK / 'out')))
CPU_ORDER = env('CPU_ORDER', '0-31,64-95,32-63,96-127')
NUMA = env('NUMA', '0,1'), env('NUMA_ABOVE_64', '0,1,2,3')
RESET = env('RESET', "sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'")
TRIM = env('TRIM', 'sudo -n fstrim -v')
QUIET_S = int(env('QUIET_S', '60'))
REPS = int(env('REPS', '0'))

SETS = {'qwen3-100m': dict(model='qwen3', n=100_000_000, dim=4096, queries='queries.fbin', gt='queries_gt.bin',
                           burnin='burnin.fbin', burnin_gt='burnin_gt.bin'),
        'harrier-10m': dict(model='harrier', n=10_000_000, dim=5376, queries='queries.fbin', gt='queries_gt.bin',
                            burnin='burnin.fbin', burnin_gt='burnin_gt.bin'),
        'qwen3-50m': dict(model='qwen3', n=50_000_000, dim=4096, queries='insert_queries.fbin', gt='gt_50000000.bin',
                          gt_after='gt_50100000.bin', source='base100m_vec.index', begin=50_000_000, count=100_000)}
# the dimension analysis: OdinANN on the first D elements of 10M vectors, at the paper's L
DIMS = {256: 22, 512: 16, 1024: 18, 2048: 30, 4096: 110}
SETS.update({'dims-d%d' % d: dict(model='dims-d%d' % d, n=10_000_000, dim=d, queries='queries.fbin', gt='queries_gt.bin')
             for d in DIMS})

# the query-only workload at the paper's operating points
QUERY = {'odinann': dict(system='odinann', L=90), 'gps': dict(system='gps', L=110), 'sep': dict(system='sep', L=170),
         'frugalann': dict(index='pq', L=90),
         'vd': dict(index='centroid', L=170, rerank='fixed-depth', depth=85, estimate='pq'),
         'cp': dict(index='centroid', L=90, rerank='fixed-depth', depth=45, estimate='refined'),
         'tkr': dict(index='centroid', L=90),
         'separate': dict(index='separate', L=90)}
# the mixed workload: each stage's queries run with the L and depth selected on the initial 50M index
MIXED = {'odinann': dict(system='odinann', L=100),
         'vd': dict(index='centroid', build='opt', prune='raw', L=190, rerank='fixed-depth', depth=95, estimate='pq'),
         'pq': dict(index='centroid', prune='pq', L=190, rerank='fixed-depth', depth=95, estimate='pq'),
         'cp': dict(index='centroid', prune='pq', L=100, rerank='fixed-depth', depth=50, estimate='refined'),
         'tkr': dict(index='centroid', prune='pq', L=100),
         'frugalann': dict(index='pq', prune='pq', L=100)}
# the L that l_search.py selected for each (workload, dataset, config, target), in place of the paper's
TABLE = OUT / 'data' / 'selected-l.tsv'
SELECTED = {}
if TABLE.is_file():
    with open(TABLE) as f:
        SELECTED = {(r['workload'], r['dataset'], r['config'], r['target']): int(r['L'])
                    for r in csv.DictReader(f, delimiter='\t')}
# sampler.py's search phase for the memory column: from RSS above SEARCH_RSS_KB (a loaded 100M index) to the SEARCH_END line
SEARCH_END = {'frugalann': r'"schema":"search_frugalann.run 1"', 'odinann': r'^search done: ', 'gps': r'^Done searching',
              'sep': r'^Done searching'}
SEARCH_RSS_KB = {'frugalann': 12_000_000, 'odinann': 12_000_000, 'gps': 16_000_000, 'sep': 16_000_000}
# GPS and Sep: the graph block and the nodes per page of the in-memory graph of each dataset, the graph cache; on Qwen3 Sep
# uses GPS's in-memory graph
GORGEOUS = {'gps': dict(block={'qwen3-100m': 20480, 'harrier-10m': 24576}, nodes={'qwen3-100m': 5, 'harrier-10m': 3}, cache=0.089),
            'sep': dict(block={'qwen3-100m': 4096, 'harrier-10m': 4096}, nodes={'harrier-10m': 5}, cache=0.092)}
# the indexes a query run of a baseline reads; FrugalANN reads frugalann-INDEX
INDEXES = {'odinann': ('odinann',), 'gps': ('gps', 'routing'), 'sep': ('sep', 'routing')}
# the ring mode of the OdinANN driver: a plain io_uring ring per worker, made after its CPU pin
PLAIN_RING = 'flag0'
_warm = set()
_staged = {}
_told = []


def ours(build, binary):
    return BUILD / build / 'tests' / binary


def base(variant, binary):
    return BUILD / 'baselines' / variant / 'bin' / binary


def depth(L):
    return max(10, L // 2)


def selected(workload, ds, config, default=None):
    if not _told:
        _told.append(True)
        print('L from %s' % TABLE if TABLE.is_file() else "L from the paper (%s does not exist)" % TABLE, flush=True)
    return SELECTED.get((workload, ds, config, '0.90'), default)


def pick(c, workload, ds, config, over=()):
    L = None if 'L' in over else selected(workload, ds, config)
    if L:
        c['L'] = L
        if 'depth' in c and 'depth' not in over:
            c['depth'] = depth(L)
    return c


def lfs(path):
    if not DRY and path.is_file() and path.stat().st_size < 1024 and \
            path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/'):
        sys.exit('%s is a Git LFS pointer file: run git lfs pull' % path)
    return path


def inp(model, name):
    path = DATA / model / name
    return path if path.exists() or not (ARCHIVE / model / name).exists() else lfs(ARCHIVE / model / name)


def built(dataset, name):
    return STORE / dataset / name


def index(dataset, name):
    return WORK / 'index' / dataset / name


def reps(n):
    return range(1, (REPS or n) + 1)


def cpus(workers):
    ids = []
    for part in CPU_ORDER.split(','):
        lo, _, hi = part.partition('-')
        ids += range(int(lo), int(hi or lo) + 1)
    if workers > len(ids):
        sys.exit('CPU_ORDER has %d CPUs, %d workers asked' % (len(ids), workers))
    return ','.join(map(str, ids[:workers]))


def numactl(workers):
    return ['numactl', '--physcpubind=' + cpus(workers), '--interleave=' + NUMA[workers > 64]]


def sh(cmd):
    if DRY:
        print('  $ ' + cmd)
    elif subprocess.run(cmd, shell=True).returncode:
        sys.exit('failed: ' + cmd)


def tool(*argv):
    sh(' '.join(shlex.quote(str(x)) for x in argv))


def summarize(kind, *args):
    tool(sys.executable, HERE / 'summarize' / (kind + '.py'), *args)


def plot(figure):
    tool(sys.executable, HERE / 'plotting' / (figure + '.py'), OUT / 'data', OUT / 'figures')


def stage(system, dataset, *names, keep=False, skip=()):
    """Copies the indexes NAMES of DATASET, and the files they link to, from $STORE to $WORK/index. The indexes of any
    other system are removed first, and a file two indexes share is copied once. With KEEP it also saves the records and
    the file list that fresh() restores; SKIP names files the runs write themselves."""
    root = WORK / 'index'
    if DRY:
        if _staged.get('system') != system:
            unstage()
            _staged['system'] = system
        for name in names:
            if (dataset, name) not in _staged:
                _staged[dataset, name] = True
                print('  stage %s to %s%s' % (built(dataset, name), index(dataset, name), ', with a copy of its records'
                                              if keep else ''))
        return
    mark = root / 'system'
    if not mark.is_file() or mark.read_text().strip() != system:
        unstage()
        root.mkdir(parents=True)
        mark.write_text(system + '\n')
    copies = {}
    for f in root.glob('*/*/staged.json'):
        copies.update(json.loads(f.read_text()))
    for name in names:
        src, dst = built(dataset, name), index(dataset, name)
        if (dst / 'staged.json').is_file():
            continue
        if not src.is_dir():
            sys.exit('%s is missing (index.py)' % src)
        print('  stage %s to %s' % (src, dst), flush=True)
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        made = {}
        for f in sorted(src.iterdir()):
            if f.name in skip:
                continue
            st = f.stat()
            key = '%d:%d' % (st.st_dev, st.st_ino)
            if key in copies:
                os.link(copies[key], dst / f.name)
            else:
                shutil.copyfile(f, dst / f.name)
                copies[key] = made[key] = str(dst / f.name)
        if keep:
            p = str(dst / 'index')
            shutil.copyfile(p + '_disk.index', p + '_disk.index.pristine')
            files = sorted(os.listdir(dst)) + ['index.pristine.json', 'staged.json']
            Path(p + '.pristine.json').write_text(json.dumps({'files': files, 'vec_bytes': os.path.getsize(p + '_vec.index')})
                                                  + '\n')
        (dst / 'staged.json').write_text(json.dumps(made) + '\n')


def unstage():
    root = WORK / 'index'
    if DRY:
        if _staged:
            print('  remove %s' % root)
            _staged.clear()
    elif root.exists():
        shutil.rmtree(root)


def mount():
    out = subprocess.run(['findmnt', '-n', '-o', 'TARGET,SOURCE', '--target', str(WORK)], capture_output=True, text=True)
    fields = out.stdout.split()
    if out.returncode or len(fields) < 2:
        sys.exit('findmnt finds no file system under %s' % WORK)
    return fields[0], os.path.basename(os.path.realpath(fields[1]))


def quiet():
    if QUIET_S <= 0:
        return
    if DRY:
        print('  wait until the device under %s writes nothing for %d s' % (WORK, QUIET_S))
        return
    stat = Path('/sys/class/block/%s/stat' % mount()[1])
    if not stat.is_file():
        sys.exit('%s is not on a block device (%s); QUIET_S=0 runs without the wait' % (WORK, stat))
    last, since = None, time.monotonic()
    while True:
        written = int(stat.read_text().split()[6])
        if written != last:
            last, since = written, time.monotonic()
        elif time.monotonic() - since >= QUIET_S:
            return
        time.sleep(1)


def done(d):
    return (d / 'rc').exists() and (d / 'rc').read_text().strip() == '0'


def run(group, name, argv, meta, envs=None, sampler=(), dirs=()):
    """Runs ARGV after RESET in $WORK/runs/GROUP/NAME, under sampler.py with the options SAMPLER unless that is None.
    The subdirectories DIRS are made before the process starts."""
    d = WORK / 'runs' / group / name
    if done(d):
        return d
    argv = [str(x) for x in argv]
    envs = {k: str(v) for k, v in (envs or {}).items()}
    print('[%s/%s]' % (group, name), flush=True)
    sh(RESET)
    if DRY:
        print('  $ ' + ' '.join(['%s=%s' % kv for kv in envs.items()] + [shlex.quote(x) for x in argv]))
        return d
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for x in dirs:
        (d / x).mkdir()
    (d / 'meta.json').write_text(json.dumps(dict(meta, argv=argv, env=envs), indent=1) + '\n')
    if sampler is None:
        with open(d / 'output.log', 'wb') as log:
            rc = subprocess.run(argv, env=dict(os.environ, **envs), stdout=log, stderr=subprocess.STDOUT).returncode
    else:
        cmd = [sys.executable, str(HERE / 'sampler.py'), *map(str, sampler), '--out', str(d / 'sampler'), '--', *argv]
        rc = subprocess.run(cmd, env=dict(os.environ, **envs)).returncode
    (d / 'rc').write_text('%d\n' % rc)
    if rc:
        sys.exit('%s/%s ended with %d (%s)' % (group, name, rc, d))
    return d


def frugalann_query(c, ds, workers, out, queries, gt, io):
    build = c.get('build', 'query') + ('-io' if io else '')
    argv = [*numactl(workers), ours(build, 'search_frugalann'), 'run', '--index', index(ds, 'frugalann-' + c['index']) / 'index',
            '--queries', queries, '--gt', gt, '--L', c['L'], '--width-cap', 32, '--workers', workers, '--cpus', cpus(workers)]
    if c['index'] == 'centroid':
        argv += ['--centroids', inp(SETS[ds]['model'], 'centroids16.fbin')]
    if c.get('rerank', 'resolver') != 'resolver':
        argv += ['--rerank', c['rerank'], '--depth', c['depth'], '--estimate', c['estimate']]
    if 'delta' in c:
        argv += ['--delta', c['delta']]
    if c.get('pools'):
        argv += ['--write-pools', 1]
    return argv + ['--output', out], {}, False


def odinann_query(c, ds, workers, out, queries, gt, io):
    s = SETS[ds]
    argv = [*numactl(workers), base('odinann-query' + ('-io' if io else ''), 'native_pipeann_sweep'),
            index(ds, 'odinann') / 'index', queries, gt, out, workers, 32, c['L'], 10, cpus(workers), 0, s['n'], s['dim'], 192,
            PLAIN_RING]
    return argv, {}, False


def gorgeous_query(c, ds, workers, out, queries, gt, io):
    system, g = c['system'], GORGEOUS[c['system']]
    if workers > 64 and not DRY and int(Path('/proc/sys/fs/aio-max-nr').read_text()) < 1024 * workers:
        sys.exit('GPS and Sep open 1,024 aio events per worker: raise fs.aio-max-nr to %d' % (1024 * workers))
    variant = system + ('-io' if io else '-trace' if c.get('trace') else '')
    if variant == 'sep' and ds == 'harrier-10m':
        variant = 'sep-harrier'
    prefix = index(ds, system) / 'index'
    env = {'OMP_NUM_THREADS': 1, 'MKL_NUM_THREADS': 1, 'OPENBLAS_NUM_THREADS': 1, 'FRUGALANN_STATS_FILE': out / 'per-query.csv'}
    if system == 'sep':
        env['FRUGALANN_SEP_VECTOR_FILE'] = str(prefix) + ('_vectors.index' if ds == 'harrier-10m' else '_vec.index')
        env['FRUGALANN_SEP_VECTOR_HEADER_BYTES'] = 4096
    if c.get('trace'):
        env['FRUGALANN_POOL_FILE'] = out / 'pool.bin'
    argv = [*numactl(workers), base(variant, 'search_disk_index'), '--data_type', 'float', '--dist_fn', 'l2',
            '--index_path_prefix', prefix, '--pq_path_prefix', index(ds, 'routing') / 'index', '--query_file', queries,
            '--gt_file', 'null', '--result_path', out / 'result', '-K', 10, '-L', c['L'], '-T', workers, '-W', 8, '--mem_L', 0,
            '--deco_impl', 1, '--use_graph_rep_index', 1, '--use_page_search', 1, '--disk_file_path',
            str(prefix) + '_disk.index', '--disk_graph_prefix', prefix, '--graph_rep_index_prefix', prefix, '--sector_len',
            g['block'][ds], '--mem_graph_use_ratio', g['cache'], '--mem_emb_use_ratio', 0,
            '--emb_search_ratio', 1.0 if c.get('trace') else 0.5, '--pq_ratio', 0.9]
    return argv, env, True


QUERY_RUN = {'frugalann': frugalann_query, 'odinann': odinann_query, 'gps': gorgeous_query, 'sep': gorgeous_query}


def query(config, workers=64, rep=1, ds='qwen3-100m', io=False, group=None, **over):
    """Runs CONFIG from QUERY once on WORKERS query workers, at its selected L and with OVER replacing its settings.
    A system's first run in a script follows an untimed burn-in on the burn-in queries, unless warm=False."""
    c = pick(dict(QUERY.get(config, {}), **over), 'query', ds, config, over)
    warm = c.pop('warm', True)
    system = c.setdefault('system', 'frugalann')
    s = SETS[ds]
    name = '%s-%s-L%d-T%d%s-r%d' % (ds, config, c['L'], workers, '-delta%s' % c['delta'] if 'delta' in c else '', rep)
    group = group or ('query-io' if io else 'query')
    d = WORK / 'runs' / group / name
    if done(d):
        return d
    stage(system, ds, *(INDEXES.get(system) or ('frugalann-' + c['index'],)))
    gt = inp(s['model'], s['gt'])
    if warm and 'burnin' in s and (system, ds, io) not in _warm:
        _warm.add((system, ds, io))
        b = {k: v for k, v in c.items() if k not in ('pools', 'trace')}
        w = d.parent / ('burnin-%s-%s' % (system, ds))
        if not DRY:
            shutil.rmtree(w, ignore_errors=True)
        argv, e, made = QUERY_RUN[system](b, ds, workers, w / 'out', inp(s['model'], s['burnin']),
                                          inp(s['model'], s['burnin_gt']), io)
        run(group, w.name, argv, dict(b, burnin=True), e, ['--interval', 1], ('out',) if made else ())
    argv, e, made = QUERY_RUN[system](c, ds, workers, d / 'out', inp(s['model'], s['queries']), gt, io)
    meta = dict(c, config=config, dataset=ds, workers=workers, rep=rep, io=io, gt=str(gt))
    phase = ['--search-workers', workers, '--search-rss-kb', SEARCH_RSS_KB[system], '--search-end', SEARCH_END[system]]
    return run(group, name, argv, meta, e, ['--interval', 0.1] + (phase if ds == 'qwen3-100m' else []), ('out',) if made else ())


def colocated(out):
    tool(base('odinann-mixed', 'growth_fixture'), '--hot', built('qwen3-50m', 'graph') / 'graph_disk.index', '--source',
         inp('qwen3', 'base50m_vec.index'), '--count', SETS['qwen3-50m']['n'], '--out', out)


def fresh(c):
    """Restores the initial 50M index of C on $WORK, since insertion runs write into it, then trims $WORK and waits until
    the device is quiet."""
    if c.get('system') == 'odinann':
        stage('odinann', 'qwen3-50m', 'odinann', skip=('index_disk.index',))
        p = index('qwen3-50m', 'odinann') / 'index_disk.index'
        tool('rm', '-f', p)
        colocated(p)
    else:
        name = 'frugalann-' + c['index']
        stage('frugalann', 'qwen3-50m', name, keep=True)
        p = index('qwen3-50m', name) / 'index'
        if DRY:
            print('  restore %s from its copy' % p.parent)
        else:
            keep = json.loads(Path(str(p) + '.pristine.json').read_text())
            for f in p.parent.iterdir():
                if f.name not in keep['files']:
                    shutil.rmtree(f) if f.is_dir() else f.unlink()
            shutil.copyfile(str(p) + '_disk.index.pristine', str(p) + '_disk.index')
            os.truncate(str(p) + '_vec.index', keep['vec_bytes'])
    sh('sync; %s %s' % (TRIM, WORK if DRY else shlex.quote(mount()[0])))
    quiet()


def grow(config, insert_workers=16, query_workers=64, rep=1, io=False, phases=False):
    """Inserts 100,000 vectors into the 50M index in steps of 10,000 while QUERY_WORKERS query workers search, after
    fresh(). CONFIG comes from MIXED, at its selected L."""
    c = pick(dict(MIXED[config]), 'mixed', 'qwen3-50m', config)
    c.setdefault('system', 'frugalann')
    s, dirs = SETS['qwen3-50m'], ()
    name = '%s-I%d-Q%d-r%d' % (config, insert_workers, query_workers, rep)
    group = 'phases' if phases else 'mixed-io' if io else 'mixed'
    d = WORK / 'runs' / group / name
    if done(d):
        return d
    print('[%s/%s] restore, trim, quiet' % (group, name), flush=True)
    fresh(c)
    queries, source = inp('qwen3', s['queries']), inp('qwen3', s['source'])
    if c['system'] == 'odinann':
        argv = [base('odinann-mixed' + ('-io' if io else ''), 'pipeann_growth'), 'grow', '--index',
                index('qwen3-50m', 'odinann') / 'index', '--search-L', c['L'], '--search-W', 32, '--queries', queries,
                '--query-limit', 0, '--source', source, '--insert-begin-row', s['begin'], '--insert-count', s['count'],
                '--step', 10000, '--checkpoint-every', 10, '--insert-threads', insert_workers, '--search-threads',
                query_workers, '--eval-threads', 64, '--insert-L', 224, '--insert-W', 8, '--window-gap-ms', 0,
                '--search-think-ms', 0, '--sample-ms', 5000, '--settle-max-ms', 120000, '--output', d / 'out']
        e = {'GROWTH_PLAN': 'omp:%d:%d' % (insert_workers, query_workers), 'OMP_DYNAMIC': 'false'}
        if io:
            e['GROWTH_DIAG_DIR'], dirs = d / 'out.diag', ('out.diag',)
    else:
        build = 'phases' if phases else c.get('build', 'pq') + ('-io' if io else '')
        argv = [ours(build, 'insert_frugalann'), 'grow', '--index', index('qwen3-50m', 'frugalann-' + c['index']) / 'index',
                '--queries', queries, '--source', source, '--begin', s['begin'], '--count', s['count'], '--step', 10000,
                '--checkpoint-every', 10, '--insert-workers', insert_workers, '--query-workers', query_workers,
                '--eval-workers', 64, '--insert-L', 224, '--insert-width', 8, '--L', c['L'], '--width-cap', 32,
                '--prune', c['prune']]
        if c['index'] == 'centroid':
            argv += ['--centroids', inp('qwen3', 'centroids16.fbin')]
        if c.get('rerank', 'resolver') != 'resolver':
            argv += ['--rerank', c['rerank'], '--depth', c['depth'], '--estimate', c['estimate']]
        argv += ['--output', d / 'out']
        e = {'OMP_DYNAMIC': 'false'}
    meta = dict(c, config=config, insert_workers=insert_workers, query_workers=query_workers, rep=rep, io=io, phases=phases,
                n0=s['begin'], gt=str(inp('qwen3', s['gt'])), gt_after=str(inp('qwen3', s['gt_after'])))
    return run(group, name, argv, meta, e, ['--interval', 1], dirs)


def diagnostic():
    """For the FP64 diagnostic, captures FrugalANN's expanded pools on Qwen3 100M (L 90, 64 query workers), runs
    accuracy_frugalann on them for both anchors and writes accuracy.py's tables to $OUT/data/accuracy."""
    capture = query('frugalann', pools=True, group='capture')
    dump = WORK / 'runs' / 'accuracy'
    if not (dump / 'summary.json').exists():
        stage('frugalann', 'qwen3-100m', 'frugalann-pq')
        tool('rm', '-rf', dump)
        tool(ours('opt', 'accuracy_frugalann'), 'run', '--index', index('qwen3-100m', 'frugalann-pq') / 'index', '--queries',
             inp('qwen3', SETS['qwen3-100m']['queries']), '--centroids', inp('qwen3', 'centroids16.fbin'), '--pools',
             capture / 'out' / 'pools.bin', '--operands', capture / 'out' / 'operands.bin', '--output', dump, '--workers', 64)
    if not (OUT / 'data' / 'accuracy' / 'summary.json').exists():
        tool('rm', '-rf', OUT / 'data' / 'accuracy')
        tool(sys.executable, HERE / 'accuracy.py', dump, OUT / 'data' / 'accuracy')
