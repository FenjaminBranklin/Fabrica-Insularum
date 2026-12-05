"""P2b: persistent cache of the mine window probe results (p2a_window.Probe.measure) across builds.

A window probe answers (width, row) for one pasted OG mine window.  P2a showed that this answer depends on the whole
map (build_area keeps the 14 biggest groups, the access test the largest walkable component), so the key hashes
EVERY input of the probe - nothing is cropped:

* base terrain of the filter: out['h'], out['area'], out['river_dist'], out['og_site_patch'], out['f1_src_patch'],
  out['m1_pool_keep'], out['a1_mines'] (full arrays, dtype + shape + bytes) and shape / dtype of the grids the
  paste only writes (gdisp, rdisp, trees, grit, ids, alpha);
* the candidate: site (every entry, the OG island data I by all its array / value attributes), k, t, offset, room,
  size, position, want_width, check_window, own_check, crop;
* parameters: the env switches read at call time (N4_CLASS, N4_DLC_OFF, SM_A1_OFF, A1_SIZE, F1_SIZE), the live
  module constants and the code of every module-level function of the probe modules (catches G1_TUNE / B3_TUNE and
  run-time replacements, e.g. by the continent code);
* code version: sha256 of the source files of the probe modules, of every module whose functions sit in their
  namespaces, of this file, plus the Python / numpy / scipy versions.

Any difference gives another key (no hit).  The stored value is the pickled (width, row) of the computed probe, so a
hit returns exactly what the probe returned.

Storage: one SQLite file <WS>/work/cache-p2/p2b.sqlite (P2B_DIR overrides the folder), LRU: every hit refreshes the
entry's use stamp, and when the stored bytes exceed P2B_MAX_MB (default 2048 = 2 GB) the least recently used entries
are deleted down to 90 % of the limit.  P2B_OFF=1: no cache (the plain P2a probe).  P2B_CHECK=1: every hit is also
computed and compared (research / tests; STATS['bad'] counts differences, the computed answer is returned).
P2B_STATS=<file>: one JSON line with the counters at process exit.  Writes are batched (P2B_BATCH entries, default
64) and flushed at the end of every filter and at exit; a cache that cannot be opened or written only costs hits.
"""
import atexit
import hashlib
import os
import pathlib
import pickle
import sys
import time
import types

import numpy as np

VERSION = 'p2b-1'
MODULES = ('grund_g1', 'p2a_window', 'slots_v112', 'minen_f3', 'plateau_b3', 'f1_export')
OUT_FIELDS = ('h', 'area', 'river_dist', 'og_site_patch', 'f1_src_patch', 'm1_pool_keep', 'a1_mines')
WRITE_ONLY = ('gdisp', 'rdisp', 'trees', 'grit', 'ids', 'alpha')
ENV = ('N4_CLASS', 'N4_DLC_OFF', 'SM_A1_OFF', 'A1_SIZE', 'F1_SIZE')
STATE = frozenset(('MINE_STATS', 'CHECK'))          # run-time counters of grund_g1 (not parameters)
STATS = {'hit': 0, 'miss': 0, 'stored': 0, 'bad': 0, 'checked': 0, 'uncacheable': 0, 'evicted': 0,
         'filters': 0, 's_key': 0., 's_base': 0., 's_lookup': 0., 's_probe': 0., 's_flush': 0., 'error': ''}


def off():
    return os.environ.get('P2B_OFF', '') == '1'


class Unhashable(Exception):
    pass


# ------------------------------------------------------------------ deterministic fingerprints
def _feed(hs, obj, depth=0):
    """Feed a type-tagged, deterministic encoding of obj into the hash; Unhashable for objects without one."""
    if depth > 12:
        raise Unhashable('depth')
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes)):
        hs.update(b'%s:%s;' % (type(obj).__name__.encode(), repr(obj).encode()))
    elif isinstance(obj, pathlib.PurePath):        # OG data paths (static decoded game files)
        hs.update(b'path:%s;' % str(obj).encode())
    elif isinstance(obj, np.generic):
        hs.update(b'np%s:%s;' % (obj.dtype.str.encode(), obj.tobytes()))
    elif isinstance(obj, np.ndarray):
        if obj.dtype == object:
            hs.update(b'oarr%s;' % repr(obj.shape).encode())
            for v in obj.ravel():
                _feed(hs, v, depth+1)
        else:
            hs.update(b'arr%s%s;' % (obj.dtype.str.encode(), repr(obj.shape).encode()))
            hs.update(memoryview(np.ascontiguousarray(obj)).cast('B'))
    elif isinstance(obj, (list, tuple)):
        hs.update(b'%s%d[' % (type(obj).__name__.encode(), len(obj)))
        for v in obj:
            _feed(hs, v, depth+1)
        hs.update(b']')
    elif isinstance(obj, (set, frozenset)):
        hs.update(b'set%d[' % len(obj))
        for d in sorted(_digest(v, depth+1) for v in obj):
            hs.update(d)
        hs.update(b']')
    elif isinstance(obj, dict):
        hs.update(b'dict%d{' % len(obj))
        for d in sorted(_digest(k, depth+1)+_digest(v, depth+1) for k, v in obj.items()):
            hs.update(d)
        hs.update(b'}')
    elif isinstance(obj, types.FunctionType):
        _feed_code(hs, obj.__code__, depth+1)
        hs.update(b'fn%s.%s;' % (str(obj.__module__).encode(), obj.__qualname__.encode()))
        for v in (obj.__defaults__ or ()):
            _feed(hs, v, depth+1)
        for cell in (obj.__closure__ or ()):
            try:
                _feed(hs, cell.cell_contents, depth+1)
            except (Unhashable, ValueError):
                hs.update(b'cell?;')
    elif hasattr(obj, '__dict__') and not isinstance(obj, (type, types.ModuleType)):
        hs.update(b'obj%s.%s{' % (type(obj).__module__.encode(), type(obj).__qualname__.encode()))
        _feed(hs, dict(vars(obj)), depth+1)
        hs.update(b'}')
    else:
        raise Unhashable(type(obj).__name__)


def _digest(obj, depth=0):
    hs = hashlib.sha256()
    _feed(hs, obj, depth)
    return hs.digest()


def _feed_code(hs, code, depth):
    hs.update(b'code%s;' % code.co_name.encode())
    hs.update(code.co_code)
    hs.update(repr(code.co_names).encode())
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            _feed_code(hs, c, depth+1)
        else:
            hs.update(b'%s:%s;' % (type(c).__name__.encode(), repr(c).encode()))


_FILES = {}


def _file_sha(path):
    try:
        st = os.stat(path)
    except OSError:
        return 'missing'
    k = (path, st.st_mtime_ns, st.st_size)
    if k not in _FILES:
        with open(path, 'rb') as f:
            _FILES[k] = hashlib.sha256(f.read()).hexdigest()
    return _FILES[k]


def code_key():
    """Code version + parameters: source files, live module constants / functions, library versions, env switches."""
    import scipy
    hs = hashlib.sha256()
    hs.update(('%s|%s|%s|%s' % (VERSION, sys.version, np.__version__, scipy.__version__)).encode())
    files = {os.path.abspath(__file__)}
    for name in MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            hs.update(b'nomod:%s;' % name.encode())
            continue
        files.add(os.path.abspath(mod.__file__))
        hs.update(b'mod:%s{' % name.encode())
        for attr in sorted(vars(mod)):
            if attr.startswith('__') or attr in STATE:
                continue
            val = vars(mod)[attr]
            if isinstance(val, types.ModuleType):
                continue
            if isinstance(val, type):
                if getattr(val, '__module__', None) != name:
                    continue
                val = dict((m, f) for m, f in vars(val).items() if isinstance(f, types.FunctionType))
                hs.update(b'class:')
            if isinstance(val, types.FunctionType):
                src = getattr(val.__code__, 'co_filename', '')
                if src and os.path.isfile(src):
                    files.add(os.path.abspath(src))
            elif attr.startswith('_'):
                continue                   # private module state (memo dicts, caches) is not a parameter
            sub = hashlib.sha256()
            try:
                _feed(sub, val)
            except Unhashable:
                sub.update(b'?%s' % type(val).__name__.encode())
            hs.update(attr.encode()+b'='+sub.digest())
        hs.update(b'}')
    for path in sorted(files):
        hs.update(('%s=%s;' % (os.path.basename(path), _file_sha(path))).encode())
    for name in ENV:
        hs.update(('%s=%r;' % (name, os.environ.get(name))).encode())
    return hs.digest()


def base_key(out):
    """Every grid / patch of `out` the probe reads (full arrays) + shape / dtype of the write-only paste grids."""
    hs = hashlib.sha256()
    for field in OUT_FIELDS:
        hs.update(b'F:%s;' % field.encode())
        if field in out:
            _feed(hs, out[field])
        else:
            hs.update(b'absent;')
    for field in WRITE_ONLY:
        v = out.get(field)
        hs.update(('W:%s=%s;' % (field, None if v is None else (v.dtype.str, v.shape))).encode())
    return hs.digest()


_SRC = {}


def site_key(site):
    """Every entry of the site dict; the OG island data I by all of its attributes (memo per object)."""
    hs = hashlib.sha256()
    for name in sorted(site):
        hs.update(b'S:%s=' % str(name).encode())
        val = site[name]
        if name == 'I':
            ident = id(val)
            got = _SRC.get(ident)
            if got is None or got[0] is not val:
                got = _SRC[ident] = (val, _digest(val))
            hs.update(got[1])
        else:
            _feed(hs, val)
    return hs.digest()


# ------------------------------------------------------------------ SQLite store (LRU, size cap)
class Store(object):
    def __init__(self, folder):
        import sqlite3
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, 'p2b.sqlite')
        self.db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS probe (key BLOB PRIMARY KEY, value BLOB NOT NULL, '
                        'size INTEGER NOT NULL, used REAL NOT NULL)')
        self.db.execute('CREATE INDEX IF NOT EXISTS probe_used ON probe (used)')
        self.limit = int(float(os.environ.get('P2B_MAX_MB', '2048'))*1024*1024)
        self.batch = max(1, int(os.environ.get('P2B_BATCH', '64')))
        self.new = {}
        self.touched = {}
        self.total = self.size()
        self.trim()

    def get(self, key):
        if key in self.new:
            return self.new[key]
        try:
            row = self.db.execute('SELECT value FROM probe WHERE key=?', (key,)).fetchone()
        except Exception as e:                       # locked / broken file: a miss
            STATS['error'] = '%s: %s' % (type(e).__name__, e)
            return None
        if row is None:
            return None
        self.touched[key] = time.time()
        return bytes(row[0])

    def put(self, key, value):
        self.new[key] = value
        if len(self.new) >= self.batch:
            flush()

    def flush(self):
        if not (self.new or self.touched):
            return
        now = time.time()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.executemany('INSERT OR REPLACE INTO probe (key, value, size, used) VALUES (?, ?, ?, ?)',
                                [(k, v, len(k)+len(v)+48, now) for k, v in self.new.items()])
            self.db.executemany('UPDATE probe SET used=? WHERE key=?', [(u, k) for k, u in self.touched.items()])
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK')
            raise
        STATS['stored'] += len(self.new)
        self.total += sum(len(k)+len(v)+48 for k, v in self.new.items())
        grew = bool(self.new)
        self.new, self.touched = {}, {}
        if grew and self.total > self.limit:
            self.total = self.size()
            self.trim()

    def size(self):
        return int(self.db.execute('SELECT COALESCE(SUM(size), 0) FROM probe').fetchone()[0])

    def trim(self):
        """LRU: above the limit delete the least recently used entries down to 90 % of it."""
        total = self.size()
        if total <= self.limit:
            return
        goal = total-int(self.limit*.9)
        gone, keys = 0, []
        for key, size in self.db.execute('SELECT key, size FROM probe ORDER BY used, key'):
            keys.append((key,))
            gone += size
            if gone >= goal:
                break
        self.db.execute('BEGIN IMMEDIATE')
        self.db.executemany('DELETE FROM probe WHERE key=?', keys)
        self.db.execute('COMMIT')
        STATS['evicted'] += len(keys)
        self.total = self.size()


_STORE = {}


def folder():
    if os.environ.get('P2B_DIR'):
        return os.environ['P2B_DIR']
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work', 'cache-p2')


def store():
    """The process-wide store (None when it cannot be opened: then every probe is computed)."""
    path = folder()
    if path not in _STORE:
        try:
            _STORE[path] = Store(path)
        except Exception as e:                       # read-only folder, locked or broken file: no cache
            STATS['error'] = '%s: %s' % (type(e).__name__, e)
            _STORE[path] = None
    return _STORE[path]


def flush():
    for st in _STORE.values():
        if st is not None:
            t0 = time.perf_counter()
            try:
                st.flush()
            except Exception as e:
                STATS['error'] = '%s: %s' % (type(e).__name__, e)
                st.new, st.touched = {}, {}
            STATS['s_flush'] += time.perf_counter()-t0


@atexit.register
def _exit():
    flush()
    if os.environ.get('P2B_STATS'):
        import json
        with open(os.environ['P2B_STATS'], 'a') as f:
            f.write(json.dumps(dict(STATS, pid=os.getpid(), folder=folder()), sort_keys=True)+'\n')


# ------------------------------------------------------------------ the probe with the cache in front
def measure(state, out, site, k, t, offset, room, size, position, want_width, check_window, own_check, crop):
    """p2a_window.Probe(out).measure(...) through the cache.  state = the per-filter dict of grund_g1 (holds the
    Probe, built only on the first miss, and the base / code keys of this filter)."""
    import p2a_window

    def compute():
        base = state.get('probe')
        if base is None or not base.valid(out):
            base = state['probe'] = p2a_window.Probe(out)
        t0 = time.perf_counter()
        res = base.measure(site, k, t, offset, room, size, position, want_width, check_window, own_check, crop)
        STATS['s_probe'] += time.perf_counter()-t0
        return res

    if off():
        return compute()
    st = store()
    if st is None:
        return compute()
    t0 = time.perf_counter()
    ident = (out['h'], out['area'], out.get('river_dist'))
    keys = state.get('p2b')
    if keys is None or any(a is not b for a, b in zip(keys[0], ident)):
        flush()                                      # a new filter: write the previous one's entries
        STATS['filters'] += 1
        t1 = time.perf_counter()
        keys = state['p2b'] = (ident, base_key(out)+code_key())
        STATS['s_base'] += time.perf_counter()-t1
    try:
        hs = hashlib.sha256(keys[1])
        hs.update(site_key(site))
        _feed(hs, (k, t, offset, room, size, position, want_width, check_window, own_check, crop))
        key = hs.digest()
    except Unhashable:
        STATS['uncacheable'] += 1
        STATS['s_key'] += time.perf_counter()-t0
        return compute()
    STATS['s_key'] += time.perf_counter()-t0
    t0 = time.perf_counter()
    got = st.get(key)
    STATS['s_lookup'] += time.perf_counter()-t0
    if got is not None:
        STATS['hit'] += 1
        if os.environ.get('P2B_CHECK', '') == '1':
            fresh = compute()
            STATS['checked'] += 1
            if _digest(fresh) != _digest(pickle.loads(got)):
                STATS['bad'] += 1
                print('p2b check MISMATCH', site.get('src'), k, tuple(t), offset, flush=True)
            return fresh
        return pickle.loads(got)
    STATS['miss'] += 1
    res = compute()
    st.put(key, pickle.dumps(res, 4))
    return res
