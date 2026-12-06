"""P6: cold map in less time - stop wasted island work early (task c3952d1315).

Measured (the second PC + local, 35 current A1 islands, results/README.md of source/generator-p6): 81 % of an island build is
the terrain child, 80 % of all island seconds go into attempts that never become the island (failed islands, failed
variants / plan ranks).  Two levers, both behind P6_OFF=1 (= the af4825e behaviour):

1. Same plan, same attempts (exact, every build): a plan rank whose plan is identical to an earlier rank of the
   same seed (F2 routes 'wall' / 'coast' often give the same layout; generator_v3.terrain draws the detail streams
   with detail_rank 0 for every plan with an F2 route, so the rank number does not enter the terrain) would repeat
   the earlier rank's attempts one by one with the same terrain and the same failures.
   The rank is skipped and the earlier rank's last gate result is kept.  A passing island is byte-identical.
2. Attempt budget per candidate (map / stock builds only, P6_MAP=1 set by karte_r5.build_island): a candidate that
   has not passed after CAP terrain attempts is dropped (not built, no gate.json -> the island cache keeps its
   meaning, like a P5B reject).  This only changes WHICH candidates a map builds; every island a map gets is the
   same as before for its class + seed (its passing attempt lies within the budget, the attempt loop up to it is
   unchanged) and the selection rule stays "first passing + fitting candidate in candidate order".
   Deterministic: the budget counts attempts, never seconds (same map on every PC).

P6_PROFILE=<dir>: research only - every konstrukt_a1 child (terrain / build) writes a cProfile file into <dir>.
"""
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

VERSION = 'p6.1'
MARKER = 'p6.json'
CAP_DEFAULT = 3            # terrain attempts per candidate in map mode (model: results/README.md, section 3)


def off():
    return os.environ.get('P6_OFF') == '1'


def map_mode():
    return not off() and os.environ.get('P6_MAP') == '1'


def cap(size, map_build=None):
    """Terrain attempts a map candidate may use (None = no budget).  P6_CAP / P6_CAP_<size> override (0 = none).
    map_build=None: the child's own P6_MAP flag; True: the budget a map build would get (karte_r5 parent)."""
    if off() or not (map_mode() if map_build is None else map_build):
        return None
    import p8_fast                     # P8: VS / VM get their own measured budget (CAP_V; P8_OFF=1: CAP_DEFAULT)
    dflt = p8_fast.cap_default(size) or CAP_DEFAULT
    v = os.environ.get(f'P6_CAP_{size}', os.environ.get('P6_CAP', str(dflt)) if dflt == CAP_DEFAULT else str(dflt))
    try:
        v = int(v)
    except ValueError:
        v = dflt
    return v if v > 0 else None


# ------------------------------------------------------------------ 1. identical plan ranks
IGNORE = ('rank', 'seconds', 'a1_log', 'a1_candidates')


def _canon(v):
    try:
        import numpy as np
    except ImportError:            # pragma: no cover
        np = None
    if isinstance(v, dict):
        return ('d', tuple(sorted(((repr(k), _canon(x)) for k, x in v.items()), key=lambda t: t[0])))
    if isinstance(v, (list, tuple)):
        return ('l' if isinstance(v, list) else 't', tuple(_canon(x) for x in v))
    if np is not None and isinstance(v, np.ndarray):
        return ('a', v.dtype.str, v.shape, hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
    if np is not None and isinstance(v, np.generic):
        return ('g', v.dtype.str, repr(v.item()))
    if isinstance(v, (str, int, float, bool, type(None))):
        return ('s', type(v).__name__, repr(v))
    if isinstance(v, (set, frozenset)):
        return ('S', tuple(sorted(repr(_canon(x)) for x in v)))
    return ('p', hashlib.sha256(pickle.dumps(v)).hexdigest())


def plan_key(plan):
    """Fingerprint of everything in a plan the terrain / build children read.  Left out: the rank number and search
    metadata (seconds, search log).  The F2 route only matters as 'f1' (generator_v3._f2_costs: no F2 river costs)
    versus any other route (its plan-stage effect is already in the plan content; terrain detail_rank is 0 for
    every F2 route)."""
    if not isinstance(plan, dict) or plan.get('gate_fail'):
        return None
    P = dict(plan.get('P') or {})
    if not P.get('f2_route'):
        return None            # no F2 route: generator_v3.terrain draws the detail streams with the rank -> no skip
    d = {k: v for k, v in plan.items() if k not in IGNORE}
    P['f2_route'] = 'f1' if P['f2_route'] == 'f1' else 'f2'
    d['P'] = P
    return hashlib.sha256(repr(_canon(d)).encode()).hexdigest()


class Ranks:
    """Per seed: remembers plan fingerprints and the last gate result of each rank (attempt loops of generator_v3
    and groessen_r3)."""

    def __init__(self):
        self.keys = {}
        self.res = {}
        self.on = not off()

    def same_as(self, rank, plan):
        """Earlier rank with the identical plan, else None (also records this rank)."""
        if not self.on:
            return None
        k = plan_key(plan)
        if k is None:
            return None
        for r, kk in self.keys.items():
            if kk == k and r != rank:
                return r
        self.keys[rank] = k
        return None

    def done(self, rank, res, built):
        if built:
            self.res[rank] = res

    def skip_row(self, rank, r0):
        return dict(plan=rank, variant=None, p6_skip=f'same plan as rank {r0}',
                    error=f'p6: plan rank {rank} = rank {r0} (its attempts would repeat rank {r0} exactly)')


# ------------------------------------------------------------------ 2. attempt budget (map mode)
class Budget:
    def __init__(self, size):
        self.size = size
        self.cap = cap(size)
        self.used = 0

    def take(self, attempts=None):
        """True: one more terrain attempt may run.  False: the candidate's budget is used up.
        P7: `attempts` (the candidate's attempt rows so far): a map candidate whose FIRST terrain failed the slot
        pre-gate is dropped before its second terrain (p7_fast.early_drop; P7_OFF=1: the P6 budget alone)."""
        if self.cap is None:
            return True
        if self.used >= self.cap:
            return False
        import p8_fast
        if attempts is not None and self.used == 1 and p8_fast.early_drop_class(self.size):   # P8: A1 classes only
            import p7_fast
            self.p7 = p7_fast.early_drop(attempts)
            if self.p7:
                return False
        self.used += 1
        return True

    def reason(self):
        if getattr(self, 'p7', None):
            return self.p7
        return f'p6: no pass in {self.cap} terrain attempts (map attempt budget, candidate dropped)'

    def refund(self):
        """Hotfix 0.12.4 (#1): a crashed terrain child is not a terrain attempt - its budget slot comes back."""
        if self.cap is not None and self.used > 0:
            self.used -= 1


def capped(res):
    """No gate.json for this result: P6 budget drop or (hotfix 0.12.4, #1) a crash error."""
    return bool(res and (res.get('p6_cap') or res.get('error')))


# ------------------------------------------------------------------ 3. hotfix 0.12.4 (GitHub #1): crash != rejection
# A terrain child that ends with an exception / exit code != 0 is an ERROR (broken installation, corrupt work
# folder, a bug), not a seed that failed the quality checks: it does not use up the attempt budget, the result
# carries 'error' (text + traceback tail) and no gate.json is written (the cache never remembers a crash as a
# rejection).  The same error in two attempts in a row stops the seed at once.  Deliberate terrain rejections that
# leave the child with an exception stay rejections: REJECT_PREFIXES (run_v16 G2, used by seed_s2).
REJECT_PREFIXES = ('G2:',)


def _log_lines(log, n=60):
    try:
        with open(log, encoding='utf-8', errors='replace') as fh:
            return [ln.rstrip() for ln in fh.read().strip().splitlines()[-n:]]
    except OSError:
        return []


def crash_of(log, code):
    """dict(error, tail, sig) for a child that ended with exit `code` != 0, None for a deliberate rejection."""
    lines = [ln for ln in _log_lines(log) if ln.strip()]
    start = max([i for i, ln in enumerate(lines) if ln.startswith('Traceback')] or [max(len(lines)-6, 0)])
    tail = lines[start:][-12:]
    exc = lines[-1].strip() if lines else 'exit code %s' % code
    msg = exc.split(':', 1)[1].strip() if ':' in exc else ''
    if any(msg.startswith(p) or exc.startswith(p) for p in REJECT_PREFIXES):
        return None
    return dict(error='terrain process failed (exit code %s): %s' % (code, exc), tail='\n'.join(tail), sig=exc)


class Crashes:
    """Per seed: record crashed terrain attempts; result() -> the error result (repeat or every attempt crashed)."""
    def __init__(self):
        self.rows = []
        self.repeat = None

    def add(self, at, crash, attempts, budget=None):
        """`at` is already the last row of `attempts`.  True: the attempt before crashed the same way - stop."""
        at['crash'] = crash['error']
        at['crash_tail'] = crash['tail']
        self.rows.append(crash)
        if budget is not None:
            budget.refund()
        prev = attempts[-2] if len(attempts) >= 2 and attempts[-1] is at else None
        if prev is not None and prev.get('crash') == crash['error']:
            self.repeat = crash
        return self.repeat is not None

    def result(self, base, attempts, cap=None):
        """The error result: the repeated crash, else (every attempt crashed) the last one, else None."""
        c = self.repeat
        if c is None and self.rows and attempts and all(a.get('crash') or a.get('p6_skip') for a in attempts):
            c = self.rows[-1]
        if c is None:
            return None
        return dict(base, passed=False, failed=['error: '+c['sig']], error=c['error'], error_tail=c['tail'],
                    error_repeated=self.repeat is not None, crashed_attempts=len(self.rows), p6_cap=cap)


def check_last(crashes, attempts, sd, budget=None):
    """groessen_r3 (L / M / S / VS / VM): classify the terrain failure of the previous attempt (its loop body stays
    as in 0.12.3 / seed_s2).  True: the same error twice in a row - stop the seed."""
    last = attempts[-1] if attempts else None
    if not last or last.get('crash_checked') or not str(last.get('error') or '').startswith('terrain: '):
        return crashes.repeat is not None
    last['crash_checked'] = True
    tag = f"p{last['plan']}v{last['variant']}" if last.get('plan') else f"v{last.get('variant')}"
    crash = crash_of(Path(sd)/f'run-{tag}.log', '!= 0')
    return crash is not None and crashes.add(last, crash, attempts, budget)


def error_fields(res):
    """The error keys of a generate() result for the P6 marker (empty dict without an error)."""
    return {k: res[k] for k in ('error', 'error_tail', 'error_repeated', 'crashed_attempts') if res and k in res}


def write_marker(sd, res):
    sd.mkdir(parents=True, exist_ok=True)
    f = sd/MARKER
    tmp = f.with_name(f'{f.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(res, version=VERSION, t=time.time()), indent=2, default=str))
    tmp.replace(f)


def read_marker(sd, since=0.):
    """The P6 budget reject of the child that ran after `since` (epoch seconds), else None (no stale markers)."""
    f = sd/MARKER
    if not f.is_file():
        return None
    try:
        r = json.loads(f.read_text())
    except ValueError:
        return None
    if r.get('version') != VERSION or float(r.get('t', 0)) < since:
        return None
    return r


def clear_marker(sd):
    try:
        (sd/MARKER).unlink()
    except OSError:
        pass


# ------------------------------------------------------------------ research: profile of the children
def profiled(fn, argv):
    d = os.environ.get('P6_PROFILE')
    if not d:
        return fn(argv)
    import cProfile
    os.makedirs(d, exist_ok=True)
    tag = '-'.join(str(a).strip('_') for a in argv[1:3])
    pr = cProfile.Profile()
    t0 = time.time()
    try:
        return pr.runcall(fn, argv)
    finally:
        pr.dump_stats(os.path.join(d, f'{tag}-{os.getpid()}.prof'))
        with open(os.path.join(d, 'children.jsonl'), 'a') as fh:
            fh.write(json.dumps(dict(argv=[str(a) for a in argv], t0=t0, s=round(time.time()-t0, 1))) + '\n')


# ------------------------------------------------------------------ 3. map zip: deflate in threads, same bytes
def _files(root, folders):
    out = []
    for folder in folders:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                out.append(path)
    return out


class _Raw:
    """Stands in for the zipfile compressor: the data is already deflated."""

    def compress(self, data):
        return bytes(data)

    def flush(self):
        return b''


def zip_folders(zpath, root, folders, level=3, workers=None):
    """The map zip of karte_r5 (ZipFile(zpath, 'w', ZIP_DEFLATED, compresslevel=level); archive.write(path,
    path.relative_to(root)) for every file of every folder in sorted rglob order) with the deflate of the members in
    a thread pool (zlib releases the GIL).  Same members, same order, same headers, same raw deflate stream
    (zlib.compressobj(level, DEFLATED, -15) like zipfile) -> the same archive bytes.  The members are written
    through ZipFile.open(zinfo, 'w') with its compressor switched off; if that private interface is missing the
    plain sequential loop runs.  Returns the member count."""
    import zipfile
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    files = _files(root, folders)
    workers = workers or max(1, min(8, (os.cpu_count() or 2)))

    def deflate(path):
        data = path.read_bytes()
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        return zlib.crc32(data), len(data), c.compress(data)+c.flush()

    attrs = ('_compressor', '_file_size', '_crc', '_compress_size')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=level) as archive:
        if off() or len(files) < 2:
            for path in files:
                archive.write(path, path.relative_to(root))
            return len(files)
        win = workers*4
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(deflate, p) for p in files[:win]]
            for i, path in enumerate(files):
                if i+win < len(files):
                    futs.append(ex.submit(deflate, files[i+win]))
                crc, size, raw = futs[i].result()
                futs[i] = None
                zinfo = zipfile.ZipInfo.from_file(path, path.relative_to(root))
                if zinfo.file_size != size:                      # file changed on disk: the plain path
                    archive.write(path, path.relative_to(root))
                    continue
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                if hasattr(zinfo, 'compress_level'):             # Python >= 3.13 name (ZipFile.write sets it)
                    zinfo.compress_level = level
                else:                                            # Python <= 3.12 (__slots__)
                    zinfo._compresslevel = level
                with archive.open(zinfo, 'w') as w:
                    if all(hasattr(w, a) for a in attrs) and w._compressor is not None:
                        w._compressor = _Raw()                   # raw deflate stream passes through, then the
                        w.write(raw)                             # real size + CRC (close() writes the header)
                        w._file_size, w._crc = size, crc
                    else:                                        # private interface changed: zipfile deflates
                        w.write(path.read_bytes())
    return len(files)
