"""P5C: island stock ('Vorrat') - build passing islands per class in the background, maps take them first.

    python karte_r5.py vorrat [--ziel XL=6,L=4,M=10,S=8,VM=3,VS=3] [--gaming] [--jobs N] [--max-gb 10] [--stunden H]
    python karte_r5.py vorrat --status          stock per class, disk use, running build
    python karte_r5.py vorrat --stop            stop a running service now (kills its build, cache stays valid)

Stock island = an island of the normal island cache (karte_r5.work_dir) that passes its class gate of the current
generator version (karte_r5.cached) AND fits the OG place of its class (karte_r5.land_fit, MAX_OVERHANG) - exactly the
rule a map applies to a candidate.  Nothing about an island changes: the service builds through karte_r5.select ->
build_island (same child command, same P5B fit, same P5D admission / gaming mode / RAM pause / CPU cap).

Seeds: the map range 1-999 (karte_r5.SEED_RANGE['vorrat']), stock order = sha256('r5', 'vorrat', 0, cls, seed).  A
stock island is therefore an ordinary map island: own RandomIsland asset, GUID = GUID_ISLAND0 + 2000 * class index +
seed, stable mod id per class + seed (two packages that share an island ship the same mod), and never a pool seed
(1000-1999), so a map package and a pool package can not define the same GUID.

Index: work/r5/vorrat/vorrat.json (written atomically: tmp + fsync + os.replace, under a lock file).  It is only
bookkeeping (added / used / size); the truth is the cache, every read re-checks karte_r5.cached + land_fit.  A build
that is killed has no gate.json, so it never counts; the service removes the seed folder of a build it killed itself.

Used: a map marks the islands it ships as used (map code + time).  Used islands do not count for the target, so the
service builds replacements.  Disk limit (default 10 GB, --max-gb / env VORRAT_MAX_GB, saved in the index): sum of the
stock islands' folders.  Eviction order: 1. used islands (their files are in the map package), oldest use first;
2. unused islands above the class target, oldest first; 3. only if still over the limit (limit lowered by the user):
the oldest unused islands.  A new build starts only if its estimated size fits after 1 + 2.
P5C_OFF=1 (or karte ... --ohne-vorrat): maps ignore the stock (pure seed selection, old behaviour).
"""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

VERSION = 'p5c.1'
ZIEL = dict(XL=6, L=4, M=10, S=8, VM=3, VS=3)
CLASSES = ('XL', 'L', 'M', 'S', 'VM', 'VS')
EST_GB = dict(XL=0.5, L=0.5, M=0.2, S=0.12, VM=0.2, VS=0.12)      # the second PC 29.11.: size of a passed seed folder
MAX_GB = 10.0


def K():
    import karte_r5
    return karte_r5


def off():
    return os.environ.get('P5C_OFF') == '1'


def root():
    return Path(os.environ['VORRAT_DIR']) if os.environ.get('VORRAT_DIR') else K().WORK/'vorrat'


def p_index():
    return root()/'vorrat.json'


def p_stop():
    return root()/'STOP'


def p_service():
    return root()/'dienst.json'


def p_maplock():
    return root()/'karte.lock'


def parse_ziel(spec):
    if not spec:
        return dict(ZIEL)
    out = {}
    for part in str(spec).split(','):
        c, n = part.split('=')
        c = c.strip().upper()
        if c not in CLASSES:
            raise ValueError(f'class {c}: stock classes are {CLASSES}')
        out[c] = int(n)
    return out


# ------------------------------------------------------------------ small file helpers
def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}-{threading.get_ident()}.tmp')     # one tmp per thread
    with open(tmp, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(data, indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    for i in range(100):                      # Windows: os.replace fails while a reader has the target open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 99:
                os.remove(tmp)
                raise
            time.sleep(0.05)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def pid_alive(pid):
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
            return code.value == 259                        # STILL_ACTIVE
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class FileLock:
    """Cross-process lock for the index read-modify-write (O_EXCL lock file; a lock of a dead process is broken)."""

    def __init__(self, path, timeout=120):
        self.path, self.timeout = Path(path), timeout

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    owner = int(self.path.read_text() or 0)
                except (OSError, ValueError):
                    owner = 0
                if (owner and not pid_alive(owner)) or time.time()-t0 > self.timeout:
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                    continue
                time.sleep(0.05)

    def __exit__(self, *a):
        try:
            os.remove(self.path)
        except OSError:
            pass


_TLOCK = threading.Lock()


class locked:
    def __enter__(self):
        _TLOCK.acquire()
        self.f = FileLock(root()/'vorrat.lock').__enter__()
        return self

    def __exit__(self, *a):
        try:
            self.f.__exit__()
        finally:
            _TLOCK.release()


# ------------------------------------------------------------------ stock = current, passing, fitting cache islands
def key(cls, seed):
    return f'{cls}-{int(seed):04d}'


def stock_ok(cls, seed):
    """True when the cached island counts as stock: current gate PASS and fits the OG place of its class."""
    k = K()
    g = k.cached(cls, seed)
    if g is None or not g.get('passed'):
        return False
    ov = k.land_fit(cls, seed).get('overhang')
    return ov is not None and ov <= k.MAX_OVERHANG


def seeds_on_disk(cls):
    k = K()
    d = k.work_dir(cls, 1).parent
    lo, hi = k.SEED_RANGE['vorrat']
    out = []
    if d.is_dir():
        for p in d.iterdir():
            if p.is_dir() and p.name.startswith('s') and p.name[1:].isdigit() and lo <= int(p.name[1:]) <= hi:
                out.append(int(p.name[1:]))
    return sorted(out)


def folder_gb(path):
    tot = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return round(tot/2**30, 4)


def load():
    idx = read_json(p_index()) or {}
    idx.setdefault('version', VERSION)
    idx.setdefault('islands', {})
    return idx


def save(idx):
    idx['version'] = VERSION
    idx['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    write_atomic(p_index(), idx)


def refresh(classes=CLASSES, busy=()):
    """Index <- cache: add current passing + fitting islands (also ones a map built), drop islands that no longer
    count (deleted, other generator version).  busy = (cls, seed) being built right now (never touched)."""
    with locked():
        idx = load()
        isl = idx['islands']
        seen = set()
        for c in classes:
            for s in seeds_on_disk(c):
                k_ = key(c, s)
                if (c, s) in busy:
                    continue
                gate = K().work_dir(c, s)/'gate.json'
                mt = gate.stat().st_mtime if gate.is_file() else None
                old = isl.get(k_)
                if old is not None and old.get('gate_t') == mt and mt is not None:
                    g = K().cached(c, s)                  # same gate file as indexed: fit known, version re-checked
                    if g is None or not g.get('passed'):
                        continue
                elif not stock_ok(c, s):
                    continue
                seen.add(k_)
                if k_ not in isl:
                    t = mt or time.time()
                    isl[k_] = dict(cls=c, seed=s, gb=folder_gb(K().work_dir(c, s)), gate_t=mt,
                                   added=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t)), added_t=t, used=[])
                else:
                    isl[k_]['gate_t'] = mt
        for k_ in list(isl):
            if isl[k_]['cls'] in classes and k_ not in seen and (isl[k_]['cls'], isl[k_]['seed']) not in busy:
                del isl[k_]
        save(idx)
        return idx


def available(idx, cls):
    return sorted([v for v in idx['islands'].values() if v['cls'] == cls and not v.get('used')],
                  key=lambda v: v['seed'])


def deficit(idx, ziel):
    return {c: max(0, n-len(available(idx, c))) for c, n in ziel.items()}


def est_gb(idx, cls):
    """Expected folder size of a new island of the class: median of the stock islands of the class, else EST_GB."""
    v = sorted(x['gb'] for x in idx['islands'].values() if x['cls'] == cls and x.get('gb'))
    return v[len(v)//2] if v else EST_GB[cls]


def total_gb(idx):
    return round(sum(v.get('gb') or 0 for v in idx['islands'].values()), 3)


def _allowed_roots():
    k = K()
    r = [os.path.realpath(str(k.BASE/'work'))]
    if os.environ.get('A1_SEED_ROOT'):
        r.append(os.path.realpath(os.environ['A1_SEED_ROOT']))
    return r


def remove_island(cls, seed, log=print):
    """Delete the seed folder of one island (regenerable: the build is deterministic from class + seed).  Refuses any
    folder that does not resolve inside this WS's work/ (or A1_SEED_ROOT) - a junction to another root is kept."""
    d = K().work_dir(cls, seed)
    real = os.path.realpath(str(d))
    if not any(real.startswith(r+os.sep) for r in _allowed_roots()) or Path(real).name != d.name:
        log(f'P5C: {key(cls, seed)} not removed: {real} is outside the own work folder')
        return False
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)
    return not d.exists()


def evict_plan(idx, max_gb, ziel, need_gb=0.0):
    """Islands to remove so that total + need_gb <= max_gb (order: used oldest use, surplus unused oldest).
    Returns (victims, fits).  Step 3 (unused within the target) only for need_gb == 0 (enforcing a lowered limit)."""
    isl = list(idx['islands'].values())
    tot = sum(v.get('gb') or 0 for v in isl)
    victims = []
    used = sorted([v for v in isl if v.get('used')], key=lambda v: v['used'][-1].get('t', 0))
    unused = sorted([v for v in isl if not v.get('used')], key=lambda v: v.get('added_t', 0))
    have = {c: sum(1 for v in unused if v['cls'] == c) for c in CLASSES}
    surplus = []
    for v in unused:                                  # oldest first; drop while the class stays >= target
        if have[v['cls']] > ziel.get(v['cls'], 0):
            surplus.append(v)
            have[v['cls']] -= 1
    steps = [used, surplus] + ([[v for v in unused if v not in surplus]] if need_gb == 0 else [])
    for group in steps:
        for v in group:
            if tot+need_gb <= max_gb+1e-9:
                return victims, True
            victims.append(v)
            tot -= v.get('gb') or 0
    return victims, tot+need_gb <= max_gb+1e-9


def evict(max_gb, ziel, need_gb=0.0, busy=(), log=print):
    with locked():
        idx = load()
        victims, fits = evict_plan(idx, max_gb, ziel, need_gb)
        for v in victims:
            if (v['cls'], v['seed']) in busy:
                continue
            if remove_island(v['cls'], v['seed'], log):
                idx['islands'].pop(key(v['cls'], v['seed']), None)
                log(f'P5C: disk limit {max_gb} GB - removed {key(v["cls"], v["seed"])} '
                    f'({"used in "+v["used"][-1]["map"] if v.get("used") else "unused"}, {v.get("gb")} GB)')
        save(idx)
        return idx, fits


def mark_used(islands, code):
    """A finished map package ships these (cls, seed): they no longer count as free stock."""
    t = time.time()
    with locked():
        idx = load()
        for c, s in islands:
            if c not in CLASSES:
                continue
            k_ = key(c, s)
            if k_ not in idx['islands']:
                d = K().work_dir(c, s)
                if not d.is_dir():
                    continue
                idx['islands'][k_] = dict(cls=c, seed=s, gb=folder_gb(d), added=time.strftime('%Y-%m-%d %H:%M:%S'),
                                          added_t=t, used=[])
            idx['islands'][k_].setdefault('used', []).append(dict(map=code, t=t, at=time.strftime('%Y-%m-%d %H:%M:%S')))
        save(idx)


def busy_now():
    """(cls, seed) the running service builds right now (a map never picks them)."""
    st = read_json(p_service()) or {}
    if not pid_alive(st.get('pid')):
        return set()
    return {(b[0], int(b[1])) for b in st.get('building') or []}


def take(needs, map_seed, log=print):
    """Map: free stock islands per class, in the map's own candidate order (sha256 of the map seed) - deterministic
    for a given stock.  Returns {cls: [seed, ...]} with at most needs[cls] seeds."""
    k = K()
    idx = refresh()
    busy = busy_now()
    out = {}
    for c, n in needs.items():
        if c not in CLASSES or n <= 0:
            continue
        free = [v['seed'] for v in available(idx, c) if (c, v['seed']) not in busy]
        free = [s for s in free if stock_ok(c, s)]
        free.sort(key=lambda s: k._h('r5', 'karte', map_seed, c, s))
        if free[:n]:
            out[c] = free[:n]
    log(f'P5C: stock -> map {sum(len(v) for v in out.values())} islands {dict((c, len(v)) for c, v in out.items())}'
        f' (needs {needs})')
    return out


class MapLock:
    """While a map is built the service starts no new island build (the map gets the machine)."""

    def __enter__(self):
        root().mkdir(parents=True, exist_ok=True)
        write_atomic(p_maplock(), dict(pid=os.getpid(), t=time.time()))
        return self

    def __exit__(self, *a):
        try:
            os.remove(p_maplock())
        except OSError:
            pass


def map_running():
    st = read_json(p_maplock())
    return bool(st) and pid_alive(st.get('pid'))


# ------------------------------------------------------------------ the service
def kill_children(log=print):
    """Terminate the running build trees of this process (P5D governor children; python processes only)."""
    import p5d_par as P5D
    with P5D.GOV.lock:
        procs = list(P5D.GOV.children.values())
    for p in procs:
        try:
            if os.name == 'nt':
                import ctypes
                k = ctypes.windll.kernel32
                k.OpenProcess.restype = ctypes.c_void_p
                for pid in reversed(P5D._descendants_nt(p.pid)):
                    h = k.OpenProcess(0x0001, False, pid)        # PROCESS_TERMINATE
                    if h:
                        k.TerminateProcess(ctypes.c_void_p(h), 1)
                        k.CloseHandle(ctypes.c_void_p(h))
            else:
                import signal
                try:
                    g = os.getpgid(p.pid)
                    if g != os.getpgrp():
                        os.killpg(g, signal.SIGKILL)
                except OSError:
                    pass
                p.kill()
            log(f'P5C: build process {p.pid} stopped')
        except Exception as e:                            # noqa: BLE001
            log(f'P5C: stop of {p.pid} failed: {e!r}')
    return len(procs)


def request_stop():
    root().mkdir(parents=True, exist_ok=True)
    write_atomic(p_stop(), dict(t=time.time(), by=os.getpid()))
    st = read_json(p_service()) or {}
    return pid_alive(st.get('pid'))


def status():
    idx = refresh(busy=busy_now())
    st = read_json(p_service()) or {}
    ziel = st.get('ziel') or idx.get('ziel') or ZIEL
    rows = {c: dict(free=len(available(idx, c)), used=sum(1 for v in idx['islands'].values() if v['cls'] == c
                                                           and v.get('used')), ziel=ziel.get(c, 0)) for c in CLASSES}
    return dict(version=VERSION, classes=rows, disk_gb=total_gb(idx), max_gb=idx.get('max_gb', MAX_GB),
                service=dict(st, alive=pid_alive(st.get('pid'))), map_running=map_running())


def dienst(ziel=None, max_gb=None, jobs=None, hours=None, log=print, poll=1.0):
    """Build stock islands until every class reaches its target (or STOP / time limit / disk limit).
    Builds go through karte_r5.select (P5D plan_jobs; --gaming = 1 build BelowNormal, RAM pause, CPU cap)."""
    k = K()
    ziel = dict(ziel or ZIEL)
    root().mkdir(parents=True, exist_ok=True)
    st = read_json(p_service()) or {}
    if st.get('pid') not in (None, os.getpid()) and pid_alive(st.get('pid')):
        log(f'P5C: service already running (pid {st["pid"]})')
        return dict(ok=False, reason='already running')
    for c, s in {tuple(x) for x in (st.get('building') or [])+(st.get('unfinished') or [])}:
        if k.cached(c, int(s)) is None:                # hard kill of an earlier service (window closed, power off):
            remove_island(c, int(s), log)              # its unfinished build folder has no result - start it clean
            log(f'P5C: unfinished build {key(c, s)} of an earlier service removed (no result)')
    st['unfinished'] = []
    try:
        os.remove(p_stop())
    except OSError:
        pass
    with locked():
        idx = load()
        if max_gb is None:
            max_gb = float(os.environ.get('VORRAT_MAX_GB', idx.get('max_gb', MAX_GB)))
        idx['max_gb'], idx['ziel'] = max_gb, ziel
        save(idx)
    jobs = k.plan_jobs(jobs)
    ledger = k.Ledger(root()/'inseln.jsonl')
    t0 = time.time()
    building, unfinished = set(), set(tuple(x) for x in st.get('unfinished') or [])
    blk = threading.RLock()
    state = dict(pid=os.getpid(), started=time.strftime('%Y-%m-%d %H:%M:%S'), t0=t0, ziel=ziel, max_gb=max_gb,
                 jobs=jobs, version=VERSION)

    def put_state(**kw):
        with blk:                                     # build threads + main thread: one writer at a time
            state.update(kw)
            state['building'] = sorted(building)
            state['unfinished'] = sorted(unfinished)
            try:
                write_atomic(p_service(), state)
            except OSError as e:                      # status bookkeeping never fails a build
                log(f'P5C: service state not written: {e!r}')

    put_state(phase='start')
    killed = []
    built = []
    flags = dict(stop=None)

    def stop_reason():
        if flags['stop']:
            return flags['stop']
        if p_stop().exists():
            flags['stop'] = 'stop'
        elif hours is not None and time.time()-t0 > hours*3600:
            flags['stop'] = 'time'
        elif map_running():
            return 'map'                                  # temporary: no new build while a map runs
        return flags['stop']

    def build(c, s, mw):
        with blk:
            building.add((c, s))
            unfinished.add((c, s))                    # kept until the folder has a result or is cleaned
        put_state(phase='build')
        try:
            r = k.build_island(c, s, mw)
        finally:
            with blk:
                building.discard((c, s))
        if flags['stop'] == 'stop' and not r.get('passed'):
            r['aborted'] = True
            killed.append((c, s))
        else:
            with blk:
                unfinished.discard((c, s))
            built.append(dict(cls=c, seed=s, passed=r.get('passed'), fits=r.get('fits'), seconds=r.get('seconds'),
                              reused=r.get('reused'), t=round(time.time()-t0, 1)))
            if r.get('passed') and r.get('fits'):
                refresh(classes=(c,), busy=set(building))
        put_state(phase='build')
        return r

    reason = None
    try:
        while True:
            reason = stop_reason()
            if reason in ('stop', 'time'):
                break
            if reason == 'map':
                put_state(phase='waiting for map')
                time.sleep(max(poll, 5))
                continue
            idx = refresh(busy=set(building))
            idx, _ = evict(max_gb, ziel, busy=set(building), log=log)
            need = {c: n for c, n in deficit(idx, ziel).items() if n > 0}
            if not need:
                reason = 'full'
                break
            # disk: only classes whose next island still fits after evicting used / surplus islands
            fit, need_gb = {}, 0.0                       # how many new islands fit (after evicting used / surplus)
            for c in sorted(need, key=k.ORDER.index):
                for _ in range(need[c]):
                    if not evict_plan(idx, max_gb, ziel, need_gb=need_gb+est_gb(idx, c))[1]:
                        break
                    need_gb += est_gb(idx, c)
                    fit[c] = fit.get(c, 0)+1
            if fit:
                idx, _ = evict(max_gb, ziel, need_gb=need_gb, busy=set(building), log=log)
            if not fit:
                reason = 'disk'
                log(f'P5C: disk limit {max_gb} GB reached (stock {total_gb(idx)} GB) - no new build')
                break
            log(f'P5C: stock {dict((c, len(available(idx, c))) for c in ziel)} target {ziel} -> build {fit}'
                f' ({jobs} build(s) at a time, {total_gb(idx)} of {max_gb} GB)')
            skip = {c: {v['seed'] for v in idx['islands'].values() if v['cls'] == c} for c in fit}
            res = {}

            def run():
                try:
                    res['out'] = k.select(fit, 'vorrat', 0, jobs, ledger, log, skip=skip, max_tries=10**6,
                                          stop=lambda: stop_reason() is not None, build=build)
                except BaseException as e:                # noqa: BLE001
                    res['err'] = e
            th = threading.Thread(target=run, name='p5c-select', daemon=True)
            th.start()
            try:
                while th.is_alive():
                    th.join(poll)
                    if stop_reason() == 'stop' and P5D_children():
                        kill_children(log)
            except KeyboardInterrupt:
                flags['stop'] = 'stop'
                kill_children(log)
                th.join()
            if 'err' in res:
                raise res['err']
            if flags['stop'] != 'stop':                  # C1 cleanup of failed builds (a stop exits at once;
                k.cleanup('karte_r5 vorrat', (res.get('out') or (None, None, {}))[2], log)   # the next run cleans)
    except KeyboardInterrupt:
        flags['stop'] = 'stop'
        reason = 'stop'
        kill_children(log)
    finally:
        for c, s in killed:                               # a killed build never wrote a valid gate.json
            if k.cached(c, s) is None:
                remove_island(c, s, log)
                log(f'P5C: aborted build {key(c, s)} removed (no result)')
            with blk:
                unfinished.discard((c, s))
        idx = refresh(busy=set())
        out = dict(reason=reason or flags['stop'], wall_s=round(time.time()-t0, 1), built=built,
                   aborted=[key(c, s) for c, s in killed], stock={c: len(available(idx, c)) for c in CLASSES},
                   disk_gb=total_gb(idx))
        put_state(phase='end', end=out, building=[])
        state['building'] = []
        write_atomic(p_service(), dict(state, pid=None, last_pid=os.getpid()))
        try:
            os.remove(p_stop())
        except OSError:
            pass
        log('P5C: service end ' + json.dumps(out, default=str))
    return dict(ok=True, **out)


def P5D_children():
    import p5d_par as P5D
    return P5D.GOV.running()


def cli(argv, log=print):
    def opt(k_, d=None):
        return argv[argv.index(k_)+1] if k_ in argv else d
    if '--stop' in argv:
        alive = request_stop()
        log(f'P5C: stop requested ({"service running, it stops now" if alive else "no service running"})')
        return 0
    if '--status' in argv:
        log(json.dumps(status(), indent=1, default=str))
        return 0
    k = K()
    res = dienst(parse_ziel(opt('--ziel')), max_gb=float(opt('--max-gb')) if opt('--max-gb') else None,
                 jobs=k.cli_jobs(argv), hours=float(opt('--stunden')) if opt('--stunden') else None, log=log)
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    sys.exit(cli(sys.argv))
