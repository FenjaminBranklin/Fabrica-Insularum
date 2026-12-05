"""Speed S1 (task c8c22c2a2c): one island build faster on the wall clock, same island (byte-identical .a7m and
gate.json except timing fields).  Switch: S1_OFF=1 = P8 behaviour (every S1 path off).

1. Terrain prefetch (S1_PREFETCH=<n>, default 1; 0 = off).  The attempt loops of generator_v3.generate and
   groessen_r3.generate run the terrain children of one plan rank one after another (variant 0, 1, 2, 3); the next
   variant only runs when the current one failed (pre-gate, slots, B3, gate).  Each terrain child is a pure function
   of (class, seed, plan rank, variant) and the read-only OG data, so the next <n> variants of the SAME rank start
   at once in their own folder (<seed>/s1-prefetch/p<rank>v<v>/) while the current attempt runs its terrain, build,
   package and gate.  When the loop asks for that variant, the finished files are moved to the place the loop
   expects (terrain.pkl + terrain-preview.png); the loop, its decisions and every file it reads stay the same.
   Variants the loop never asks for (attempt passed, rank change, budget) are killed and their files and logs are
   removed, so the seed folder holds exactly the files of the sequential build.  The terrain child also reads and
   writes <seed>/f1-mine-cap.json (F1_MINE_CAP_PATH): a prefetched child works on its own copy (copied back / removed
   on adoption) and is only adopted when <seed>/*.json is still in the state it started from, else run again.
2. Concurrent route plans (S1_ROUTES=1, default on; 0 = off): konstrukt_a1.run_plan always needs the plans of the
   preferred F2 route and of the legacy 'f1' route, and for a 'wall' route often 'coast' as well.  Their plan searches
   are independent (each one a deterministic function of size, seed, route); they now share the plan-search pool at
   the same time instead of one after another.  The speculative 'coast' search is kept in memory only and written to
   the plan cache when run_plan really asks for it (same cache files as before).
3. Outline cache (S1_OUTLINE=1, default on; 0 = off): a plan candidate k draws its outline (konstrukt_a1 outline
   drafts, ~30 % of a candidate) from rng([seed, k]) BEFORE the route enters the plan - the 'wall', 'f1', 'coast'
   and 'inland' searches of one seed compute the same outlines.  The first worker stores (land, bays, rng state
   after the drafts, draft count) under a key of every input (class, island type, area, plan parameters without the
   route, outline check on/off, rng state before); the other routes load it and continue with the same rng state.
   Cache folder: one temp folder per build process (removed at exit), shared by its pool workers.
4. OG data once per process (S1_OGCACHE=1, default on; 0 = off): ogdata.islands() (npz load + coarse / coast / zone
   fields per OG island) and slots_v112.library() (OG slot library, once per G1 slot round = up to 9x per terrain)
   are pure functions of read-only OG data.  The first call builds them; every call returns its own deep copy, so
   a caller that changes the objects cannot change what the next call gets (same values as a fresh build).
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

VERSION = 's1.4'


def on():
    return os.environ.get('S1_OFF', '') != '1'


def prefetch_depth():
    if not on():
        return 0
    try:
        return max(0, int(os.environ.get('S1_PREFETCH', '1')))
    except ValueError:
        return 1


def routes_on():
    return on() and os.environ.get('S1_ROUTES', '1') != '0'


# ================================================================== 1. terrain prefetch
def parse(cmd):
    """(variant, rank, out) of a terrain child command (mapped or not), else None."""
    cmd = [str(c) for c in cmd]
    if '--variant' in cmd and '--out' in cmd:
        rank = int(cmd[cmd.index('--plan')+1]) if '--plan' in cmd else 0
        return int(cmd[cmd.index('--variant')+1]), rank, cmd[cmd.index('--out')+1]
    if '_terrain' in cmd:
        j = cmd.index('_terrain')
        if len(cmd) >= j+6:
            return int(cmd[j+3]), int(cmd[j+4]), cmd[j+5]
    return None


def with_variant(cmd, v, out):
    cmd = [str(c) for c in cmd]
    if '--variant' in cmd:
        cmd[cmd.index('--variant')+1] = str(v)
        cmd[cmd.index('--out')+1] = str(out)
    else:
        j = cmd.index('_terrain')
        cmd[j+3], cmd[j+5] = str(v), str(out)
    return cmd


def log_of(log, v_old, v_new):
    """Log path of another variant of the same rank: run-v0.log -> run-v1.log, run-p2v0.log -> run-p2v1.log."""
    p = Path(log)
    name = re.sub(r'v%d\.log$' % v_old, 'v%d.log' % v_new, p.name)
    return p.with_name(name) if name != p.name else None


def _snap(sd):
    """The small state files of the seed folder a terrain child may read (F1 mine cap, markers): name -> bytes."""
    out = {}
    for p in sorted(Path(sd).glob('*.json')):
        try:
            out[p.name] = p.read_bytes()
        except OSError:
            out[p.name] = None
    return out


class _Job:
    def __init__(self, cmd, log, folder, cwd, env=None, snap=None, cap=None):
        self.cmd, self.log, self.folder, self.cwd = cmd, Path(log), Path(folder), cwd
        self.env, self.snap, self.cap = env, snap, cap     # cap: file name of the private F1 mine cap (or None)
        self.pr, self.code, self.peak, self.t0, self.t1 = None, None, None, time.time(), None
        self.killed = False
        self.started = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        import generator_v3 as g3
        try:
            with open(self.log, 'w', encoding='utf-8') as f:
                self.pr = subprocess.Popen(self.cmd, cwd=self.cwd, stdout=f, stderr=subprocess.STDOUT, env=self.env)
                self.started.set()
                self.code = self.pr.wait()
                self.peak = g3._peak_handle(self.pr) if os.name == 'nt' else None
        except Exception:                        # noqa: BLE001 - a failed prefetch is run again in the loop
            self.code = None
        finally:
            self.started.set()
            self.t1 = time.time()

    def kill(self):
        self.killed = True
        self.started.wait(30)
        try:
            if self.pr is not None and self.pr.poll() is None:
                if os.name == 'nt':                  # the whole tree (a child's own workers keep the log open)
                    subprocess.call(['taskkill', '/F', '/T', '/PID', str(self.pr.pid)], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
                else:
                    self.pr.kill()
        except OSError:
            pass
        self.th.join(60)


class Prefetch:
    """Wraps generator_v3._run (the base runner, below every hook): terrain commands get their next variants
    started ahead; every other command runs unchanged."""

    def __init__(self, base, cwd):
        self.base, self.cwd = base, cwd
        self.variants = None
        self.jobs = {}                           # (rank, variant, out) -> _Job
        self.bjobs = {}                          # S1 lever 6: (rank, variant, seed folder) -> early build (dict)
        self.lock = threading.Lock()

    # ---- the loop's view
    def begin(self, variants):
        self.end()
        self.variants = tuple(int(v) for v in variants)
        if prefetch_depth() > 0 and os.environ.get('S1_POOL_RELEASE', '1') != '0':
            release_pool()                       # the idle plan-search workers give their RAM to the terrains

    def end(self):
        with self.lock:
            jobs, self.jobs = list(self.jobs.values()), {}
            bjobs, self.bjobs = list(self.bjobs.values()), {}
        for bj in bjobs:
            bj['cancel'].set()
        for bj in bjobs:
            self._bdiscard(bj)
        for j in jobs:
            self._discard(j)
        self.variants = None

    def __call__(self, cmd, log):
        b = parse_build(cmd, log) if self.variants is not None and build_ahead_on() else None
        if b is not None:
            return self._build(cmd, log, *b)
        info = parse(cmd) if self.variants is not None and prefetch_depth() > 0 else None
        if info is None:
            return self.base(cmd, log)
        v, rank, out = info
        with self.lock:
            stale = [k for k in self.jobs if k[0] != rank or k[2] != out]
            olds = [self.jobs.pop(k) for k in stale]
            job = self.jobs.pop((rank, v, out), None)
        for j in olds:
            self._discard(j)
        if job is not None and job.snap != _snap(Path(out).parent):
            self._discard(job)                   # the seed folder state the child started from is not the one the
            job = None                           # sequential loop starts this variant from (e.g. F1 mine cap) -> rerun
        if job is None:
            self._ahead(cmd, log, v, rank, out)
            return self.base(cmd, log)
        t = time.time()
        job.th.join()
        if job.code is None or job.killed:
            self._discard(job)
            self._ahead(cmd, log, v, rank, out)
            return self.base(cmd, log)
        self._adopt(job, out)
        self._ahead(cmd, log, v, rank, out)      # after the adoption: next child starts from this variant's state
        import generator_v3 as g3
        g3.LAST_PEAK_MB[0] = job.peak
        return job.code, round(time.time()-t, 1)

    # ---- internals
    def _ahead(self, cmd, log, v, rank, out):
        if v not in self.variants:
            return
        i = self.variants.index(v)
        for nv in self.variants[i+1:i+1+prefetch_depth()]:
            key = (rank, nv, out)
            with self.lock:
                if key in self.jobs:
                    continue
            if not ram_ok():
                return
            nlog = log_of(log, v, nv)
            if nlog is None:
                return
            sd = Path(out).parent
            folder = sd/'s1-prefetch'/('p%dv%d' % (rank, nv))
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            env, cap = dict(os.environ), None
            c = env.get('F1_MINE_CAP_PATH')
            if c and Path(c).parent.resolve() == sd.resolve():
                cap = Path(c).name               # F1 mine cap: the child reads / writes its own copy
                if Path(c).is_file():
                    shutil.copy2(c, folder/cap)
                env['F1_MINE_CAP_PATH'] = str(folder/cap)
            job = _Job(with_variant(cmd, nv, folder/Path(out).name), nlog, folder, self.cwd, env, _snap(sd), cap)
            with self.lock:
                self.jobs[key] = job

    def _adopt(self, job, out):
        out = Path(out)
        if job.cap and not (job.folder/job.cap).exists() and out.with_name(job.cap).exists():
            out.with_name(job.cap).unlink()      # the child removed its mine cap (every mine fitted)
        for f in sorted(job.folder.iterdir()):
            dst = out if f.name == out.name else out.with_name(f.name)
            if dst.exists():
                dst.unlink()
            shutil.move(str(f), str(dst))
        self._rmdir(job.folder)

    def _discard(self, job):
        job.kill()
        shutil.rmtree(job.folder, ignore_errors=True)
        self._rmdir(job.folder)
        for _ in range(50):
            try:
                if job.log.exists():
                    job.log.unlink()
                break
            except OSError:
                time.sleep(.2)

    # ---- S1 lever 6: the build of the next variant starts as soon as its prefetched terrain is there
    def _build(self, cmd, log, rank, v, pkl, out):
        sd = str(Path(pkl).parent)
        with self.lock:
            stale = [k for k in self.bjobs if k[0] != rank or k[2] != sd or k[1] < v]
            olds = [self.bjobs.pop(k) for k in stale]
            bj = self.bjobs.pop((rank, v, sd), None)
        for o in olds:
            self._bdiscard(o)
        self._build_ahead(cmd, rank, v, pkl)     # next variant's build, once its terrain is finished
        if bj is None:
            return self.base(cmd, log)
        t = time.time()
        bj['th'].join()
        job = bj.get('job')
        cap = bj.get('cap')
        same = (job is not None and _sha(pkl) == bj['pkl_sha'] and _env_key() == bj['env']
                and (cap is None or _read(Path(sd)/cap) == bj['capb']))
        if same:
            job.th.join()
            same = (job.code == 0 and not job.killed and (cap is None or _read(bj['folder']/cap) == bj['capb'])
                    and (bj['folder']/'build').is_dir())
        if not same:                             # other input than the sequential build would get -> build now
            _say('build ahead p%dv%d not used (%s)' % (rank, v, bj.get('why') or 'input changed / build failed'))
            self._bdiscard(bj)
            return self.base(cmd, log)
        _say('build ahead p%dv%d used (waited %.1f s)' % (rank, v, time.time()-t))
        out = Path(out)
        if out.exists():
            shutil.rmtree(out)                   # the build itself starts with rmtree(OUT) as well
        shutil.move(str(bj['folder']/'build'), str(out))
        if Path(log).exists():
            Path(log).unlink()
        shutil.move(str(bj['folder']/'build.log'), str(log))
        shutil.rmtree(bj['folder'], ignore_errors=True)
        self._rmdir(bj['folder'])
        import generator_v3 as g3
        g3.LAST_PEAK_MB[0] = job.peak
        return job.code, round(time.time()-t, 1)

    def _build_ahead(self, cmd, rank, v, pkl):
        if v not in self.variants or self.variants.index(v)+1 >= len(self.variants):
            return
        nv = self.variants[self.variants.index(v)+1]
        sd = Path(pkl).parent
        tkey, bkey = (rank, nv, str(pkl)), (rank, nv, str(sd))
        with self.lock:
            tj = self.jobs.get(tkey)
            if tj is None or bkey in self.bjobs:
                return
            bj = dict(job=None, cancel=threading.Event(), folder=sd/'s1-prefetch'/('b-p%dv%d' % (rank, nv)))
            bj['th'] = threading.Thread(target=self._watch, args=(bj, tj, tkey, cmd, sd), daemon=True)
            self.bjobs[bkey] = bj
        bj['th'].start()

    def _watch(self, bj, tj, tkey, cmd, sd):
        while tj.th.is_alive() and not bj['cancel'].is_set():
            tj.th.join(.5)                       # a cancel (rank change, end) must not wait for the terrain child
        with self.lock:                          # the loop pops / adopts terrain jobs under the same lock
            if bj['cancel'].is_set() or self.jobs.get(tkey) is not tj or tj.code != 0 or tj.killed:
                bj['why'] = 'terrain prefetch not used'
                return
            if not ram_ok():
                bj['why'] = 'RAM: %.1f GB free' % (_free_ram_gb() or 0.)
                return
            src = tj.folder/Path(tkey[2]).name
            if not src.is_file():
                return
            folder = bj['folder']
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, folder/'terrain.pkl')   # own copy: the terrain file is moved on adoption
            env, cap, capb = dict(os.environ), None, None
            c = env.get('F1_MINE_CAP_PATH')
            if c and Path(c).parent.resolve() == sd.resolve():
                cap = Path(c).name               # the build reads the F1 mine cap the terrain left
                if (tj.folder/cap).is_file():
                    shutil.copy2(tj.folder/cap, folder/cap)
                capb = _read(folder/cap)
                env['F1_MINE_CAP_PATH'] = str(folder/cap)
            bj.update(pkl_sha=_sha(folder/'terrain.pkl'), env=_env_key(), cap=cap, capb=capb)
            bcmd = [str(x) for x in cmd]
            j = bcmd.index('_build')
            bcmd[j+3], bcmd[j+4] = str(folder/'terrain.pkl'), str(folder/'build')
            bj['job'] = _Job(bcmd, folder/'build.log', folder, self.cwd, env, None, cap)

    def _bdiscard(self, bj):
        bj['cancel'].set()
        bj['th'].join()
        if bj.get('job') is not None:
            bj['job'].kill()
        shutil.rmtree(bj['folder'], ignore_errors=True)
        self._rmdir(bj['folder'])

    @staticmethod
    def _rmdir(folder):
        try:
            folder.rmdir()
        except OSError:
            pass
        try:
            folder.parent.rmdir()                # s1-prefetch/ itself once empty
        except OSError:
            pass


_PF = []
_OUT = []
_OGC = {}


def og_cache_on():
    return on() and os.environ.get('S1_OGCACHE', '1') != '0'


def og_copy(key, make):
    import copy
    if key not in _OGC:
        _OGC[key] = make()
    return copy.deepcopy(_OGC[key])


def release_pool():
    """Shut the plan-search pool down before the attempt loop (stateless workers; a later plan rank that needs a
    search starts a new pool, same results).  Frees ~0.1 GB per worker for the prefetched terrain children."""
    mk = sys.modules.get('makro_v2')
    if mk is not None and getattr(mk, '_PAR', {}).get('ex') is not None:
        with _POOL_LOCK:
            mk._par_reset()


def outline_on():
    return on() and os.environ.get('S1_OUTLINE', '1') != '0'


def outline_dir():
    """Temp folder of this build's outline cache (env S1_OUTLINE_DIR, inherited by the pool workers spawned after)."""
    if not outline_on():
        return None
    if os.environ.get('S1_OUTLINE_DIR') and not _OUT:
        return os.environ['S1_OUTLINE_DIR']     # a worker or a child: the build's folder
    if not _OUT:
        import atexit
        import tempfile
        d = tempfile.mkdtemp(prefix='s1-outline-')
        os.environ['S1_OUTLINE_DIR'] = d
        _OUT.append(d)
        atexit.register(shutil.rmtree, d, True)
    return _OUT[0]


def outline_cached(fn, rng, area, ctx, wait_s=300.):
    """fn(rng, area) -> (land, bays) through the build's outline cache; identical result and rng state."""
    d = os.environ.get('S1_OUTLINE_DIR') if outline_on() else None
    if not d or not os.path.isdir(d):
        return fn(rng, area)
    import hashlib
    import pickle
    import makro_v2 as mk
    P = sorted((k, v) for k, v in (ctx.get('P') or {}).items() if k != 'f2_route')
    key = repr((VERSION, ctx.get('size'), ctx.get('kind'), ctx.get('need_bays'), float(area), P,
                mk.OUTLINE_CHECK[0] is not None, rng.bit_generator.state))
    f = Path(d)/(hashlib.sha256(key.encode()).hexdigest()+'.pkl')
    lock = f.with_suffix('.lock')

    def load():
        try:
            land, bays, state, drafts, k2 = pickle.loads(f.read_bytes())
        except (OSError, EOFError, pickle.UnpicklingError, ValueError):
            return None
        if k2 != key:
            return None
        rng.bit_generator.state = state
        if drafts is not None:
            ctx['outline_drafts'] = drafts
        return land, bays
    if f.is_file():
        r = load()
        if r is not None:
            return r
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        mine = True
    except OSError:
        mine = False
    if not mine:                                 # another worker computes this outline right now: wait for it
        t = time.time()
        while time.time()-t < wait_s and lock.exists() and not f.is_file():
            time.sleep(.05)
        if f.is_file():
            r = load()
            if r is not None:
                return r
    ctx.pop('outline_drafts', None)
    land, bays = fn(rng, area)
    if mine:
        try:
            tmp = f.with_name(f.stem+'.%d.tmp' % os.getpid())
            tmp.write_bytes(pickle.dumps((land, bays, rng.bit_generator.state, ctx.get('outline_drafts'), key)))
            tmp.replace(f)
        finally:
            try:
                lock.unlink()
            except OSError:
                pass
    return land, bays
_POOL_LOCK = threading.Lock()


def pool(mk, ctx, workers):
    """makro_v2._pool under a lock: route searches of two threads share ONE plan-search pool."""
    with _POOL_LOCK:
        return mk._pool(ctx, workers)


def _free_ram_gb():
    """Available physical memory in GB (Windows), None = unknown."""
    try:
        if os.name == 'nt':
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys/2**30
            return None
        return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30
    except Exception:                            # noqa: BLE001
        return None


PREFETCH_RAM_GB = float(os.environ.get('S1_PREFETCH_RAM_GB', '2.5'))   # free RAM a prefetched terrain child needs


def _say(text):
    print('s1 '+text, flush=True)


def build_ahead_on():
    return prefetch_depth() > 0 and os.environ.get('S1_BUILDAHEAD', '1') != '0'


def parse_build(cmd, log):
    """(rank, variant, pkl, out) of a groessen_r3 / vulkan_r4 build child with log build-p<r>v<v>.log, else None."""
    cmd = [str(c) for c in cmd]
    m = re.search(r'build-p(\d+)v(\d+)\.log$', Path(log).name)
    if '_build' not in cmd or m is None:
        return None
    j = cmd.index('_build')
    if len(cmd) != j+5:
        return None
    return int(m.group(1)), int(m.group(2)), cmd[j+3], cmd[j+4]


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    try:
        with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 22), b''):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def _read(p):
    try:
        return Path(p).read_bytes()
    except OSError:
        return None


def _env_key():
    return tuple(sorted((k, v) for k, v in os.environ.items() if k != 'F1_MINE_CAP_PATH'))


def ram_ok():
    """Admission of one more terrain child: measured terrain peak 2.1-2.4 GB (+ reserve)."""
    if os.environ.get('S1_PREFETCH_FORCE') == '1':
        return True
    f = _free_ram_gb()
    return f is None or f >= PREFETCH_RAM_GB


# ================================================================== 2. concurrent route plans
class Routes:
    """konstrukt_a1.run_plan helper: route plans computed by threads that share the plan-search pool.
    get(route) returns exactly what _route_plan(size, seed, route) returns; a speculative route keeps its plan in
    memory (cache file written by get) and is stopped by close() when run_plan does not use it."""

    def __init__(self, size, seed, route_plan, write):
        import makro_v2 as mk
        self.size, self.seed, self.route_plan, self.write = size, seed, route_plan, write
        self.on = mk.par_workers() > 1           # serial plan search (MAKRO_WORKERS=1) keeps the plain order
        self.threads = {}

    def start(self, routes, speculative=False):
        if not self.on:
            return
        for r in routes:
            if r in self.threads:
                continue
            stop = threading.Event() if speculative else None
            hold = [] if speculative else None
            box = {}

            def run(r=r, stop=stop, hold=hold, box=box):
                try:
                    box['o'] = self.route_plan(self.size, self.seed, r, stop, hold)
                except BaseException as e:      # noqa: BLE001 - raised again in get()
                    box['e'] = e
            th = threading.Thread(target=run, daemon=True)
            th.start()
            self.threads[r] = (th, box, stop, hold)

    def get(self, route):
        t = self.threads.pop(route, None)
        if t is None:
            return self.route_plan(self.size, self.seed, route)
        th, box, stop, hold = t
        th.join()
        if 'e' in box:
            raise box['e']
        o = box.get('o')
        if o is None:
            return self.route_plan(self.size, self.seed, route)
        if hold:
            self.write(hold[0], o)               # the speculative plan is used: same cache file as before
        return o

    def close(self):
        for r, (th, box, stop, hold) in list(self.threads.items()):
            if stop is not None:
                stop.set()                       # stops after the candidate it waits for; writes nothing
        self.threads.clear()


def install(g3):
    """Once per process, before any hook captures generator_v3._run."""
    if _PF or not on():
        return _PF[0] if _PF else None
    pf = Prefetch(g3._run, g3.BASE)
    g3._run = pf
    _PF.append(pf)
    import atexit
    atexit.register(pf.end)
    return pf


def begin(variants):
    if _PF:
        _PF[0].begin(variants)


def end():
    if _PF:
        _PF[0].end()


# ================================================================== 5. G1 fixed-point slot rounds
# grund_g1.install_river_pick runs up to 9 slot rounds; round r is a pure function of the terrain (the same deep
# copy of `out` and of the rng every round), the probe flags of the round and the module block lists
# (_RIVER_BLOCK, RIVER_BLOCK_POS, _RIVER_FAILED, _MINE_BLOCK, _MINE_BAD_FEET; _MINE_CACHE / MINE_STATS are cleared
# per round).  When a round left nothing to block and the next round gets the same flags, the next round has the
# same input and computes the same probe again (seen on L / S: rounds 4-8 repeat round 3).  Such a round reuses the
# previous round's result (probe, result, probe counts, window stats); the loop's decisions are unchanged (the key
# is equal, so `best` stays; the block-list updates are the same).  The only side effect skipped is the mine-cap
# file write of slots_r3b.mine_sites, which writes the same (want, got) as the round before.
# S1_G1SKIP=0: off.  S1_G1SKIP_CHECK=<dir>: every hit is computed anyway and compared (JSONL row), computed result
# returned (identity harness, old behaviour).
G1_FLAGS = ('g1_probe_optics', 'g1_rank_rims', 'g1_check_mine_window', 'g1_mine_width', 'g1_mine_target')
G1_STATS = dict(rounds=0, reused=0, checked=0, same=0)


def g1_skip_on():
    return on() and os.environ.get('S1_G1SKIP', '1') != '0'


def g1_check_dir():
    return os.environ.get('S1_G1SKIP_CHECK') or None


def _canon(v):
    import numpy as np
    if isinstance(v, np.ndarray):
        return ('nd', v.dtype.str, v.shape, v.tobytes())
    if isinstance(v, np.generic):
        return ('np', v.dtype.str, v.tobytes())
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_canon(x) for x in v))
    if isinstance(v, (set, frozenset)):
        return ('set', tuple(sorted(repr(_canon(x)) for x in v)))
    if isinstance(v, dict):
        return ('dict', tuple(sorted((repr(k), _canon(x)) for k, x in v.items())))
    return (type(v).__name__, repr(v))


def g1_sig(probe, state):
    """Input signature of one slot round: probe flags + block lists (exact values, numpy bytes)."""
    if not g1_skip_on():
        return None
    return repr((tuple((k, _canon(probe[k])) for k in G1_FLAGS if k in probe), _canon(list(state))))


def g1_round(last, sig):
    """The stored round to reuse (None = compute).  `last` = (sig, probe, res, rivers, mines, bad_river, bad_mine,
    course_ok, windows) of the previous round or None."""
    G1_STATS['rounds'] += 1
    if sig is None or last is None or last[0] != sig or g1_check_dir():
        return None
    G1_STATS['reused'] += 1
    return last


def g1_keep(sig, probe, res, rivers, mines, bad_river, bad_mine, course_ok, windows):
    """Kept for the next round only when it can repeat: a round with failed sites always changes a block list."""
    if sig is None or bad_river or bad_mine:
        return None
    return (sig, probe, res, rivers, mines, bad_river, bad_mine, course_ok, dict(windows))


def g1_compare(last, sig, probe, res, rivers, mines, bad_river, bad_mine, course_ok, windows):
    """S1_G1SKIP_CHECK: a round the skip would have reused was computed; compare it with the stored round."""
    d = g1_check_dir()
    if not d or last is None or last[0] != sig:
        return
    import json
    import pickle
    G1_STATS['checked'] += 1
    a = pickle.dumps((last[1], last[2], last[3:8], last[8]), protocol=4)
    b = pickle.dumps((probe, res, (rivers, mines, bad_river, bad_mine, course_ok), dict(windows)), protocol=4)
    same = a == b
    G1_STATS['same'] += int(same)
    row = dict(same=same, pid=os.getpid(), size=os.environ.get('A1_SIZE') or os.environ.get('F1_SIZE'),
               seed=os.environ.get('V2_SEED'), argv=' '.join(sys.argv[1:6]), rivers=rivers, mines=mines)
    if not same:
        diff = [k for k in set(last[1]) | set(probe)
                if pickle.dumps(last[1].get(k), protocol=4) != pickle.dumps(probe.get(k), protocol=4)]
        row.update(probe_keys_differ=sorted(map(str, diff))[:20], res_same=pickle.dumps(last[2], protocol=4) ==
                   pickle.dumps(res, protocol=4))
    Path(d).mkdir(parents=True, exist_ok=True)
    with open(Path(d)/'g1-check.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(row)+'\n')
        fh.flush()
        os.fsync(fh.fileno())


# ================================================================== 7. zones shared by the route searches
# makro_v2.attempt calls zones() twice per plan candidate (massif draft without mouths, then with the planned
# mouths), each with a fresh rng([seed, k, 1]).  zones() reads the route (P['f2_route']) only for 'inland', so the
# 'wall', 'f1' and 'coast' searches of one seed compute the same zones for candidate k (~2 s each).  Like the outline
# cache: the first worker stores (result, rng state after) under a key of every input (rng state, land / bays /
# P without the route as exact bytes, A1 context); the other routes load it.  'inland' is never cached (it may
# change P).  S1_ZONES=0: off.  The wrapper keeps __wrapped__ (inspect.getsource -> the original source).
ZONES_STATS = dict(calls=0, hits=0)


def zones_on():
    return outline_on() and os.environ.get('S1_ZONES', '1') != '0'


def zones_cached(fn, ctx, wait_s=300.):
    import functools

    @functools.wraps(fn)
    def zones(rng, land, bays, P):
        d = os.environ.get('S1_OUTLINE_DIR') if zones_on() else None
        if not d or not os.path.isdir(d) or P.get('f2_route') == 'inland':
            return fn(rng, land, bays, P)
        import hashlib
        import pickle
        ZONES_STATS['calls'] += 1
        Pk = {k: v for k, v in P.items() if k != 'f2_route'}
        key = repr((VERSION, 'zones', ctx.get('on'), ctx.get('size'), ctx.get('kind'), ctx.get('need_bays'),
                    rng.bit_generator.state, _canon(land), _canon(bays), _canon(Pk)))
        h = hashlib.sha256(key.encode()).hexdigest()
        f = Path(d)/('z-'+h+'.pkl')
        lock = f.with_suffix('.lock')

        def load():
            try:
                res, state, k2 = pickle.loads(f.read_bytes())
            except (OSError, EOFError, pickle.UnpicklingError, ValueError):
                return None
            if k2 != h:
                return None
            rng.bit_generator.state = state
            ZONES_STATS['hits'] += 1
            return res
        if f.is_file():
            r = load()
            if r is not None:
                return r
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            mine = True
        except OSError:
            mine = False
        if not mine:                             # another route computes these zones right now: wait for it
            t = time.time()
            while time.time()-t < wait_s and lock.exists() and not f.is_file():
                time.sleep(.05)
            if f.is_file():
                r = load()
                if r is not None:
                    return r
        res = fn(rng, land, bays, P)
        if mine:
            try:
                tmp = f.with_name(f.stem+'.%d.tmp' % os.getpid())
                tmp.write_bytes(pickle.dumps((res, rng.bit_generator.state, h), protocol=4))
                tmp.replace(f)
            finally:
                try:
                    lock.unlink()
                except OSError:
                    pass
        return res
    zones._s1_zones = True
    return zones


# ================================================================== 8. threaded 1-D correlation (gaussian filters)
# scipy.ndimage.gaussian_filter / gaussian_filter1d / sobel / prewitt run scipy.ndimage._filters.correlate1d once
# per axis (the hottest function of the profile, 12 % of all CPU).  A 1-D correlation along `axis` computes every
# line along that axis on its own, so cutting the array along ANOTHER axis into slabs and running the same C
# function on each slab (input slab -> output slab) gives the same bytes: the same lines with the same weights,
# mode and origin.  The C code releases the GIL, so the slabs run in threads.  Only arrays >= 2^18 elements, only in
# a process's main interpreter (not in plan-pool workers, whose CPUs are busy), never when the output overlaps the
# input other than being the same array (that is how scipy itself is called in place).  S1_THREADS=<n> (default
# min(4, CPUs - 2)), S1_THREADS=0 / 1: off.
THREADS_MIN = 1 << 18
_THR = []


def threads_n():
    if not on():
        return 0
    try:
        n = int(os.environ.get('S1_THREADS', '-1'))
    except ValueError:
        n = -1
    if n < 0:
        n = min(4, (os.cpu_count() or 1)-2)
    return n if n >= 2 else 0


def threaded_correlate1d(orig, n):
    import functools
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from scipy.ndimage import _ni_support
    ex = ThreadPoolExecutor(n, thread_name_prefix='s1-corr')

    @functools.wraps(orig)
    def correlate1d(input, weights, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
        a = input
        if (not isinstance(a, np.ndarray) or a.ndim < 2 or a.size < THREADS_MIN or a.dtype.kind not in 'fiub'
                or np.iscomplexobj(weights) or not isinstance(mode, str)
                or (isinstance(output, np.ndarray) and output is not a and np.may_share_memory(a, output))
                or threading.current_thread().name.startswith('s1-corr')):
            return orig(input, weights, axis, output, mode, cval, origin)
        out = _ni_support._get_output(output, a)
        if out.dtype.kind == 'c' or out.shape != a.shape:
            return orig(input, weights, axis, output, mode, cval, origin)
        ax = int(axis) % a.ndim
        ax2 = max((d for d in range(a.ndim) if d != ax), key=lambda d: a.shape[d])
        m = a.shape[ax2]
        k = min(n, m)
        b = [m*i//k for i in range(k+1)]

        def one(i):
            sl = [slice(None)]*a.ndim
            sl[ax2] = slice(b[i], b[i+1])
            sl = tuple(sl)
            orig(a[sl], weights, ax, out[sl], mode, cval, origin)
        for f in [ex.submit(one, i) for i in range(k)]:
            f.result()
        return out
    correlate1d._s1_threads = n
    return correlate1d


def install_threads():
    """scipy.ndimage._filters.correlate1d -> threaded slabs (once per process, main interpreter only)."""
    if _THR:
        return _THR[0]
    n = threads_n()
    if not n:
        return None
    try:
        import multiprocessing
        if multiprocessing.current_process().name != 'MainProcess':
            return None
        from scipy.ndimage import _filters
    except ImportError:
        return None
    if getattr(_filters.correlate1d, '_s1_threads', None):
        return None
    _filters.correlate1d = threaded_correlate1d(_filters.correlate1d, n)
    _THR.append(_filters.correlate1d)
    return _THR[0]


install_threads()
