"""P5D: one parallelism plan for the map build (karte_r5 --jobs) and the plan-search worker pools inside every build
(P1b, makro_v2.par_workers via MAKRO_WORKERS), plus a gaming mode.

Normal mode
  budget   = logical CPUs - 1
  jobs     = min(budget, available RAM // (measured peak RAM of one build + reserve)), at least 1  (explicit --jobs wins)
  workers  = budget // jobs plan-search workers per build, but 2 while jobs < budget (1 = serial search, no pool)
  A build computes either in its main process (terrain, build, gate) or in its pool (plan search; the main process
  then only waits on the futures, makro_v2._generate_par / konstrukt_a1.search), so a build has `workers` busy
  processes only in its plan phase and about 1 busy core otherwise.  Measured on the second PC (29.11., 6 threads, map 4
  slice): 4 builds x 2 workers kept 3.9 cores busy on average, and every island took 0.76-1.16 x its time at 2 x 2,
  so jobs <= budget bounds the average and the plan-phase burst (jobs * workers) costs no build time.
  The P5A RAM peak (4.07 GB, taken with 5 idle plan workers per build) + 1 GB gave only 2 builds on the second PC and made the
  map 2.5x slower than 4 builds; the second PC measured 9.3 GB for the whole tree of 4 builds (2.1-2.8 GB per build), so a
  build counts 2.5 GB + 0.5 GB reserve (KARTE_PEAK_GB / KARTE_RAM_RESERVE_GB / KARTE_JOB_RAM_GB override).
  RAM admission: a build waits before it starts while the available RAM is below that and another build is running
  (a game or another program took memory after the plan).  Before P5D: batch_workers = max(2, (cpus-1) // jobs),
  i.e. 5 builds on 6 threads = 10 pool workers, and jobs from a fixed 2.5 GB per build.

Gaming mode (karte_r5 / gui_worker --gaming or env KARTE_GAMING=1)
  at most 1 build, plan search serial (KARTE_GAMING_WORKERS, default 1 -> mean CPU share <= 1 core), the process and
  every child at BelowNormal priority (Windows) / nice 10 (POSIX, children inherit both), and the build is paused
  while the available RAM is below 3 GB (KARTE_GAMING_PAUSE_GB): no new build starts, a running one is suspended
  (Windows NtSuspendProcess on the child tree, POSIX SIGSTOP) and resumed at 3 GB + 0.5 GB.
  Windows: the build child tree also runs in a job object with a hard CPU rate cap of 1 core
  (KARTE_GAMING_CORES, default 1, 0 = off); the second PC 29.11. without the cap: 1.05 cores mean, bursts to 2 cores while a
  terrain child starts and its parent still works.

The result does not change: the plan search consumes the attempts strictly in order for any worker count (P1b,
byte-identical), the map selection takes the first passing candidates in candidate order for any --jobs, and
priority / waiting / suspension only shift time.  P5D_OFF=1 restores the P1 formulas.
"""
import os
import sys
import threading
import time

P5A_PEAK_GB = 4.07          # P5A: peak RAM of one island build with 5 plan workers (XL-901 on the second PC: 4172 MB WS, 9 procs)
PEAK_GB = 2.5               # P5D, the second PC 29.11.: build tree peak 9.25 GB for 4 builds x 2 workers, 6.46 GB for 2 x 2
RESERVE_GB = 0.5            # P5D: reserve per build on top of the measured peak (4 builds on the second PC: min 4.15 GB free)
GAMING_PAUSE_GB = 3.0       # P5D: gaming mode pauses below this much available RAM
GAMING_CORES = 1.0          # P5D: gaming mode hard CPU cap of the build child tree (Windows job object), in cores
RESUME_HYST_GB = 0.5
BELOW_NORMAL = 0x00004000   # Windows BELOW_NORMAL_PRIORITY_CLASS
NICE = 10


def off():
    return os.environ.get('P5D_OFF') == '1'


def gaming(argv=None):
    """Gaming mode: --gaming in argv (also exported as KARTE_GAMING=1 for children) or env KARTE_GAMING=1."""
    if argv is not None and '--gaming' in argv:
        os.environ['KARTE_GAMING'] = '1'
    return os.environ.get('KARTE_GAMING', '').strip() in ('1', 'true', 'yes', 'on') and not off()


def _envf(name, default):
    v = os.environ.get(name, '').strip()
    return float(v) if v else default


def peak_gb():
    return _envf('KARTE_PEAK_GB', PEAK_GB)


def per_build_gb():
    """RAM one build may need: measured peak 2.5 GB + 0.5 GB reserve (KARTE_JOB_RAM_GB overrides the sum)."""
    v = os.environ.get('KARTE_JOB_RAM_GB', '').strip()
    return float(v) if v else peak_gb()+_envf('KARTE_RAM_RESERVE_GB', RESERVE_GB)


def pause_gb():
    return _envf('KARTE_GAMING_PAUSE_GB', GAMING_PAUSE_GB)


def gaming_cores():
    return _envf('KARTE_GAMING_CORES', GAMING_CORES)


def cpu_cap(proc, cores=None, cpus=None):
    """Windows: put `proc` (a Popen) into a new job object with a hard CPU rate cap of `cores` cores (children it
    starts afterwards are in the job too).  Returns the job handle (close it with uncap) or None (POSIX / off /
    failed - then only priority and the RAM pause apply)."""
    cores = gaming_cores() if cores is None else float(cores)
    if os.name != 'nt' or cores <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.CreateJobObjectW.restype = wintypes.HANDLE
        job = k.CreateJobObjectW(None, None)
        if not job:
            return None

        class RATE(ctypes.Structure):
            _fields_ = [('ControlFlags', wintypes.DWORD), ('CpuRate', wintypes.DWORD)]
        n = int(cpus or os.cpu_count() or 1)
        r = RATE(0x1 | 0x4, max(1, min(10000, int(round(10000*cores/n)))))   # ENABLE | HARD_CAP, 1/100 percent
        ok = k.SetInformationJobObject(wintypes.HANDLE(job), 15, ctypes.byref(r), ctypes.sizeof(r)) and             k.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))
        if not ok:
            k.CloseHandle(wintypes.HANDLE(job))
            return None
        return job
    except Exception:
        return None


def uncap(job):
    if job:
        try:
            import ctypes
            ctypes.WinDLL('kernel32').CloseHandle(ctypes.c_void_p(job))
        except Exception:
            pass


def free_ram_gb():
    """Available physical memory in GB (Windows GlobalMemoryStatusEx, else MemAvailable / sysconf), None = unknown."""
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
        try:
            with open('/proc/meminfo') as fh:
                for line in fh:
                    if line.startswith('MemAvailable:'):
                        return int(line.split()[1])/2**20
        except OSError:
            pass
        return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30
    except Exception:
        return None


def plan(cpus=None, avail_gb=None, is_gaming=None, jobs=None, per_gb=None, measure=True):
    """The parallelism plan: dict(jobs, workers, budget, procs, per_build_gb, avail_gb, ram_jobs, gaming, reason).
    cpus / avail_gb default to this machine; jobs = an explicit --jobs (kept, except gaming caps it to 1)."""
    cpus = int(cpus or os.cpu_count() or 2)
    if avail_gb is None and measure:
        avail_gb = free_ram_gb()
    g = gaming() if is_gaming is None else bool(is_gaming)
    per = per_build_gb() if per_gb is None else float(per_gb)
    budget = max(1, cpus-1)
    ram_jobs = max(1, int(avail_gb//per)) if avail_gb is not None else budget
    if g:
        j = 1
        w = max(1, min(budget, int(_envf('KARTE_GAMING_WORKERS', 1))))
        reason = 'gaming: 1 build, small pool, BelowNormal'
    else:
        if jobs:
            j = max(1, int(jobs))
            reason = 'explicit --jobs'
        else:
            j = max(1, min(budget, ram_jobs))
            reason = 'auto: min(cpus-1=%d, RAM %.1f GB // %.2f GB = %d)' % (budget, avail_gb or -1, per, ram_jobs)
        w = workers_rule(budget, j)
    return dict(jobs=j, workers=w, budget=budget, procs=j*w, cpus=cpus, per_build_gb=round(per, 2),
                avail_gb=None if avail_gb is None else round(avail_gb, 2), ram_jobs=ram_jobs, gaming=g, reason=reason)


def workers_rule(budget, jobs):
    """Plan workers per build: budget // jobs, at least 2 while the builds leave a core of the budget free
    (jobs < budget), else 1 (the main processes alone fill the budget)."""
    w = budget//max(1, jobs)
    if w < 2:
        w = 2 if jobs < budget else 1
    return max(1, min(budget, w))


def default_jobs():
    return plan()['jobs']


def workers_for(jobs):
    """Plan-search workers per build when `jobs` builds run at once (MAKRO_WORKERS of the child)."""
    return plan(jobs=jobs, measure=False)['workers']


def describe(p):
    return ('P5D: %d build(s) x %d plan worker(s) = %d of %d logical CPUs (budget %d), %.2f GB RAM per build, '
            'available %s GB%s - %s' % (p['jobs'], p['workers'], p['procs'], p['cpus'], p['budget'], p['per_build_gb'],
                                       p['avail_gb'], ', GAMING' if p['gaming'] else '', p['reason']))


# ------------------------------------------------------------------ priority
_LOWERED = [False]


def lower_priority():
    """BelowNormal (Windows) / nice +10 (POSIX) for this process; children created afterwards inherit it."""
    if _LOWERED[0]:
        return True
    try:
        if os.name == 'nt':
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            ok = bool(k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), BELOW_NORMAL))
        else:
            os.nice(NICE)
            ok = True
    except Exception:
        ok = False
    _LOWERED[0] = ok
    return ok


def priority_class():
    """Windows priority class of this process (0x4000 BelowNormal, 0x20 Normal) or the POSIX nice value."""
    try:
        if os.name == 'nt':
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            return int(k.GetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess())))
        return os.nice(0)
    except Exception:
        return None


def popen_kwargs():
    """Extra subprocess.Popen kwargs for a build child (gaming: BelowNormal / nice, also when the parent was not
    lowered, e.g. karte_r5 imported as a library)."""
    if not gaming():
        return {}
    if os.name == 'nt':
        return dict(creationflags=BELOW_NORMAL)
    return dict(preexec_fn=lambda: os.nice(NICE), start_new_session=True)


# ------------------------------------------------------------------ suspend / resume a child tree
def _descendants_nt(root):
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_void_p), ('th32ModuleID', wintypes.DWORD),
                    ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_char*260)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = k.CreateToolhelp32Snapshot(2, 0)          # TH32CS_SNAPPROCESS
    kids = {}
    try:
        e = PE()
        e.dwSize = ctypes.sizeof(PE)
        ok = k.Process32First(ctypes.c_void_p(snap), ctypes.byref(e))
        while ok:
            if e.szExeFile.lower().startswith(b'python'):  # only build processes, never a foreign process
                kids.setdefault(int(e.th32ParentProcessID), []).append(int(e.th32ProcessID))
            ok = k.Process32Next(ctypes.c_void_p(snap), ctypes.byref(e))
    finally:
        k.CloseHandle(ctypes.c_void_p(snap))
    out, todo = [], [int(root)]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def _signal_tree(pid, stop):
    """Suspend (stop=True) or resume one child process tree; returns the pids touched."""
    if os.name == 'nt':
        import ctypes
        k, nt = ctypes.windll.kernel32, ctypes.windll.ntdll
        k.OpenProcess.restype = ctypes.c_void_p
        fn = nt.NtSuspendProcess if stop else nt.NtResumeProcess
        done = []
        for p in _descendants_nt(pid):
            h = k.OpenProcess(0x0800, False, p)          # PROCESS_SUSPEND_RESUME
            if h:
                try:
                    fn(ctypes.c_void_p(h))
                    done.append(p)
                finally:
                    k.CloseHandle(ctypes.c_void_p(h))
        return done
    import signal
    sig = signal.SIGSTOP if stop else signal.SIGCONT
    try:
        g = os.getpgid(pid)
        if g != os.getpgrp():                            # own session (popen_kwargs), never our own group
            os.killpg(g, sig)
            return [pid]
    except Exception:
        pass
    os.kill(pid, sig)
    return [pid]


class Governor:
    """Admission and RAM pause for the build children of one map / batch run (thread-safe, one per process)."""

    def __init__(self, log=None, interval=5.0, ram=None):
        self.log = log or (lambda m: print(m, flush=True))
        self.interval = interval
        self.ram = ram or free_ram_gb
        self.lock = threading.Lock()
        self.children = {}            # pid -> Popen
        self.suspended = False
        self.pauses = []              # (t_start, t_end)
        self.caps = {}                # pid -> job handle (gaming CPU cap)
        self._watch = None

    def running(self):
        with self.lock:
            return len(self.children)

    def admit(self, label=''):
        """Block before a build starts: gaming -> while RAM < pause_gb; normal -> while RAM < per build and
        another build is running.  Returns the seconds waited."""
        if off():
            return 0.0
        t0, said = time.time(), False
        while True:
            a = self.ram()
            if a is None:
                break
            if gaming():
                if a >= pause_gb() and not self.suspended:
                    break
                need = pause_gb()
            else:
                if a >= per_build_gb() or self.running() == 0:
                    break
                need = per_build_gb()
            if not said:
                self.log('P5D: %s waits - available RAM %.1f GB < %.1f GB' % (label, a, need))
                said = True
            time.sleep(self.interval)
        w = time.time()-t0
        if said:
            self.log('P5D: %s starts after %.0f s' % (label, w))
        return w

    def add(self, proc):
        with self.lock:
            self.children[proc.pid] = proc
            if self.suspended:
                _signal_tree(proc.pid, True)
        if gaming():
            job = cpu_cap(proc)
            if job:
                with self.lock:
                    self.caps[proc.pid] = job
            self._ensure_watch()

    def remove(self, proc):
        with self.lock:
            self.children.pop(proc.pid, None)
            job = self.caps.pop(proc.pid, None)
        uncap(job)

    def _ensure_watch(self):
        with self.lock:
            if self._watch is not None and self._watch.is_alive():
                return
            self._watch = threading.Thread(target=self._loop, name='p5d-ram-watch', daemon=True)
            self._watch.start()

    def _set(self, stop):
        with self.lock:
            pids = list(self.children)
            for p in pids:
                try:
                    _signal_tree(p, stop)
                except Exception as e:            # noqa: BLE001
                    self.log('P5D: %s of %d failed: %r' % ('suspend' if stop else 'resume', p, e))
            self.suspended = stop
        return pids

    def check(self):
        """One RAM check of the gaming pause (the watch thread calls it every `interval` s)."""
        a = self.ram()
        if a is None:
            return
        if not self.suspended and a < pause_gb():
            pids = self._set(True)
            self.pauses.append([time.time(), None])
            self.log('P5D: gaming pause - available RAM %.1f GB < %.1f GB, build(s) %s suspended' % (a, pause_gb(), pids))
        elif self.suspended and a >= pause_gb()+RESUME_HYST_GB:
            pids = self._set(False)
            if self.pauses:
                self.pauses[-1][1] = time.time()
            self.log('P5D: resume - available RAM %.1f GB, build(s) %s' % (a, pids))

    def _loop(self):
        while True:
            time.sleep(self.interval)
            if not gaming():
                continue
            with self.lock:
                idle = not self.children and not self.suspended
            if idle:
                continue
            try:
                self.check()
            except Exception as e:                # noqa: BLE001
                self.log('P5D: RAM watch error %r' % (e,))


GOV = Governor()


def run_child(cmd, label='', **kw):
    """subprocess.call with P5D admission, gaming priority and the gaming RAM pause; returns the exit code."""
    import subprocess
    GOV.admit(label)
    kw.update(popen_kwargs())
    p = subprocess.Popen(cmd, **kw)
    GOV.add(p)
    try:
        return p.wait()
    finally:
        GOV.remove(p)


def setup(argv=None, log=None):
    """CLI entry: read --gaming, lower the priority in gaming mode, return the plan (jobs from --jobs if given;
    '--jobs auto' / 0 = automatic)."""
    argv = list(argv if argv is not None else sys.argv)
    g = gaming(argv)
    if g:
        lower_priority()
    j = None
    if '--jobs' in argv:
        i = argv.index('--jobs')
        v = argv[i+1] if i+1 < len(argv) else ''
        if v not in ('', 'auto', '0'):
            j = int(v)
    p = plan(jobs=j)
    (log or (lambda m: print(m, flush=True)))(describe(p))
    return p
