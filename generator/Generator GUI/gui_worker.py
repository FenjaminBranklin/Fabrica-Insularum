"""Generator 4 / R8: background worker of the GUI.  Runs the pipelines in their own process and reports progress as
JSON lines on stdout (prefix '@@'), so the GUI can show progress and stays responsive.

    python gui_worker.py generate <seed>                 XL: stadtkern_r3b.generate (plan -> terrain -> build -> gate)
    python gui_worker.py publish <seed>                  XL: generator_v3.publish (mod + ZIP in <WS>/Generator Seeds)
    python gui_worker.py layers <seed>                   map layers for an older XL build (gui_layers.py)
    python gui_worker.py island <cls> <seed>       build one island locally
    python gui_worker.py preview <cls> <seed>            volcanic preview (VS/VM/K) in its own material set colours
    python gui_worker.py export_island <cls> <seed>      island mod + ZIP -> Generator Seeds/Insel-<cls>-<seed>
    python gui_worker.py tamper <seed>                   R7 single export for TAMPER (tamper_bridge.export_island)
    python gui_worker.py karte <seed> [--dlc] [--jobs n] R5 complete new Latium map (karte_r5.karte)
        P5D: --jobs n | auto (no --jobs = auto: cores and RAM), --gaming or env KARTE_GAMING=1 (every command):
        1 build, small plan pool, BelowNormal / nice 10, pause below 3 GB free RAM
    python gui_worker.py pool <seed> --n n --sizes S,M --jobs n   R6 n islands per size into the pool (karte_r5.pool)
    python gui_worker.py batch <cls> <a-b> [--jobs n]    night batch: build islands a..b of a class (gallery)
    python gui_worker.py favexport <XL-13,L-8,...>       favourites as island mods in one folder + ZIP
    python gui_worker.py testworld <a,b> [--debug]       test world (generator_v3) or R13 debug world (debug_testmodus)

N2: XL and L (generate / publish / island / export_island / karte / pool / testworld) come from the current generator
pipeline A1 -> A4 -> K1 -> V2/V3 -> F1 -> F2 -> F3: karte_r5.build_island runs `konstrukt_a1.py generate <cls> <seed>`
(the direct generator run) into konstrukt_a1.seed_dir; `generate`/`publish` <seed> are kept as XL aliases of
`island XL`/`export_island XL`.  testworld --debug takes island IDs (XL-0001,L-0001; a bare number = XL),
--out <folder> and --kontors / --camera (default off, debug_testmodus.DEFAULTS).  N2_PIPELINE_OFF=1 = R8 behaviour.

Progress events: {stage}, {progress: {done, total, good, eta_s, text}}, {result}, {error}; N5: {step: {id, cls, seed,
step plan|terrain|coast|export|gate|done, attempt, plan, variant}} per running island (StepWatch, island_step).
P5E (karte / pool): {build: {id, cls, seed, state start}} when a fresh build starts; {island: {id, cls, seed, source
vorrat|cache|build, seconds, slots, fit}} for every candidate that passes and fits (stock and ledger hits included,
the GUI gallery adds it at once); {reject: {id, cls, seed, kind fit|gate|error|abort, de, en, seconds}} for every one
that does not; {compose: {state, stopped}}.  karte: stdin line 'compose' = compose now (no new build, running builds
stopped, KARTE_DROP_UNFILLED); --k-og (with --dlc) = KARTE_K_OG.  ETA = gui_p5e.eta_seconds (P5D time model + the real
build times of the job); P5E_OFF=1 = the N5 estimate.
Nothing here installs into the game; installation is done by the GUI itself (copy with backup) on request.
"""
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# measured mean build seconds per island class (report r5-karte, ledger work/r5/inseln.jsonl)
# N2: XL / L = konstrukt_a1 (A1 -> F3, several plan/terrain variants): F2/F3 ledgers 380-1380 s, mean ~800 s
# SM: M / S = konstrukt_a1 too (runs S-0001..3 / M-0001..3 of source/generator-sm: M 374-731 s, S 326-1025 s)
CLASS_SECONDS = {'XL': 800., 'L': 800., 'M': 590., 'S': 700., 'VM': 814., 'VS': 700., 'K': 596.}
_LOCK = threading.Lock()
import gui_p5e as P5E                                   # noqa: E402  P5E: progress / gallery events, time model
P5E_OFF = os.environ.get('P5E_OFF') == '1'              # P5E: N5 ETA (fixed class seconds, one global pass rate)
COMPOSE = threading.Event()                             # P5E: 'compose now' requested (stdin line from the GUI)


def emit(**kw):
    kw['t'] = round(time.time(), 2)
    with _LOCK:
        sys.stdout.write('@@'+json.dumps(kw, default=str)+'\n')
        sys.stdout.flush()


def instrument(G):
    """Wrap the pipeline steps of generator_v3 so every stage is announced (no change to generator_v3 itself)."""
    run, export, check, gate, render, publish = G._run, G.export, G.check_package, G.gate, G.render, G.publish
    state = {'variant': 0}

    def _run(cmd, log):
        script = Path(str(cmd[1])).name
        if script.startswith('run_v16'):
            state['variant'] = int(cmd[cmd.index('--variant')+1]) if '--variant' in cmd else 0
            emit(stage='terrain', variant=state['variant'], log=str(log))
        elif script.startswith('build_sinus_viridis'):
            emit(stage='build', variant=state['variant'], log=str(log))
        code, secs = run(cmd, log)
        emit(stage_done=script, code=code, seconds=secs)
        return code, secs

    def _export(seed, dest_root):
        emit(stage='package', variant=state['variant'], dest=str(dest_root))
        return export(seed, dest_root)

    def _check(seed, mod, isl):
        emit(stage='package_check', variant=state['variant'])
        return check(seed, mod, isl)

    def _gate(seed, package_check=None):
        emit(stage='gate', variant=state['variant'])
        return gate(seed, package_check)

    def _render(seed, a7m=None, out_png=None):
        emit(stage='render')
        return render(seed, a7m, out_png)

    G._run, G.export, G.check_package, G.gate, G.render = _run, _export, _check, _gate, _render
    return publish


class Tracker:
    """Progress of a multi-island job: islands needed (or planned), finished builds, ETA from measured class times."""

    def __init__(self, jobs, tail_s=0.):
        self.jobs = max(1, int(jobs))
        self.needs = {}
        self.rows = []
        self.t0 = time.time()
        self.tail_s = tail_s          # packaging after the islands (map: TAMPER export + ZIP)
        self.running = {}
        self.count_all = False        # batch: every finished build counts (passed or not)
        self.packing = None           # N5: time the packaging started (islands chosen) - ETA = tail only
        self.full_needs = False       # P5E: needs set by select_with_stock (stock + rest), select must not shrink them
        self.phase = 'karte'          # P5E: 'vorrat' while select_with_stock takes the stock islands

    def set_needs(self, needs, full=False):
        if self.full_needs and not full:
            return
        self.full_needs = self.full_needs or full
        self.needs = dict(needs)
        self.report('plan')

    def started(self, cls, seed):
        with _LOCK:
            self.running[(cls, seed)] = time.time()

    def done(self, row, source=None):
        with _LOCK:
            self.running.pop((row['cls'], row['seed']), None)
            self.rows.append(row)
        self.announce(row, source)
        self.report(f"{row['cls']}-{row['seed']}: " + ('ok' if row.get('passed') and row.get('fits', True) else
                                                      'verworfen' if not row.get('passed') else 'passt nicht'))

    def announce(self, row, source=None):
        """P5E: gallery / reject event of one finished candidate (stock and cache hits included)."""
        if source is None:
            source = ('vorrat' if self.phase == 'vorrat' else 'cache') if row.get('reused') else 'build'
        if P5E.good(row):
            emit(island=P5E.island_event(row, source))
        else:
            emit(reject=P5E.reject_event(row))

    def hit(self, row):
        """P5E: a ledger row taken by karte_r5.select without a build counts at once (before: only after select)."""
        with _LOCK:
            if any((r['cls'], r['seed']) == (row['cls'], row['seed']) for r in self.rows):
                return
            self.rows.append(row)
        self.announce(row, 'cache')
        self.report(f"{row['cls']}-{row['seed']}: Cache " + ('ok' if P5E.good(row) else 'verworfen'))

    def report(self, text=''):
        total = sum(self.needs.values()) or 1
        good = {}
        for r in self.rows:
            if r.get('passed') and r.get('fits', True):
                good[r['cls']] = good.get(r['cls'], 0)+1
        g = sum(min(good.get(c, 0), n) for c, n in self.needs.items())
        if self.count_all:
            g = len(self.rows)
        built = [r for r in self.rows if not r.get('reused')]
        tries = len(self.rows)
        rate = 1. if self.count_all else max(.25, (sum(1 for r in self.rows if r.get('passed') and r.get('fits', True))/tries) if tries >= 3 else .6)
        rest_s = 0.
        for c, n in self.needs.items():
            miss = max(0, n-(sum(1 for r in self.rows if r['cls'] == c) if self.count_all else good.get(c, 0)))
            mean = [r['seconds'] for r in built if r['cls'] == c]
            sec = sum(mean)/len(mean) if mean else CLASS_SECONDS.get(c, 500.)
            rest_s += miss/rate*sec
        eta = rest_s/self.jobs+self.tail_s
        if not self.count_all and not P5E_OFF:      # P5E: P5D time model (s, q per class) + this job's real builds
            with _LOCK:
                rows, run = list(self.rows), [(c, t) for (c, _), t in self.running.items()]
            eta = P5E.eta_seconds(self.needs, rows, self.jobs, run, tail_s=self.tail_s)
        if COMPOSE.is_set():                        # P5E: compose now - no further build, only the packaging is left
            eta = self.tail_s
        if self.packing is not None:  # N5: islands are chosen (missing ones stay OG / fail the pool) - only the tail left
            eta = max(10., self.tail_s-(time.time()-self.packing))
        emit(progress=dict(done=g, total=total, builds=tries, built=len(built), running=len(self.running),
                           eta_s=round(eta), elapsed_s=round(time.time()-self.t0), text=text))


# N5: current step of a running island, read from the files its generator writes into the seed folder (no change to
# the generator: the child processes inherit PYTHONUNBUFFERED, so run-*.log / build-*.log grow live).
STEP_LOG = re.compile(r'^(run|build)-(?:p(\d+))?v(\d+)\.log$')
COAST_MARKS = ('shoreline tidied', 'bay shore', 'og massifs', 'og needles', 'bay beaches', 'og bays', 'shore {', 'k1 coast')
AFTER_COAST = ('og slot sites', 'optik r1', 'a2 terrace', 'a2 road', 'a2 steep', 'b3 shave', 'f3 access', 'f1 walls',
               'estimated buildable')
STEPS = ('plan', 'terrain', 'coast', 'export', 'gate')


def _tail(p, n=6000):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size-n))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def island_step(folder, t0):
    """{step, attempt, plan, variant} of the island built in `folder` since t0 (step one of STEPS, or 'done').
    plan = before the first terrain log; terrain / coast = run-*.log (coast from the first shore line on, including the
    finishing passes after it - slots, terraces, roads - as detail 'finish'); export = build-*.log (a7m, materials, props) until its closing JSON; gate = package check + quality gate."""
    folder = Path(folder)
    out = dict(step='plan', attempt=0, plan=0, variant=0)
    try:
        g = folder/'gate.json'
        if g.is_file() and g.stat().st_mtime >= t0-1:
            out['step'] = 'done'
            return out
        logs = []
        for p in folder.glob('*.log'):
            m = STEP_LOG.match(p.name)
            if not m:
                continue
            st = p.stat()
            if max(st.st_mtime, st.st_ctime) >= t0-1:
                logs.append((st.st_mtime, m.group(1), int(m.group(2) or 0), int(m.group(3)), p))
    except OSError:
        return out
    if not logs:
        return out
    runs = {(pl, v) for _, k, pl, v, _ in logs if k == 'run'}
    _, kind, pl, v, p = max(logs, key=lambda r: (r[0], r[1] == 'build'))
    out.update(attempt=max(1, len(runs)), plan=pl, variant=v)
    txt = _tail(p)
    if kind == 'build':
        out['step'] = 'gate' if '{"island"' in txt else 'export'
    elif any(m in txt for m in AFTER_COAST):          # terrain finish after the coast pass: chips stay on coast
        out['step'] = 'coast'
        out['detail'] = 'finish'
    elif any(m in txt for m in COAST_MARKS):
        out['step'] = 'coast'
    else:
        out['step'] = 'terrain'
    return out


class StepWatch:
    """Background thread: emits {step: {...}} whenever the step of a running island changes (every 2 s)."""

    def __init__(self, K=None):
        self.K = K
        self.items = {}
        self.stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def add(self, cls, seed, folder=None):
        if folder is None and self.K is not None:
            folder = self.K.work_dir(cls, seed)
        with _LOCK:
            self.items[(cls, seed)] = dict(folder=folder, t0=time.time(), last=None)
        emit(step=dict(id=f'{cls}-{seed:04d}', cls=cls, seed=seed, step='plan', attempt=0, plan=0, variant=0))

    def remove(self, cls, seed, passed=None):
        with _LOCK:
            self.items.pop((cls, seed), None)
        emit(step=dict(id=f'{cls}-{seed:04d}', cls=cls, seed=seed, step='done', passed=passed))

    def _loop(self):
        while not self.stop.wait(2.):
            with _LOCK:
                items = list(self.items.items())
            for (cls, seed), it in items:
                if it['folder'] is None:
                    continue
                s = island_step(it['folder'], it['t0'])
                key = (s['step'], s['attempt'], s['plan'], s['variant'], s.get('detail'))
                if key != it['last'] and s['step'] != 'done':
                    it['last'] = key
                    emit(step=dict(s, id=f'{cls}-{seed:04d}', cls=cls, seed=seed))


def wrap_karte(K, tracker, watch=None):
    """Announce the needs of karte_r5.select and every finished island build (no change to karte_r5 itself).
    P5E: stock islands (select_with_stock) and ledger hits count at once; every finished candidate becomes an island
    or a reject event; COMPOSE set = select starts no new build (the running ones were stopped, compose_now)."""
    sel, build = K.select, K.build_island
    stock_sel = getattr(K, 'select_with_stock', None)
    lrow = getattr(K, 'ledger_row', None)

    def select(needs, kind, key, jobs, ledger, log=print, **kw):
        tracker.set_needs(needs)
        tracker.phase = 'karte'
        stop = kw.get('stop')
        kw['stop'] = lambda: COMPOSE.is_set() or bool(stop and stop())
        res = sel(needs, kind, key, jobs, ledger, log, **kw)
        chosen = res[0] if isinstance(res, tuple) else {}
        with _LOCK:                               # islands taken from the ledger/cache never reach build_island
            have = {(r['cls'], r['seed']) for r in tracker.rows}
            for c, rows in (chosen or {}).items():
                for r in rows:
                    if (c, r.get('seed')) not in have:
                        tracker.rows.append(dict(r, cls=c, reused=True))
        tracker.packing = time.time()
        emit(stage='package')
        tracker.report('package')
        return res

    def build_island(cls, seed, makro_workers=None):
        tracker.started(cls, seed)
        fresh = watch is not None and K.cached(cls, seed) is None
        if fresh:
            emit(build=dict(id=f'{cls}-{seed:04d}', cls=cls, seed=seed, state='start'))
            watch.add(cls, seed)
        row = None
        try:
            row = build(cls, seed, makro_workers)
        finally:
            if fresh:
                watch.remove(cls, seed, (row or {}).get('passed'))
        if COMPOSE.is_set() and fresh and not row.get('passed'):
            row = dict(row, aborted=True)             # stopped by 'compose now' (no gate result: rebuilt next time)
        tracker.done(row)
        return row

    def select_with_stock(needs, seed, jobs, ledger, log=print):
        tracker.set_needs(needs, full=True)           # P5E: x/N of the whole map, stock hits included
        tracker.phase = 'vorrat'
        try:
            return stock_sel(needs, seed, jobs, ledger, log)
        finally:
            tracker.phase = 'karte'

    def ledger_row(ledger, cls, seed):
        r = lrow(ledger, cls, seed)
        if r is not None:
            tracker.hit(dict(r, cls=cls, seed=seed, reused=True))
        return r

    K.select, K.build_island = select, build_island
    if stock_sel is not None:
        K.select_with_stock = select_with_stock
    if lrow is not None:
        K.ledger_row = ledger_row


def compose_now(K, log=print):
    """P5E: 'compose now' - no new build starts, the running builds are stopped (P5D governor children, python
    processes only), unfilled player places leave the map (KARTE_DROP_UNFILLED) and the map is packed with the
    islands that exist.  Returns the number of stopped builds."""
    if COMPOSE.is_set():
        return 0
    COMPOSE.set()
    K.DROP_UNFILLED = True
    os.environ['KARTE_DROP_UNFILLED'] = '1'
    n = 0
    try:
        import vorrat_p5c as VR
        n = VR.kill_children(log)
    except Exception as e:                            # noqa: BLE001
        log(f'P5E: stopping the running builds failed: {e!r}')
    emit(compose=dict(state='requested', stopped=n))
    return n


def listen_stdin(K):
    """P5E: the GUI writes the line 'compose' to the worker's stdin (no file polling).  The pipe moves to a private
    descriptor and fd 0 becomes the null device, so the build / TAMPER children never inherit it (as before: DEVNULL)."""
    try:
        fd = os.dup(0)                                # non-inheritable copy of the pipe
        nul = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nul, 0)                               # Windows CRT: also SetStdHandle(STD_INPUT_HANDLE)
        os.close(nul)
        src = os.fdopen(fd, 'r', encoding='utf-8', errors='replace')
    except OSError:
        src = sys.stdin

    def run():
        try:
            for line in src:
                if line.strip() == 'compose':
                    compose_now(K, lambda t: emit(stage='package', text=t))
        except (OSError, ValueError):
            pass
    threading.Thread(target=run, daemon=True).start()


def _zip_dir(folder, zpath):
    from zipfile import ZipFile, ZIP_DEFLATED
    folder = Path(folder)
    with ZipFile(zpath, 'w', ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p.resolve() != Path(zpath).resolve():
                z.write(p, p.relative_to(folder.parent))
    return Path(zpath).stat().st_size


def _seeds(spec):
    out = []
    for part in str(spec).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b)+1))
        elif part.strip():
            out.append(int(part))
    return out


def _volcanic_preview(cls, folder):
    """e59a: build/preview-volcanic.png for VS/VM/K (render_island.preview, volcanic material set); never fails."""
    import gui_preview
    try:
        info = gui_preview.render_volcanic_preview(folder, cls)
        return info and info.get('png')
    except Exception as e:                     # the preview is optional - the build result stays valid
        emit(stage='preview', text=f'volcanic preview failed: {type(e).__name__}: {e}')
        return None


def _opt(argv, key, default=None):
    return argv[argv.index(key)+1] if key in argv else default


def export_islands(items, dest):
    """Island mods of finished seeds (karte_r5 layout, own GUID per class/seed) into dest + one ZIP + seed codes."""
    import karte_r5 as K
    import seedcode
    K.move_aside(dest)
    dest.mkdir(parents=True)
    mods, codes = [], []
    for cls, seed in items:
        if K.cached(cls, seed) is None or not K.cached(cls, seed).get('passed'):
            raise RuntimeError(f'{cls}-{seed}: kein bestandener Build der aktuellen Version (zuerst erzeugen)')
        emit(stage='package', item=f'{cls}-{seed}')
        if cls == 'K':                          # e59a: the continent has its own path and no asset / GUID
            mod, isl = K.export_continent_mod(dest, seed)
            mods.append(str(mod))
            codes.append(f'{seedcode.make(cls, seed)}  {isl["mod_folder"]}  {isl["path"]}')
            continue
        isl = K.island_def(cls, seed)
        mods.append(str(K.export_island_mod(dest, isl)))
        codes.append(f'{seedcode.make(cls, seed)}  {isl["mod_folder"]}  GUID {isl["guid"]}')
    (dest/'Seed-Codes.txt').write_text('\n'.join(codes)+'\n', encoding='utf-8')
    emit(stage='zip')
    zp = dest/(dest.name+'.zip')
    zb = _zip_dir(dest, zp)
    return dict(folder_abs=str(dest), mods=mods, zip=str(zp), zip_bytes=zb, codes=codes)


A1_PIPELINE = os.environ.get('N2_PIPELINE_OFF') != '1'

def route(argv):
    """N2: (command, argv) actually run - XL generate / publish become island XL / export_island XL (A1 -> F3)."""
    cmd = argv[0]
    if A1_PIPELINE and cmd in ('generate', 'publish'):
        return ('island' if cmd == 'generate' else 'export_island'), [cmd, 'XL', argv[1]]+list(argv[2:])
    return cmd, list(argv)


def p5d_jobs(argv):
    """P5D: --jobs N (explicit), --jobs auto / 0 or no --jobs = automatic (cores and RAM); gaming mode = 1 build."""
    import karte_r5 as K
    v = _opt(argv, '--jobs')
    return K.plan_jobs(None if v in (None, '', 'auto', '0') else int(v))


def main(argv):
    cmd, argv = route(argv)
    os.chdir(WS)
    import p5d_par as P5D
    if P5D.gaming(argv):                                # P5D: --gaming / KARTE_GAMING=1 - BelowNormal / nice 10 (children
        P5D.lower_priority()                            # inherit it), small plan-search pool, 1 build
        os.environ.setdefault('MAKRO_WORKERS', str(P5D.plan(measure=False)['workers']))
    try:
        import ogdata                                   # path setup (python-packages, native_io, TAMPER) - first
        if cmd in ('generate', 'publish', 'layers'):
            seed = int(argv[1])
            import generator_v3 as G
            import stadtkern_r3b as SK                  # R3b: island type from the seed (Stadtkern / zerklueftet)
            kind = SK.island_type('XL', seed)
            if A1_PIPELINE:                             # N2 (only 'layers' gets here): A1 seed folder + A1 hooks
                import konstrukt_a1 as KA
                kind = KA.island_type('XL', seed)
                KA.hook('XL', seed, kind)
            else:
                # r3b.2: every seed in work/r3b/XL/s<nnn> with the hard slot rule; Stadtkern also plan + city gate
                SK.hook('XL', seed, kind)
        if cmd == 'generate':
            import makro_v2 as mk
            cached = ((SK.plan_dir('XL') if kind == 'stadtkern' else mk.SEEDDIR)/f'seed-{seed}.pkl').exists()
            emit(stage='makro', cached=cached, island_type=kind)
            instrument(G)
            res = SK.generate('XL', seed, reuse=False)
            emit(result=dict(passed=bool(res.get('passed')), failed=res.get('failed'), times=res.get('times'),
                             island_type=kind))
        elif cmd == 'publish':
            emit(stage='publish')
            gate_file = G.seed_dir(seed)/'gate.json'
            g = json.loads(gate_file.read_text())
            if not g.get('passed'):
                raise RuntimeError(f'Seed {seed} hat das Gate nicht bestanden - Export nur fuer bestandene Seeds')
            res = G.publish(seed)
            isl = G.island_def(seed)
            res['mod_folder'] = isl['mod_folder']
            res['folder_abs'] = str(G.SEEDS_OUT/f'Seed-{seed:03d}')
            import seedcode
            res['seed_code'] = seedcode.make('XL', seed)
            (G.SEEDS_OUT/f'Seed-{seed:03d}'/'Seed-Code.txt').write_text(res['seed_code']+'\n', encoding='utf-8')
            g['export'] = res
            gate_file.write_text(json.dumps(g, indent=2, default=str))
            emit(result=res)
        elif cmd == 'layers':
            emit(stage='layers')
            import gui_layers
            gui_layers.main(seed)
            emit(result=dict(layers=True))
        elif cmd == 'island':
            import karte_r5 as K
            cls, seed = argv[1], int(argv[2])
            cached = K.cached(cls, seed) is not None
            emit(stage='island', cls=cls, seed=seed, cached=cached, expect=CLASS_SECONDS.get(cls, 500.))
            watch = None if cached else StepWatch(K)
            if watch is not None:
                watch.add(cls, seed)
            row = K.build_island(cls, seed)
            if watch is not None:
                watch.remove(cls, seed, row.get('passed'))
            g = K.cached(cls, seed) or {}
            prev = _volcanic_preview(cls, K.work_dir(cls, seed))
            emit(result=dict(row, passed=bool(g.get('passed')), failed=g.get('failed') or row.get('failed'),
                             work_dir=str(K.work_dir(cls, seed)), preview=prev))
        elif cmd == 'preview':
            import karte_r5 as K
            cls, seed = argv[1], int(argv[2])
            emit(result=dict(cls=cls, seed=seed, preview=_volcanic_preview(cls, K.work_dir(cls, seed))))
        elif cmd == 'export_island':
            import seedcode
            cls, seed = argv[1], int(argv[2])
            emit(stage='publish')
            res = export_islands([(cls, seed)], __import__('appenv').long_path(WS/'Generator Seeds')/f'Insel-{cls}-{seed:04d}')
            res['mod_folder'] = Path(res['mods'][0]).name
            res['seed_code'] = seedcode.make(cls, seed)
            emit(result=res)
        elif cmd == 'tamper':
            import tamper_bridge as TB
            seed = int(argv[1])
            emit(stage='tamper')
            dest, rep = TB.export_island(seed)
            emit(result=dict(folder_abs=str(dest), all_checks_passed=rep.get('all_checks_passed', rep.get('ok'))))
        elif cmd in ('karte', 'pool'):
            import karte_r5 as K
            import seedcode
            seed, jobs = int(argv[1]), p5d_jobs(argv)
            # packing tail: map without DLC measured 45-107 s from the cache (N2/N5), with DLC ~10 min (R8)
            tr = Tracker(jobs, tail_s=((800. if '--dlc' in argv else 300.) if cmd == 'karte' else 150.))
            wrap_karte(K, tr, StepWatch(K))
            if cmd == 'karte':
                listen_stdin(K)                       # P5E: 'compose' from the GUI
                if '--k-og' in argv and '--dlc' in argv:
                    K.K_OG = True                     # P5E: continent stays OG (karte_r5 KARTE_K_OG, the tester 28.11.)
                    os.environ['KARTE_K_OG'] = '1'
            emit(stage='select')
            if cmd == 'karte':
                dlc = '--dlc' in argv
                dest, rep = K.karte(seed, dlc=dlc, jobs=jobs)
                code = seedcode.make('KARTEDLC' if dlc else 'KARTE', seed)
            else:
                n, sizes = int(_opt(argv, '--n', 2)), _opt(argv, '--sizes', 'S,M,L,XL').split(',')
                dest, rep = K.pool(seed, n=n, sizes=sizes, jobs=jobs)
                code = seedcode.make('POOL', seed, n=n, sizes=[s.split('=')[0] for s in sizes])
            (Path(dest)/'Seed-Code.txt').write_text(code+'\n', encoding='utf-8')
            mods = sorted(str(p.parent) for p in Path(dest).glob('*/modinfo.json'))
            emit(result=dict(folder_abs=str(dest), all_checks_passed=rep.get('all_checks_passed'), seed_code=code,
                             zip=rep.get('zip'), mods=mods))
        elif cmd == 'batch':
            import karte_r5 as K
            from concurrent.futures import ThreadPoolExecutor
            cls, seeds, jobs = argv[1], _seeds(argv[2]), p5d_jobs(argv)
            tr = Tracker(jobs)
            tr.needs = {cls: len(seeds)}
            tr.count_all = True
            ledger = K.Ledger(WS/'work/r8/batch.jsonl')
            emit(stage='batch')
            tr.report('start')
            mw = K.makro_workers_for(jobs)          # P5D: p5d_par.workers_rule
            emit(stage='batch', text=P5D.describe(dict(P5D.plan(jobs=jobs), workers=mw, procs=jobs*(mw or 1))))

            watch = StepWatch(K)

            def one(s):
                tr.started(cls, s)
                fresh = K.cached(cls, s) is None
                if fresh:
                    watch.add(cls, s)
                r = K.build_island(cls, s, mw)
                if fresh:
                    watch.remove(cls, s, r.get('passed'))
                ledger.add(r)
                tr.done(r)
                return r
            with ThreadPoolExecutor(jobs) as ex:
                rows = list(ex.map(one, seeds))
            emit(result=dict(cls=cls, seeds=seeds, passed=sum(1 for r in rows if r['passed']),
                             fits=sum(1 for r in rows if r.get('fits')), rows=rows))
        elif cmd == 'favexport':
            items = [(p.split('-')[0], int(p.split('-')[1])) for p in argv[1].split(',') if p]
            dest = __import__('appenv').long_path(WS/'Generator Seeds')/('Favoriten-'+time.strftime('%Y%m%d-%H%M%S'))
            emit(result=export_islands(items, dest))
        elif cmd == 'testworld':
            debug = '--debug' in argv
            emit(stage='testworld', debug=debug)
            import generator_v3 as G
            out = Path(_opt(argv, '--out', str(G.SEEDS_OUT)))
            if debug:
                import debug_testmodus as D
                # N2: island IDs of any class (XL-0001,L-0001, bare number = XL), islands from karte_r5 (A1 -> F3)
                ids = argv[1] if A1_PIPELINE else _seeds(argv[1])
                opts = dict(kontors='--kontors' in argv, camera='--camera' in argv,
                            allow_gate_fail='--allow-gate-fail' in argv)     # N2: opt-in, gate-FAIL island kept + reported
                res = D.build_debug_world(ids, out, options=opts, progress=lambda text: emit(stage='testworld', text=text))
            else:
                res = G.build_test_world(_seeds(argv[1]), out)
            f = Path(str(res.get('folder', '')))
            emit(result=dict(res, debug=debug, folder_abs=str(f if f.is_absolute() else out/f)))
        else:
            raise SystemExit('unknown command '+cmd)
    except BaseException as e:                            # report everything to the GUI, then fail
        emit(error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:])
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
