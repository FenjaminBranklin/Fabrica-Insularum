"""C1: report and clean up <WS>/work (regenerable intermediate builds only).

    python cleanup_work.py                       report: size per work sub-folder + what --apply would remove
    python cleanup_work.py --apply               remove every regenerable intermediate build (tier A, see below)
    python cleanup_work.py --max-gb 60           dry run: oldest regenerable builds until work/ < 60 GB
    python cleanup_work.py --apply --max-gb 60   ... and do it
    options: --json (machine-readable report), --min-age-h H (skip folders touched in the last H hours, default 2),
             --old (with --max-gb: also allow tier B, see below), --quiet

Removed (tier A, "regenerable intermediate build"): the contents of build/ and package/ of a seed folder (and
build512/, k768/ of a continent seed) when the build is NOT read by the active karte_r5 / debug_testmodus cache:
  * current generator roots (karte_r5.work_dir: work/r3b/XL|L|M, work/r4/VM|VS, work/r5/inseln/SF, work/r4/kontinent):
    kept when karte_r5.cached(cls, seed) returns a PASSED gate (same function the maps, pools, GUI and
    debug_testmodus use), i.e. current generator version + gate passed + exported .a7m / k768 present.
    Removed when the seed failed its gate or belongs to an older generator version (cached() = None / failed).
    build512/ of a continent seed is always removed (read only by kontinent_r4.export768 inside generate(),
    which rebuilds build512 first).
  * work/gen3/s<nnn> (generator_v3): kept when the seed passed and is not published in <WS>/Generator Seeds/Seed-<nnn>
    (debug_testmodus G3-<n> would publish from it); removed when failed or already published.
  * seed folders (s<nnn> / dtest* / folders with gate.json or terrain.pkl) under OUTDATED_ROOTS (work/r3/L|M|S =
    groessen_r3 r3.2, work/r1/gen = optik_r1, r2*, gen1/gen2, r3b/dtest*): older generators, nothing reads them.
    Seed folders under any other root are kept ('unknown generator root') - new generators are never cleaned.
Inside a removed build/package these files are ALWAYS kept: gate.json, *.png, *.jpg, terrain.pkl, *.log, *.json,
*.txt, *.md, layers.npz (GUI / tamper_bridge previews read build/layers.npz and build/Inselvorschau.png).
Tier B (only with --max-gb N --old, oldest first, after tier A): superseded output copies in work/*/old/* and
work/*/aborted/* (map/island packages moved aside by rule 6).
NEVER touched: <WS>/Generator Seeds, Generator Karten, work/Sinus Viridis*, work/installed-backup*, work/og-*,
work/generator-seeds-backup*, python-packages, venv/site-packages, logs, everything outside work/.
Folders modified in the last --min-age-h hours are skipped (a build in progress in another process).
Log: work/cleanup/cleanup.log + cleanup.jsonl (one fsynced line per run).  auto() is called at the end of
generator_v3 batch runs and karte_r5 karte / pool / inseln runs (tier A only; GENERATOR_NO_CLEANUP=1 disables it).
Report: reports/generator/c1-cleanup.md (project folder).
"""
import json
import os
import re
import stat
import sys
import time
from pathlib import Path

VERSION = 'c1.1'
WS = Path(__file__).resolve().parent
WORK = WS/'work'
LOGDIR = WORK/'cleanup'
GB = 1e9

KEEP_NAMES = {'gate.json', 'terrain.pkl', 'layers.npz', 'series.json'}
KEEP_SUFFIX = ('.png', '.jpg', '.jpeg', '.log', '.json', '.jsonl', '.txt', '.md')
PROTECTED_TOP = ('sinus viridis', 'installed-backup', 'installed-superseded', 'og-', 'generator-seeds-backup',
                 'python-packages', 'cleanup', 'game-config', 'seed-finder-source', 'src-')
SKIP_PARTS = {'venv', 'site-packages', 'python-packages', 'pylib', '__pycache__', 'old', 'aborted', 'backup', 'game',
              'tpl', 'mods-copy'}
BUILD_NAMES = ('build', 'package')
SEED_RE = re.compile(r'^s\d{3,4}$')
# seed roots of superseded generators / test runs (nothing in karte_r5, debug_testmodus, the GUI or tamper_bridge reads
# their build/package; checked by code grep, reports/generator/c1-cleanup.md).  Seed folders under any OTHER root are
# kept and reported as 'unknown root' - a new generator of a parallel task is never cleaned by accident.
OUTDATED_ROOTS = ('r1/', 'r2/', 'r2b/', 'r2c/', 'r3/', 'r3b/dtest', 'gen1/', 'gen2/', 'a1/', 'a2/', 'a3/', 'a4/', 'r4a/', 'r5/', 'r7/', 'r8/', 'r13/', 'r13b/', 'gen3/', 'b3/', 'k1/', 'v2/')


# ------------------------------------------------------------------ file system helpers (long Windows paths)
def _x(p):
    """Extended-length path for os.* on Windows (seed builds reach > 260 characters)."""
    s = os.path.abspath(str(p))
    if os.name == 'nt' and not s.startswith('\\\\?\\'):
        s = '\\\\?\\'+s
    return s


def dir_size(p):
    """Bytes below p (os.scandir, no symlinks), and the newest file mtime."""
    total, newest, stack = 0, 0., [_x(p)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            st = e.stat(follow_symlinks=False)
                            total += st.st_size
                            newest = max(newest, st.st_mtime)
                    except OSError:
                        pass
        except OSError:
            pass
    return total, newest


def entry_size(e):
    if e.is_dir(follow_symlinks=False):
        return dir_size(e.path)[0]
    try:
        return e.stat(follow_symlinks=False).st_size
    except OSError:
        return 0


def keep_file(name):
    n = name.lower()
    return n in KEEP_NAMES or n.endswith(KEEP_SUFFIX)


def removable_size(p):
    """Bytes that a clean of build dir p would free (everything but the keep list)."""
    total, stack = 0, [_x(p)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif not keep_file(e.name):
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def clean_dir(p):
    """Delete every file below p except the keep list, then the emptied folders (p itself stays if anything is kept)."""
    freed, files, errors = 0, 0, []
    root = _x(p)
    for d, dirs, names in os.walk(root, topdown=False):
        for n in names:
            if keep_file(n):
                continue
            f = os.path.join(d, n)
            try:
                size = os.lstat(f).st_size
                try:
                    os.unlink(f)
                except PermissionError:
                    os.chmod(f, stat.S_IWRITE)
                    os.unlink(f)
                freed += size
                files += 1
            except OSError as ex:
                errors.append(f'{n}: {ex}')
        for n in dirs:
            try:
                os.rmdir(os.path.join(d, n))
            except OSError:
                pass                                       # not empty (kept files) -> stays
    try:
        os.rmdir(root)
    except OSError:
        pass
    return freed, files, errors[:5]


def protected(p):
    """True for anything that must never be touched (outside work/, protected top folders)."""
    try:
        rel = Path(p).resolve().relative_to(WORK.resolve())
    except ValueError:
        return True
    if not rel.parts:
        return True
    top = rel.parts[0].lower()
    return any(top.startswith(t) for t in PROTECTED_TOP)


# ------------------------------------------------------------------ what the active cache reads
def _kr():
    sys.path.insert(0, str(WS))
    import karte_r5
    return karte_r5


CLASSES = ('XL', 'L', 'M', 'VM', 'VS', 'S', 'K')


def current_roots(KR):
    """Class -> seed root of the active karte_r5 cache (same function karte_r5 / debug_testmodus / GUI use)."""
    return {c: Path(KR.work_dir(c, 0)).parent for c in CLASSES}


def _seeds_in(root):
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and SEED_RE.match(p.name))


def _newest_top(d):
    """Newest mtime of the seed folder and its direct entries (logs/gate are written while a build runs)."""
    m = 0.
    try:
        m = os.stat(_x(d)).st_mtime
        with os.scandir(_x(d)) as it:
            for e in it:
                try:
                    m = max(m, e.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    pass
    except OSError:
        pass
    return m


def _gate(d, name='gate.json'):
    try:
        return json.loads((d/name).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def candidates(min_age_h=2., with_old=False, fresh=()):
    """All build folders with a decision: keep (+ reason) or remove (+ reason, tier A/B).
    fresh: seed folders the calling run has just finished itself (exempt from the --min-age-h guard)."""
    KR = _kr()
    now = time.time()
    fresh = {str(Path(f).resolve()).lower() for f in fresh}
    rows, seen = [], set()

    def add(seed_dir, sub, remove, reason, tier='A'):
        p = seed_dir/sub
        if not p.is_dir():
            return
        seen.add(str(p.resolve()).lower())
        if protected(p):
            remove, reason = False, 'protected folder'
        age_h = (now-_newest_top(seed_dir))/3600.
        if remove and age_h < min_age_h and str(seed_dir.resolve()).lower() not in fresh:
            remove, reason = False, f'touched {age_h:.1f} h ago (build in progress?) - skipped'
        rows.append(dict(path=str(p.relative_to(WORK)).replace('\\', '/'), remove=remove, reason=reason, tier=tier,
                         mtime=_newest_top(seed_dir), age_h=round(age_h, 1)))

    # 1) active karte_r5 cache roots
    roots = current_roots(KR)
    for cls, root in roots.items():
        for d in _seeds_in(root):
            seed = int(d.name[1:])
            try:
                g = KR.cached(cls, seed)
            except Exception as ex:                    # unreadable gate -> keep, never guess
                g, err = 'error', str(ex)
            if g == 'error':
                for sub in BUILD_NAMES+('build512', 'k768'):
                    add(d, sub, False, f'cache check failed ({err[:60]}) - kept')
                continue
            needed = bool(g) and bool(g.get('passed'))
            if cls == 'K':
                add(d, 'build512', True, 'continent intermediate (only export768 inside generate reads it)')
                add(d, 'k768', not needed, 'karte_r5 cache (passed, current version)' if needed else
                    ('gate failed' if g else 'not in the cache (older version / no series.json)'))
                for sub in BUILD_NAMES:
                    add(d, sub, not needed, 'karte_r5 cache' if needed else 'not in the cache')
                continue
            if needed:
                for sub in BUILD_NAMES:
                    add(d, sub, False, f'karte_r5 cache ({cls}, passed, current version)')
            else:
                why = 'gate failed (current version)' if g else 'older generator version / no gate'
                for sub in BUILD_NAMES:
                    add(d, sub, True, why)
    # 2) generator_v3 (gen3): debug_testmodus G3-<n> publishes from work/gen3 when Generator Seeds/Seed-<n> is missing
    for d in _seeds_in(WORK/'gen3'):
        g = _gate(d) or {}
        published = (WS/'Generator Seeds'/f'Seed-{int(d.name[1:]):03d}').is_dir()
        if g.get('passed') and not published:
            for sub in BUILD_NAMES:
                add(d, sub, False, 'generator_v3 passed, not published (debug_testmodus G3 source)')
        else:
            for sub in BUILD_NAMES:
                add(d, sub, True, 'generator_v3 ' + ('published in Generator Seeds' if g.get('passed') else 'failed / no gate'))
    # 3) every other seed folder under work/ (older generators, test runs)
    skip_roots = {str(r.resolve()).lower() for r in roots.values()} | {str((WORK/'gen3').resolve()).lower()}
    for top in sorted(WORK.iterdir()):
        if not top.is_dir() or protected(top):
            continue
        for d, dirs, names in os.walk(top):
            dp = Path(d)
            low = str(dp.resolve()).lower()
            if low in skip_roots:
                dirs[:] = []
                continue
            here = [x for x in dirs if x in BUILD_NAMES]
            dirs[:] = [x for x in dirs if x.lower() not in SKIP_PARTS and x not in BUILD_NAMES+('build512', 'k768')
                       and not x.startswith('[')]
            if not here:
                continue
            seedish = SEED_RE.match(dp.name) or dp.name.startswith('dtest') or 'gate.json' in names \
                or 'terrain.pkl' in names
            rel = dp.relative_to(WORK).as_posix()+'/'
            known = any(rel.startswith(r) for r in OUTDATED_ROOTS)
            for sub in here:
                if str((dp/sub).resolve()).lower() in seen:
                    continue
                if not seedish:
                    add(dp, sub, False, 'not a seed folder - kept')
                elif not known:
                    add(dp, sub, False, 'unknown generator root - kept (add it to OUTDATED_ROOTS or karte_r5.work_dir)')
                else:
                    add(dp, sub, True, 'older generator / test run (not read by karte_r5 or debug_testmodus)')
    # 4) tier B: superseded output copies (rule 6 moves) - only for --max-gb --old
    if with_old:
        for top in sorted(WORK.iterdir()):
            if not top.is_dir() or protected(top):
                continue
            for holder in ('old', 'aborted'):
                h = top/holder
                if h.is_dir():
                    for e in sorted(h.iterdir()):
                        if e.is_dir():
                            rows.append(dict(path=str(e.relative_to(WORK)).replace('\\', '/'), remove=True, tier='B',
                                             reason='superseded output copy (moved aside earlier)',
                                             mtime=_newest_top(e), age_h=round((now-_newest_top(e))/3600., 1),
                                             whole=True))
    return rows


# ------------------------------------------------------------------ report / apply
def folder_sizes():
    out = []
    with os.scandir(_x(WORK)) as it:
        for e in it:
            out.append((e.name, entry_size(e), e.is_dir(follow_symlinks=False)))
    out.sort(key=lambda r: -r[1])
    return out


def _log(line, rec=None):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(LOGDIR/'cleanup.log', 'a', encoding='utf-8') as fh:
        fh.write(f'{stamp} {line}\n')
    if rec is not None:
        with open(LOGDIR/'cleanup.jsonl', 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(rec, at=stamp), default=str)+'\n')
            fh.flush()
            os.fsync(fh.fileno())


class _Lock(object):
    """One cleanup at a time (a second run - e.g. two batches finishing together - just skips)."""
    def __init__(self):
        self.f = LOGDIR/'cleanup.lock'
        self.ok = False

    def __enter__(self):
        LOGDIR.mkdir(parents=True, exist_ok=True)
        try:
            if self.f.exists() and time.time()-self.f.stat().st_mtime > 6*3600:
                self.f.unlink()                            # stale lock of a killed run
            fd = os.open(str(self.f), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            self.ok = True
        except OSError:
            self.ok = False
        return self

    def __exit__(self, *a):
        if self.ok:
            try:
                self.f.unlink()
            except OSError:
                pass


def run(apply=False, max_gb=None, min_age_h=2., with_old=False, source='cli', fresh=()):
    t0 = time.time()
    sizes = folder_sizes()
    before = sum(s for _, s, _ in sizes)
    rows = candidates(min_age_h, with_old and max_gb is not None, fresh)
    for r in rows:
        if r['remove']:
            p = WORK/r['path']
            r['bytes'] = dir_size(p)[0] if r.get('whole') else removable_size(p)
        else:
            r['bytes'] = 0
    todo = [r for r in rows if r['remove'] and r['bytes'] > 0]
    if max_gb is not None:                             # oldest first, tier A before tier B, stop below the target
        todo.sort(key=lambda r: (r['tier'], r['mtime']))
        need, sel = before-max_gb*GB, []
        for r in todo:
            if need <= 0:
                break
            sel.append(r)
            need -= r['bytes']
        todo = sel
    plan = sum(r['bytes'] for r in todo)
    rep = dict(version=VERSION, source=source, apply=apply, max_gb=max_gb, min_age_h=min_age_h,
               work_gb_before=round(before/GB, 2), folders=[(n, round(s/GB, 3)) for n, s, _ in sizes],
               candidates=len([r for r in rows if r['remove']]), kept=len([r for r in rows if not r['remove']]),
               selected=len(todo), selected_gb=round(plan/GB, 2), scan_s=round(time.time()-t0, 1))
    freed, files, errs = 0, 0, []
    if apply and todo:
        with _Lock() as lk:
            if not lk.ok:
                rep['skipped'] = 'another cleanup is running (work/cleanup/cleanup.lock)'
                _log(f'[{source}] skipped: lock held', rep)
                return rep, rows, todo
            for r in todo:
                p = WORK/r['path']
                if protected(p):                       # last guard
                    continue
                if r.get('whole'):
                    f, n, e = clean_whole(p)
                else:
                    f, n, e = clean_dir(p)
                freed += f
                files += n
                errs += e
                r['freed'] = f
                _log(f'[{source}] removed {f/GB:.3f} GB ({n} files) in {r["path"]} - {r["reason"]}')
        after = sum(s for _, s, _ in folder_sizes())
        rep.update(freed_gb=round(freed/GB, 2), files=files, errors=errs[:20], work_gb_after=round(after/GB, 2),
                   removed=[r['path'] for r in todo])
    rep['seconds'] = round(time.time()-t0, 1)
    if apply:
        rep.setdefault('work_gb_after', rep['work_gb_before'])
        rep.setdefault('freed_gb', 0)
        _log(f'[{source}] {VERSION}: work {rep["work_gb_before"]} GB -> {rep.get("work_gb_after")} GB, '
             f'freed {rep.get("freed_gb", 0)} GB in {rep["seconds"]} s', rep)
    return rep, rows, todo


def clean_whole(p):
    """Tier B: a complete superseded output copy; only *.log / *.md / *.json / *.png at its top stay."""
    return clean_dir(p)


def auto(source, fresh=(), say=None):
    """End of a generator_v3 batch / karte_r5 run: tier A only, never fails the caller.
    fresh = seed folders this run built (finished, so no age guard); other folders need --min-age-h (1 h)."""
    if os.environ.get('GENERATOR_NO_CLEANUP') == '1':
        return None
    try:
        rep, _, _ = run(apply=True, min_age_h=float(os.environ.get('GENERATOR_CLEANUP_MIN_AGE_H', '1')),
                        source=source, fresh=fresh)
        if rep.get('skipped'):
            msg = f'cleanup_work skipped: {rep["skipped"]}'
        else:
            msg = (f'cleanup_work {VERSION}: freed {rep.get("freed_gb", 0)} GB of regenerable builds, '
                   f'work {rep["work_gb_before"]} -> {rep.get("work_gb_after", rep["work_gb_before"])} GB '
                   f'(log work/cleanup/cleanup.log)')
    except Exception as ex:                            # cleanup must never break a generator run
        msg = f'cleanup_work skipped: {ex!r}'
        rep = None
        try:
            _log(f'[{source}] ERROR {ex!r}')
        except OSError:
            pass
    if say is not None:
        try:
            say(msg)
        except Exception:
            pass
    else:
        print(msg, flush=True)
    return rep


def _opt(argv, key, default=None):
    return argv[argv.index(key)+1] if key in argv else default


def main(argv):
    if '-h' in argv or '--help' in argv:
        print(__doc__)
        return 0
    apply = '--apply' in argv
    max_gb = float(_opt(argv, '--max-gb')) if '--max-gb' in argv else None
    rep, rows, todo = run(apply=apply, max_gb=max_gb, min_age_h=float(_opt(argv, '--min-age-h', 2)),
                          with_old='--old' in argv, source='cli')
    if '--json' in argv:
        print(json.dumps(dict(report=rep, rows=rows), indent=1, default=str))
        return 0
    print(f'work/ = {rep["work_gb_before"]} GB  (scan {rep["scan_s"]} s)')
    for n, s in rep['folders'][:40]:
        if s >= 0.01:
            print(f'  {s:8.2f} GB  {n}')
    if '--quiet' not in argv:
        print('\nkept build folders (read by the cache or protected):')
        for r in rows:
            if not r['remove']:
                print(f'  keep    {r["path"]}  - {r["reason"]}')
    print(f'\n{"removing" if apply else "would remove"} ({len(todo)} folders, {rep["selected_gb"]} GB):')
    for r in todo:
        print(f'  [{r["tier"]}] {r["bytes"]/GB:6.3f} GB  {r["path"]}  - {r["reason"]}')
    if max_gb is not None:
        left = rep['work_gb_before']-rep['selected_gb']
        print(f'\ntarget {max_gb} GB: {"reached" if left <= max_gb else "NOT reachable with regenerable builds"}'
              f' (work/ would be {left:.2f} GB)')
    if apply:
        print(f'\nfreed {rep.get("freed_gb", 0)} GB, work/ now {rep.get("work_gb_after")} GB, '
              f'errors {len(rep.get("errors", []))} {rep.get("skipped", "")}')
    else:
        print('\ndry run - nothing deleted (use --apply)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
