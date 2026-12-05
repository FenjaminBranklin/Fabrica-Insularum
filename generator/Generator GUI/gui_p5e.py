"""P5E (tester 28.11.): map-build progress and live gallery - the parts without tkinter.

* ETA from the P5D time model (mean build seconds s and pass+fit rate q per class, measured on the second PC 29.11.), blended
  with the real build times of the running job (the model counts as PRIOR_N builds).
* MapProgress: the GUI-side state of a map / pool job, fed with the worker's events (gui_worker.emit): islands done
  x/N (stock and cache hits included), one row per running build (class-seed, stage plan/terrain/build/gate,
  runtime), rejected candidates with reason and time, finished islands for the gallery, the islands of the current map.
* stock_index: free / used state of the P5C stock (vorrat_p5c index file, read only).
test_p5e.py drives all of it with the real event stream of gui_worker.wrap_karte + karte_r5.select (no window)."""
import json
import os
import time
from pathlib import Path

from gui_i18n import T

# P5D model (source/generator-p5d/results/p5d-model.json inputs.per_class: s = mean seconds of one build incl. failed
# attempts, q = share of builds that pass the gate AND fit the OG place); K from the GUI class table (gate ~3 of 4).
MODEL = {'XL': (1472.3, .5), 'L': (370.1, .667), 'M': (1251.3, .857), 'S': (2218.8, .667), 'VM': (2854.1, .667),
         'VS': (1755.9, .667), 'K': (596., .75)}
ASSEMBLE_S = 156.          # P5D inputs.assemble_s: TAMPER export + ZIP of the map after the islands
PRIOR_N = 2.               # weight of the model against the measured builds of this job
STAGES = ('plan', 'terrain', 'build', 'gate')
STAGE_OF = {'plan': 'plan', 'terrain': 'terrain', 'coast': 'terrain', 'export': 'build', 'gate': 'gate'}


def stage_label(st):
    return {'plan': T('Plan', 'plan'), 'terrain': T('Gelände', 'terrain'), 'build': T('Bau', 'build'),
            'gate': T('Prüfung', 'gate')}.get(st, st or '')


def good(r):
    return bool(r.get('passed')) and r.get('fits', True) is not False


def class_estimate(cls, rows):
    """(seconds per build, pass+fit rate) of a class: model blended with this job's real (not reused) builds."""
    s0, q0 = MODEL.get(cls, (800., .6))
    built = [r for r in rows if r.get('cls') == cls and not r.get('reused') and not r.get('aborted')
             and r.get('seconds') is not None]
    n = len(built)
    s = (s0*PRIOR_N+sum(float(r['seconds']) for r in built))/(PRIOR_N+n)
    q = (q0*PRIOR_N+sum(1 for r in built if good(r)))/(PRIOR_N+n)
    return s, max(.1, q)


def eta_seconds(needs, rows, jobs, running=(), now=None, tail_s=ASSEMBLE_S):
    """Remaining wall seconds: missing islands per class / q * s spread over `jobs` builds, minus the work the running
    builds already did, at least the rest of the slowest running build, plus the packaging tail.
    running = [(cls, start_time)]."""
    now = time.time() if now is None else now
    jobs = max(1, int(jobs))
    have = {}
    for r in rows:
        if good(r):
            have[r['cls']] = have.get(r['cls'], 0)+1
    work, slow = 0., 0.
    for c, n in needs.items():
        miss = max(0, n-have.get(c, 0))
        if miss:
            s, q = class_estimate(c, rows)
            work += miss/q*s
    for c, t0 in running:
        s, _ = class_estimate(c, rows)
        el = max(0., now-t0)
        if needs.get(c, 0) > have.get(c, 0):
            work -= min(el, .9*s)
        slow = max(slow, max(.1*s, s-el))
    rest = max(work/jobs, slow if running else 0.)
    return rest+tail_s if needs else tail_s


def reject_info(row):
    """(kind, German text, English text) of a candidate that does not reach the map."""
    if row.get('aborted'):
        return 'abort', 'abgebrochen (jetzt zusammensetzen)', 'stopped (compose now)'
    if row.get('passed') and row.get('fits') is False:
        ov = (row.get('fit') or {}).get('overhang')
        x = f' (Überhang {ov})' if ov is not None else ''
        return 'fit', 'passt nicht auf den Platz'+x, 'does not fit the place'+x.replace('Überhang', 'overhang')
    if row.get('p5b'):
        return 'fit', 'passt nicht auf den Platz (Plan, vor dem Gelände)', 'does not fit the place (plan, before terrain)'
    f = [str(x) for x in (row.get('failed') or [])][:2]
    if any(x.startswith('exit ') for x in f):
        return 'error', 'Bau abgebrochen: '+f[0], 'build failed: '+f[0]
    return 'gate', 'Prüfung nicht bestanden: '+(', '.join(f) or '?'), 'gate failed: '+(', '.join(f) or '?')


def reject_event(row):
    kind, de, en = reject_info(row)
    return dict(id=f"{row['cls']}-{int(row['seed']):04d}", cls=row['cls'], seed=int(row['seed']), kind=kind, de=de, en=en,
                seconds=row.get('seconds'), reused=bool(row.get('reused')))


def island_event(row, source):
    """source: 'vorrat' (P5C stock), 'cache' (ledger / cache hit of the map), 'build' (built by this job)."""
    return dict(id=f"{row['cls']}-{int(row['seed']):04d}", cls=row['cls'], seed=int(row['seed']), source=source,
                seconds=row.get('seconds'), slots=row.get('slots'), fit=row.get('fit'), reused=bool(row.get('reused')))


def fmt_s(s):
    s = max(0, int(round(s or 0)))
    if s < 60:
        return f'{s} s'
    if s < 3600:
        return f'{s//60} min {s % 60:02d} s'
    return f'{s//3600} h {s % 3600//60:02d} min'


def reject_line(ev):
    return f"{ev['id']} {T('verworfen', 'rejected')}: {T(ev['de'], ev['en'])} - {fmt_s(ev.get('seconds'))}" + \
        (T(' (Cache)', ' (cache)') if ev.get('reused') else '')


class MapProgress:
    """State of one map / pool job in the GUI (fed by GUI.poll with every worker event; no file access)."""

    def __init__(self, now=None):
        self.t0 = time.time() if now is None else now
        self.total = 0
        self.done = 0
        self.eta_s = None
        self.eta_at = self.t0
        self.builds = {}           # id -> dict(cls, seed, stage, start, since)
        self.rejects = []          # reject events, newest last
        self.islands = {}          # id -> island event (finished and fitting, this job)
        self.compose = None        # None | 'requested' | 'done'
        self.text = ''

    def feed(self, ev, now=None):
        """One worker event; returns the set of changed parts ('progress', 'builds', 'rejects', 'gallery')."""
        now = time.time() if now is None else now
        ch = set()
        if 'progress' in ev:
            p = ev['progress']
            self.total, self.done = int(p.get('total') or 0), int(p.get('done') or 0)
            self.eta_s, self.eta_at, self.text = p.get('eta_s'), now, p.get('text') or self.text
            ch.add('progress')
        elif 'build' in ev:
            b = ev['build']
            if b.get('state') == 'start':
                self.builds[b['id']] = dict(cls=b['cls'], seed=b['seed'], stage='plan', start=now, since=now)
            else:
                self.builds.pop(b['id'], None)
            ch.add('builds')
        elif 'step' in ev:
            s = ev['step']
            b = self.builds.get(s.get('id'))
            if s.get('step') == 'done':
                if b is not None:
                    self.builds.pop(s['id'], None)
                    ch.add('builds')
            elif b is not None:
                st = STAGE_OF.get(s.get('step'), b['stage'])
                if st != b['stage']:
                    b.update(stage=st, since=now)
                    ch.add('builds')
        elif 'reject' in ev:
            r = ev['reject']
            self.builds.pop(r['id'], None)
            self.rejects.append(r)
            ch |= {'rejects', 'builds'}
        elif 'island' in ev:
            i = ev['island']
            self.builds.pop(i['id'], None)
            self.islands[i['id']] = i
            ch |= {'gallery', 'builds'}
        elif 'compose' in ev:
            self.compose = ev['compose'].get('state')
            ch.add('progress')
        return ch

    def rows(self, now=None):
        """Running builds: [dict(id, cls, seed, stage, runtime_s, stage_s)] oldest first."""
        now = time.time() if now is None else now
        out = [dict(id=k, cls=b['cls'], seed=b['seed'], stage=b['stage'], runtime_s=now-b['start'], stage_s=now-b['since'])
               for k, b in self.builds.items()]
        return sorted(out, key=lambda r: -r['runtime_s'])

    def eta(self, now=None):
        if self.eta_s is None:
            return None
        now = time.time() if now is None else now
        return max(0., self.eta_s-(now-self.eta_at))

    def fraction(self):
        return min(1., self.done/self.total) if self.total else 0.

    def on_map(self):
        return {(i['cls'], i['seed']) for i in self.islands.values()}


# ------------------------------------------------------------------ P5C stock (read only)
def stock_path(ws):
    d = os.environ.get('VORRAT_DIR')
    return (Path(d) if d else Path(ws)/'work'/'r5'/'vorrat')/'vorrat.json'


def stock_index(ws):
    """{(cls, seed): 'free' | 'used'} from the P5C stock index (vorrat_p5c.load format); {} when there is none."""
    try:
        idx = json.loads(stock_path(ws).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    out = {}
    for v in (idx.get('islands') or {}).values():
        try:
            out[(v['cls'], int(v['seed']))] = 'used' if v.get('used') else 'free'
        except (KeyError, TypeError, ValueError):
            continue
    return out


SOURCES = ('all', 'map', 'stock', 'stock_free')


def source_label(k):
    return {'all': T('alle', 'all'), 'map': T('aktuelle Karte', 'current map'), 'stock': T('Vorrat', 'stock'),
            'stock_free': T('Vorrat frei', 'stock free')}[k]


def decorate(items, on_map, stock, src='all'):
    """Gallery items (gui_tabs.gallery_items rows) + flags on_map / stock ('free' | 'used' | None), filtered by source.
    Islands of the current map come first (newest island events last in on_map order are not needed: sorted by class
    and seed inside each group)."""
    out = []
    for it in items:
        k = (it['cls'], int(it['seed']))
        it = dict(it, on_map=k in on_map, stock=stock.get(k))
        if src == 'map' and not it['on_map']:
            continue
        if src == 'stock' and it['stock'] is None:
            continue
        if src == 'stock_free' and it['stock'] != 'free':
            continue
        out.append(it)
    out.sort(key=lambda i: (not i['on_map'], i['cls'], i['seed']))
    return out
