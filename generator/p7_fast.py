"""P7 (task 4a33397b61): cold map towards 30 min - batch slot search (same results) and the plan-level slot
predictor of the map build.  Switch: P7_OFF=1 = 92437bd behaviour (every P7 path off).

1. Slot search (slots_v112._river_candidates_v, used by the native finder and by slots_r3b's derived finder):
   the per (path point, section rotation) work as batch array operations; same candidate tuples, same order,
   same floats.  P7_CHECK=<dir>: research / identity harness - every call runs the 92437bd finder AND the batch
   finder on the same real input, compares the results exactly (== and repr, i.e. order, types, float bits),
   appends one JSONL row to <dir>/p7-check.jsonl and returns the 92437bd result (the island is the old one).
2. Plan predictor (map / stock builds only, P6_MAP=1): see predict() below.
"""
import json
import os
import sys
import time
from pathlib import Path

ON = os.environ.get('P7_OFF', '') != '1'
STATS = {}


def _stat(name, sec):
    n, s = STATS.get(name, (0, 0.))
    STATS[name] = (n+1, round(s+sec, 4))


def checked(name, old, new, args, kw):
    """new(*args, **kw); with P7_CHECK also old(...) on the same input, exact comparison logged, old returned."""
    d = os.environ.get('P7_CHECK')
    if not d:
        t = time.perf_counter()
        r = new(*args, **kw)
        _stat(name, time.perf_counter()-t)
        return r
    t = time.perf_counter()
    a = old(*args, **kw)
    t_old = time.perf_counter()-t
    t = time.perf_counter()
    b = new(*args, **kw)
    t_new = time.perf_counter()-t
    same = (a == b) and repr(a) == repr(b)
    row = dict(fn=name, same=bool(same), n=len(a), n_new=len(b), old_s=round(t_old, 4), new_s=round(t_new, 4),
               kw={k: (v if isinstance(v, (int, float, bool, str)) else repr(v)) for k, v in kw.items()},
               pid=os.getpid(), argv=" ".join(sys.argv[1:4]))
    if not same:
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if repr(x) != repr(y)), min(len(a), len(b)))
        row.update(first_diff=first, old_item=repr(a[first]) if first < len(a) else None,
                   new_item=repr(b[first]) if first < len(b) else None)
    Path(d).mkdir(parents=True, exist_ok=True)
    with open(Path(d)/'p7-check.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(row)+'\n')
        fh.flush()
        os.fsync(fh.fileno())
    return a


# ------------------------------------------------------------------ 2. plan-level slot predictor (map builds only)
# A map candidate whose rank-0 plan cannot carry the river slots of its class is not built: the P6 budget would
# drop it after 3 terrain attempts (calibration: every such candidate failed its first 3 attempts, mostly at the slot
# pre-gate; source/generator-p7/results/README.md section 2).  Two rules on plan fields that exist before the
# terrain child (both decided once per candidate, deterministic):
#   - XL / L: the A3 river capacity of the plan's two kept rivers (plan['a3_cap']['usable'], slots_a3) < USABLE_MIN
#   - every A1 class: the plan's planned river slot positions (plan['metrics']['river_slots']) < RSLOT_MIN x the class
#     river target (slots_r3b.SLOT_MIN)
# It only changes WHICH candidates a map builds (the selection rule stays "first passing + fitting candidate in
# candidate order" among the candidates not ruled out); gates, attempt loop and every built island are unchanged.
# Active only with the P6 map budget (P6_MAP=1, P6 on); P7_OFF=1 or P7_PREDICT=0: off.
PRED_VERSION = 'p7.1'
USABLE_MIN = 75.
RSLOT_MIN = .9


def predict_on():
    import p6_fast
    return ON and os.environ.get('P7_PREDICT', '1') != '0' and p6_fast.map_mode()


def plan_reject(cls, plan):
    """Reason string when the plan cannot carry the class river slots, else None (pure function of the plan)."""
    import slots_r3b
    if not plan or plan.get('gate_fail'):
        return None
    cap = plan.get('a3_cap') or {}
    if cls in ('XL', 'L') and isinstance(cap.get('usable'), (int, float)) and cap['usable'] < USABLE_MIN:
        return f'p7: plan river capacity {cap["usable"]} < {USABLE_MIN} (A3 usable kept-river tiles)'
    rs = (plan.get('metrics') or {}).get('river_slots')
    want = slots_r3b.SLOT_MIN.get(cls, {}).get('river')
    if isinstance(rs, (int, float)) and want and rs < RSLOT_MIN*want:
        return f'p7: plan river slots {rs} < {RSLOT_MIN} x {want} (class river target)'
    return None


def predict(cls, size, seed, plan):
    """Map build: the P6-style reject dict (reason, p7 version) of a candidate ruled out by its plan, else None."""
    if not predict_on():
        return None
    why = plan_reject(cls, plan)
    if why is None:
        return None
    import p6_fast
    return dict(reason=why, cap=p6_fast.cap(size), cls=cls, seed=int(seed), attempts=[], p7=PRED_VERSION)


def marker_ok(m):
    """karte_r5 resume: a P7 reject stands only for the same predictor (P7 on, same version)."""
    if not (m or {}).get('p7'):
        return True
    return predict_on_parent() and m.get('p7') == PRED_VERSION


def predict_on_parent():
    """The karte_r5 parent: the predictor a map build child would run (P6 budget on for map builds)."""
    import p6_fast
    return ON and os.environ.get('P7_PREDICT', '1') != '0' and not p6_fast.off()


# P7 early drop (the same budget, one evidence step later): a map candidate whose FIRST terrain attempt failed the
# slot pre-gate (fewer OG river / mine sites than the class needs) is dropped before its second terrain.
# Calibration: 17 candidates of both measured generator versions had a first-attempt slot failure (a1.6 current:
# XL-169, XL-451, M-695, S-196, S-395, S-531, S-610, S-835; a1.5: 9) - none passed within the 3-attempt budget
# (3 passed at attempt 6-7, i.e. the P6 budget drops them anyway).  Saves attempts 2 and 3 of those candidates.
def early_drop(attempts):
    """Reason string (drop the candidate now) or None; called by p6_fast.Budget.take before the second terrain."""
    if not predict_on():
        return None
    ats = [a for a in attempts if a.get('terrain_s') is not None and not a.get('p6_skip')]
    if len(ats) != 1:
        return None
    e = str(ats[0].get('error') or '')
    if not e.startswith('slots:'):
        return None
    return 'p7: first terrain failed the slot pre-gate (' + e + '), candidate dropped'
