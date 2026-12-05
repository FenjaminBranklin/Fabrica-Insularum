"""P8 (task 771e21a3c2): cold complete map below 2 h - volcanic classes VS / VM under a map attempt budget, plan
predictor + OG-place fit before any terrain for every class, build order measured (the e732cdf order is kept).
Switch: P8_OFF=1 = e732cdf behaviour (every P8 path off).  Gates are unchanged; every island a map gets is the
e732cdf island of its class + seed (P8 only changes WHICH candidates are built and WHEN).

Measured (source/generator-p8/results/README.md, the second PC attempt rows of 9 VS / VM candidates):
- VS / VM pass late: the passing terrain attempt is attempt 1, 6, 7, 8, 8 (VS) and 7, 9 (VM); the failing VM-755
  used 12 attempts + a 1,376 s plan search for a rank that the plan gate then refused (5,848 s in total), VM-272
  of the P7 cold run 20 attempts.  The P6 cap of 3 would drop almost every VS / VM -> own cap: CAP_V = 10
  (largest measured passing attempt 9, +1).  Deterministic: the budget counts attempts, never seconds.
- the P7 early drop (first terrain failed the slot pre-gate) is wrong for VS / VM: VM-001, VM-901 and VS-001 pass
  after a first-attempt slot failure -> early drop only for the A1 classes.
- no plan search once the budget is used up (the candidate is dropped at that point anyway).
- plan predictor for VS / VM: the P7 river-slot rule (rank-0 plan river slots < 0.9 x class river target); the plan /
  coarse-grid features of the late gate keys (plain_steep_share, f1_mine_relief, f3_river_access) do not separate
  on the measured candidates (README, section 2) - no further threshold is set (no false rejects by construction).
- OG-place fit (P5B, plan land box vs OG envelope) before terrain for VS / VM too (was A1 only).
- XL / L / M / S: the P7 plan predictor runs before the P5B fit check (konstrukt_a1): the P5B check may search plan
  ranks 1-3 first (P7 cold run: XL-0774 rejected after 1,163 s, its rank-0 plan took 197 s).
- XL: rank-0 fit predictor (fit_predict) - a rank-0 plan that cannot fit the OG place is not built.
"""
import math
import os

VERSION = 'p8.1'
VOLCANIC = ('VS', 'VM')
CAP_V = {'VS': 10, 'VM': 10}      # terrain attempts per VS / VM map candidate (max measured passing attempt 9, + 1)


def on():
    return os.environ.get('P8_OFF') != '1'


def volcanic_map(cls):
    """karte_r5 parent: VS / VM map candidates get the P6 budget / P5B fit / P8 predictor."""
    return on() and cls in VOLCANIC


def cap_default(size):
    """P6 budget default of the class (None = the P6 default CAP_DEFAULT)."""
    if on() and size in VOLCANIC:
        return CAP_V[size]
    return None


def early_drop_class(size):
    """P7 early drop (first terrain failed the slot pre-gate) only for the A1 classes (P8_OFF=1: every class)."""
    return not (on() and size in VOLCANIC)


def stop_before_plan(budget, rank):
    """groessen_r3 rank loop: True = the budget is used up, do not search the next plan rank (candidate dropped)."""
    return on() and rank > 0 and budget.cap is not None and budget.used >= budget.cap


def v_plan_reject(size, plan):
    """VS / VM plan predictor (pure function of the rank-0 plan): the P7 river-slot rule with the VS / VM targets."""
    import p7_fast
    import vulkan_r4
    if not plan or plan.get('gate_fail'):
        return None
    rs = (plan.get('metrics') or {}).get('river_slots')
    want = vulkan_r4.SLOT_TARGET.get(size, {}).get('river')
    if isinstance(rs, (int, float)) and want and rs < p7_fast.RSLOT_MIN*want:
        return f'p8: plan river slots {rs} < {p7_fast.RSLOT_MIN} x {want} (class river target, P7 rule)'
    return None


def early_predict(cls, size, seed, plan):
    """konstrukt_a1 map build: the P7 predictor reject (same rule, same marker) before the P5B fit check.  Both
    rejects mean 'not built'; only the order changes, so the chosen islands and every built island are unchanged."""
    if not on():
        return None
    import p7_fast
    return p7_fast.predict(cls, size, seed, plan)


FIT_CLASSES = ('XL',)             # rank-0 fit predictor: calibrated on XL only (P5B data 15 + P7 cold run 11 candidates)


def fit_predict(cls, size, seed, plan):
    """konstrukt_a1 map build (P5B_MAP_FIT=1): reject a candidate whose RANK-0 plan cannot fit the OG place even with
    the P5B shrink (lower-bound overhang > MAX_OVERHANG).  The budgeted XL build (3 attempts, 4 variants per rank)
    stays in rank 0 unless two early failures break the rank, so such a candidate ends 'passed but does not fit' or
    'failed'.  Measured: every candidate with a rank-0 lower bound > 16 ended without a fitting island (P7 cold run
    XL-0774 P7 reject, XL-0679 budget drop 2,351 s, XL-0842 PASS overhang 31 after 1,733 s); the 4 good (pass + fit)
    XL candidates with a known rank-0 plan (P5B data XL-8 / 139 / 901, P7 cold run XL-74 / 139) all have lower bound
    0.  Threshold = the P5B constants (MAX_OVERHANG 16, SHRINK 9), not fitted.  A predictor like P7's: it changes
    only which candidates are built, never a built island."""
    if not on() or cls not in FIT_CLASSES or not plan or plan.get('gate_fail'):
        return None
    import p5b_fit
    if not p5b_fit.map_mode():
        return None
    import karte_r5
    env = karte_r5.og_envelope(cls)
    if env is None:
        return None
    b = p5b_fit.bbox(p5b_fit.plan_land(size, plan))
    if b is None:
        return None
    lb = p5b_fit.overhang(env, b, p5b_fit.SHRINK)
    if lb <= karte_r5.MAX_OVERHANG:
        return None
    import p6_fast
    return dict(reason=f'p8: rank-0 plan cannot fit the OG place (land box {lb} > {karte_r5.MAX_OVERHANG} tiles beyond '
                       f'the OG envelope after the P5B shrink of {p5b_fit.SHRINK})',
                cap=p6_fast.cap(size), cls=cls, seed=int(seed), attempts=[], p8=VERSION, fit_lb=lb, bbox=b)


def v_ranks(size):
    """Plan ranks a budgeted VS / VM build can use (each rank costs >= 1 terrain attempt, no same-plan skips: VS / VM
    plans have no F2 route) - the P5B fit looks at all of them."""
    import p6_fast
    c = p6_fast.cap(size)
    import groessen_r3 as r3
    n = r3.PLAN_RANKS
    if c is None:
        return n
    return min(n, int(math.ceil(c/float(len(r3.VARIANTS)))))


# ------------------------------------------------------------------ build order (karte_r5.select): unchanged
# Measured decision (README section 4, results/tools/p8_order_sim.py, 3,000 Monte Carlo maps 2811 with the P7 class
# times / pass rates): the e732cdf order - long classes first (ORDER), next candidate of a class as soon as one fails,
# free slots speculatively to the class with the fewest running builds - has the lowest mean makespan of 6 rules
# (15,173 s; remaining-work, chain, LPT-chain and expected-count rules 15,609-17,879 s: they add speculative builds).
# The cold map is work-bound (makespan ~ island seconds / builds), so P8 cuts the work (VS / VM budget) instead.
