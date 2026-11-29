#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (v2).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...], "values": [...]}
Writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output): {"label": ..., "onset_time": ...}
Labels: sustained_rise | step_stable | spike_recovery | no_change |
insufficient_data. Stdlib only, deterministic, O(n log n).

Design (see design-v2.md): every window is TIME-based (days), never a
count of readings; all fits are L1 / median / MAD; the floor split comes
from the largest bimodal gap of log values; Rule C runs on unsmoothed
data; spike decisions are non-greedy (candidates first, verdict after
the step/rise model). Stage 2: P1 floor + P6 Rule C + time-based
scaffold for change detection. Stage 3: P4 L1 model selection + P5
non-greedy spike. Stage 4: P2 binning/deseasonalize/VIF + P3 regimes.
"""
import bisect
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
MIN_ACTIVE = 15
MIN_SPAN_DAYS = 14.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0
CONTRAST_MIN = math.log(1.10)
SIG_MIN = 4.0
BUMP_MIN_DAYS = 2.0
SIGMA_FLOOR = 0.02
LOG = math.log


def _median(xs):
    return statistics.median(xs)


def _percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def _mad_sigma(xs, med=None):
    if len(xs) < 4:
        return SIGMA_FLOOR
    m = _median(xs) if med is None else med
    return max(SIGMA_FLOOR, 1.4826 * _median([abs(x - m) for x in xs]))


# ---- P1: adaptive floor split -------------------------------------------
def _median_sorted(sv, lo, hi):
    """Median of the already-sorted slice sv[lo:hi] by indexing (O(1),
    no re-sort)."""
    n = hi - lo
    if n <= 0:
        return None
    mid = lo + n // 2
    if n % 2 == 1:
        return sv[mid]
    return 0.5 * (sv[mid - 1] + sv[mid])


def _floor_split(v):
    """Return (is_active, theta). Floor = the lower cluster of the largest
    bimodal gap of log values (near-zero branch, or >=20x high-scale
    branch). No gap -> all active (or all-floor when flat and tiny)."""
    n = len(v)
    if n == 0:
        return [], None
    if max(v) <= 0.25:
        p95 = _percentile(v, 0.95)
        p10 = _percentile(v, 0.10)
        if p10 > 0 and p95 / p10 < 1.8:
            return [False] * n, None
    sv = sorted(v)
    lv = [LOG(x) if x > 0 else -18.0 for x in sv]
    gaps = sorted(((lv[j + 1] - lv[j], j) for j in range(n - 1)),
                  reverse=True)
    # only the 10 largest gaps can be a bimodal split; scanning all
    # of them with a median per gap is O(N^2) (T09: 1.1s). The cluster
    # medians come from the already-sorted array (O(1) each).
    for gap, j in gaps[:10]:
        if gap <= 0:
            continue
        med_lo = _median_sorted(sv, 0, j + 1)
        med_hi = _median_sorted(sv, j + 1, n)
        if med_lo <= 0:
            continue
        ratio = med_hi / med_lo
        # the upper cluster must be real, not one lone glitch: >=4 points
        # or two time-adjacent points (checked by the caller via indices)
        near_zero = (med_lo <= 0.25 and ratio >= 4.0
                     and gap >= LOG(2.5))
        high_scale = (ratio >= 20.0 and gap >= LOG(10.0))
        if not (near_zero or high_scale):
            continue
        theta = math.exp((lv[j] + lv[j + 1]) / 2.0)
        is_active = [x >= theta for x in v]
        # upper cluster validity: >=4 active points, or a time-adjacent pair
        act_idx = [i for i, a in enumerate(is_active) if a]
        if len(act_idx) >= 4:
            return is_active, theta
        ok = False
        for a, b in zip(act_idx, act_idx[1:]):
            if b == a + 1:
                ok = True
                break
        if ok:
            return is_active, theta
        # lone-glitch upper cluster: try the next gap
    # Fallback for a FUZZY floor (no clean bimodal gap, e.g. dev-7: floor
    # 0.06-0.17 overlapping active 0.25-0.75): v1-style absolute/relative
    # threshold, only when a substantial low population exists, so a slow
    # low-amplitude rise (T04: ~8% below theta) is not eaten.
    p90 = _percentile(v, 0.90)
    theta = min(0.25, 0.5 * p90)
    low = sum(1 for x in v if x < theta)
    # the low readings must be INTERLEAVED with actives (a persistent
    # floor population, e.g. dev-7's scattered floor), not a monotone
    # low start (a slow low-amplitude rise such as T04 has only one
    # low->high crossing and must keep its early readings).
    crossings = sum(1 for i in range(1, n)
                    if (v[i] < theta) != (v[i - 1] < theta))
    if (0 < low and low >= 0.15 * n and crossings >= 3
            and theta < max(v)):
        return [x >= theta for x in v], theta
    return [True] * n, None


def _rescue(t, is_active):
    """O(N) rescue of isolated low glitches inside active stretches.
    Returns sorted full_active indices (raw_active + rescued)."""
    n = len(t)
    act = [i for i, a in enumerate(is_active) if a]
    if len(act) < 2:
        return act
    gaps = [t[act[k + 1]] - t[act[k]] for k in range(len(act) - 1)]
    dt_med = _median(gaps) or 1.0
    prev_act = [None] * n
    nxt_act = [None] * n
    last = None
    for i in range(n):
        if is_active[i]:
            last = i
        prev_act[i] = last
    last = None
    for i in range(n - 1, -1, -1):
        if is_active[i]:
            last = i
        nxt_act[i] = last
    runlen = [0] * n
    r = 0
    for i in range(n):
        if is_active[i]:
            r = 0
        else:
            r += 1
            runlen[i] = r
    r = 0
    for i in range(n - 1, -1, -1):
        if is_active[i]:
            r = 0
        else:
            r += 1
            runlen[i] = runlen[i] + r - 1
    full = set(act)
    for i in range(n):
        if is_active[i] or runlen[i] != 1:
            continue
        p, q = prev_act[i], nxt_act[i]
        if p is not None and q is not None:
            if (t[i] - t[p] <= min(4.0, 3.0 * dt_med)
                    and t[q] - t[i] <= min(4.0, 3.0 * dt_med)):
                full.add(i)
        elif p is not None or q is not None:
            near = p if p is not None else q
            if abs(t[i] - t[near]) <= min(2.0, 2.0 * dt_med):
                cnt = sum(1 for j in act
                          if abs(t[j] - t[i]) <= 2.0 * min(2.0, 2.0 * dt_med))
                if cnt >= 3:
                    full.add(i)
    return sorted(full)


def _clean(t, y, full_idx):
    """Drop isolated 1-point glitches from full_active (levels only).
    A point is a glitch when it deviates far from its 5-point local
    median while both neighbours stay close to it."""
    m = len(full_idx)
    keep = []
    for k, i in enumerate(full_idx):
        lo = max(0, k - 2)
        hi = min(m, k + 3)
        win = [y[full_idx[j]] for j in range(lo, hi)]
        m5 = _median(win)
        sig = _mad_sigma(win, m5)
        if abs(y[i] - m5) > max(LOG(1.8), 5.0 * sig):
            bad_neigh = False
            seen = 0
            for j in (k - 1, k + 1):
                if 0 <= j < m:
                    seen += 1
                    if abs(y[full_idx[j]] - m5) > max(LOG(1.35), 3.0 * sig):
                        bad_neigh = True
            if seen and not bad_neigh:
                continue
        keep.append(i)
    return keep


# ---- time-based level + noise ---------------------------------------------
def _time_median(t, y, half_days=3.5):
    """Running median with a TIME window (+-half_days), not a count window.
    Evaluated on a subsampled grid (<=2000 points) and linearly
    interpolated; each window is capped at 200 points. Keeps dense
    series (N=30000) fast without changing the level."""
    m = len(t)
    out = [0.0] * m
    if m == 0:
        return out
    s = max(1, m // 2000)
    ev = list(range(0, m, s))
    if ev[-1] != m - 1:
        ev.append(m - 1)
    vals = {}
    j0 = 0
    j1 = 0
    for i in ev:
        while j0 < m and t[j0] < t[i] - half_days:
            j0 += 1
        while j1 < m and t[j1] <= t[i] + half_days:
            j1 += 1
        w = y[j0:j1]
        if len(w) > 200:
            step = len(w) / 200.0
            w = [w[int(k * step)] for k in range(200)]
        vals[i] = _median(w)
    for a, b in zip(ev, ev[1:]):
        va, vb = vals[a], vals[b]
        if b == a:
            out[a] = va
            continue
        for i in range(a, b + 1):
            f = (i - a) / (b - a)
            out[i] = va + f * (vb - va)
    out[0] = vals[ev[0]]
    return out


def _time_p80(t, y, half_days=3.5):
    """80th percentile of the raw log values in a +-half_days window
    (same grid + interpolation as _time_median). Unlike the median, it
    preserves short blocks: a 3-day spike or a 3-day regime block stays
    visible, so the spike hunt (bump / recovery / veto) can see them."""
    m = len(t)
    out = [0.0] * m
    if m == 0:
        return out
    s = max(1, m // 2000)
    ev = list(range(0, m, s))
    if ev[-1] != m - 1:
        ev.append(m - 1)
    vals = {}
    j0 = 0
    j1 = 0
    for i in ev:
        while j0 < m and t[j0] < t[i] - half_days:
            j0 += 1
        while j1 < m and t[j1] <= t[i] + half_days:
            j1 += 1
        w = y[j0:j1]
        if len(w) > 200:
            step = len(w) / 200.0
            w = [w[int(k * step)] for k in range(200)]
        vals[i] = _percentile(w, 0.80)
    for a, b in zip(ev, ev[1:]):
        va, vb = vals[a], vals[b]
        if b == a:
            out[a] = va
            continue
        for i in range(a, b + 1):
            f = (i - a) / (b - a)
            out[i] = va + f * (vb - va)
    out[0] = vals[ev[0]]
    return out


def _level_noise(y, smooth):
    res = [a - b for a, b in zip(y, smooth)]
    if len(res) < 4:
        return SIGMA_FLOOR
    med = _median(res)
    return max(SIGMA_FLOOR, 1.4826 * _median([abs(r - med) for r in res]))


def _win_median(t, y, t0, t1):
    """Median of y for readings with t in [t0, t1) (bisect: O(log n))."""
    a = bisect.bisect_left(t, t0)
    b = bisect.bisect_left(t, t1)
    return _median(y[a:b]) if b > a else None


def _win_count(t, t0, t1):
    return bisect.bisect_left(t, t1) - bisect.bisect_left(t, t0)


# ---- anchored L1 hinge onset for a rise (P4 refinement, pulled forward:
# T04/T08/T18/T20/TX2 all need it — forward-change lags any slow rise) ---
def _theil_sen(tt, yy):
    """Theil-Sen line (median pairwise slope, median intercept). tt/yy
    subsampled by the caller to <=40 points."""
    n = len(tt)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if tt[j] != tt[i]:
                slopes.append((yy[j] - yy[i]) / (tt[j] - tt[i]))
    if not slopes:
        return 0.0, _median(yy)
    b = _median(slopes)
    a = _median([yy[i] - b * tt[i] for i in range(n)])
    return b, a


def _hinge_onset(t, y, c1, sigma, t_split, dt_med=1.0):
    """Find the rise start o by a LOCAL anchored-hinge cost: for each
    candidate o, pre = [o-30d, o) must fit the anchored baseline c1 and
    post = [o, o+W] must fit a rising Theil-Sen line. The true onset
    minimises the local median absolute deviation. Among near-ties
    (within 1%) pick the earliest. W and the data-check windows scale
    with the sampling interval, so a sparse series (T21: a reading
    every ~3 days) still gets >=5 post points and >=2 check points."""
    m = len(t)
    w_post = max(15.0, 6.0 * dt_med)
    w_early = max(5.0, 3.0 * dt_med)
    w_late_lo = max(10.0, 4.0 * dt_med)
    lo = t[0] + 10.0
    cands = [i for i in range(m) if lo <= t[i] <= t_split]
    if len(cands) > 50:
        step = len(cands) / 50.0
        cands = [cands[int(k * step)] for k in range(50)]
    scored = []
    for ci in cands:
        o = t[ci]
        pre = [(t[i], y[i]) for i in range(m)
               if o - 30.0 <= t[i] < o]
        post = [(t[i], y[i]) for i in range(m)
                if o <= t[i] <= o + w_post]
        if len(pre) < 5 or len(post) < 5:
            continue
        if pre[-1][0] - pre[0][0] < 5.0:
            continue
        fp = post
        if len(fp) > 40:
            st = len(fp) / 40.0
            fp = [fp[int(k * st)] for k in range(40)]
        b, a = _theil_sen([p[0] for p in fp], [p[1] for p in fp])
        if b < 0.005:
            continue
        # DATA checks (not line extrapolation): the rise must already
        # be visible shortly after o, and clearly above the baseline
        # later. A flat pre-onset candidate (dev-1 o=21, T19 o=24.9)
        # fails both: its post window is still flat.
        early = [v for tt, v in post if o + 1.0 <= tt <= o + w_early]
        late = [v for tt, v in post
                if o + w_late_lo <= tt <= o + w_post]
        if len(early) < 2 or len(late) < 2:
            continue
        if (_median(early) - c1
                < max(LOG(1.04), 2.0 * sigma)):
            continue
        if (_median(late) - c1
                < max(LOG(1.20), 4.0 * sigma)):
            continue
        # MEDIAN cost (not mean): a transient inside the pre window
        # (T23) or a flat prefix inside the post window cannot pull
        # the cost, so the true onset wins by a clear margin.
        cost = (_median([abs(v - c1) for _, v in pre])
                + _median([abs(v - (a + b * tt)) for tt, v in post])) / 2.0
        scored.append((o, cost))
    if not scored:
        return None
    best_cost = min(c for _, c in scored)
    # among near-ties (within 1% of the best cost) pick the EARLIEST.
    # The tie is deliberately tight: with the baseline anchored early
    # the argmin is already near the true onset, and a loose tie let a
    # pre-rise drift (dev-1: 8.5->11 before day 42) win as "earlier".
    best = min(o for o, c in scored if c <= best_cost * 1.01)
    prev = [x for x in t if x < best]
    return (prev[-1] + best) / 2.0 if prev else best
# Search runs on a coarse grid (<=800 points); the onset is refined at
# full resolution afterwards. Keeps dense series fast.
def _grid(t, m):
    """Search grid: indices evenly spaced in TIME (<=800 points), not
    in index. An index-based grid starves sparse zones: T09's spike
    (11 readings in a 150-day sparse region) got 1 grid point and
    could never meet min_read. A time-even grid gives it ~16."""
    if m <= 800:
        return list(range(m))
    span = t[-1] - t[0]
    step = span / 800.0
    g = []
    target = t[0]
    j = 0
    while target <= t[-1] and len(g) < 800:
        while j < m and t[j] < target:
            j += 1
        if j < m and (not g or j != g[-1]):
            g.append(j)
        target += step
    if not g or g[-1] != m - 1:
        g.append(m - 1)
    return g


def _level_seen_elsewhere(ct, cy, t_start, t_end, level, tol):
    """True if `level` appears as a stable flat block (>=3 consecutive
    RAW readings within tol, spanning >=2 days) anywhere OUTSIDE the
    bump [t_start, t_end] (plus a 3.5d exclusion zone for the bump's
    own smeared edges): before it (a return to an earlier level) or
    after it (the level recurs, so the bump was a regime visit, not
    a spike). Runs on RAW values, not on the P80 series: under
    heavy-tail noise the P80 is biased high and fakes blocks
    everywhere (T11b), while raw readings must actually sit at the
    level."""
    lo = t_start - 3.5
    hi = t_end + 3.5
    run = 0
    start = 0.0
    for i in range(len(ct)):
        if lo <= ct[i] <= hi:
            run = 0
            continue
        if abs(cy[i] - level) <= tol:
            if run == 0:
                start = ct[i]
            run += 1
            if run >= 3 and ct[i] - start >= 2.0:
                return True
        else:
            run = 0
    return False


def _find_spike(t, y, hi, smooth, sigma, dt_med, t_orig):
    """Spike hunt on the P80 series (hi): the median erases 3-day
    spikes and 3-day regime blocks, the P80 preserves them. The BASE
    comes from the median smooth, not from hi: under heavy-tail
    noise the P80 itself is biased high (+0.15), which would lift
    the bump line above a real 1.65x spike (T11b). The regime veto
    runs on the RAW values y. t_orig is the ORIGINAL timestamp
    list: the restart-transient gap must be a real machine-off gap,
    not an artificial gap left by floor removal in the clean series
    (dev-7 regression)."""
    m = len(t)
    g = _grid(t, m)
    gt = [t[i] for i in g]
    gs = [hi[i] for i in g]
    sm = [smooth[i] for i in g]
    gm = len(g)
    bump = max(LOG(1.30), 2.5 * sigma)
    min_read = 2
    gi = 0
    while gi < gm:
        i = g[gi]
        if i < MIN_PRE_COUNT or t[i - 1] - t[0] < MIN_PRE_SPAN:
            gi += 1
            continue
        base = _win_median(gt, sm, gt[gi] - 30.0, gt[gi])
        if base is None or gs[gi] <= base + bump:
            gi += 1
            continue
        gj = gi
        while gj < gm and gs[gj] > base + bump:
            gj += 1
        if gj - gi < min_read or gt[gj - 1] - gt[gi] < BUMP_MIN_DAYS:
            # too short to be a bump: skip the whole run so the same
            # transient is not re-found one grid point later (T22)
            gi = gj
            continue
        # recovery: back near the BASELINE for a sustained stretch.
        # The line is tight (1.10x, not 1.20x): a step overshoot that
        # settles at 1.18x (T26) is not a recovery.
        rec_line = base + max(LOG(1.10), 2.0 * sigma)
        rec = None
        for r in range(gj, gm):
            if gs[r] <= rec_line:
                k = r
                while k < gm and gs[k] <= rec_line:
                    k += 1
                if (k - r >= min_read and gt[k - 1] - gt[r] >= BUMP_MIN_DAYS):
                    rec = r
                    break
        if rec is None:
            gi = gj
            continue
        # restart-transient guard (P5): a bump preceded by a gap, with
        # its peak early and decaying to 25% of peak height within 7
        # days, is a restart transient, not a spike. (The old test
        # compared the last above-line point to peak+ln0.7, which is
        # below the bump line by construction and could never fire.)
        peak_gi = max(range(gi, gj), key=lambda q: gs[q])
        peak = gs[peak_gi]
        # gap before the bump, measured on the ORIGINAL timestamps
        pos = bisect.bisect_left(t_orig, gt[gi])
        gap_before = (pos > 0 and pos < len(t_orig)
                      and t_orig[pos] - t_orig[pos - 1]
                      >= max(2.0, 3.0 * dt_med))
        peak_early = (gt[peak_gi] - gt[gi]
                      <= max(1.0, 0.25 * (gt[gj - 1] - gt[gi])))
        thr = base + 0.25 * (peak - base)
        decay_ok = False
        for r in range(peak_gi, gm):
            if gs[r] <= thr:
                decay_ok = (gt[r] - gt[peak_gi]) <= 7.0
                break
        if gap_before and peak_early and decay_ok:
            gi = gj
            continue
        # regime veto (P3): the bump level appears as a stable flat
        # block elsewhere (before or after) -> the machine visited an
        # earlier operating level, not a spike.
        bump_med = _median(gs[gi:gj])
        if _level_seen_elsewhere(t, y, gt[gi], gt[gj - 1],
                                 bump_med,
                                 max(LOG(1.25), 2.5 * sigma)):
            gi = gj
            continue
        if m - i < MIN_POST_COUNT or t[-1] - t[i] < MIN_POST_SPAN:
            gi = gj
            continue
        # refine onset at full resolution: walk back from the grid bump
        # start while the P80 level is still above the DEPARTURE line
        # (a lower line than the bump line, so a gradual-onset spike
        # walks back to its true start, T27a) — at most 7 days.
        o = i
        depart = base + max(LOG(1.08), 2.0 * sigma)
        while o > 0 and t[o - 1] >= t[i] - 7.0 and hi[o - 1] > depart:
            o -= 1
        return (t[o - 1] + t[o]) / 2.0 if o > 0 else t[o]
    return None


# ---- best split, time-based (scaffold; Stage 3 -> L1 model selection) ----
def _best_split(t, smooth, sigma):
    m = len(t)
    g = _grid(t, m)
    gt = [t[i] for i in g]
    gs = [smooth[i] for i in g]
    gm = len(g)
    # the comparison window is 30 days for a ~100-day series, but
    # it must grow with the series span: a slow rise (0.37%/day,
    # big-rise stress: 5 -> 4700 over 1850 days) gains only 11%
    # in 30 days — below CONTRAST_MIN — so no split is found at
    # all. span/12 keeps the window at 30d for a 100-day series
    # and 304d for a 3650-day series (contrast 1.12 there).
    win = max(30.0, (t[-1] - t[0]) / 12.0)
    best = None
    best_score = 0.0
    for gk in range(1, gm):
        k = g[gk]
        if k < MIN_PRE_COUNT or m - k < MIN_POST_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN or t[-1] - t[k] < MIN_POST_SPAN:
            continue
        m1 = _win_median(gt, gs, gt[gk] - win, gt[gk])
        m2 = _win_median(gt, gs, gt[gk], gt[gk] + win)
        if m1 is None or m2 is None:
            continue
        diff = m2 - m1
        if abs(diff) < CONTRAST_MIN:
            continue
        n1 = _win_count(gt, gt[gk] - win, gt[gk])
        n2 = _win_count(gt, gt[gk], gt[gk] + win)
        if n1 < 3 or n2 < 3:
            continue
        sig = abs(diff) / (sigma * math.sqrt(1.0 / n1 + 1.0 / n2))
        if sig < SIG_MIN:
            continue
        score = sig * abs(diff)
        if score > best_score:
            best_score = score
            best = (k, m1, m2)
    return best


def _transition_days(t, smooth, k, pre_level, post_level):
    """Active-time days for the level to travel 20% -> 80% of the split
    change. Gaps longer than 2 days do not count (a step across a gap is
    still a step). Direction-aware, so down-steps work. t80 is the
    FIRST crossing of the 80% line (scanning forward from the start of
    the change region) and t20 the LAST point at/below the 20% line
    before it — anchoring t20 to k measured flat pre-step time as
    transition (T15: 7d instead of 2d)."""
    diff = post_level - pre_level
    if abs(diff) < 1e-9:
        return 0.0
    d = 1.0 if diff > 0 else -1.0
    thr20 = pre_level + 0.2 * diff
    thr80 = pre_level + 0.8 * diff
    i80 = None
    for i in range(max(0, k - 10), len(t)):
        if d * smooth[i] >= d * thr80:
            i80 = i
            break
    if i80 is None:
        return float("inf")
    t20 = None
    for i in range(i80 - 1, -1, -1):
        if d * smooth[i] <= d * thr20:
            t20 = t[i]
            break
    if t20 is None:
        return 0.0
    # active time: sum inter-reading gaps capped at 2 days each
    total = 0.0
    prev = None
    for i in range(len(t)):
        if t[i] <= t20:
            prev = t[i]
            continue
        if t[i] >= t[i80]:
            total += min(2.0, t[i] - prev) if prev is not None else 0.0
            return total
        if prev is not None:
            total += min(2.0, t[i] - prev)
        prev = t[i]
    return float("inf")


def _kink_onset(t, smooth, k):
    """L1 kink onset on one FIXED time window around k (all candidates
    scored on the same data). Pre level anchored to the global pre median."""
    m = len(t)
    t0 = t[k] - 30.0
    t1 = t[k] + 30.0
    idx = [i for i in range(m) if t0 <= t[i] < t1]
    if len(idx) < MIN_PRE_COUNT + MIN_POST_COUNT:
        return k
    pre_all = [smooth[i] for i in idx if t[i] < t[k]]
    c1 = _median(pre_all) if pre_all else smooth[idx[0]]
    best_o = k
    best_cost = None
    for o in idx:
        if o < MIN_PRE_COUNT or m - o < MIN_POST_COUNT:
            continue
        pre = [smooth[i] for i in idx if i < o]
        post = [smooth[i] for i in idx if i >= o]
        if len(pre) < 3 or len(post) < 3:
            continue
        c2 = _median(post)
        cost = sum(abs(v - c1) for v in pre) + sum(abs(v - c2) for v in post)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_o = o
    return best_o


def _forward_change_onset(t, smooth, k, sigma):
    """First reading at/before k whose level keeps climbing: +30%
    within 7 days and +50% within 14 days (time-based, noise-aware
    floors). Returns None when no steep rise is found (a slow rise
    never triggers it) — the caller then falls back to the hinge.
    Unlike _rise_onset it does NOT fall back to the kink."""
    m = len(t)
    need7 = max(LOG(1.30), 3.0 * sigma)
    need14 = max(LOG(1.50), 4.0 * sigma)
    for o in range(max(MIN_PRE_COUNT, k - 80), k + 1):
        j = o
        while j < m and t[j] < t[o] + 7.0:
            j += 1
        l = o
        while l < m and t[l] < t[o] + 14.0:
            l += 1
        if j >= m or l >= m:
            continue
        if (smooth[j] - smooth[o] >= need7
                and smooth[l] - smooth[o] >= need14):
            return o
    return None


def _rise_onset(t, smooth, k, sigma):
    """First reading at/before k whose level keeps climbing: +30% within
    7 days and +50% within 14 days (time-based, noise-aware floors).
    Falls back to the kink scan."""
    m = len(t)
    need7 = max(LOG(1.30), 3.0 * sigma)
    need14 = max(LOG(1.50), 4.0 * sigma)
    for o in range(max(MIN_PRE_COUNT, k - 80), k + 1):
        j = o
        while j < m and t[j] < t[o] + 7.0:
            j += 1
        l = o
        while l < m and t[l] < t[o] + 14.0:
            l += 1
        if j >= m or l >= m:
            continue
        if (smooth[j] - smooth[o] >= need7
                and smooth[l] - smooth[o] >= need14):
            return o
    return _kink_onset(t, smooth, k)


# ---- P6: Rule C on unsmoothed data -----------------------------------------
def _rule_c(t, y, full_t, dt_med):
    """Thin tail-only departure -> insufficient_data. Runs on clean_active
    log values (no smoothing); timing on full_active timestamps."""
    m = len(t)
    if m < 10:
        return False
    # k is the ACTUAL trailing run of elevated points (not a loop over
    # 2..5: a 5-point tail must be judged as k=5, or the k=2 subset's
    # timing makes a 9-day departure look like 3 days — T30d bug).
    pre = y[:max(5, m - 5)]
    b = _median(pre)
    sig_pre = _mad_sigma(pre, b)
    line = b + max(LOG(1.30), 3.5 * sig_pre)
    k = 0
    while k < m and y[m - 1 - k] > line:
        k += 1
    if k < 2 or k > 5:
        return False
    pre = y[:m - k]
    tail = y[m - k:]
    if _median(tail) - b < max(LOG(1.35), 4.0 * sig_pre / k):
        return False
    t_first = t[m - k]
    prevs = [x for x in full_t if x < t_first]
    t_prev = prevs[-1] if prevs else t[0]
    t_last = full_t[-1]
    if t_last - (t_prev + t_first) / 2.0 >= 7.0:
        return False
    # (1) not a decaying transient at the tail
    if tail[-1] < tail[0] - LOG(1.15):
        gap_before = t_first - t_prev >= max(2.0, 3.0 * dt_med)
        if gap_before:
            return False
    # (2) not a return to an earlier high regime: scan the WHOLE
    # pre-pool for a FLAT block at tail level (transients decay, so
    # only flat blocks count as a regime)
    tail_med = _median(tail)
    blocked = False
    run_start = 0
    for i in range(1, len(pre) + 1):
        if i == len(pre) or abs(pre[i] - pre[run_start]) > max(LOG(1.20), 2.5 * sig_pre):
            run = pre[run_start:i]
            if len(run) >= 3 and _median(run) >= tail_med - LOG(1.18):
                blocked = True
                break
            run_start = i
    if blocked:
        return False
    return True


def _overshoot_is_spike(t, y, k, pre_level, post_level, sigma):
    """True if the level right after the split is a spike, not a
    step: a peak far above the post level that decays GRADUALLY
    (>=2 days, >=2 substantial decreases) to a plateau is a spike
    (T25a: 3.0 decays over 8 days to a 1.30 plateau); a flat
    overshoot that drops in one day is a step (T26). Only for
    UP-steps: for a DOWN-step the pre-step level is above the post
    level by definition, so the check would misfire on the step
    itself (big-downstep stress: 2.0 -> 0.5 read as a spike).
    Runs on raw values: the median smooth smears an abrupt drop
    into a gradual one."""
    if post_level <= pre_level:
        return False
    m = len(t)
    t_k = t[k]
    pk = None
    pk_val = None
    for i in range(k, m):
        if t[i] > t_k + 7.0:
            break
        if pk_val is None or y[i] > pk_val:
            pk_val = y[i]
            pk = i
    if pk is None:
        return False
    if pk_val - post_level < max(LOG(1.25), 3.0 * sigma):
        return False
    settle = post_level + max(LOG(1.10), 2.0 * sigma)
    j = None
    for i in range(pk + 1, m):
        if t[i] > t[pk] + 10.0:
            break
        if y[i] <= settle:
            j = i
            break
    if j is None:
        return False
    if t[j] - t[pk] < 2.0:
        return False
    # gradual: at least 2 SUBSTANTIAL decreases between peak and
    # settle (noise wobble on a flat overshoot does not count).
    step = max(LOG(1.05), 2.0 * sigma)
    dec = 0
    for i in range(pk + 1, j + 1):
        if y[i - 1] - y[i] >= step:
            dec += 1
    if dec < 2:
        return False
    if pk_val - y[j] < 0.35 * (pk_val - pre_level):
        return False
    return True


def _departure_walkback(t, s, o, pre_level, sigma, max_days=12.0):
    """Walk a kink index back to where the level first departs from
    the pre level (a ramp's start, T17; the last pre-gap reading,
    T16). Walks on the SMOOTH with a single-point test: the test
    is whether s[o-1] exceeds the line. A windowed test (median
    or max over 4-8 days) is worse: a median is fooled by an
    oscillation's low block (T14: the 8-day median at 52 is 1.15,
    just below the line) and a max walks through the pre-step
    region's high oscillation blocks (T14: to 39.5) and through
    a step's smear (dev-6: 46.94). The threshold is pre +
    max(ln1.12, 2.5*sigma) — a 12% departure: a slow baseline
    drift is only ~8% (dev-4's smooth creeps to 0.04, below the
    0.071 line), a real step/ramp is 50%+. A sharp step does not
    walk back at all. (Kept for the overshoot path; the step
    path uses _first_exceedance instead.)"""
    line = pre_level + max(LOG(1.12), 2.5 * sigma)
    t0 = t[o]
    while o > 0 and t0 - t[o - 1] <= max_days:
        if s[o - 1] <= line:
            break
        o -= 1
    return o


def _first_exceedance(t, s, k, pre_level, post_level):
    """Index of the first time the SMOOTH crosses pre + 40% of the
    change, scanning forward from k-10. A kink (L1 hinge) lands in
    the middle of a smeared transition and a walk-back from it
    cannot reliably recover the start through an oscillation
    (T14: kink 52, step 45; the smooth at 48-51 sits in a low
    oscillation block, so a walk-back from the kink stops at
    51.5). The 40% crossing is robust: a slow baseline drift is
    only ~17% of a real step's change (dev-4: drift 0.04 vs
    change 0.24, so the smooth first crosses the 40% line at
    72.4), while a real step crosses it at its start (T14: at
    46). The caller walks back from this index with
    _departure_walkback to reach a ramp's exact start (T17:
    40% crossing at 45, walk-back to 40.5). Returns the index,
    or None if the smooth never crosses (then the caller falls
    back to the kink)."""
    tot = post_level - pre_level
    if abs(tot) < 1e-9:
        return None
    line = pre_level + 0.4 * tot
    for i in range(max(0, k - 10), len(t)):
        if (tot > 0 and s[i] > line) or (tot < 0 and s[i] < line):
            return i
    return None


# ---- main classification ---------------------------------------------------
def classify(t, v):
    """Return (label, onset_time_or_None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    if max(v) <= 0.0:
        return "insufficient_data", None
    # ---- P1: floor split + rescue + clean --------------------------------
    is_active, _theta = _floor_split(v)
    full_idx = _rescue(t, is_active)
    if len(full_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    full_t = [t[i] for i in full_idx]
    if full_t[-1] - full_t[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None
    y = [LOG(x) if x > 0 else -18.0 for x in v]
    clean_idx = _clean(t, y, full_idx)
    if len(clean_idx) < MIN_ACTIVE:
        clean_idx = full_idx
    ct = [t[i] for i in clean_idx]
    cy = [y[i] for i in clean_idx]
    gaps = [ct[k + 1] - ct[k] for k in range(len(ct) - 1)]
    dt_med = _median(gaps) if gaps else 1.0
    smooth = _time_median(ct, cy)
    hi = _time_p80(ct, cy)
    sigma = _level_noise(cy, smooth)

    # ---- spike hunt (P80 series) ------------------------------------------
    spike = _find_spike(ct, cy, hi, smooth, sigma, dt_med, t)
    if spike is not None:
        return "spike_recovery", round(float(spike), 4)

    # ---- best split: step vs sustained rise (scaffold) ---------------------
    split = _best_split(ct, smooth, sigma)
    if split is not None:
        k, pre_level, post_level = split
        post = smooth[k:]
        m_post = len(post)
        post_last = post[-1]
        if m_post >= 4:
            span_post = ct[-1] - ct[k]
            last = [smooth[i] for i in range(k, len(ct))
                    if ct[i] >= ct[-1] - 0.25 * span_post]
            post_last = _median(last) if last else post[-1]
        # rise vs step: a GRADUAL change (20%->80% of the FULL change,
        # early baseline to end level, over >14 active days: a finite
        # 18-day ramp is a step, T17; a moderate rise is 16d, T18) or
        # a post segment that is STILL climbing in its last 35% (a
        # sparse rise whose transition looks short, T21) is a
        # sustained rise. The old post_first/post_last test was fooled
        # whenever the split landed early (T15/T16). The transition
        # must use the FULL change, not the split's partial levels:
        # for a rise the split often lands at the rise start, so its
        # post level is only the rise midpoint (T20/T21).
        early = [smooth[i] for i in range(len(ct))
                 if ct[i] < ct[0] + 15.0]
        c1 = _median(early) if len(early) >= 5 else pre_level
        trans = _transition_days(ct, smooth, k, c1, post_last)
        # slow variability (P2, VIF): the level's own wander scale.
        # 1.4826*MAD of the 10-day block medians of the smooth
        # before the split. A 10-day block averages out a FAST
        # oscillation (T14's 4-day 2.0/3.5 blocks: block medians
        # ~2.7, sig_slow ~0.12) but NOT a slow AR(1) wander (T10:
        # block medians wander 0.10-0.16). The raw MAD of the
        # smooth is useless here — T14's oscillation inflates it
        # to 0.33 and a real step (0.71) gets rejected. A real
        # step/rise is 3x+ its pre-change wander (dev-4 0.20 vs
        # 0.06, T14 0.71 vs 0.36, T04 0.92 vs 0.02); a T10
        # "step" (0.13-0.25) is only 1-2x its wander. Falls back
        # to the residual sigma when fewer than 2 blocks exist.
        blocks = []
        if k > 0:
            t_start = ct[0]
            b = 0
            while b < 7:
                lo = t_start + 16.0 * b
                hi = lo + 16.0
                if lo >= ct[k]:
                    break
                vals = [smooth[i] for i in range(k)
                        if lo <= ct[i] < hi]
                if len(vals) >= 5:
                    blocks.append(_median(vals))
                b += 1
        if len(blocks) >= 2:
            # RANGE/3, not MAD: the MAD ignores a single outlying
            # block, and the wander's evidence is often one
            # excursion block (T10-6: one block at -0.22).
            sig_slow = max(sigma,
                           (max(blocks) - min(blocks)) / 3.0)
        else:
            sig_slow = sigma
        late_rise = False
        if m_post >= 6:
            span_post = ct[-1] - ct[k]
            late_lo = ct[-1] - 0.35 * span_post
            late = [smooth[i] for i in range(k, len(ct))
                    if ct[i] >= late_lo]
            n_late = len(late)
            if n_late >= 6:
                h = n_late // 2
                a = _median(late[:h])
                b = _median(late[h:])
                sig_d = sigma * math.sqrt(1.0 / h + 1.0 / (n_late - h))
                # monotone climb only: an oscillating late window
                # (T14's 2.8/4.9 blocks) can fake a two-half climb,
                # so a big drawdown inside the window vetoes it.
                draw = 0.0
                run_max = late[0]
                for v in late:
                    if v > run_max:
                        run_max = v
                    draw = max(draw, run_max - v)
                late_rise = ((b - a) >= max(LOG(1.10), 3.0 * sig_d)
                             and draw < max(LOG(1.15), 3.0 * sigma))
        # late climb (weak): the post segment's last 35% still
        # climbing at all — used only together with a forward-change
        # trigger, for a sparse rise (T21) whose transition looks
        # short and whose late window is too small for late_rise.
        late_climb = False
        if m_post >= 3:
            span_post = ct[-1] - ct[k]
            late_lo = ct[-1] - 0.35 * span_post
            late = [smooth[i] for i in range(k, len(ct))
                    if ct[i] >= late_lo]
            if len(late) >= 3:
                h = len(late) // 2
                a = _median(late[:h])
                b = _median(late[h:])
                sig_d = sigma * math.sqrt(1.0 / h
                                          + 1.0 / (len(late) - h))
                # monotone climb only (same drawdown veto as
                # late_rise): an oscillating late window (T14) can
                # fake a two-half climb.
                draw = 0.0
                run_max = late[0]
                for v in late:
                    if v > run_max:
                        run_max = v
                    draw = max(draw, run_max - v)
                late_climb = ((b - a) >= max(LOG(1.05), 2.0 * sig_d)
                              and draw < max(LOG(1.15), 3.0 * sigma))
        o_fc = _forward_change_onset(ct, smooth, k, sigma)
        # A long transition is a rise ONLY if the level climbs fast
        # enough: an AR(1) wander (T10) also takes 20+ days to go
        # from 20% to 80%, but its average slope is ~0.01/day, while
        # a real rise climbs >=0.02/day (T04 0.037, T20 0.031,
        # dev-1 0.068). trans=inf (never reaches 80%) is not a rise.
        slope = ((post_last - c1) / trans
                 if trans != float("inf") else 0.0)
        # a rise must also be BIG against the pre-change wander
        # (T10-2: a 0.07 net drift is not a rise, however gradual).
        big_enough = ((post_last - c1)
                      >= max(CONTRAST_MIN, 3.0 * sig_slow))
        is_rise = (big_enough and ((trans > 14.0 and slope >= 0.02)
                                    or late_rise
                                    or (o_fc is not None
                                        and late_climb)))
        if is_rise:
            # Hinge first (it finds the true start of a slow or
            # sparse rise, T04/T21), forward-change second — EXCEPT
            # when the hinge onset is followed by a plateau: then the
            # hinge found a pre-rise drift, not the rise, and the
            # steep rise starts later (dev-1: hinge 29, level at
            # +10d only +29% above baseline, forward-change 41).
            o_h = _hinge_onset(ct, cy, c1, sigma, ct[k], dt_med)
            if (o_h is not None and o_fc is not None
                    and ct[o_fc] > o_h):
                # level ~10 days after the hinge onset, as a raw
                # timestamp (not an index: the hinge returns a time)
                lvl = [cy[i] for i in range(len(ct))
                       if o_h + 8.0 <= ct[i] <= o_h + 12.0]
                if (len(lvl) >= 2
                        and _median(lvl) - c1
                        < max(LOG(1.35), 4.0 * sigma)):
                    o_h = None
            if o_h is not None:
                return "sustained_rise", round(float(o_h), 4)
            if o_fc is not None:
                onset = (ct[o_fc - 1] + ct[o_fc]) / 2.0 if o_fc > 0 \
                    else ct[o_fc]
                return "sustained_rise", round(float(onset), 4)
            o = _rise_onset(ct, smooth, k, sigma)
            onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
            return "sustained_rise", round(float(onset), 4)
        # The walk-back anchors on the split's pre level (median of
        # the smooth over the split's 30-day pre window): it is the
        # pre-change level, and the walk-back itself runs on the
        # smooth with a 15% threshold, so a slow baseline drift
        # (dev-4) cannot pull it back.
        pre_anchor = pre_level
        # overshoot decay: a gradual decay from a much higher peak is
        # a spike, not a step (T25a); a flat overshoot dropping in one
        # day is a step (T26). The onset is the 40% crossing walked
        # back to the departure (see the step path).
        if _overshoot_is_spike(ct, cy, k, pre_level, post_level, sigma):
            o = _first_exceedance(ct, smooth, k, pre_level,
                                  post_level)
            if o is None:
                o = _kink_onset(ct, cy, k)
            o = _departure_walkback(ct, smooth, o, pre_anchor, sigma)
            onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
            return "spike_recovery", round(float(onset), 4)
        # global consistency (P3): the split's change must account
        # for the GLOBAL change (end level minus the split's pre
        # level), not just a local excursion. An AR(1) wander (T10)
        # has a split diff of ~0.25 but a global change of only
        # ~0.13-0.23 — the "step" is a local wander, not a level
        # change. A real step has split diff ~= global change
        # (dev-4 0.24/0.24, T03 0.92/0.92, T14 0.52/0.52). The
        # global change uses the SPLIT's pre level, not c1 (the
        # first-15-days baseline): a startup transient (dev-4,
        # t=4-6) inflates c1 and shrinks the c1-based change to
        # 0.12, which would reject a real step.
        global_ok = (abs(post_last - pre_level)
                     >= max(CONTRAST_MIN,
                            0.5 * abs(post_level - pre_level),
                            3.0 * sig_slow))
        # persistence (P3): a step whose post level does not survive
        # to the end of the series is a regime visit, not a step
        # (T30b/T13).
        persist_ok = (abs(post_last - post_level)
                      <= max(LOG(1.20), 2.5 * sigma))
        if global_ok and persist_ok:
            o = _first_exceedance(ct, smooth, k, pre_level,
                                  post_level)
            if o is None:
                o = _kink_onset(ct, cy, k)
            o = _departure_walkback(ct, smooth, o, pre_anchor, sigma)
            onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
            return "step_stable", round(float(onset), 4)

    # ---- P6: Rule C ---------------------------------------------------------
    if _rule_c(ct, cy, full_t, dt_med):
        return "insufficient_data", None

    return "no_change", None


def solve_case(data):
    try:
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
    except Exception:
        return "insufficient_data", None
    if len(t) != len(v) or len(t) == 0:
        return "insufficient_data", None
    try:
        label, onset = classify(t, v)
    except Exception:
        return "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = round(t[0], 4)
        onset = min(max(onset, t[0]), t[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = None
        if data is None:
            label, onset = "insufficient_data", None
        else:
            label, onset = solve_case(data)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
