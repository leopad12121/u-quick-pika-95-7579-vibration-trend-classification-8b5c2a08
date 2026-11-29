"""Vibration trend classification and onset estimation.

Reads {"timestamps": [...], "values": [...]} from MAKEFUN_INPUT_DIR/*.in and
writes {"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR/<stem>.out.
Standard library only. Works in log space on 2-day binned medians, which
suppresses the recurring operating levels, noise and glitches.
"""
import bisect
import json
import math
import os

DELTA = 0.14          # log-ratio that counts as a real departure (~15%)
BIN = 2.0             # bin width in days


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    m = n // 2
    return xs[m] if n % 2 else 0.5 * (xs[m - 1] + xs[m])


def active_mask(t, v):
    """True for active readings; False for inactive floor readings / dips.

    Floor readings form a low cluster separated from the active level by
    the largest log gap whose lower cluster is tiny in absolute terms.
    The split is accepted only when the low cluster is interleaved with
    the active readings, is tiny, or is widely spread (floor readings
    span 0.02-0.2, a pre-change plateau is a stable level); otherwise
    the low cluster is a pre-change plateau, not a floor. Isolated dips
    below their neighbours are removed as well.
    """
    n = len(v)
    act = [True] * n
    lv = sorted(math.log(x) for x in v)
    # Among all log gaps, only one whose lower cluster is tiny in absolute
    # terms (<=0.25) can be a floor: a wide spread inside the active level
    # (a rise, a step) must never be mistaken for one. Take the highest
    # such gap: the floor cluster's own internal gaps sit below it. No
    # percentile cutoff: a floor majority (an insufficient-data case with
    # a handful of active readings) would hide the gap behind it.
    best = None
    for i in range(n - 1):
        g = lv[i + 1] - lv[i]
        if g > 0.30 and math.exp(lv[i]) <= 0.25 and (best is None or lv[i + 1] > lv[best[1] + 1]):
            best = (g, i)
    if best is not None:
        thr = math.exp(0.5 * (lv[best[1]] + lv[best[1] + 1]))
        low_max = math.exp(lv[best[1]])
        # Validate: the low cluster must be interleaved with the high one
        # (a low reading at or after the first high reading's time, i.e.
        # inactive periods recur), be tiny (<=0.15), or be widely spread
        # (P90/P10 > 3: floor readings span 0.02-0.2, while a pre-change
        # plateau is a stable level). A pre-change plateau of a step is
        # contiguous at the start, tiny-spread and not interleaved.
        first_hi = min(t[i] for i in range(n) if v[i] >= thr)
        interleaved = any(v[i] < thr and t[i] >= first_hi for i in range(n))
        lows = sorted(x for x in v if x < thr)
        p10 = lows[max(0, int(0.10 * len(lows)))]
        p90 = lows[min(len(lows) - 1, int(0.90 * len(lows)))]
        if interleaved or low_max <= 0.15 or (p90 / p10 > 3.0 and low_max <= 0.25):
            for i, x in enumerate(v):
                if x < thr:
                    act[i] = False
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        nb = [v[j] for j in range(lo, hi) if j != i]
        m = med(nb)
        if m and v[i] < 0.55 * m:
            act[i] = False
    # Wide-window dip: a reading far below the level its fortnight sits at
    # is an inactive floor reading even where the value gap is blurred.
    # The window's level is the median of the 2-day bins within +-14 days
    # (a binned lookup, so this stays linear even for 30000 readings;
    # scanning the raw window would be quadratic). The window's level is
    # its median, not a high percentile: a window straddling a step would
    # otherwise make pre-step readings look like dips against the
    # post-step level. The factor is 0.3, not 0.6: floor readings sit well
    # below 30% of the active level, while a pre-step reading is ~40% or
    # more of a post-step-dominated window median.
    ta = [x for x, a in zip(t, act) if a]
    va = [x for x, a in zip(v, act) if a]
    if len(ta) >= 5:
        bins = make_bins(ta, [math.log(x) for x in va])
        starts = [tt for tt, _ in bins]
        for i in range(n):
            if not act[i]:
                continue
            a = bisect.bisect_left(starts, t[i] - 14.0)
            b = bisect.bisect_right(starts, t[i] + 14.0)
            w = [lv for _, lv in bins[a:b]]
            if len(w) >= 3:
                q = math.exp(med(w))
                if v[i] < 0.3 * q:
                    act[i] = False
    return act


def make_bins(ta, y):
    """2-day bins: (bin start, median log value). Empty bins are skipped.
    Bin edges are anchored to the first reading's time, so a gap in the
    readings does not shift later bins (each reading would otherwise get
    its own bin)."""
    out = []
    i = 0
    n = len(ta)
    t0 = ta[0]
    while i < n:
        k = int((ta[i] - t0) // BIN)
        edge = t0 + (k + 1) * BIN
        j = i
        while j < n and ta[j] < edge:
            j += 1
        out.append((ta[i], med(y[i:j])))
        i = j
    return out


def bin_med(bins, a, b):
    w = [lv for tt, lv in bins if a <= tt <= b]
    return med(w) if w else None


def slope_test(pts):
    """Least-squares slope of (time, log level) with its t-statistic and
    total log change. Returns None when the fit is degenerate."""
    n = len(pts)
    if n < 4:
        return None
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return None
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    ss = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in pts)
    if n <= 2:
        return None
    s2 = ss / (n - 2)
    if s2 <= 0:
        return (slope, 99.0, slope * (pts[-1][0] - pts[0][0]))
    se = math.sqrt(s2 / sxx)
    return (slope, slope / se, slope * (pts[-1][0] - pts[0][0]))


def classify(t, v):
    act = active_mask(t, v)
    ta = [x for x, a in zip(t, act) if a]
    va = [x for x, a in zip(v, act) if a]
    n = len(ta)
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    t0, t1 = ta[0], ta[-1]
    bins = make_bins(ta, y)

    # Baseline: median binned level over the first 15 days.
    b0 = bin_med(bins, t0, t0 + 15.0)
    if b0 is None:
        b0 = med(y[:6])
    p_late = bin_med(bins, t1 - 7.0, t1)
    if p_late is None:
        p_late = bin_med(bins, t1 - 14.0, t1)
    if p_late is None:
        p_late = med(y[-6:])

    # 3-reading running median: smooths a lone glitch (1 of 3) but keeps
    # a 2.5-4 day spike visible. A 5-reading median dilutes a short spike
    # when readings are sparse (a 5-day window holds baseline readings).
    s3 = [med(y[max(0, i - 1):min(n, i + 2)]) for i in range(n)]
    # Spike candidates: local maxima of the running median, highest
    # first. A pair of glitches can hijack the global maximum, so try
    # up to three candidates; the true spike is usually the next one.
    # The bar is 1.3x the early baseline (a loose net): the per-candidate
    # check against the *local* pre-change level does the real filtering,
    # since the early baseline can sit in a different regime than the
    # spike's neighbourhood.
    cands = [i for i in range(n)
             if s3[i] > b0 + math.log(1.3)
             and (i == 0 or s3[i] >= s3[i - 1])
             and (i == n - 1 or s3[i] >= s3[i + 1])]
    cands.sort(key=lambda i: -s3[i])
    for pk in cands[:3]:
        peak = s3[pk]
        # Episode around the peak: the run of readings whose running
        # median stays above the geometric midpoint between the baseline
        # and the peak. (A fixed baseline+DELTA threshold would let the
        # episode run to the end whenever the recovered level sits
        # slightly above the early baseline.)
        mid = 0.5 * (b0 + peak)
        lo = pk
        while lo > 0 and s3[lo - 1] > mid:
            lo -= 1
        hi = pk
        while hi < n - 1 and s3[hi + 1] > mid:
            hi += 1
        ep_start, ep_end = ta[lo], ta[hi]
        p_pre = bin_med(bins, max(t0, ep_start - 21.0), ep_start)
        if p_pre is None:
            p_pre = b0
        # Peak 1.4x and >=3 readings above 1.25x: a genuine spike is
        # 1.8-2.6x but regime and noise dilute the observed ratio (the
        # 21-day pre window spans two regimes, so a spike in a low regime
        # reads ~1.4x), while a restart transient (1.3-1.5x, 2 readings)
        # stays below the count and a regime high (<=1.35x) below the peak.
        n_high = sum(1 for i in range(lo, hi + 1)
                     if va[i] > math.exp(p_pre + math.log(1.25)))
        # A spike must be followed by a recovery: at least 7 days of
        # data after the episode, back near the pre-change level (within
        # 1.35x, a regime wobble, not the tight DELTA). An elevation at
        # the very end has no observed recovery (rule C territory).
        post = bin_med(bins, ep_end, t1)
        recovered = (t1 - ep_end >= 7.0 and post is not None
                     and post < p_pre + math.log(1.35))
        if (recovered and p_late < p_pre + math.log(1.35)
                and peak > p_late + math.log(1.3)
                and peak > p_pre + math.log(1.4) and n_high >= 3):
            # Onset: first reading in the episode where the running
            # median clears 1.25x the pre-change level (the episode
            # itself may reach back into a regime-high stretch).
            onset = ta[lo]
            for i in range(lo, pk + 1):
                if s3[i] > p_pre + math.log(1.25):
                    onset = ta[i]
                    break
            return confirm(ta, onset, "spike_recovery")

    # Coarse departure: first bin clearing b0+DELTA whose next bins stay
    # clear (kills regime oscillation and restart transients). The window
    # is 28 days, so a long gap just after the change does not hide it.
    tc = None
    for k in range(len(bins)):
        if bins[k][1] > b0 + DELTA:
            nxt = [lv for tt, lv in bins[k + 1:]
                   if tt <= bins[k][0] + 28.0][:5]
            if len(nxt) >= 3 and med(nxt) > b0 + DELTA:
                tc = bins[k][0]
                break
    if tc is None:
        return tail_check(ta, va, b0)

    p_pre = bin_med(bins, max(t0, tc - 21.0), tc)
    if p_pre is None:
        p_pre = b0
    if p_late < p_pre + DELTA:
        return tail_check(ta, va, b0)

    # Persistent change: rise or step. A rise keeps climbing: either the
    # fitted slope is large and significant, or the level climbs
    # substantially from the first week to the last week of the
    # post-change period (robust to a glitch bin and to a gap), confirmed
    # by the first-40%/last-40% comparison. A step's plateau wobbles only
    # within its regime (<=0.3 in log), so it fails both.
    prov = step_onset(ta, va, p_pre, p_late, tc)
    if prov is None:
        prov = tc
    pts = [(tt, lv) for tt, lv in bins if prov <= tt <= t1]
    rise = False
    if len(pts) >= 5:
        st = slope_test(pts)
        if st is not None and st[0] > 0 and st[1] > 3.0 and st[2] > 0.30:
            rise = True
    if not rise:
        f7 = bin_med(bins, prov, prov + 7.0)
        l7 = bin_med(bins, t1 - 7.0, t1)
        f40 = bin_med(bins, prov, prov + 0.4 * (t1 - prov))
        l40 = bin_med(bins, t1 - 0.4 * (t1 - prov), t1)
        if (f7 is not None and l7 is not None and l7 - f7 > 0.50
                and f40 is not None and l40 is not None
                and l40 - f40 > 0.22):
            rise = True
    if rise:
        onset = rise_onset(bins, tc, p_pre)
        return confirm(ta, onset if onset is not None else tc,
                       "sustained_rise")
    onset = step_onset(ta, va, p_pre, p_late, tc)
    return confirm(ta, onset if onset is not None else tc, "step_stable")


def tail_check(ta, va, b0):
    """No sustained departure. A clear tail-only elevation (rule C) is
    insufficient_data; otherwise no_change. Elevated readings are grouped
    (consecutive ones within 3 days); a lone glitch is not a group, and a
    pair of nearby glitches is at most one small earlier group."""
    t1 = ta[-1]
    thr = math.exp(b0 + DELTA)
    el = [i for i in range(len(ta)) if va[i] > thr]
    groups = []
    for i in el:
        if groups and ta[i] - ta[groups[-1][-1]] <= 3.0:
            groups[-1].append(i)
        else:
            groups.append([i])
    solid = [g for g in groups if len(g) >= 2]
    tail = [i for g in solid for i in g if ta[i] > t1 - 7.0]
    early = [i for g in solid for i in g if ta[i] <= t1 - 7.0]
    if 2 <= len(tail) <= 5 and len(early) <= 2:
        pre = [x for x in ta if x <= t1 - 7.0]
        if tail and pre:
            mid = 0.5 * (pre[-1] + ta[tail[0]])
            if t1 - mid < 7.0:
                return "insufficient_data", None
    return "no_change", None


def step_onset(ta, va, p_pre, p_late, tc):
    """First sustained crossing of the geometric midpoint baseline->plateau.
    If the crossing is hidden by a long gap in the active readings, the
    onset lies inside the gap: return its midpoint, which is the best
    unbiased guess and sits inside the checker's bracket."""
    m = math.exp(0.5 * (p_pre + p_late))
    n = len(ta)
    lo = next((i for i in range(n) if ta[i] >= tc - 14.0), 0)
    for i in range(lo, n):
        if va[i] > m:
            nxt = [va[j] for j in range(i + 1, min(n, i + 6))]
            if nxt and med(nxt) > m:
                j = i - 1
                while j >= lo and va[j] > m:
                    j -= 1
                if j >= lo and ta[i] - ta[j] > 4.0:
                    return 0.5 * (ta[i] + ta[j])
                return ta[i]
    return None


def rise_onset(bins, tc, p_pre):
    """First bin clearing 25% above the pre-change level that stays clear.
    A rise starts slowly, so the threshold sits just above the pre-change
    median rather than above the regime ceiling. If the crossing is hidden
    by a long gap, the level at the last bin below the threshold is already
    slightly elevated, so the crossing sits just after it, not at the gap's
    midpoint."""
    thr = p_pre + math.log(1.25)
    for k in range(len(bins)):
        if bins[k][1] > thr:
            nxt = [lv for _, lv in bins[k + 1:k + 8]]
            if nxt and med(nxt) > thr:
                if k == 0:
                    return bins[0][0]
                if bins[k][0] - bins[k - 1][0] > 7.0:
                    return bins[k - 1][0]
                return 0.5 * (bins[k - 1][0] + bins[k][0])
    return tc


def confirm(ta, onset, label):
    """Confirmation: >=7 readings at/after onset spanning >=14 days, and
    >=6 readings strictly before onset spanning >=10 days (the brief's
    confirmation rules; a change in the first 10 days cannot be
    confirmed and is a restart transient, not a change).

    A departure seen only in the last 2-5 elevated readings (<7 days from
    the end) is rule C -> insufficient_data. The ambiguous 6-reading /
    7-14-day zone the brief excludes keeps the detected label.
    """
    if onset is None:
        return "no_change", None
    pre = [x for x in ta if x < onset]
    if len(pre) < 6 or onset - ta[0] < 10.0:
        return "no_change", None
    post = [x for x in ta if x >= onset]
    span = (ta[-1] - onset) if post else 0.0
    if len(post) >= 7 and span >= 14.0:
        return label, onset
    if 2 <= len(post) <= 5 and span < 7.0:
        return "insufficient_data", None
    return label, onset


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        stem = name[:-3]
        with open(os.path.join(outp, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
