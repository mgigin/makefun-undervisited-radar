#!/usr/bin/env python3
"""Undervisited Radar: rank sub-25k-visit Roblox games by breakout chance.

Ensemble of a mechanistic projection model (pA) and a logistic model over
hand-built trajectory features (pB), with a week-type (drift) gate and an
expected-points-optimal list length.
"""
import json
import math
import os
import sys
from pathlib import Path


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def daily(game):
    dv = game.get("daily_visits") or []
    return [float(x) for x in dv]


def drift(games):
    ratios = []
    for g in games:
        if float(g.get("visits") or 0) < 25000:
            continue
        dv = daily(g)[-14:]
        if len(dv) < 14:
            continue
        first = sum(dv[:7])
        if first > 0:
            ratios.append(sum(dv[7:]) / first)
    if not ratios:
        return 1.0
    return median(ratios)


def week_type(d):
    if d < 0.89:
        return "none", -1.0
    if d < 0.985:
        return "quiet", -0.35
    if d < 1.11:
        return "normal", 0.0
    return "viral", 0.6


def weighted_fit(xs, ys, ws):
    sw = sum(ws)
    if sw <= 0:
        return (ys[0] if ys else 0.0), 0.0
    mx = sum(w * x for w, x in zip(ws, xs)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    if den <= 0:
        return my, 0.0
    slope = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)) / den
    return my - slope * mx, slope


def prob_a(game, d_drift, shift):
    v = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 0)
    dv = daily(game)
    m = int(min(age, 14, len(dv)))
    m = max(m, 1)
    d = dv[-m:] if dv else [0.0]
    m = len(d)

    if m == 1:
        l_fit = max(d[0], 0.1)
        g = 0.0
        res = 0.0
    else:
        xs = list(range(m))
        ys = [math.log(x + 3.0) for x in d]
        ws = [1.0] * m
        a, g = weighted_fit(xs, ys, ws)
        for _ in range(10):
            resid = [y - (a + g * x) for x, y in zip(xs, ys)]
            med_r = median(resid)
            s = 1.4826 * median([abs(r - med_r) for r in resid]) + 0.05
            ws = [1.0 if r == 0 else min(1.0, 1.345 * s / abs(r)) for r in resid]
            a, g = weighted_fit(xs, ys, ws)
        resid = [y - (a + g * x) for x, y in zip(xs, ys)]
        res = math.sqrt(sum(r * r for r in resid) / m)
        l_fit = max(math.exp(a + g * (m - 1)) - 3.0, 0.1)

    l_r = median(d[-3:])
    last = d[-1]

    jump = 1.0
    b_pre = l_r
    if m > 3:
        best = None
        for t in range(3, m):
            base = median(d[max(0, t - 4):t])
            ratio = d[t] / max(base, 20.0)
            if best is None or ratio > best:
                best = ratio
                b_pre = base
        jump = best

    zf = clip(math.log(((favorites + 2.0) / (v + 40.0)) / 0.05), -1.6, 1.6)
    zs = clip(math.log(max(session, 0.5) / 13.0), -1.6, 1.6)
    q = clip(0.719903 * zf + 0.468302 * zs, -1.0, 1.0)

    young = math.exp(-max(age - 1.0, 0.0) / 4.0)
    l_eff = math.exp(0.674968 * math.log(l_fit) + 0.325032 * math.log(max(l_r, 0.1)))
    cred = 1.0 / (1.0 + math.exp((age - 58.0) / 7.0))
    g_shr = g * m / (m + 2.013254) * cred
    launch_p = young / (1.0 + math.exp(-(math.log(l_eff) - math.log(1100.0)) / 0.35))

    g0 = (0.890967 * clip(g_shr, -0.25, 0.180806)
          + 0.040871 * q
          + 0.064729 * (d_drift - 1.0)
          - 0.013478 * young
          + 0.020839 * q * young
          - 0.052595 * launch_p * math.exp(-max(q, 0.0))
          - 0.052132 * max(res - 0.25, 0.0))
    tau = math.exp(clip(
        2.715229 + 0.413646 * q + 0.341871 * (d_drift - 1.0)
        + 0.138299 * math.log(clip(age, 2.0, 120.0) / 20.0),
        math.log(3.0), math.log(40.0)))
    proj = v + sum(
        l_eff * math.exp(clip(g0 * tau * (1.0 - math.exp(-t / tau)), -8.0, 8.0))
        for t in range(1, 31))

    sigma = math.exp(-0.684907 + 0.369352 * young)

    def p_of(x):
        return phi((math.log(max(x, 1.0)) + 0.433982 * shift
                    - math.log(100000.0)) / sigma)

    logit_w = (-1.014218 + 2.178197 * (math.log(l_eff) - math.log(1200.0))
               - 0.9 * math.log(clip(age, 1.0, 12.0) / 2.0) - 0.711935 * q)
    w_launch = sigmoid(logit_w) * math.exp(-max(age - 7.0, 0.0) / 4.0)
    tau_d = clip(6.0 * math.exp(0.35 * q), 2.5, 14.0)
    geom = (math.exp(-1.0 / tau_d) * (1.0 - math.exp(-30.0 / tau_d))
            / (1.0 - math.exp(-1.0 / tau_d)))
    gain_decay = l_eff * (0.12 * 30.0 + 0.88 * geom)
    p = (1.0 - w_launch) * p_of(proj) + w_launch * p_of(v + gain_decay)

    spike = jump > 3.5
    if spike:
        p = p_of(v + 30.0 * b_pre * math.exp(-0.15)
                 + max(last - b_pre, 0.0) * 2.2)

    if spike:
        p_late = 0.0
    else:
        logit_late = (-4.555841 + 0.891800 * q
                      + 0.35 * clip(math.log(l_eff / 80.0), -1.0, 2.5)
                      + 0.30 * clip(math.log(v / 8000.0), -1.5, 1.2)
                      + 2.0 * (d_drift - 1.0)) if v > 0 else (
                      -4.555841 + 0.891800 * q
                      + 0.35 * clip(math.log(l_eff / 80.0), -1.0, 2.5)
                      + 0.30 * (-1.5) + 2.0 * (d_drift - 1.0))
        p_late = sigmoid(logit_late) / (1.0 + math.exp((age - 58.0) / 6.0))
    p = 1.0 - (1.0 - p) * (1.0 - p_late)

    pc = clip(p, 1e-9, 1.0 - 1e-9)
    return sigmoid(-0.119968 + 1.070055 * math.log(pc / (1.0 - pc)))


# (weight, mean, sd) for the 23 logistic features, in order.
LOGISTIC = [
    (0.636495, 8.060291, 1.314990),
    (1.337011, 4.712229, 1.546112),
    (1.515710, 0.017485, 0.094850),
    (-1.827004, 0.017907, 0.139107),
    (-0.057723, 0.218089, 0.209638),
    (1.069386, 0.563614, 0.850183),
    (1.059968, -0.485669, 0.601861),
    (0.772308, 3.651685, 1.480907),
    (-0.551708, 0.127312, 0.333322),
    (1.101732, 0.052467, 0.029847),
    (0.999083, 13.879957, 7.675152),
    (0.886730, 1.005453, 0.138133),
    (0.741497, 0.852258, 0.287697),
    (0.542795, 0.098584, 0.159932),
    (2.540882, 0.274142, 0.811584),
    (0.027424, 5.462796, 4.712191),
    (-3.386348, 0.102796, 0.303692),
    (0.198707, 5.243499, 1.677768),
    (1.196716, 0.205437, 0.182625),
    (-0.968245, 0.086593, 0.083377),
    (-1.134258, 0.050356, 0.219402),
    (-0.617256, 1.081104, 1.931331),
    (-1.786349, 0.373333, 0.483690),
]
INTERCEPT = -7.939914


def ols_slope_resid(points):
    if len(points) < 2:
        return 0.0, 0.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    a, slope = weighted_fit(xs, ys, [1.0] * len(points))
    resid = math.sqrt(sum((y - (a + slope * x)) ** 2
                          for x, y in points) / len(points))
    return slope, resid


def prob_b(game, d_drift):
    v = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    session_raw = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 0)
    dv = daily(game)[-14:] or [0.0]
    n = len(dv)

    pts = [(i, math.log(dv[i])) for i in range(n) if dv[i] > 0]
    slope14, resid = ols_slope_resid(pts)
    slope7, _ = ols_slope_resid([p for p in pts if p[0] >= n // 2])

    jumps = [math.log((dv[t] + 5.0) / (dv[t - 1] + 5.0))
             for t in range(1, n) if dv[t - 1] >= 20]
    maxjump = max(jumps) if jumps else 0.0

    last3 = sum(dv[-3:]) / len(dv[-3:])
    first3 = sum(dv[:3]) / len(dv[:3])
    prev = dv[max(0, n - 7):max(0, n - 3)]
    prev4 = sum(prev) / len(prev) if prev else first3
    mx = max(dv)
    argmax = dv.index(mx)
    fav_share = clip(favorites / max(1.0, v), 0.0, 0.2)
    session = clip(session_raw, 0.0, 40.0)
    half = n // 2

    feats = [
        math.log(1.0 + v),
        math.log(1.0 + last3),
        clip(slope14, -0.2, 0.45),
        clip(slope7, -0.3, 0.5),
        clip(resid, 0.0, 1.0),
        clip(maxjump, 0.0, 4.0),
        clip(math.log((dv[-1] + 5.0) / (mx + 5.0)), -3.0, 0.0),
        math.log(1.0 + age),
        1.0 if age <= 4 else 0.0,
        fav_share,
        session,
        d_drift,
        sum(1 for x in dv if x > 0) / n,
        clip(math.log((last3 + 5.0) / (first3 + 5.0)) / max(1, n - 3),
             -0.2, 0.45),
        clip(math.log((last3 + 5.0) / (prev4 + 5.0)), -2.0, 2.0),
        float(n - 1 - argmax),
        1.0 if maxjump > 1.5 else 0.0,
        math.log(1.0 + mx),
        clip(mx / (sum(dv) + 1.0), 0.0, 1.0),
        fav_share * session / 10.0,
        clip(math.log((dv[-1] + 5.0) / (dv[-4] + 5.0)) / 3.0, -0.5, 0.5)
        if n >= 4 else 0.0,
        math.log((sum(dv[half:]) + 7.0) / (sum(dv[:half]) + 7.0)),
        1.0 if age > 60 else 0.0,
    ]
    z = INTERCEPT + sum(w * (x - mean) / sd
                        for x, (w, mean, sd) in zip(feats, LOGISTIC))
    return sigmoid(clip(z, -30.0, 30.0))


RANGES = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
FALLBACK = {"quiet": 3, "normal": 6, "viral": 10}
GUARD = {"quiet": (2, 5), "normal": (3, 8), "viral": (10, 10)}


def choose_length(probs, kind):
    pool = len(probs)
    if pool == 0 or kind == "none":
        return 0
    lo0, hi0 = RANGES[kind]
    lo, hi = min(lo0, pool), min(hi0, pool)
    top = probs[:10]
    rest = probs[10:]
    k = len(top)

    # Poisson-binomial distribution of breakout count among the rest,
    # with mass above 18 collected at 18.
    dist = [0.0] * 19
    dist[0] = 1.0
    for p in rest:
        new = [0.0] * 19
        for c in range(19):
            if dist[c] == 0.0:
                continue
            new[c] += dist[c] * (1.0 - p)
            new[min(c + 1, 18)] += dist[c] * p
        dist = new

    discounts = [1.0 / math.log2(i + 1) for i in range(1, 11)]
    prefix = [0.0]
    for dsc in discounts:
        prefix.append(prefix[-1] + dsc)

    max_n = min(10, pool)
    expected = [0.0] * (max_n + 1)
    mass = 0.0
    for mask in range(1 << k):
        prob = 1.0
        hits = []
        for i in range(k):
            if mask & (1 << i):
                prob *= top[i]
                hits.append(i)
            else:
                prob *= 1.0 - top[i]
        if prob == 0.0:
            continue
        hit_prefix = [0.0] * (max_n + 1)
        for i in hits:
            if i < max_n:
                for nn in range(i + 1, max_n + 1):
                    hit_prefix[nn] += discounts[i]
        for r in range(19):
            if dist[r] == 0.0:
                continue
            total_b = len(hits) + r
            if not lo <= total_b <= hi:
                continue
            w = prob * dist[r]
            mass += w
            for nn in range(max_n + 1):
                if total_b == 0:
                    score = 1.0 if nn == 0 else 0.0
                else:
                    denom = prefix[max(nn, min(total_b, 10))]
                    score = hit_prefix[nn] / denom if denom > 0 else 0.0
                reward = 2.0 * sum(1 for bar in (0.2, 0.4, 0.6)
                                   if bar <= score)
                expected[nn] += w * reward

    total_p = sum(probs)
    if mass < 1e-9 or not (0.3 * lo0 <= total_p <= 3.0 * hi0):
        return min(FALLBACK[kind], pool)
    expected = [e / mass for e in expected]
    best_n = 0
    for nn in range(1, max_n + 1):
        if expected[nn] > expected[best_n]:
            best_n = nn
    glo, ghi = GUARD[kind]
    return min(clip(best_n, glo, ghi), pool)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    d = drift(games)
    kind, shift = week_type(d)
    if kind == "none":
        return []
    scored = []
    for g in games:
        if float(g.get("visits") or 0) >= 25000:
            continue
        p = 0.5 * prob_a(g, d, shift) + 0.5 * prob_b(g, d)
        scored.append((g.get("id"), p))
    scored.sort(key=lambda item: (-item[1], item[0]))
    n = choose_length([p for _, p in scored], kind)
    return [gid for gid, _ in scored[:n]]


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR") or "/input")
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = out_dir / (in_path.stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
