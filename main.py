#!/usr/bin/env python3
"""Undervisited Radar: rank the games in one snapshot most likely to pass
100,000 visits within the next 30 days.

Reads /input/<id>.in, writes /output/<id>.out (or argv[1] -> argv[2] when
given). Pure standard library, deterministic, well inside the 2s cap.

Method (fitted offline on the 12 public practice snapshots, validated
leave-one-week-out):
  * per-game features: level (log visits / last / 3-day / 7-day means),
    robust log-growth slopes (last-7-days excluding the spike day, full
    series, and a positive-days half ratio), log-linear fit R^2, last-day
    spike ratio, favourites share, session length, age, days with visits,
    launch flag and its interactions, and the week's platform drift.
  * three diverse models, each beating the baselines alone on practice:
    (1) logistic regression on breakout, (2) ridge regression on
    log10(30-day future visits) -> predicted total, (3) decayed geometric
    extrapolation of the recent level at the robust growth rate.
    Their ranks are averaged (weighted) into one ordering.
  * list length follows the expected score under the model's own
    breakout probabilities: short lists on quiet weeks, where extra picks
    only dilute the score, long lists on viral weeks.
  * nothing-broke-out gate: when the platform drift of established games
    is strongly negative (practice nothing-weeks: -0.022..-0.025, quiet
    weeks: -0.012..-0.003) and no game looks like a breakout, output an
    empty list -- the only answer that passes a nothing week.
  * one-day spikes are excluded by construction: the robust slope drops
    the spike day, the spike ratio is a feature, and flat-then-spike games
    score low on every model.
"""
import json
import math
import os
import sys

# --- fitted weights (logistic regression on breakout) -------------------
# Feature order:
KEYS = ["log_visits", "fav", "sess", "age", "log_last", "log_m7", "log_m3",
        "s7r", "s14", "halfr", "r2", "spike", "last_over_m7", "npos", "new",
        "launch", "wd", "proj_log", "need_log", "fav_x_sess",
        "launch_fav", "launch_sess", "launch_loglast", "spike_s7r", "s7r_x_r2"]
LR_W = [0.3222858664, 0.5014475463, 0.2484359564, -0.2348597742, 0.6170658972,
        0.2194826852, 0.3171488908, -0.2674050571, 0.6216580954, -0.3723995596,
        0.25952298, -0.6927466128, 0.4691500949, -0.0868331353, 0.0984364381,
        0.0984364381, 0.6852329804, 0.1579159802, 0.1888886905, -0.0995399501,
        -0.0331075421, 0.2570900568, 0.1598423169, -0.4564687692, 0.726697857]
LR_B = -5.2571447967
LR_MU = [3.5001666819, 0.05246721, 13.8987096774, 97.7195698925, 2.0397470097,
         1.9948420559, 2.0332676742, 0.0114962481, 0.0154903257, 0.0176774542,
         0.3657259908, 4.8315185772, 1.3693907309, 11.9316129032, 0.127311828,
         0.127311828, -0.0010757939, 4.0420800577, 4.9713611853, 0.8678214958,
         0.0066151504, 1.7003870968, 0.3208618853, 0.1383484419, 0.009693187]
LR_SD = [0.5716711241, 0.0298469749, 7.7481357072, 130.0556922222, 0.7012954138,
         0.6715184695, 0.6901646744, 0.1200924191, 0.0819315533, 0.0815312526,
         0.335658101, 7.23618325, 1.1922852177, 4.0277599341, 0.3333219561,
         0.3333219561, 0.0187496319, 0.7316883388, 0.0310419576, 0.8428996266,
         0.0205984007, 5.2282824603, 0.8552677291, 1.0063778396, 0.0671078522]
# --- fitted weights (ridge regression on log10 future 30-day visits) -----
RG_W = [0.0850041875, 0.0447787706, 0.0342952251, -0.0344889049, 0.7484402551,
        -0.4600337003, 0.4187029701, -0.1266351146, 0.206852412, -0.1316152099,
        0.023694231, -0.222737811, -0.0596853883, -0.1670614086, 0.0550643822,
        0.0550643822, 0.0616887866, -0.136868109, 0.0122417898, -0.0303308441,
        0.0226963521, 0.0507137465, -0.1372773733, -0.1050770607, 0.24878792,
        3.4779184938]   # last element is the intercept
RG_MU = [3.5001666819, 0.05246721, 13.8987096774, 97.7195698925, 2.0397470097,
         1.9948420559, 2.0332676742, 0.0114962481, 0.0154903257, 0.0176774542,
         0.3657259908, 4.8315185772, 1.3693907309, 11.9316129032, 0.127311828,
         0.127311828, -0.0010757939, 4.0420800577, 4.9713611853, 0.8678214958,
         0.0066151504, 1.7003870968, 0.3208618853, 0.1383484419, 0.009693187]
RG_SD = [0.5716711241, 0.0298469749, 7.7481357072, 130.0556922222, 0.7012954138,
         0.6715184695, 0.6901646744, 0.1200924191, 0.0819315533, 0.0815312526,
         0.335658101, 7.23618325, 1.1922852177, 4.0277599341, 0.3333219561,
         0.3333219561, 0.0187496319, 0.7316883388, 0.0310419576, 0.8428996266,
         0.0205984007, 5.2282824603, 0.8552677291, 1.0063778396, 0.0671078522]
# Ensemble rank weights: (logistic, ridge-total, projection)
ENS_W = (1.0, 1.0, 1.0)
# Nothing-week gate: drift at or below this, with no strong candidate, -> []
DRIFT_GATE = -0.018
STRONG_P = 0.35


def _slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def week_drift(games):
    """Median log-slope of established (>=25k visits) games' daily series."""
    slopes = []
    for g in games:
        if g["visits"] >= 25000:
            slopes.append(_log_slope_full(g["daily_visits"]))
    return _median(slopes) if slopes else 0.0


def _log_slope_full(d):
    idx = [i for i, v in enumerate(d) if v > 0]
    if len(idx) < 4:
        return 0.0
    ys = [math.log(d[i]) for i in idx]
    return _slope(idx, ys)


def game_feats(g, wd):
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    v = g["visits"]
    fav = g["favorites"] / max(v, 1)
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    npos = sum(1 for x in d if x > 0)
    last = d[-1]
    m7 = sum(d[-7:]) / 7.0 if n >= 7 else sum(d) / max(n, 1)
    m3 = sum(d[-3:]) / 3.0
    med_prev = _median(d[:-1]) if n > 1 else 0.0
    tail = d[-7:]
    tmax = max(tail)
    xs, ys = [], []
    for k in range(7):
        if tail[k] > 0 and tail[k] < tmax:
            xs.append(k)
            ys.append(math.log(tail[k]))
    s7r = _slope(xs, ys)
    pos = [x for x in d if x > 0]
    if len(pos) >= 6:
        halfr = math.log(max(sum(pos[-3:]) / 3.0, 1.0) /
                         max(sum(pos[:3]) / 3.0, 1.0)) / max(len(pos) - 3, 1)
    else:
        halfr = 0.0
    idx = [i for i, x in enumerate(d) if x > 0]
    if len(idx) >= 4:
        ys2 = [math.log(d[i]) for i in idx]
        s14 = _slope(idx, ys2)
        mx = sum(idx) / len(idx)
        my = sum(ys2) / len(ys2)
        pred = [my + s14 * (i - mx) for i in idx]
        ss_res = sum((y - p) ** 2 for y, p in zip(ys2, pred))
        ss_tot = sum((y - my) ** 2 for y in ys2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    else:
        r2, s14 = 0.0, 0.0
    spike = min(last / max(med_prev, 1.0), 20.0)
    launch = 1.0 if npos <= 4 else 0.0
    g0 = max(min(s7r + wd * 0.5, 0.30), -0.05)
    proj = 0.0
    lv = max(m3, 1.0)
    for t in range(30):
        lv *= math.exp(g0 * (0.96 ** t))
        proj += lv
    log_last = math.log10(max(last, 1.0))
    return {
        "log_visits": math.log10(max(v, 1)),
        "fav": fav, "sess": sess, "age": age,
        "log_last": log_last,
        "log_m7": math.log10(max(m7, 1.0)),
        "log_m3": math.log10(max(m3, 1.0)),
        "s7r": s7r, "s14": s14, "halfr": halfr, "r2": r2,
        "spike": spike,
        "last_over_m7": last / max(m7, 1.0),
        "npos": npos, "new": 1.0 if age <= 4 else 0.0,
        "launch": launch,
        "wd": wd,
        "proj_log": math.log10(max(v + proj, 1.0)),
        "need_log": math.log10(max(100000 - v, 1)),
        "fav_x_sess": fav * sess,
        "launch_fav": launch * fav,
        "launch_sess": launch * sess,
        "launch_loglast": launch * log_last,
        "spike_s7r": spike * s7r,
        "s7r_x_r2": s7r * r2,
        "visits": v,
    }


def _dot(w, mu, sd, feats):
    z = 0.0
    for wi, mui, sdi, k in zip(w, mu, sd, KEYS):
        z += wi * (feats[k] - mui) / sdi
    return z


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = "/input"
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        names.sort()
        in_path = os.path.join(in_dir, names[0])
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    wd = week_drift(games)
    elig = [g for g in games if g["visits"] < 25000]
    feats = [game_feats(g, wd) for g in elig]
    if not elig:
        ranked = []
    else:
        p_lr = []
        p_tot = []
        p_proj = []
        for f in feats:
            z = _dot(LR_W, LR_MU, LR_SD, f) + LR_B
            z = max(min(z, 30.0), -30.0)
            p_lr.append(1.0 / (1.0 + math.exp(-z)))
            log_fut = _dot(RG_W[:-1], RG_MU, RG_SD, f) + RG_W[-1]
            p_tot.append(f["visits"] + 10.0 ** log_fut)
            p_proj.append(f["proj_log"])
        # weighted rank-average ensemble
        n = len(elig)
        tot = [0.0] * n
        for scores, w in ((p_lr, ENS_W[0]), (p_tot, ENS_W[1]),
                          (p_proj, ENS_W[2])):
            order = sorted(range(n), key=lambda j: -scores[j])
            for r, j in enumerate(order):
                tot[j] += w * r
        order = sorted(range(n), key=lambda j: tot[j])
        if wd <= DRIFT_GATE and max(p_lr) < STRONG_P:
            ranked = []
        else:
            # List length: pick the L (1..10) that maximises the expected
            # score under the model's own breakout probabilities, with the
            # denominator using the expected number of breakouts. Short
            # lists win on quiet weeks (extra picks only dilute the score);
            # long lists win on viral weeks.
            wts = [1.0 / math.log2(i + 1) for i in range(1, 11)]
            q = [p_lr[j] for j in order[:10]]
            t_hat = int(round(sum(p_lr)))
            best_l, best_v = 1, 0.0
            for length in range(1, min(10, len(q)) + 1):
                num = sum(q[i] * wts[i] for i in range(length))
                m = max(length, min(t_hat, 10))
                val = num / sum(wts[:m])
                if val > best_v:
                    best_v, best_l = val, length
            ranked = [elig[j]["id"] for j in order[:best_l]]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
