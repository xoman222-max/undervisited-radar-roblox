"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (/input/<id>.in) and writes {"ranked": [...]} to
/output/<id>.out.  A game is eligible when visits < 25000.  Each eligible
game gets a breakout probability from a small logistic model fitted on the
12 public practice snapshots; the model keys on:

  * a band of steady log growth (slope of log daily visits over the last
    7 days near 0.21/day -- too flat means no momentum, too steep is a
    one-day spike or a brand-new launch with no history),
  * the recent daily level against the daily visits still needed to reach
    100k in 30 days,
  * staying power: favorites/visits and average session length,
  * age (games 90+ days old essentially never break out),
  * for brand-new games (<=4 days of history) level + quality only.

A week-level signal -- the median last-week / first-week daily-visits
ratio of games 90+ days old -- separates weeks where nothing breaks out
(ratio ~0.86) from quiet weeks (~0.94) and viral weeks (~1.2).  When the
signal says the platform is shrinking that far, the answer is [].
Otherwise the top games with probability over 0.25 are picked, at most 10.
"""
import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots (features below).
W = [1.0974, 0.1779, 0.7589, -0.0079, 0.1907, 0.165, 0.5643, 0.5068,
     0.3826, 0.1173, 0.1361, -0.0651, 0.5237, 0.2273, 0.0443]
MU = [0.1442, -0.0162, -0.4215, -0.0028, -0.1154, -0.0236, -3.1894,
      -0.5223, 0.1273, -0.0178, -0.0089, -0.3276, -0.5295, 0.1839, 0.2595]
SD = [0.2309, 0.1666, 0.6578, 0.1719, 0.5905, 0.6143, 1.3496, 0.747,
      0.3333, 0.2244, 0.2241, 0.9486, 0.5067, 0.2764, 0.6749]
B = -4.6803
C, WD, T_PICK, T_EMPTY, T_WEEK = 0.21, 0.13, 0.25, 0.05, 0.90


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def logslope(d, w):
    w = min(w, len(d))
    if w < 2:
        return 0.0
    lg = [math.log(y + 1) for y in d[-w:]]
    mx = (w - 1) / 2.0
    my = sum(lg) / w
    den = sum((x - mx) ** 2 for x in range(w))
    return sum((x - mx) * (y - my) for x, y in zip(range(w), lg)) / den


def feats(g):
    d = g.get("daily_visits") or []
    v = g.get("visits", 0)
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    mf = sum(d[:7]) / 7.0
    need = (100000 - v) / 30.0
    mxd = max(d) if d else 0
    nz = sum(1 for y in d if y > 0)
    favr = max((g.get("favorites") or 0) / max(1, v), 0.001)
    sess = max(g.get("avg_session_min", 0) or 0, 0.1)
    sl7 = logslope(d, 7)
    sl14 = logslope(d, 14)
    fav_c = clip(math.log(favr / 0.05), -1.5, 1.2)
    ses_c = clip(math.log(sess / 12), -1.5, 1.2)
    lvl_c = clip(math.log((m3 + 1) / need), -5, 1)
    bump7 = math.exp(-((sl7 - C) / WD) ** 2) if nz >= 7 else 0.0
    bump14 = math.exp(-((sl14 - C) / WD) ** 2) if nz >= 10 else 0.0
    new = 1.0 if nz <= 4 else 0.0
    return [
        bump7, bump7 * fav_c, bump7 * lvl_c, bump7 * ses_c,
        fav_c, ses_c, lvl_c,
        -clip(math.log(max(g.get("days_since_release") or 1, 1) / 45), 0, 2),
        new, new * fav_c, new * ses_c, new * lvl_c,
        clip(math.log((m3 + 1) / (mxd + 1)), -3, 0),
        bump14,
        clip(math.log((m7 + 1) / (mf + 1)), -1, 2) if nz >= 7 else 0.0,
    ]


def prob(x):
    z = B
    for wi, xi, mi, si in zip(W, x, MU, SD):
        z += wi * (xi - mi) / si
    z = clip(z, -30, 30)
    return 1.0 / (1.0 + math.exp(-z))


def week_signal(games):
    rs = []
    for g in games:
        if (g.get("days_since_release") or 0) >= 90:
            d = g.get("daily_visits") or []
            a = sum(d[:7])
            b = sum(d[-7:])
            if a > 0:
                rs.append(b / a)
    if not rs:
        return 1.0
    rs.sort()
    n = len(rs)
    return rs[n // 2] if n % 2 else (rs[n // 2 - 1] + rs[n // 2]) / 2.0


def rank(snap):
    games = snap.get("games") or []
    if week_signal(games) < T_WEEK:
        return []
    scored = []
    for g in games:
        if not isinstance(g, dict) or "id" not in g:
            continue
        if g.get("visits", 0) < 25000:
            scored.append((prob(feats(g)), g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    if scored[0][0] < T_EMPTY:
        return []
    k = sum(1 for p, _ in scored if p > T_PICK)
    return [gid for _, gid in scored[:min(10, max(1, k))]]


def main():
    if len(sys.argv) >= 3:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not ins:
            os.makedirs("/output", exist_ok=True)
            with open("/output/empty.out", "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": []}) + "\n")
            return
        inp = "/input/" + ins[0]
        cid = ins[0][:-3]
        outp = "/output/" + cid + ".out"
    with open(inp, encoding="utf-8") as f:
        snap = json.load(f)
    ans = {"ranked": rank(snap)}
    outdir = os.path.dirname(outp)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
