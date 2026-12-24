"""Trend Color v3 (the user's TradingView script, stock mode) and the four-stage weekly classification, for all liquid stocks.

1 blue = trend template + weekly SAR up + close above the 21EMA of lows, 2 yellow = same but below that EMA,
4 green = only one of template / weekly SAR, 3 red = neither. The dark/light shade uses TOPIX ETF vs its 200-day line
(the script itself uses QQQ). Stages: 30-week average, 4-week slope +-0.5%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUT = {1: (2, 5), 2: (7, 20), 3: (2, 5), 4: (5, 14)}  # early / middle / late, thirds of past week counts (2017-2026)


def _f(v, nd=4):
    return round(float(v), nd) if v is not None and np.isfinite(v) else None


def friday_closed(day):
    """True when the last bar is the final session of its week (Friday, or Thursday before a Friday holiday)."""
    if day.weekday() == 4:
        return True
    try:
        import jpholiday
    except ImportError:
        return False
    rest = pd.date_range(day + pd.Timedelta(days=1), day + pd.Timedelta(days=4 - day.weekday()))
    return all(jpholiday.is_holiday(x.date()) for x in rest)


def colors(c, h, l, psar):
    m50, m150, m200 = (c.rolling(n).mean() for n in (50, 150, 200))
    tt = (c > m50) & (m50 > m150) & (m150 > m200) & (m200 > m200.shift(20)) & (c >= .75 * h.rolling(252, min_periods=245).max())
    el = l.ewm(span=21, adjust=False).mean()
    wk = pd.Series(c.index.to_period("W-FRI"), index=c.index)
    H, L, C = h.groupby(wk).max(), l.groupby(wk).min(), c.groupby(wk).last()
    U = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    for t in C:
        x = pd.DataFrame({"h": H[t], "l": L[t], "c": C[t]}).dropna()
        if len(x) >= 10:
            U.loc[x.index, t] = psar(*[x[k].to_numpy(float) for k in "hlc"], .02, .02, .08)[0].astype(float)
    end = (wk != wk.shift(-1)).to_numpy(copy=True)
    end[-1] = friday_closed(c.index[-1])
    pos = {w: i for i, w in enumerate(U.index)}
    ix = np.array([pos[w] - (0 if e else 1) for w, e in zip(wk, end)])
    vals = U.to_numpy()[np.maximum(ix, 0)].copy()
    vals[ix < 0] = np.nan
    sar = pd.DataFrame(vals, index=c.index, columns=c.columns) == 1
    ready = m200.shift(20).notna() & h.rolling(252, min_periods=245).max().notna() & c.notna()
    return pd.DataFrame(np.where(tt & sar, np.where(c >= el, 1, 2), np.where(tt | sar, 4, 3)), index=c.index, columns=c.columns).where(ready)


def stages(c):
    wk = pd.Series(c.index.to_period("W-FRI"), index=c.index)
    W = c.ffill(limit=5).groupby(wk).last()
    M = W.rolling(30).mean()
    sl = M / M.shift(4) - 1
    G, prev = np.zeros(W.shape, int), np.zeros(W.shape[1], int)
    for i in range(len(W)):
        up, dn = (W.iloc[i] > M.iloc[i]) & (sl.iloc[i] > .005), (W.iloc[i] < M.iloc[i]) & (sl.iloc[i] < -.005)
        s = np.where(up, 2, np.where(dn, 4, np.where(np.isin(prev, (2, 3)), 3, np.where(np.isin(prev, (4, 1)), 1, 0))))
        prev = G[i] = np.where(sl.iloc[i].notna(), s, 0)
    return pd.DataFrame(G, index=W.index, columns=W.columns), W, M, sl


def runlen(v):
    n = 1
    while n < len(v) and v[-1 - n] == v[-1]:
        n += 1
    return n


def compute(c, h, l, live, uni, themes_of, topix, psar):
    c, h, l = c[live], h[live], l[live]
    d = c.index
    S = colors(c, h, l, psar)
    ok = S.notna().sum(axis=1)
    H = S[(ok >= 500)].iloc[-240:]
    s33 = uni["s33"].reindex(live)
    now, days = S.iloc[-1], {t: runlen(S[t].to_numpy()) for t in live}
    tp = topix.reindex(d).ffill()
    blue = [t for t in live if now[t] == 1]
    r5 = c.iloc[-1] / c.iloc[-6] - 1

    def share(groups, least):
        out = []
        for name, mem in groups.items():
            m = [t for t in mem if pd.notna(now[t])]
            if len(m) >= least:
                was = [t for t in mem if pd.notna(S.iloc[-22][t])]
                b = [t for t in m if now[t] == 1]
                out.append({"name": name, "n": len(m), "blue": len(b), "share": _f(len(b) / len(m), 3),
                            "ago": _f(sum(S.iloc[-22][t] == 1 for t in was) / max(len(was), 1), 3), "red": _f(sum(now[t] == 3 for t in m) / len(m), 3)})
        return sorted(out, key=lambda x: (-x["share"], -x["blue"]))

    th = {}
    for t in live:
        for k in themes_of.get(t, []):
            th.setdefault(k, []).append(t)
    prev = S.iloc[-2]
    color = {"regime": bool(tp.iloc[-1] > tp.rolling(200).mean().iloc[-1]), "n": int(now.notna().sum()),
             "count": {str(k): int((now == k).sum()) for k in (1, 4, 2, 3)}, "ago5": {str(k): int((S.iloc[-6] == k).sum()) for k in (1, 4, 2, 3)},
             "hist": {"dates": [str(x.date()) for x in H.index], **{f"s{k}": [_f(x, 3) for x in (H == k).sum(axis=1) / H.notna().sum(axis=1)] for k in (1, 4, 2, 3)}},
             "sector": share({k: list(g.index) for k, g in s33.groupby(s33)}, 5), "theme": share(th, 5),
             "blue": sorted([{"t": t, "d": days[t], "r5": _f(r5[t])} for t in blue], key=lambda x: x["d"]),
             "in": [t for t in blue if pd.notna(prev[t]) and prev[t] != 1], "out": [t for t in live if prev[t] == 1 and pd.notna(now[t]) and now[t] != 1]}

    G, W, M, sl = stages(c)
    g, p = G.iloc[-1], G.iloc[-2]
    wk = {t: runlen(G[t].to_numpy()) for t in live}
    ph = lambda t: 0 if wk[t] <= CUT[g[t]][0] else 1 if wk[t] <= CUT[g[t]][1] else 2  # noqa: E731
    keep = G[(G > 0).sum(axis=1) >= 500].iloc[-60:]
    dv = [t for t in live]
    mv = {}
    for t in dv:
        if g[t] and p[t] and g[t] != p[t]:
            mv.setdefault(f"{p[t]}{g[t]}", []).append(t)
    stage = {"n": int((g > 0).sum()), "partial": not friday_closed(d[-1]), "count": {str(k): int((g == k).sum()) for k in (1, 2, 3, 4)},
             "prev": {str(k): int((p == k).sum()) for k in (1, 2, 3, 4)},
             "phase": {str(k): [sum(1 for t in live if g[t] == k and ph(t) == j) for j in range(3)] for k in (1, 2, 3, 4)},
             "hist": {"weeks": [str(min(x.end_time.normalize(), d[-1]).date()) for x in keep.index],
                      **{f"s{k}": [_f(x, 3) for x in (keep == k).sum(axis=1) / (keep > 0).sum(axis=1)] for k in (1, 2, 3, 4)}},
             "moves": mv, "early": {str(k): [t for t in dv if g[t] == k and ph(t) == 0][:40] for k in (1, 2, 3, 4)},
             "sector": sorted([{"name": k, "n": int((g[m.index] > 0).sum()), **{f"s{j}": int((g[m.index] == j).sum()) for j in (1, 2, 3, 4)}}
                               for k, m in s33.groupby(s33) if (g[m.index] > 0).sum() >= 5], key=lambda x: -x["s2"] / x["n"])}
    each = {t: [None if pd.isna(now[t]) else int(now[t]), days[t], int(g[t]), wk[t], _f(W[t].iloc[-1] / M[t].iloc[-1] - 1, 3)] for t in live}
    return color, stage, each
