"""Market internals, rotation map, heatmaps, multi-window RS and the ticker lookup (display only, no trading rule).

Everything comes from the daily bars already in the cache. Universe = the same 900 liquid stocks as pulse.py.
The pulse score is a plain average of eight participation rates: it describes today, it is not a signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIQ_N, LIQ_MIN_PX, HIST = 900, 100, 252
SIZES = ["TOPIX Core30", "TOPIX Large70", "TOPIX Mid400", "TOPIX Small 1", "TOPIX Small 2"]
SIZE_JP = {"TOPIX Core30": "超大型（Core30）", "TOPIX Large70": "大型（Large70）", "TOPIX Mid400": "中型（Mid400）",
           "TOPIX Small 1": "小型（Small 1）", "TOPIX Small 2": "小型（Small 2）"}
PARTS = [("ma20", "20日線より上"), ("ma50", "50日線より上"), ("ma200", "200日線より上"), ("r21", "1か月でプラス"),
         ("r63", "3か月でプラス"), ("order", "50日線が200日線より上"), ("dd15", "52週高値から15%以内"),
         ("lowside", "52週安値から20%以上")]


def _f(v, nd=4):
    v = float(v) if v is not None else np.nan
    return round(v, nd) if np.isfinite(v) else None


def _l(s, nd=4):
    return [_f(x, nd) for x in s]


def liquid_mask(c, v):
    dv50 = (c * v).rolling(50, min_periods=40).mean()
    return dv50.where(c >= LIQ_MIN_PX).rank(axis=1, ascending=False) <= LIQ_N, dv50


def pulse_parts(c, h, l, liq):
    """Eight participation rates (0-1) per day. A stock without enough history is left out of that rate."""
    ma = {n: c.rolling(n).mean() for n in (20, 50, 200)}
    hi, lo = h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min()
    raw = {"ma20": (c > ma[20], ma[20]), "ma50": (c > ma[50], ma[50]), "ma200": (c > ma[200], ma[200]),
           "r21": (c > c.shift(21), c.shift(21)), "r63": (c > c.shift(63), c.shift(63)),
           "order": (ma[50] > ma[200], ma[200]), "dd15": (c >= .85 * hi, hi), "lowside": (c >= 1.2 * lo, lo)}
    return pd.DataFrame({k: m.astype(float).where(liq & c.notna() & ref.notna()).mean(axis=1) for k, (m, ref) in raw.items()})


def label(p):
    return "強い" if p >= 70 else "やや強い" if p >= 55 else "中立" if p >= 45 else "やや弱い" if p >= 30 else "弱い"


def compute(c, h, l, v, uni, refs, themes_of, rs, tt_n):
    d = c.index
    liq, dv50 = liquid_mask(c, v)
    ret = c.pct_change(fill_method=None)
    live = list(liq.columns[liq.iloc[-1] & c.iloc[-1].notna()])
    out = {}

    # ---- pulse
    P = pulse_parts(c, h, l, liq)
    score = (P.mean(axis=1, skipna=False) * 100).dropna().iloc[-HIST:]
    out["pulse"] = {"dates": [str(x.date()) for x in score.index], "score": _l(score, 1), "label": label(score.iloc[-1]),
                    "d5": _f(score.iloc[-1] - score.iloc[-6], 1), "d21": _f(score.iloc[-1] - score.iloc[-22], 1),
                    "parts": [{"key": k, "name": n, "now": _f(P[k].iloc[-1], 3), "ago5": _f(P[k].iloc[-6], 3),
                               "ago21": _f(P[k].iloc[-22], 3), "hist": _l(P[k].reindex(score.index), 3)} for k, n in PARTS]}

    # ---- internals
    lr = ret.where(liq)
    adv, dec = (lr > 0).sum(axis=1), (lr < 0).sum(axis=1)
    ratio = (adv - dec) / (adv + dec).replace(0, np.nan)
    mcc = (ratio.ewm(span=19, adjust=False).mean() - ratio.ewm(span=39, adjust=False).mean()) * 1000
    toraku = adv.rolling(25).sum() / dec.rolling(25).sum() * 100
    turn = (c * v).where(liq)
    tot = turn.sum(axis=1)
    part = tot / tot.rolling(200, min_periods=150).mean()
    upv, dnv = turn.where(lr > 0).sum(axis=1), turn.where(lr < 0).sum(axis=1)
    accd = upv.rolling(20).sum() / dnv.rolling(20).sum()
    a200 = P["ma200"]
    t = d[-HIST:]
    out["internals"] = {"dates": [str(x.date()) for x in t], "adv": int(adv.iloc[-1]), "dec": int(dec.iloc[-1]),
                        "turnover": _f(tot.iloc[-1] / 1e12, 2), "mcc": _l(mcc.loc[t], 1), "toraku": _l(toraku.loc[t], 1),
                        "part": _l(part.rolling(5).mean().loc[t], 3), "accd": _l(accd.loc[t], 3), "a200": _l(a200.loc[t], 3)}

    # ---- index tiles
    idx = []
    for sym, name in (("^N225", "日経平均"), ("1306.T", "TOPIX連動ETF"), ("2516.T", "グロース250ETF")):
        if sym not in refs:
            continue
        s = refs[sym].reindex(d).ffill()
        base = s[s.index.year < d[-1].year]
        w = s.iloc[-252:]
        idx.append({"name": name, "close": _f(s.iloc[-1], 2), "ytd": _f(s.iloc[-1] / base.iloc[-1] - 1),
                    "r5": _f(s.iloc[-1] / s.iloc[-6] - 1), "r21": _f(s.iloc[-1] / s.iloc[-22] - 1),
                    "r63": _f(s.iloc[-1] / s.iloc[-64] - 1), "r252": _f(s.iloc[-1] / s.iloc[-253] - 1),
                    "pos52": _f((s.iloc[-1] - w.min()) / (w.max() - w.min()), 3)})
    out["index"] = idx

    # ---- equal-weight baskets
    cr = ret.clip(-.5, 1.)

    def basket(cols, liquid=True):
        x = cr[cols]
        if liquid:
            x = x.where(liq[cols].shift(1, fill_value=False))
        return (1 + x.mean(axis=1).fillna(0)).cumprod()

    def rets(ix):
        return {"d1": _f(ix.iloc[-1] / ix.iloc[-2] - 1), "r5": _f(ix.iloc[-1] / ix.iloc[-6] - 1),
                "r21": _f(ix.iloc[-1] / ix.iloc[-22] - 1), "r63": _f(ix.iloc[-1] / ix.iloc[-64] - 1)}

    size = uni["size"].reindex(c.columns)
    out["size"] = [{"name": SIZE_JP[z], "n": int((size == z).sum()), **rets(basket(list(size.index[size == z]), False))} for z in SIZES]
    mkt = basket(list(c.columns))
    s33 = uni["s33"].reindex(live)
    rrg, sec = [], []
    for name, g in s33.groupby(s33):
        if len(g) < 5:
            continue
        ix = basket(list(g.index))
        rel = ix / mkt
        x = rel / rel.rolling(50).mean() * 100
        y = 100 + x.diff(10)
        rrg.append({"name": name, "n": len(g), "x": [_f(x.iloc[-1 - k], 2) for k in (0, 5, 10, 21)],
                    "y": [_f(y.iloc[-1 - k], 2) for k in (0, 5, 10, 21)]})
        sec.append({"name": name, "n": len(g), **rets(ix)})
    out["rrg"], out["heat_sec"] = rrg, sec

    # ---- theme heat (today / week / month)
    mem = {}
    for tk in live:
        for th in themes_of.get(tk, []):
            mem.setdefault(th, []).append(tk)
    out["heat_theme"] = [{"name": k, "n": len(m), **rets(basket(m))} for k, m in mem.items() if len(m) >= 4]

    # ---- RS windows inside the liquid universe
    L = c[live]
    pr = {n: (L.iloc[-1] / L.iloc[-1 - n] - 1).rank(pct=True) * 100 for n in (21, 63, 126, 189)}
    out["rs"] = {str(n): [{"t": k, "rs": int(round(x)), "r": _f(L[k].iloc[-1] / L[k].iloc[-1 - n] - 1)}
                          for k, x in pr[n].dropna().sort_values(ascending=False).head(15).items()] for n in pr}
    cross = [k for k in live if all((pr[n].get(k) or 0) >= 85 for n in (21, 63, 189))]
    cross.sort(key=lambda k: -min(pr[n][k] for n in (21, 63, 189)))
    out["cross"] = {"n": len(cross), "rows": [{"t": k, **{f"r{n}": int(round(pr[n][k])) for n in (21, 63, 189)}} for k in cross[:20]]}
    hist21 = {k: (L.iloc[-1 - k] / L.iloc[-22 - k] - 1).rank(pct=True) * 100 for k in (0, 10, 21)}
    run = []
    for k in pr[189].dropna().sort_values(ascending=False).head(30).index:
        a, b, z = (hist21[j].get(k) for j in (21, 10, 0))
        if any(pd.isna(q) for q in (a, b, z)):
            continue
        st = "巡航" if min(a, b, z) >= 80 else "加速" if z >= 70 and z - a >= 10 else "失速" if z < 50 or z - a <= -20 else "中立"
        run.append({"t": k, "a": int(round(a)), "b": int(round(b)), "z": int(round(z)), "s": st})
    out["run"] = run

    # ---- movers
    mv = {}
    for key, n in (("d1", 1), ("r5", 5), ("r21", 21)):
        r = (L.iloc[-1] / L.iloc[-1 - n] - 1).dropna().sort_values()
        mv[key] = {"up": [[k, _f(x)] for k, x in r[::-1][:10].items()], "dn": [[k, _f(x)] for k, x in r[:10].items()]}
    out["movers"] = mv

    # ---- ticker lookup (separate file): state plus a one-year weekly shape scaled 0-99, no price history
    m50, m200 = L.rolling(50).mean().iloc[-1], L.rolling(200).mean().iloc[-1]
    hi, lo = h[live].iloc[-252:].max(), l[live].iloc[-252:].min()
    wk = L.iloc[-252:].iloc[::-1].iloc[::5].iloc[::-1]
    stocks = {}
    for k in live:
        s = wk[k].ffill()
        a, b = s.min(), s.max()
        px = L[k]
        g = lambda n: _f(px.iloc[-1] / px.iloc[-1 - n] - 1, 3)  # noqa: E731
        stocks[k] = {"c": _f(px.iloc[-1], 1), "r": [g(1), g(5), g(21), g(63), g(126), g(189)],
                     "p": [None if pd.isna(pr[n].get(k)) else int(round(pr[n][k])) for n in (21, 63, 189)],
                     "m": [_f(px.iloc[-1] / m50[k] - 1, 3), _f(px.iloc[-1] / m200[k] - 1, 3)],
                     "h": [_f(px.iloc[-1] / hi[k] - 1, 3), _f(px.iloc[-1] / lo[k] - 1, 3)],
                     "tt": int(tt_n.get(k, 0)), "dv": _f(dv50.iloc[-1][k] / 1e8, 1), "th": themes_of.get(k, [])[:4],
                     "w": [None if pd.isna(q) else int(round((q - a) / (b - a) * 99)) if b > a else 50 for q in s]}
    out["names_used"] = live
    return out, stocks


def macro(refs, d, y):
    """JGB yields (Ministry of Finance), yen, and realized volatility of the Nikkei computed here."""
    y = y[y.index <= d[-1]]
    t = y.iloc[-252:]
    n = refs["^N225"].reindex(d).ffill()
    rv = (np.log(n / n.shift(1)).rolling(20).std() * np.sqrt(245) * 100).dropna()
    r = rv.iloc[-252:]
    chg = lambda k, n: _f(y[k].iloc[-1] - y[k].iloc[-1 - n], 3)  # noqa: E731
    return {"date": str(y.index[-1].date()), "y": {k: {"v": _f(y[k].iloc[-1], 3), "d5": chg(k, 5), "d21": chg(k, 21), "d252": chg(k, 245)} for k in y},
            "dates": [str(x.date()) for x in t.index], "y2": _l(t["2年"], 3), "y10": _l(t["10年"], 3), "spread": _l(t["10年"] - t["2年"], 3),
            "rv": {"dates": [str(x.date()) for x in r.index], "v": _l(r, 1), "pct": _f((r <= r.iloc[-1]).mean(), 3), "d5": _f(r.iloc[-1] - r.iloc[-6], 1)}}


def candles(P, syms, n=90):
    """Last n daily bars for the names shown on the page, scaled to 0-999 to stay small (the axis range travels along)."""
    out = {}
    d = P["close"].index[-n:]
    for t in syms:
        o, h, l, c = (P[k][t].loc[d].ffill() for k in ("open", "high", "low", "close"))
        m, v = P["close"][t].ffill().rolling(50).mean().loc[d], P["volume"][t].loc[d].fillna(0)
        if c.isna().any() or h.isna().any():
            continue
        a, b = min(l.min(), m.min()), max(h.max(), m.max())
        if not b > a:
            continue
        q = lambda s: [None if pd.isna(x) else int(round((x - a) / (b - a) * 999)) for x in s]  # noqa: E731
        vm = v.max() or 1
        out[t] = {"a": _f(a, 2), "b": _f(b, 2), "o": q(o), "h": q(h), "l": q(l), "c": q(c), "m": q(m), "v": [int(x / vm * 99) for x in v]}
    return {"dates": [str(x.date()) for x in d], "s": out}


def track(raw):
    """Aggregate of the scored paper trades (no tickers)."""
    t = pd.DataFrame(raw["trades"])
    day = t.groupby("date").pct.agg(["mean", "sum", "count"])
    g = lambda x: {"n": int(len(x)), "win": int((x.pct > 0).sum()), "avg": _f(x.pct.mean(), 2), "sum": _f(x.pct.sum(), 2)}  # noqa: E731
    return {"from": t.date.min(), "to": raw["to"], "all": g(t), "side": {k: g(x) for k, x in t.groupby("side")}, "cond": {k: g(x) for k, x in t.groupby("cond")},
            "best": _f(t.pct.max(), 2), "worst": _f(t.pct.min(), 2),
            "days": [{"date": k, "avg": _f(r["mean"], 2), "n": int(r["count"])} for k, r in day.iterrows()], "cum": _l(day["mean"].cumsum(), 2)}


def panic_check(hist, close):
    """All-out-selling days in the shown window: TOPIX ETF five sessions later (overlapping days)."""
    s = close.dropna()
    s = close.loc[s.index[0]:s.index[-1]].ffill()
    rows = []
    for x, p in zip(hist["dates"], hist["panic"]):
        x = pd.Timestamp(x)
        if p is None or p < .05 or x not in s.index:
            continue
        i = s.index.get_loc(x)
        rows.append({"date": str(x.date()), "r": _f(s.iloc[i + 5] / s.iloc[i] - 1) if i + 5 < len(s) else None})
    return rows
