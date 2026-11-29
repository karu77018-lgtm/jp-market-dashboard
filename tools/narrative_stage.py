#!/usr/bin/env python3
"""Narrative stages from prices only (shared by research and display).

A narrative is a fixed basket in seed/narratives.json. Its index is the equal-weight
average of the members' daily returns (members join when they start trading). The
relative line is that index divided by the market benchmark (SPY / TOPIX ETF).

Stages, checked in this order (rules fixed before the 2016-2026 test):
  崩壊 broken   : index under its 200-day average, the average falling over 20 days,
                  and the relative line down over 126 days.
  疑い doubt    : the relative line still up over 252 days (the story had been winning)
                  but the index is under its 50-day average and the relative line is
                  down over 21 days.
  過熱 hot      : index above its 200-day average by more than its own one-year
                  volatility (ext200 / annual vol >= 1.0) and relative line up 63 days.
  浸透 accepted : index above a rising 200-day average, relative line up 126 and 252 days.
  芽生え emerging: relative line up 63 days, index above its 50-day average, but not yet
                  a one-year relative winner.
  休眠 dormant  : anything else.
A change of stage counts only after the new stage holds 3 sessions in a row
(confirmed stage), so one noisy day does not flip the story.
Descriptive only; never a trading signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STAGES = ["芽生え", "浸透", "過熱", "疑い", "崩壊", "休眠"]
STAGE_EN = {"芽生え": "emerging", "浸透": "accepted", "過熱": "hot", "疑い": "doubt", "崩壊": "broken", "休眠": "dormant"}
CONFIRM = 3
HORIZONS = {"1D": 1, "1W": 5, "1M": 21, "1Q": 63, "1Y": 252, "3Y": 756}
HOT_Z = 1.0


def basket_index(close: pd.DataFrame, members: list[str]) -> pd.Series:
    cols = [m for m in members if m in close.columns]
    if not cols:
        return pd.Series(dtype=float)
    rets = close[cols].pct_change(fill_method=None).clip(-0.5, 1.0)
    avg = rets.mean(axis=1, skipna=True)
    started = close[cols].notna().any(axis=1)
    avg = avg[started.cumsum() > 0].fillna(0.0)
    return (1 + avg).cumprod()


def features(index: pd.Series, bench: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"p": index}).join(bench.rename("b"), how="left")
    df["b"] = df["b"].ffill()
    df = df.dropna()
    p, b = df["p"], df["b"]
    rel = p / b
    out = pd.DataFrame(index=df.index)
    out["p"] = p
    out["rel"] = rel
    for n in (21, 63, 126, 252):
        out[f"rr{n}"] = rel / rel.shift(n) - 1
    sma50 = p.rolling(50, min_periods=50).mean()
    sma200 = p.rolling(200, min_periods=200).mean()
    out["above50"] = p > sma50
    out["above200"] = p > sma200
    out["s200_up"] = sma200 > sma200.shift(20)
    out["ext200"] = p / sma200 - 1
    vol = p.pct_change().rolling(252, min_periods=126).std() * np.sqrt(252)
    out["vol"] = vol
    out["ext_z"] = out["ext200"] / vol
    out["dd63"] = p / p.rolling(63, min_periods=20).max() - 1
    return out


def raw_stage(f: pd.DataFrame) -> pd.Series:
    s = pd.Series("休眠", index=f.index, dtype=object)
    ready = f[["rr252", "ext_z"]].notna().all(axis=1) & f["s200_up"].notna()
    emerging = (f["rr63"] > 0) & f["above50"] & (f["rr252"] <= 0)
    accepted = f["above200"] & f["s200_up"] & (f["rr126"] > 0) & (f["rr252"] > 0)
    hot = (f["ext_z"] >= HOT_Z) & (f["rr63"] > 0)
    doubt = (f["rr252"] > 0) & (~f["above50"]) & (f["rr21"] < 0)
    broken = (~f["above200"]) & (~f["s200_up"]) & (f["rr126"] < 0)
    # lowest priority first, highest last
    for mask, name in ((emerging, "芽生え"), (accepted, "浸透"), (hot, "過熱"), (doubt, "疑い"), (broken, "崩壊")):
        s[mask.fillna(False)] = name
    s[~ready] = None
    return s


def confirmed_stage(raw: pd.Series, k: int = CONFIRM) -> pd.Series:
    out, cur, cand, run = [], None, None, 0
    for v in raw.tolist():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(cur)
            continue
        if cur is None:
            cur = v
        elif v == cur:
            cand, run = None, 0
        else:
            if v == cand:
                run += 1
            else:
                cand, run = v, 1
            if run >= k:
                cur, cand, run = v, None, 0
        out.append(cur)
    return pd.Series(out, index=raw.index, dtype=object)


def horizon_returns(series: pd.Series) -> dict[str, float | None]:
    s = series.dropna()
    res = {}
    for lab, n in HORIZONS.items():
        res[lab] = float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else None
    return res


# ---------------------------------------------------------------- snapshot
EXPECT = {"浸透": 1, "過熱": 1, "崩壊": -1}  # direction the 2016-2026 study supports (relative, 63 sessions)


def align(close: pd.DataFrame, bench: str) -> pd.DataFrame:
    """Benchmark trading days; members are never filled before they start trading."""
    days = close[bench].dropna().index
    c = close.reindex(days).ffill(limit=5)
    for m in c.columns:
        first = close[m].first_valid_index()
        if first is not None:
            c.loc[c.index < first, m] = np.nan
    return c


def _num(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def narrative_state(c: pd.DataFrame, members: list[str], bench: str) -> dict | None:
    idx = basket_index(c, members)
    if idx.empty:
        return None
    f = features(idx, c[bench])
    if len(f) < 260:
        return None
    raw = raw_stage(f)
    conf = confirmed_stage(raw)
    cur = conf.iloc[-1]
    since = conf.index[-1]
    for d, v in zip(conf.index[::-1], conf.values[::-1]):
        if v != cur:
            break
        since = d
    last = f.iloc[-1]
    return {
        "stage": cur, "raw": raw.iloc[-1], "since": since.strftime("%Y-%m-%d"),
        "rel": {k: _num(v) for k, v in horizon_returns(f["rel"]).items()},
        "abs": {k: _num(v) for k, v in horizon_returns(f["p"]).items()},
        "ext200": _num(last["ext200"]), "ext_z": _num(last["ext_z"]),
        "history": conf, "rel_line": f["rel"], "index": idx,
    }


def market_snapshot(close: pd.DataFrame, ledger: dict, market: str) -> dict:
    bench = ledger["benchmarks"][market]
    c = align(close, bench)
    session = c.index[-1].strftime("%Y-%m-%d")
    out = {"market": market, "session": session, "benchmark": bench, "narratives": [], "sectors": [], "indices": []}
    for n in ledger["narratives"]:
        if n["market"] != market:
            continue
        st = narrative_state(c, n["members"], bench)
        if st is None:
            continue
        hist = st.pop("history")
        changes = []
        prev = None
        for d, v in hist.dropna().items():
            if prev is not None and v != prev:
                changes.append({"date": d.strftime("%Y-%m-%d"), "from": prev, "to": v})
            prev = v
        st["recent_changes"] = changes[-6:]
        out["narratives"].append({"id": n["id"], "name": n["name"], "span": n["span"],
                                  "members": [m for m in n["members"] if m in c.columns], **st})
    for t, name in ledger["sectors"][market].items():
        if t in c.columns and c[t].notna().sum() > 300:
            rel = horizon_returns(c[t] / c[bench])
            out["sectors"].append({"ticker": t, "name": name, "rel": {k: _num(v) for k, v in rel.items()},
                                   "abs": {k: _num(v) for k, v in horizon_returns(c[t]).items()}})
    for t, name in ledger["indices"][market].items():
        if t in c.columns:
            out["indices"].append({"ticker": t, "name": name,
                                   "abs": {k: _num(v) for k, v in horizon_returns(c[t]).items()}})
    lead = {}
    for h in HORIZONS:
        vals = [(n["rel"][h], n["name"]) for n in out["narratives"] if n["rel"].get(h) is not None]
        vals.sort(reverse=True)
        lead[h] = {"top": [v[1] for v in vals[:2]], "bottom": [v[1] for v in vals[-2:][::-1]]}
        secs = [(s["rel"][h], s["name"]) for s in out["sectors"] if s["rel"].get(h) is not None]
        secs.sort(reverse=True)
        lead[h]["sec_top"] = [v[1] for v in secs[:2]]
        lead[h]["sec_bottom"] = [v[1] for v in secs[-2:][::-1]]
    out["leaders"] = lead
    out["_aligned"] = c
    return out


def attach_stock(c: pd.DataFrame, snap: dict, ticker: str, ledger: dict) -> dict | None:
    """A stock's own stage (same rules vs the benchmark) and the narrative it moves with."""
    bench = snap["benchmark"]
    if ticker not in c.columns or c[ticker].notna().sum() < 260:
        return None
    s = c[ticker].dropna()
    f = features(s / s.iloc[0], c[bench])
    raw = raw_stage(f)
    conf = confirmed_stage(raw)
    member_of = [n for n in snap["narratives"] if ticker in n["members"]]
    r = s.pct_change().iloc[-126:]
    best, corr = None, None
    for n in snap["narratives"]:
        nr = n["index"].pct_change().reindex(r.index)
        if nr.notna().sum() < 100:
            continue
        cc = r.corr(nr)
        if np.isfinite(cc) and (corr is None or cc > corr):
            best, corr = n, cc
    link = member_of[0] if member_of else (best if corr is not None and corr >= 0.4 else None)
    return {
        "ticker": ticker, "stage": conf.iloc[-1],
        "abs": {k: _num(v) for k, v in horizon_returns(s).items()},
        "rel": {k: _num(v) for k, v in horizon_returns(f["rel"]).items()},
        "narrative": link["name"] if link else None, "narrative_stage": link["stage"] if link else None,
        "link": "構成銘柄" if member_of else (f"値動きの連動 {corr:.2f}" if link else (f"最大の連動 {corr:.2f}" if corr is not None else None)),
    }
