"""Margin balance analysis: market-wide weekly balance, an estimate of when standardized-margin longs fall due, per-stock weight.

A standardized margin position must be closed within six months. JPX publishes balances, not entry dates, so the due-date
schedule is an ESTIMATE: a weekly net increase becomes a new cohort, a net decrease shrinks every cohort in proportion,
and whatever is left after 26 weeks is treated as closed and replaced. Real turnover is faster, so old cohorts are overstated.
Only derived figures go to data.json; the balance files stay in the cache.
"""
from __future__ import annotations

import re
import subprocess

import numpy as np
import pandas as pd

WEEKS = 26
# 2002-08 to 2026-09, weekly: Nikkei return over the next 4 weeks by quintile of the share due within 8 weeks (low -> high)
STUDY = {"period": "2003〜2026年・週次", "n": 1200, "q4": [.0157, .0115, .0054, .0095, .0017], "win4": [.63, .64, .55, .59, .56],
         "corr": -.068, "corr_half": [-.033, -.121]}


def _f(v, nd=4):
    return round(float(v), nd) if v is not None and np.isfinite(v) else None


def _num(x):
    return float(str(x).replace("▲", "-").replace(",", "").replace(" ", ""))


def weekly(j):
    """total short/long shares and value, standardized and negotiable longs (thousand shares, million yen), Tokyo + Nagoya."""
    f = sorted(j.glob("*_mtgk.xls"))[-1]
    a = pd.read_excel(f, header=None)
    a = a[pd.to_datetime(a[0], errors="coerce").notna()]
    a = a.set_index(pd.to_datetime(a[0])).iloc[:, 1:13]
    a.columns = ["ss", "sv", "bs", "bv", "sns", "snv", "sks", "skv", "bns", "bnv", "bks", "bkv"]
    a = a.apply(pd.to_numeric, errors="coerce")
    a = a[a.index >= "2002-08-01"][["ss", "sv", "bs", "bv", "bns", "bnv", "bks", "bkv"]]
    rows = {}
    for f in sorted(j.glob("*_mtcurrent_hist.xlsx"))[-1:]:
        x = pd.read_excel(f, header=None)
        for _, r in x[pd.to_datetime(x[0], errors="coerce").notna()].iterrows():
            v = [pd.to_numeric(q, errors="coerce") for q in r.iloc[1:17]]
            if np.isnan(v).any():
                continue
            rows[pd.Timestamp(r[0])] = [v[12], v[13], v[14], v[15], v[10], v[11], v[2] + v[6], v[3] + v[7]]
    for f in sorted(j.glob("????????_mtcurrent.xlsx")):
        x = pd.read_excel(f, header=None).to_numpy()
        g, sec = {}, ""
        for r in x:
            s = " ".join(str(q) for q in r[:4])
            sec = "std" if "制度信用" in s else "neg" if "一般信用取引残高" in s else "tot" if "信用取引残高合計" in s else "end" if "社内対当" in s else sec
            who = "own" if "自己" in s and sec == "std" else None
            if "株数" in s and sec in ("std", "neg", "tot"):
                g["key"] = f"{sec}_{'own' if who else 'x'}"
                g[g["key"] + "_s"] = (_num(r[4]), _num(r[6]))
            elif "金額" in s and sec in ("std", "neg", "tot") and "key" in g:
                g[g["key"] + "_v"] = (_num(r[4]), _num(r[6]))
        rows[pd.Timestamp(f.name[:8])] = [g["tot_x_s"][0], g["tot_x_v"][0], g["tot_x_s"][1], g["tot_x_v"][1], g["neg_x_s"][1], g["neg_x_v"][1],
                                          g["std_x_s"][1] + g["std_own_s"][1], g["std_x_v"][1] + g["std_own_v"][1]]
    b = pd.DataFrame.from_dict(rows, orient="index", columns=a.columns)
    return pd.concat([a[~a.index.isin(b.index)], b]).sort_index().dropna()


def cohorts(s):
    C, out = np.full(WEEKS, s.iloc[0] / WEEKS), []
    for x in s.iloc[1:]:
        C = np.r_[0, C[:-1]]
        d = x - C.sum()
        C = C + np.r_[d, np.zeros(WEEKS - 1)] if d >= 0 else C * x / C.sum()
        out.append(C.copy())
    return np.array(out)


def market(j, nk):
    a = weekly(j)
    C = cohorts(a["bks"])
    w = nk.reindex(a.index, method="ffill")
    near = pd.Series(C[:, 18:].sum(axis=1) / C.sum(axis=1), index=a.index[1:])
    last, px = C[-1], w.iloc[-1]
    entry = [w.iloc[-1 - k] if pd.notna(w.iloc[-1 - k]) else np.nan for k in range(WEEKS)]
    due = [{"week": str((a.index[-1] - pd.Timedelta(weeks=k) + pd.DateOffset(months=6)).date()), "from": str(a.index[-1 - k].date()),
            "share": _f(last[k] / last.sum(), 4), "pl": _f(px / entry[k] - 1)} for k in range(WEEKS - 1, -1, -1)]
    pl = np.nansum(last * (px / np.array(entry) - 1)) / last.sum()
    t = a.iloc[-260:]
    q = near.iloc[52:]
    return {"date": str(a.index[-1].date()), "buy": _f(a.bv.iloc[-1] / 1e6, 2), "sell": _f(a.sv.iloc[-1] / 1e6, 2), "ratio": _f(a.bv.iloc[-1] / a.sv.iloc[-1], 2),
            "buy_w1": _f(a.bv.iloc[-1] / a.bv.iloc[-2] - 1), "buy_w4": _f(a.bv.iloc[-1] / a.bv.iloc[-5] - 1), "buy_w13": _f(a.bv.iloc[-1] / a.bv.iloc[-14] - 1),
            "sh_w4": _f(a.bs.iloc[-1] / a.bs.iloc[-5] - 1), "std": _f(a.bkv.iloc[-1] / 1e6, 2), "neg": _f(a.bnv.iloc[-1] / 1e6, 2),
            "pct5y": _f((t.bv <= t.bv.iloc[-1]).mean(), 3), "peak": {"date": str(t.bv.idxmax().date()), "v": _f(t.bv.max() / 1e6, 2)},
            "near": _f(near.iloc[-1], 3), "near4": _f(near.iloc[-5], 3), "near_pct": _f((q <= q.iloc[-1]).mean(), 3), "near_q": int(min(4, (q < q.iloc[-1]).mean() * 5)),
            "pl": _f(pl), "due": due, "study": STUDY,
            "hist": {"dates": [str(x.date()) for x in t.index], "buy": [_f(x / 1e6, 3) for x in t.bv], "std": [_f(x / 1e6, 3) for x in t.bkv],
                     "ratio": [_f(x, 2) for x in t.bv / t.sv], "near": [_f(x, 3) for x in near.reindex(t.index)]}}


def split_std(pdf):
    """standardized-margin long shares per code from the JPX daily PDF."""
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    code, out, pat = None, {}, re.compile(r"(?<![0-9A-Z])([0-9][0-9A-Z]{2}[0-9A-Z]0)(?![0-9A-Z])")
    for ln in txt.splitlines():
        for m in pat.finditer(ln):
            code = m.group(1)
        if "株数 Shs." in ln and code:
            v = [x for x in ln.split("株数 Shs.", 1)[1].replace("▲ ", "-").split() if re.fullmatch(r"-?[\d,.]+%?|\*", x)]
            if len(v) >= 14:
                out[code[:4] + ".T"] = _num(v[12])
    return out


def stocks(j, mdir, c, v, live, uni):
    """Per-stock weight of the long balance, change since about four weeks ago, and longs opened about six months ago."""
    files = {pd.Timestamp(f.name[7:17]): f for f in mdir.glob("margin-*.csv.gz")}
    if len(files) < 2:
        return None, {}
    days = sorted(files)
    end = days[-1]
    base = min((x for x in days if x < end), key=lambda x: abs((end - x).days - 28))
    if (end - base).days < 20:  # without a file from about four weeks ago the change columns would mean something else
        return None, {}
    rd = lambda x: pd.read_csv(files[x], dtype={"code": str}).assign(t=lambda q: q.code.str[:4] + ".T").drop_duplicates("t").set_index("t")  # noqa: E731
    A, B = rd(end), rd(base)
    pdf = j / f"{end:%Y%m%d}_mtall.pdf"
    std = split_std(pdf) if pdf.exists() else {}
    k0, k1 = c.index[-1] - pd.DateOffset(months=6), c.index[-1] - pd.DateOffset(months=6) + pd.Timedelta(days=30)
    win, half = (c.index > k0) & (c.index <= k1), c.index > k0
    each = {}
    for t in live:
        if t not in A.index or pd.isna(A.buy_sh[t]) or A.buy_sh[t] <= 0:
            continue
        px, vol = c[t], v[t]
        buy, sell = A.buy_sh[t], A.sell_sh[t] or 0
        v20 = vol.iloc[-20:].mean()
        vw = (px[win] * vol[win]).sum() / vol[win].sum() if vol[win].sum() > 0 else np.nan
        chg = buy / B.buy_sh[t] - 1 if t in B.index and B.buy_sh[t] > 0 else np.nan
        i0 = c.index.searchsorted(base, side="right") - 1
        i1 = c.index.searchsorted(end, side="right") - 1
        split = pd.notna(px.iloc[i0]) and c[t].iloc[i0:].pct_change(fill_method=None).abs().max() < .45
        each[t] = {"val": _f(buy * px.iloc[-1] / 1e8, 1), "days": _f(buy / v20, 1) if v20 else None, "ratio": _f(buy / sell, 2 if buy < sell else 1) if sell else None,
                   "chg": _f(chg) if split and abs(chg) < 5 else None, "px": _f(px.iloc[i1] / px.iloc[i0] - 1),
                   "win": _f(px.iloc[-1] / vw - 1), "wsh": _f(vol[win].sum() / vol[half].sum(), 3), "std": _f(std[t] / buy, 3) if t in std else None}
    big = {t: x for t, x in each.items() if x["val"] and x["val"] >= 10 and x["days"] is not None}
    pick = lambda f, key, n=15: [{"t": t, **big[t]} for t in sorted((t for t in big if f(big[t])), key=lambda t: key(big[t]))[:n]]  # noqa: E731
    heavy = pick(lambda x: x["days"] >= 3 and (x["win"] or 0) <= -.10, lambda x: -x["days"] * x["wsh"] * min(-x["win"], .5))
    light = pick(lambda x: x["chg"] is not None and x["chg"] <= -.15 and (x["px"] or 0) > 0, lambda x: x["chg"])
    pile = pick(lambda x: x["chg"] is not None and x["chg"] >= .15 and (x["px"] or 0) < 0, lambda x: -x["chg"])
    short = pick(lambda x: x["ratio"] is not None and x["ratio"] < 1, lambda x: x["ratio"])
    s33 = uni["s33"].reindex(live)
    sec = []
    for name, g in s33.groupby(s33):
        m = [t for t in g.index if t in each and each[t]["chg"] is not None]
        if len(m) < 5:
            continue
        now = sum(each[t]["val"] for t in m)
        was = sum(each[t]["val"] / (1 + each[t]["chg"]) for t in m)  # both at today's price: a change in shares, not in price
        tv = sum(float((c[t].iloc[-20:] * v[t].iloc[-20:]).mean()) for t in m) / 1e8
        sec.append({"name": name, "n": len(m), "val": _f(now, 0), "chg": _f(now / was - 1), "days": _f(now / tv, 1)})
    sec.sort(key=lambda x: x["chg"])
    keep = {t: [x["val"], x["days"], x["ratio"], x["chg"], x["win"], x["std"]] for t, x in each.items()}
    return {"date": str(end.date()), "base": str(base.date()), "window": [str(c.index[win][0].date()), str(c.index[win][-1].date())],
            "n": len(each), "heavy": heavy, "light": light, "pile": pile, "short": short, "sector": sec}, keep


def yields(j):
    fr = []
    for f in ("jgb_all.csv", "jgb_cur.csv"):
        x = pd.read_csv(j / f, encoding="cp932", skiprows=1)
        x = x[x.iloc[:, 0].astype(str).str.match(r"^[SHR]\d+\.\d+\.\d+$")]
        e = {"S": 1925, "H": 1988, "R": 2018}
        x.index = [pd.Timestamp(e[s[0]] + int(s[1:].split(".")[0]), *map(int, s.split(".")[1:])) for s in x.iloc[:, 0]]
        fr.append(x[["2年", "10年", "30年"]].apply(pd.to_numeric, errors="coerce"))
    y = pd.concat(fr)
    return y[~y.index.duplicated(keep="last")].sort_index().dropna()
