"""Narrative ledger for the JP site (runs locally from build.py; display only).

Same rules as the US site (tools/narrative_stage.py is a copy of
market-dashboard/scripts/narrative_stage.py): fixed story baskets (tools/narratives.json),
price-only stages vs the TOPIX ETF (1306.T), six horizons, TOPIX-17 sector ETFs.
The live stage log is carried forward inside data.json (narrative.log), never rewritten.
Research: market-dashboard/research/narrative-2026-11 (2016-2026). Not a trading signal.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from narrative_stage import EXPECT, market_snapshot

HERE = Path(__file__).resolve().parent
STUDY_JP = {  # research/narrative-2026-11/results.json, JP 2016-2026, 63 sessions: median relative return / share above 0
    "過熱": [0.024, 0.581], "浸透": [0.026, 0.610], "芽生え": [0.012, 0.561], "疑い": [0.010, 0.549],
    "休眠": [0.002, 0.509], "崩壊": [0.006, 0.532], "全日": [0.011, 0.552]}


def _download(ledger: dict) -> pd.DataFrame:
    import yfinance as yf
    t = set(ledger["benchmarks"].values()) | set(ledger["sectors"]["JP"]) | set(ledger["indices"]["JP"])
    for n in ledger["narratives"]:
        t |= set(n["members"])
    d = yf.download(sorted(t), start="2021-01-01", progress=False, auto_adjust=True, threads=True)["Close"]
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if not isinstance(v, (pd.Series, pd.DataFrame))}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    return x


def compute(root: Path, session: str | None = None, close: pd.DataFrame | None = None) -> dict:
    ledger = json.loads((HERE / "narratives.json").read_text(encoding="utf-8"))
    close = _download(ledger) if close is None else close
    snap = market_snapshot(close, ledger, "JP")
    prev = {}
    try:
        prev = json.loads((root / "data.json").read_text(encoding="utf-8")).get("narrative") or {}
    except Exception:
        pass
    current = prev.get("current") or {}
    log = prev.get("log") or []
    started = prev.get("started") or snap["session"]
    s = snap["session"]
    for n in snap["narratives"]:
        cur = current.get(n["id"])
        if cur is None:
            current[n["id"]] = {"stage": n["stage"], "since": n["since"], "seen": s}
            ch = n.get("recent_changes") or []
            if ch and ch[-1]["date"] == s:
                log.append({"session": s, "id": n["id"], "name": n["name"], "from": ch[-1]["from"], "to": n["stage"],
                            "expect": EXPECT.get(n["stage"], 0), "after": {}})
            continue
        if cur.get("seen") == s:
            if cur["stage"] != n["stage"] and log and log[-1]["id"] == n["id"] and log[-1]["session"] == s:
                log[-1]["to"] = n["stage"]
                cur["stage"] = n["stage"]
            continue
        if n["stage"] != cur["stage"]:
            log.append({"session": s, "id": n["id"], "name": n["name"], "from": cur["stage"], "to": n["stage"],
                        "expect": EXPECT.get(n["stage"], 0), "after": {}})
            cur.update({"stage": n["stage"], "since": s})
        cur["seen"] = s
    for e in log:
        nar = next((n for n in snap["narratives"] if n["id"] == e["id"]), None)
        if nar is None:
            continue
        line = nar["rel_line"]
        pos = line.index.searchsorted(pd.Timestamp(e["session"]))
        for h in (21, 63):
            if str(h) not in e["after"] and pos + h < len(line):
                e["after"][str(h)] = round(float(line.iloc[pos + h]) / float(line.iloc[pos]) - 1, 4)
    today = [e for e in log if e["session"] == s]
    head = f"【物語のステージ変化 {s.replace('-', '/')}・日本株】"
    body = ("\n".join(f"・{e['name']}：{e['from']}→{e['to']}" for e in today) if today else
            "ステージの変化なし（1か月の主役：" + "・".join(snap["leaders"]["1M"]["top"]) + "）")
    out = {
        "session": s, "build_session": session, "started": started,
        "narratives": [{k: v for k, v in n.items() if k not in ("rel_line", "index")} for n in snap["narratives"]],
        "sectors": snap["sectors"], "indices": snap["indices"], "leaders": snap["leaders"],
        "current": current, "log": log[-200:], "study": STUDY_JP,
        "note_text": head + "\n" + body + "\n※値動きだけで決めた分類で、売買の推奨ではありません。",
    }
    return _clean(out)


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
    print(json.dumps(compute(root), ensure_ascii=False)[:2000])
