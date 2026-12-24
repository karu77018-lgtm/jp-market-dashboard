"""Margin balances (JPX), JGB yields (MOF) -> cache. Local only; none of the raw files are committed.

usage: python3 tools/fetch_extra.py
JPX keeps only the last five daily files, so older daily CSVs come from the user's Drive folder (margin-YYYY-MM-DD.csv.gz).
"""
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CACHE = Path(os.environ.get("JP_CACHE", Path.home() / "jp-cache"))
J, M = CACHE / "jpx", CACHE / "margin"
JPX, PAGE = "https://www.jpx.co.jp", "/markets/statistics-equities/margin/%s.html"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
        return r.read()


def main():
    J.mkdir(parents=True, exist_ok=True), M.mkdir(parents=True, exist_ok=True)
    links = []
    for p, pat in (("05", r"_mtgk\.xls|_mtcurrent_hist\.xlsx"), ("04", r"_mtcurrent\.xlsx"), ("01", r"_mtall\.pdf")):
        html = get(JPX + PAGE % p).decode("utf-8", "ignore")
        links += [h for h in dict.fromkeys(re.findall(r'href="([^"]+)"', html)) if re.search("(" + pat + ")$", h)]
    for h in links:
        f = J / h.rsplit("/", 1)[1]
        if not f.exists():
            f.write_bytes(get(JPX + h))
            time.sleep(1)
        if f.suffix == ".pdf":
            d = f.name[:8]
            out = M / f"margin-{d[:4]}-{d[4:6]}-{d[6:]}.csv"
            if not out.with_suffix(".csv.gz").exists():
                subprocess.run([sys.executable, str(Path(__file__).parent / "parse_mtall.py"), str(f), str(out)], check=True)
                subprocess.run(["gzip", "-f", str(out)], check=True)
    mof = "https://www.mof.go.jp/jgbs/reference/interest_rate/"
    (J / "jgb_all.csv").write_bytes(get(mof + "data/jgbcm_all.csv"))
    (J / "jgb_cur.csv").write_bytes(get(mof + "jgbcm.csv"))
    print("extra ok", sorted(x.name for x in M.glob("*.gz"))[-3:])


if __name__ == "__main__":
    main()
