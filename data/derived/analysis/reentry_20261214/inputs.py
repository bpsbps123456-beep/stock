"""Read the exact frozen market snapshot used by the preceding Pine audit."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "escape_audit_20261214"
sys.path.insert(0, str(STUDY))
from sources import BARS, RAW, START, END, MANIFEST, members, verify, manifest
from signals import calendar, day_frame, regular, cash_intraday

LOCK = HERE / "inputs_manifest.json"
OUT = HERE / "results"
CACHE = Path(tempfile.gettempdir()) / "reentry_eval_20261214"


def validate():
    key = verify()
    old = json.loads(MANIFEST.read_text(encoding="utf8"))
    paths = [RAW / q["path"] for q in old["files"]]
    if not LOCK.exists():
        prior = manifest.ROOT
        try:
            manifest.ROOT = RAW
            manifest.write(LOCK, paths, provider="Alpaca SIP split · XNYS · 12/10 Pine and annual universe · escape_audit_20261214")
        finally:
            manifest.ROOT = prior
    new = manifest.verify(LOCK, RAW)
    assert new["files"] == old["files"]
    assert key == manifest.sha12(new) == "657367aa412e"
    return key


def intraday(z, b):
    z = cash_intraday(z, b)
    # Missing bars do not count as passed conditions. The final hour follows early closes.
    for t in (570, 580, 585, 590):
        part = b.loc[b.minute.eq(t)].set_index("date")
        z[f"p{t}"] = part.Open
        if t == 580:
            z["last15"] = part.Close
    opening = b[b.minute.lt(585)].groupby("date")
    z["opening_bars"] = opening.size()
    z["low15"] = opening.Low.min()
    z["post45"] = b.loc[b.minute.ge(585)].groupby("date").Low.min()
    z["last_hour"] = b[b.minute.eq(b.end-60)].set_index("date").Open
    z["volume"] = b.groupby("date").Volume.sum(min_count=1)
    return z


def features(z):
    c, h, l = z.c, z.h, z.l
    z["a10"] = c.ewm(span=10, adjust=False).mean()
    z["a20"] = c.ewm(span=20, adjust=False).mean()
    z["up20"] = z.a20.gt(z.a20.shift(5))
    z["vol20"] = z.volume.rolling(20).mean().shift()
    z["strength5"] = c/c.shift(5)-1
    z["top5"] = h.rolling(5).max().shift()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    z["atr"] = tr.rolling(14).mean().shift()
    return z


def build():
    raw = pd.read_parquet(RAW / "daily.parquet")
    names, cal, rows = members(), calendar(), []
    for sym, g in raw.groupby("sym"):
        z = day_frame(sym,names[sym],g,cal)
        bars = regular(pd.read_parquet(BARS / f"{sym}.parquet"),cal)
        tab = features(intraday(z, bars))
        rows.append(tab.loc[START:END].reset_index())
    data = pd.concat(rows,ignore_index=True)
    cols = ["sym","group","date","o","h","l","c","pos","first_prev","after","red","green","orange",
            "a10","a20","up20","vol20","strength5","top5","atr","volume","last_hour",
            "opening_bars","p570","p575","p580","p585","p590","p595","last15","low15","post45"]
    data = data[cols].copy()
    assert len(data) == 161*238
    assert data[["o","h","l","c","green","red","orange","atr","vol20"]].notna().all().all()
    assert data.pos.eq(data.groupby("sym").after.shift()).groupby(data.sym).sum().eq(237).all()
    return data


def load(rebuild=False):
    key = validate()
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not CACHE.resolve().is_relative_to(HERE.parents[3])
    name = CACHE / "features.parquet"
    proof = CACHE / "features.sha256"
    # Cache is only an acceleration of the deterministic lower timeframe aggregation.
    def fingerprint():
        h = hashlib.sha256(key.encode())
        for file in (Path(__file__), STUDY/"sources.py", STUDY/"signals.py", name):
            h.update(file.read_bytes())
        return h.hexdigest()
    if not rebuild and name.is_file() and proof.is_file() and fingerprint() == proof.read_text():
        return pd.read_parquet(name)
    table = build()
    table.to_parquet(name,index=False)
    proof.write_text(fingerprint(),encoding="ascii")
    return table


def write(frame, name):
    OUT.mkdir(exist_ok=True)
    path = OUT / (name+".csv")
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
    assert path.stat().st_size < 10_000_000


if __name__ == "__main__":
    x = load(rebuild=True)
    print(x.shape, x.date.min(), x.date.max())
    print(x.loc[x.date.ge("2026-07-01"),["last_hour","p575","p580","p585","p590","p595"]].isna().sum())
