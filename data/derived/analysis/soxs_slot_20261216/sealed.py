"""One-time append for the external signals. Simulation reuses the sealed CSV offline."""

from pathlib import Path
import sys
import tempfile
import shutil
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
A, ROOT = HERE.parent, HERE.parents[3]
B, D = A / "soxs_atr_20261216", A / "astra_vol_20261216"
RAW = A / "raw_rescan_20261211"
R1 = RAW / "cands/p2_soxs_red_code"
TAIL = HERE / "tail.csv"
LOCK = HERE / "inputs_manifest.json"
sys.path[:0] = [str(B), str(D), str(ROOT)]
import study_atr as base  # noqa: E402
import model as astra  # noqa: E402
from gbrc import manifest  # noqa: E402

MIN, LAST, END = base.MIN, astra.LAST, base.END


def fetch():
    import requests

    if TAIL.exists() or LOCK.exists():
        raise FileExistsError("Sealed inputs already exist")
    start = LAST - (1440 + 1380) * MIN
    assert LAST <= pd.Timestamp.now(tz="UTC").value
    q = dict(
        symbols="SOXL,SOXX",
        timeframe="1Min",
        feed="sip",
        adjustment="split",
        start=pd.Timestamp(start, tz="UTC").isoformat(),
        end=pd.Timestamp(LAST - MIN, tz="UTC").isoformat(),
        limit=10000,
        sort="asc",
    )
    r = requests.get(astra.mk.URL, headers=astra.mk.keys(), params=q, timeout=45)
    r.raise_for_status()
    obj = r.json()
    assert not obj.get("next_page_token")
    tables = []
    for symbol in ("SOXL", "SOXX"):
        z = pd.DataFrame(obj["bars"][symbol])[list("tohlcvn")]
        z.t = pd.to_datetime(z.t, utc=True).dt.as_unit("ns").astype("int64")
        assert z.t.between(start, LAST - MIN).all() and (z.t.diff().dropna() > 0).all()
        assert (z.l.le(z[["o", "c"]].min(axis=1)) & z.h.ge(z[["o", "c"]].max(axis=1))).all()
        assert (z.l > 0).all() and z.t.max() == LAST - MIN
        print(symbol, len(z), z.t.min(), z.t.max())
        tables.append(z.assign(symbol=symbol))
    TAIL.write_bytes(pd.concat(tables).to_csv(index=False, lineterminator="\n").encode())


if __name__ == "__main__":
    fetch()


def lock():
    old, ag, ex, ast = base.OLD, base.AD, base.EXEC, base.AST
    red = A / "red_run_short_20261207"
    files = [
        HERE / "BRIEF.md",
        TAIL,
        ROOT / "gbrc/overfit.py",
        ROOT / "gbrc/manifest.py",
        B / "study_atr.py",
        B / "results.csv",
        B / "compare.py",
        D / "model.py",
        D / "dec15_close.csv",
        *(ag / (t + ".csv") for t in astra.TAIL),
        *(ag / name for name in ("market.py", "rules.py", "current_ledger.csv")),
        *(
            ast / name
            for name in (
                "minute.py",
                "signals.py",
                "sip.csv",
                "xnys.csv",
                "gpt-6.3-astra-indicator-soxs.pine",
            )
        ),
        *(ex / name for name in ("sources.py", "replay.py", "account.py", "results/ledger.csv")),
        old / "results/ledger.csv",
        A / "soxs_five_20261212/inputs.py",
        *(A / f"soxs_minute_run_20261211/cache/m1_{s}.parquet" for s in ("SOXS", "SOXL", "SOXX")),
        A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
        A / "soxs_early_low_hold_20261211/soxs_low_rebound.pine",
        *(
            red / "cache" / f
            for f in (
                "sip_5Min.parquet",
                "boats_5Min.parquet",
                "sip_5Min_live.parquet",
                "boats_5Min_live.parquet",
                "daily_yf.parquet",
            )
        ),
        red / "code/engine.py",
        red / "r1_soxs_v3.pine",
        *(R1 / name for name in ("market.py", "backtest.py", "config.py")),
        *(
            base.PINE / name
            for name in (
                "soxs_rest_and_go_v3.pine",
                "soxs_keeps_going_v3.pine",
                "soxl_kimchi_gap_v3.pine",
                "verify/soxs_rest_and_go_mirror.py",
            )
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="gbrc_slot_lock_") as tmpdir:
        tmp = Path(tmpdir)
        paths = []
        for src in files:
            dest = tmp / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".parquet":
                shutil.copyfile(src, dest)
            else:
                dest.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            paths.append(dest)
        with patch.object(manifest, "ROOT", tmp):
            if not LOCK.exists():
                manifest.write(
                    LOCK,
                    paths,
                    provider="Alpaca SIP + BOATS, XNYS, SOXX daily warm-up, archived Pine signals & engines. Text LF.",
                )
                LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
            state = manifest.verify(LOCK, tmp)
            assert manifest.build(paths)["combined_sha256"] == state["combined_sha256"]
    return manifest.sha12(state)


def extra(sym):
    if sym == "SOXS":
        return pd.concat(
            [*(base.read(base.AD / (f + ".csv")) for f in astra.TAIL), base.read(D / "dec15_close.csv")],
            ignore_index=True,
        )
    return base.read(TAIL).loc[lambda x: x.symbol == sym]


def full(sym):
    if sym == "SOXS":
        return astra.tape()
    return astra.mk.extend(base.prior.tape(sym), extra(sym))
