"""Replay the deployed 1m Pine with the locked 15m SOXS bars and chart ledger."""

from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np
import pandas as pd

import study_step as study
from sealed import astra

HERE = Path(__file__).resolve().parent
PINE = HERE / "soxs_rest_and_go_v3.pine"
ENGINE = study.PREV.parent / "raw_rescan_20261211/pine/verify/replay_v3.cjs"
MS = 60_000
NS_PER_MS = 1_000_000


def fixture(folder):
    assert study.lock() == "57bba348586c"
    m = study.full("SOXS")
    x = study.full("SOXX")
    for sym, tape in [("SOXS", m), ("SOXX", x)]:
        frame = pd.DataFrame({k: getattr(tape, k) for k in "tohlcv"})
        frame = frame[frame.t >= study.JUL - 2 * 1440 * study.MIN].copy()
        frame.t = frame.t // NS_PER_MS
        frame.to_json(folder / f"{sym}.json", orient="values", double_precision=12)
    chart = astra.mk.chart(m)
    rank = astra.ranks(chart).slot
    chart["rank20"] = (rank * 20).round()
    chart["end"] = chart.index // NS_PER_MS
    chart[["end", "o", "h", "l", "close", "atr", "rank20"]].to_json(
        folder / "15m.json", orient="values", double_precision=12
    )
    ledger = pd.read_csv(HERE / "ledger.csv")
    for k, code in [(2, "slot"), (1, "plain")]:
        tr = ledger[(ledger.window == "H2") & (ledger["case"] == "chart") & (ledger.k == k)].copy()
        for key in ("entry_kst", "exit_kst", "atr_kst"):
            tr[key] = (
                pd.to_datetime(tr[key])
                .dt.tz_localize("Asia/Seoul")
                .dt.as_unit("ns")
                .astype("int64")
                // NS_PER_MS
            )
        tr = tr.rename(columns={"entry_kst": "start_kst", "exit_kst": "end_kst", "price": "sold"})
        cols = [
            "start_kst",
            "end_kst",
            "atr_kst",
            "paid",
            "sold",
            "reason",
            "width",
            "last_width",
            "rank",
        ]
        tr[cols].to_json(folder / f"{code}.json", orient="records", double_precision=12)
        print(code, len(tr), "chart entries", len(chart), "15m bars", flush=True)


def verify(folder, code, months):
    def read(key):
        return json.loads((folder / f"{key}.json").read_text(encoding="utf8"))

    refs = read(code)
    htf = np.asarray(read("15m"), dtype=float)
    bars = np.asarray([x[0] for x in read("SOXS")], dtype=np.int64)
    times = htf[:, 0].astype(np.int64)
    stats = dict(entries=0, wide=0, equal=0, minutes=0, stops=0, changes=0, crossovers=0)
    nav = [1.0]
    for month in months:
        result = read(f"{code}-{month}")
        # No position straddled these UTC month boundaries in the locked ledger.
        start = pd.Timestamp(2026, month, 1, tz="UTC")
        a, b = (p.value // NS_PER_MS for p in (start, start + pd.offsets.MonthBegin()))
        assert not result.get("pos")
        assert not any(r["start_kst"] < a < r["end_kst"] for r in refs)
        rows = [r for r in refs if a <= r["start_kst"] < b]
        assert len(rows) == len(result["actions"]), (code, month, rows, result["actions"])

        # Compare every minute, including the boundary minute and the last minute before it.
        minute, end, rank = np.asarray(result["ranks"], dtype=float).T
        np.testing.assert_array_equal(minute, bars[(bars >= a) & (bars < b)])
        idx = times.searchsorted(minute, side="right") - 1
        assert idx.min() >= 0 and (end <= minute).all()
        np.testing.assert_array_equal(end, times[idx])
        np.testing.assert_array_equal(rank, 5 * htf[idx, 6])
        stats["minutes"] += len(minute)

        stops, events = [], []
        for actual, ref in zip(result["actions"], rows):
            start_at, exit_at = ref["start_kst"], ref["end_kst"]
            for key in ("start_kst", "end_kst", "reason"):
                assert actual[key] == ref[key], (code, key, actual, ref)
            target = ref["paid"] * 1.02
            np.testing.assert_allclose(
                [actual["paid"], actual["sold"], actual["target"]],
                [ref["paid"], ref["sold"], target],
                atol=1e-7,
                rtol=0,
            )
            j = minute.searchsorted(start_at)
            assert end[j] == ref["atr_kst"] and rank[j] == round(ref["rank"] * 100)
            factor = 2 if code == "slot" and rank[j] >= 50 else 1
            stats["entries"] += 1
            stats["wide"] += factor == 2
            stats["equal"] += bool(rank[j] == 50)
            width = 8 * factor
            assert width / 100 == ref["width"]
            holding = (minute >= start_at) & (minute < exit_at)
            stats["crossovers"] += bool(np.any((rank[holding] >= 50) != (rank[j] >= 50)))
            for t in minute[holding].astype(np.int64):
                before = width
                if (t // MS + 540) % 1440 >= 480:
                    age = (t - start_at) // MS
                    width = factor * (4 if age >= 480 else 6 if age >= 180 else 8)
                if width != before and (t + MS < exit_at or ref["reason"] == "close"):
                    events.append(int(t))
                px = ref["paid"] * (1 - width / 100)
                stops.append([t, px, px, factor, target])
            assert width / 100 == ref["last_width"], (actual, ref, width)

        assert events == result["change"], (code, month, events, result["change"])
        np.testing.assert_allclose(result["stops"], stops, atol=1e-7, rtol=0)
        stats["changes"] += len(events)
        stats["stops"] += len(stops)
        nav.extend(nav[-1] * (1 + np.asarray(result["curve"]) / 100))
    print(code, stats, flush=True)
    if len(months) == 6:
        paths = pd.read_csv(HERE / "results.csv")
        k = 2 if code == "slot" else 1
        ref = paths[(paths.window == "H2") & (paths["case"] == "chart") & (paths.k == k)].iloc[0]
        assert stats["entries"] == ref.n
        assert stats["wide"] == (ref.high if k == 2 else 0)
        assert stats["equal"] > 0 and stats["crossovers"] > 0
        assert stats["minutes"] == len(
            bars[bars >= pd.Timestamp("2026-07-01", tz="UTC").value // NS_PER_MS]
        )
        drawdown = min(nav / np.maximum.accumulate(nav) - 1)
        np.testing.assert_allclose(
            [nav[-1] - 1, drawdown], [ref["cum"], ref.mdd], atol=1e-7, rtol=0
        )


def check_modes(folder):
    def output(code):
        return json.loads((folder / f"{code}-12.json").read_text(encoding="utf8"))

    # Deliberately omit the 15m warm-up. Every December entry must use the original ladder.
    cold, original = output("cold"), output("plain")
    assert all(rank is None for _, _, rank in cold["ranks"])
    for key in ("actions", "stops", "change", "curve"):
        assert cold[key] == original[key], key
    print("cold start", len(cold["actions"]), "original entries", flush=True)

    old = pd.read_csv(study.PREV.parent / "soxs_b50_july_20261214/results/ledger.csv")
    for mode in ("F8", "F0"):
        result = output(mode)
        assert not result["change"] and not result.get("pos")
        rows = old[
            (old.window == "h2") & (old.code == mode) & (old.start_kst >= "2026-12-01 09:00")
        ]
        # The archived study ends at the close of the 12/11 session.
        limit = pd.Timestamp("2026-12-11 20:00", tz="America/New_York").value // NS_PER_MS
        seen = [a for a in result["actions"] if a["start_kst"] < limit]
        assert len(seen) == len(rows) > 0
        for actual, ref in zip(seen, rows.itertuples()):
            for key in ("start_kst", "end_kst"):
                assert (
                    actual[key]
                    == pd.Timestamp(getattr(ref, key), tz="Asia/Seoul").value // NS_PER_MS
                )
            assert actual["reason"] == ref.reason
            np.testing.assert_allclose(
                [actual["paid"], actual["sold"], actual["target"]],
                [ref.paid, ref.sold, ref.paid * 1.02],
                atol=1e-7,
                rtol=0,
            )
        assert bool(result["stops"]) == (mode == "F8")
        for _, line, shown, factor, target in result["stops"]:
            assert factor == 1
            assert abs(line - target / 1.02 * 0.92) < 1e-7 and shown == line
        print(mode, len(seen), "unchanged through 12/11", flush=True)


def main():
    months = range(7, 13)
    with tempfile.TemporaryDirectory(prefix="soxs_slot_pine_") as temp:
        folder = Path(temp)
        fixture(folder)
        for code in ("slot", "plain"):
            for month in months:
                subprocess.run(["node", ENGINE, folder, code, str(month), PINE], check=True)
            verify(folder, code, months)
        for code in ("cold", "F8", "F0"):
            subprocess.run(["node", ENGINE, folder, code, "12", PINE], check=True)
        check_modes(folder)


if __name__ == "__main__":
    main()
