"""SOXS v3 차트 재생. 한국 시간 손절선, 시가 이탈, 청산 및 표시·알림을 저장된 원장에 대조한다."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from check_v2 import ANALYSIS, HERE, JUL, MIN, STUDY, check_bundle, sources

REF = ANALYSIS / "soxs_b50_july_20261214/results"
MS = 60_000
# 연구는 04:00 ET SIP 개장 봉을 보정하고 지표는 차트의 고가를 쓴다.
EARLY = {"2026-10-23 16:49", "2026-11-18 17:15"}


def fixture(raw, folder):
    sys.path.insert(0, str(STUDY))
    import sources as frozen

    listing = frozen.manifest.verify(STUDY / "inputs_manifest.json", raw)
    print("분봉 해시", frozen.manifest.sha12(listing), flush=True)
    for sym in ("SOXS", "SOXX"):
        df = frozen.read_minutes(sym, raw)
        df["ts"] = df.start.dt.as_unit("ns").astype("int64") // 1_000_000
        mask = (df.ts >= (JUL - 1440 * MIN) // 1_000_000) & (df.ts < frozen.END // 1_000_000)
        frame = df.loc[mask, ["ts", "open", "high", "low", "close", "volume"]]
        frame.to_json(folder / f"{sym}.json", orient="values", double_precision=12)
    ledger = pd.read_csv(REF / "ledger.csv")
    for code in ("T8a180", "F8", "F0"):
        rows = ledger[(ledger.window == "h2") & (ledger.code == code) & ledger.ret.notna()].copy()
        for key in ("start_kst", "end_kst"):
            series = pd.to_datetime(rows[key]).dt.tz_localize("Asia/Seoul").dt
            rows[key] = series.as_unit("ns").astype("int64") // 1_000_000
        cols = ["start_kst", "end_kst", "paid", "sold", "reason", "width"]
        rows[cols].to_json(folder / f"{code}.json", orient="records", double_precision=12)


def local(t):
    return pd.Timestamp(t, unit="ms", tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M")


def check(folder, code, months):
    def read(key):
        return json.loads((folder / f"{key}.json").read_text(encoding="utf8"))

    expected = read(code)
    bars = np.array([x[0] for x in read("SOXS")])
    returns = [1.0]
    count = levels = changes = 0
    early = []
    for month in months:
        # UTC 월 경계에 보유가 없어서 한 달씩 재생할 수 있다. 1일 준비 후 성과를 이어 붙인다.
        data = read(f"{code}-{month}")
        assert not data.get("pos")
        left = pd.Timestamp(2026, month, 1, tz="UTC")
        begin, end = [t.value // 1_000_000 for t in (left, left + pd.offsets.MonthBegin())]
        assert not any(e["start_kst"] < begin < e["end_kst"] for e in expected)
        ref = [e for e in expected if begin <= e["start_kst"] < end]
        assert len(ref) == len(data["actions"]), (code, month, len(ref), len(data["actions"]))
        lines, events = [], []
        for e, seen in zip(ref, data["actions"]):
            t = e["start_kst"]
            assert seen["start_kst"] == t and seen["reason"] == e["reason"], (e, seen)
            np.testing.assert_allclose([seen["paid"], seen["sold"]], [e["paid"], e["sold"]], atol=1e-7, rtol=0)
            if seen["end_kst"] != e["end_kst"]:
                assert local(t) in EARLY and seen["end_kst"] == e["end_kst"] - MS and e["reason"] == "target"
                early.append(local(t))
            count += 1
            if code == "F0":
                continue
            width = 8
            for s in bars[bars.searchsorted(t):bars.searchsorted(seen["end_kst"])]:
                old = width
                if code == "T8a180" and (s // MS + 540) % 1440 >= 480:
                    width = 4 if s - t >= 480 * MS else 6 if s - t >= 180 * MS else 8
                if width != old and s + MS < seen["end_kst"]:
                    events.append(int(s))
                line = e["paid"] * (1 - width / 100)
                lines.append((int(s), line, line))
            assert e["width"] == width, e
        assert events == data["change"], (events, data["change"])
        np.testing.assert_allclose(data["stops"], lines, atol=1e-7, rtol=0)
        changes += len(events)
        levels += len(lines)
        returns.extend(returns[-1] * (1 + np.asarray(data["curve"]) / 100))
    stats = pd.read_csv(REF / "accounts.csv").query("window == 'h2' and code == @code").iloc[0]
    if code == "T8a180":
        dd = min(returns / np.maximum.accumulate(returns) - 1)
        assert count == stats.n and set(early) == EARLY
        np.testing.assert_allclose([returns[-1] - 1, dd], [stats["cum"], stats.mdd], atol=1e-7, rtol=0)
        print(f"누적 {returns[-1]-1:+.2%} · 평가 최대낙폭 {dd:.2%} · 목표 1분 빠름 {early}")
    print(code, "거래", count, "손절선", levels, "변경 알림 조건", changes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    check_bundle(sources())
    with tempfile.TemporaryDirectory(prefix="pine_b50_") as root:
        folder = Path(root)
        fixture(args.raw, folder)
        for code, months in (("T8a180", range(7, 13)), ("F8", [12]), ("F0", [12])):
            for m in months:
                subprocess.run(["node", str(HERE / "replay_v3.cjs"), str(folder), code, str(m)], check=True)
            check(folder, code, months)
