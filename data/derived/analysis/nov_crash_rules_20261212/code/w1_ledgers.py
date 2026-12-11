"""SOXS 분봉 7개와 SOXS 안죽었다 기본값을 재현하고 진입 시각으로 자른다.

실행: py -B data/derived/analysis/nov_crash_rules_20261212/code/w1_ledgers.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANDS = ROOT.parent / "raw_rescan_20261211/cands"
LOW = ROOT.parent / "soxs_early_low_hold_20261211"
RESULTS = ROOT / "results"
REPO = ROOT.parents[3]
ET, KST = "America/New_York", "Asia/Seoul"

NAMES = {
    "soxs-minute-pullback-b50": "SOXS 쉬었다 간다 (B50)",
    "soxs-minute-b2": "SOXS 3분 하락·SOXX 20일선 아래 (B2)",
    "soxs-minute-a100": "SOXS 2분 눌림·SOXX 20일선 위 (A100)",
    "soxs-open-reclaim": "SOXS 5% 하락 뒤 시가 회복",
    "soxs-drop5-rebound4-bracket": "SOXS 5% 하락 뒤 4% 반등",
    "soxs-three-green-next-close": "SOXS 2분 양봉 3개 (U2)",
    "soxs-three-red-kst-close": "SOXS 1분 음봉 3개 (U1)",
    "soxs-low-rebound-default": "SOXS 안죽었다",
}
LOW_ID = "soxs-low-rebound-default"
FIELDS = ("entry_et", "entry_kst", "exit_et", "exit_kst", "entry_px", "exit_px", "ret", "entry_session", "exit_reason")
EXIT_REASONS = {1: "목표", 2: "손절"}


def stamp(date):
    return pd.Timestamp(date, tz=ET).value


JUL = stamp("2026-07-01")
OCT = stamp("2026-10-01")
NOV = stamp("2026-11-01")
DEC = stamp("2026-12-01")
CRASH = stamp("2026-10-29 16:00")
RECENT = stamp("2026-11-20 16:00")


def local(ns, zone=ET):
    return pd.Timestamp(int(ns), tz="UTC").tz_convert(zone)


def entry_session(ns):
    t = local(ns)
    hm = t.hour * 60 + t.minute
    if 570 <= hm < 960:
        return "정규장"
    if 240 <= hm < 570:
        return "프리장"
    if 960 <= hm < 1200:
        return "애프터"
    return "주간거래"


def compounded(returns):
    return float(np.prod(1.0 + returns) - 1.0)


def stats(ledger):
    r = ledger.ret.to_numpy()
    equity = np.r_[1.0, np.cumprod(1.0 + r)]
    return dict(n=len(r), cum=float(equity[-1] - 1.0),
                win=float(np.mean(r > 0)) if len(r) else None,
                mean=float(r.mean()) if len(r) else None,
                worst=float(r.min()) if len(r) else None,
                best=float(r.max()) if len(r) else None,
                cum_ex_best=compounded(np.delete(r, r.argmax())) if len(r) else 0.0,
                mdd=float(np.min(equity / np.maximum.accumulate(equity) - 1.0)),
                kst_entries=sum(local(e, KST).hour >= 8 for e in ledger.entry))


def pick(ledger, start, end):
    return ledger.loc[(ledger.entry >= start) & (ledger.entry < end)]


def comparison(expected, got):
    return dict(expected_n=expected["n"], expected_cum=expected["cum"],
                got_n=got["n"], got_cum=got["cum"],
                match=expected["n"] == got["n"] and abs(expected["cum"] - got["cum"]) <= 1e-9)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def low_ledgers(vol, sim, temp):
    hd = vol.Hd
    hd.check_manifest()
    # hold.load()는 원래 캐시에 쓰므로 같은 병합을 로컬 임시 파일에 재현한다.
    bars = pd.concat([pd.read_parquet(path) for path in hd.SRC], ignore_index=True)
    bars = bars.sort_values("start").drop_duplicates(["start", "feed"], keep="first").reset_index(drop=True)
    hd.COMBINED = temp / "soxs.parquet"
    bars.to_parquet(hd.COMBINED)
    hd.S.CACHE = hd.COMBINED
    hd.S.END = pd.Timestamp("2026-12-10")
    hd.EXAMPLE = "2026-12-11"  # 12/10 진입의 기한만 계산하며 12/11 봉은 사용하지 않는다.
    regular = hd.S.load()
    hd.add_exits(regular, bars)
    minute, sessions = vol.bars(), vol.sessions()
    vol.session_prices(sessions, minute)
    choices = {"sma20_up": [], "none": []}
    hd.LAST = "2026-12-10"
    for day, index, px, low in vol.detect(regular, 0.07, 120, "reg", None):
        entry = int(regular["open_ns"][day]) + index * vol.MIN
        path = vol.path(regular, minute, sessions, day, index)
        ret, exit_ns, _ = vol.exits(path, px)["C1", 0.02, 0.10, "reg"]
        exit_px = px * (1.0 + ret)
        if not np.isfinite(ret) or exit_ns >= sim.END:
            exit_ns, ret, exit_px, reason = sim.PENDING, np.nan, np.nan, "미청산"
        elif exit_ns == path["c1_t"]:
            reason = "다음 날 정규장 종가"
        else:
            reason = "목표" if ret > 0.0 else "손절"
        row = (entry, exit_ns, px, exit_px, ret, reason)
        choices["none"].append(row)
        if entry < stamp("2026-12-10") and vol.day_features(regular, sessions, day, low, px)["sma20_up"]:
            choices["sma20_up"].append(row)

    frames = {}
    for filt, trades in choices.items():
        frame = pd.DataFrame(trades, columns=("entry", "exit", "entry_px", "exit_px", "ret", "exit_reason"))
        frames[filt] = frame.loc[vol.kept_ns(frame.entry, frame.exit)]
    return frames["sma20_up"], frames["none"]


def summarize(rule, family, ledger, reference, orders, check, notes, sim, last_px):
    complete = ledger.loc[ledger.exit != sim.PENDING]
    open_rows = ledger.loc[ledger.exit == sim.PENDING]
    if (complete.exit < complete.entry).any() or (ledger.entry.to_numpy()[1:] < ledger.exit.to_numpy()[:-1]).any():
        raise ValueError(f"{rule}: 원장 시각 순서 또는 한 자리 회계 불일치")
    if not check["match"]:
        delta_n = check["got_n"] - check["expected_n"]
        delta_cum = check["got_cum"] - check["expected_cum"]
        notes.append(f"재현 관문 불일치. 거래 수 차이 {delta_n:+d}, 누적 차이 {delta_cum:+.12g}.")
    total = pick(complete, CRASH, sim.END)
    windows = {"crash": stats(pick(total, CRASH, RECENT)),
               "recent": stats(pick(total, RECENT, sim.END)),
               "crash_recent": stats(total)}
    windows["crash_recent"]["costs"] = {str(c): compounded((1.0 + total.ret.to_numpy()) * (1 - c) / (1 + c) - 1)
                                        for c in (0.001, 0.0025)}
    eligible = check["match"] and all(windows[w]["n"] >= 3 and windows[w]["cum"] > 0 for w in ("crash", "recent"))
    open_at_end = [dict(entry_et=local(t.entry).isoformat(), entry_kst=local(t.entry, KST).isoformat(),
                        entry_px=t.entry_px, last_px=last_px, mtm=last_px / t.entry_px - 1.0)
                   for t in open_rows.itertuples()]
    result = dict(id=rule, name_kr=NAMES[rule], family=family, worker="w1", data_end=local(sim.END).isoformat(),
                  baseline_check=check, windows=windows, open_at_end=open_at_end, reference=reference,
                  implementable_kst=orders, eligible=eligible, notes=notes)

    with (RESULTS / "ledgers" / f"{rule}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for t in total.itertuples():
            writer.writerow((local(t.entry).isoformat(), local(t.entry, KST).isoformat(), local(t.exit).isoformat(),
                             local(t.exit, KST).isoformat(), format(t.entry_px, ".15g"), format(t.exit_px, ".15g"),
                             t.ret, entry_session(t.entry), t.exit_reason))
    write_json(RESULTS / f"{rule}.json", result)
    return result


def run(temp):
    sys.path.insert(0, str(CANDS / "p2_soxs_min_code"))
    sys.path.insert(0, str(LOW / "code"))
    import simulation as sim
    import vol
    from gbrc import manifest

    (RESULTS / "ledgers").mkdir(parents=True, exist_ok=True)
    sources = {rule: read_json(CANDS / rule / "results/result.json") for rule in sim.CANDIDATES}
    for rule in sources:
        manifest.verify(CANDS / rule / "inputs_manifest.json", REPO)
    study = sim.Research()
    last_bar = np.flatnonzero(study.minute["ns"] < sim.END)[-1]
    assert study.minute["ns"][last_bar] + sim.MIN == sim.END
    last_px = float(study.minute["c"][last_bar])
    rows = []
    for rule, original in sources.items():
        spec = sim.CANDIDATES[rule]
        ledger = sim.choose(study.run(spec, spec["base"]), JUL, sim.END).copy()
        baseline = original["baseline_rule_metrics"]
        got = stats(ledger.loc[ledger.exit != sim.PENDING])
        check = comparison(baseline, got)
        deadline = {"C1": "진입 뒤 둘째 정규장 종가", "KEND": "한국 자정 마지막 실행봉", "close": "당일 정규장 종가"}
        ledger["exit_px"] = ledger.entry_px * (1.0 + ledger.ret)
        ledger["exit_reason"] = ledger.kind.map(EXIT_REASONS).fillna(deadline[spec["base"]["deadline"]])
        ref = {"nov_calendar": original["monthly"]["2026-11"], "main": baseline,
               "q4": baseline["q4"], "h1": baseline["h1"]}
        notes = ["7/1부터 한 자리로 돌린 뒤 진입 ET로 구간을 나눴다. 비용 본값은 0%다."]
        if spec["label"] in ("B2", "A100#8"):
            notes.append("SOXX 맥락 자료가 12/9 종가까지만 있어 12/10 16:00 ET부터 신규 신호를 제외했다.")
        rows.append(summarize(rule, "p2_soxs_min", ledger, ref, original["implementable_kst"], check, notes, sim, last_px))

    baseline, default = low_ledgers(vol, sim, temp)
    expected = read_json(LOW / "results/vol.json")["best"]
    assert expected["name"] == "reg_W120_X7|C1_T2_S10_reg|sma20_up"
    check = comparison(expected, stats(baseline.loc[baseline.exit != sim.PENDING]))
    complete = default.loc[default.exit != sim.PENDING]
    ref = dict(main=stats(complete), q4=stats(pick(complete, OCT, sim.END)),
               nov_calendar=stats(pick(complete, NOV, DEC)), h1=None)
    orders = dict(entries_in_kst_hours=sum(local(e, KST).hour >= 8 for e in default.entry), total_entries=len(default),
                  note="정규장 신호 일부는 한국 자정 뒤에 발생한다. 한국 새벽의 기한 청산은 종가 경매 주문 지원이 필요하다.")
    notes = ["재현 관문은 7/1~12/9 진입의 연구 1위(20일선 위) 원장이다. 보고서의 반올림 전 값을 비교했다.",
             "구간 성적은 필터를 끄고 12/10 진입까지 포함한 현재 지표 기본값이다. 상반기는 원 연구에 수치가 없다.",
             "정규장만 감시하고, 같은 봉에 목표·손절이 함께 닿으면 손절로 처리했다. 장중 청산 시각은 연구 원장과 같은 체결 봉 시작 시각이다."]
    rows.append(summarize(LOW_ID, "soxs_early_low_hold_20261211", default, ref, orders, check, notes, sim, last_px))

    ranks = sorted((row for row in rows if row["eligible"]), key=lambda row: row["windows"]["crash_recent"]["cum"], reverse=True)
    winner = ranks[0]["id"] if ranks else None
    summary = dict(worker="w1", data_end=local(sim.END).isoformat(), configs_tested=len(rows), winner=winner,
                   eligible_rank=[row["id"] for row in ranks],
                   rules=[{key: row[key] for key in ("id", "name_kr", "baseline_check", "windows", "eligible")} for row in rows])
    write_json(RESULTS / "w1_summary.json", summary)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix="gbrc-nov-crash-w1-") as work:
        temp = Path(work)
        os.environ["NUMBA_CACHE_DIR"] = str(temp / "numba")
        run(temp)
