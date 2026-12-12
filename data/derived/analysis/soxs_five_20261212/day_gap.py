"""오늘도 간다·속지마 8개 고정 설정. py -B day_gap.py <SIP 증분을 둔 임시 폴더>"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "raw_rescan_20261211/pine/verify"))
import soxl_kimchi_gap_mirror as M  # noqa: E402
from three_rules import DAY, GAP, EXPECT, manifest, stamp  # noqa: E402

START, HALF = stamp("2026-01-02"), stamp("2026-07-01")
PRIOR, END = stamp("2026-12-10 20:00"), stamp("2026-12-11 20:00")
COLUMNS = ["rule", "variant", "entry", "exit", "entry_px", "ret", "reason"]


def day_ledgers(folder):
    inputs = manifest.verify(DAY.MANIFEST)
    inputs["files"].append({"path": folder / "SOXS.parquet"})
    with patch.object(DAY, "END", "2026-12-11"):
        days, _, excluded = DAY.load_sessions(inputs)
    # 장 마감 때만 알 수 있는 '당일 300봉 이상'으로 신호를 선별하지 않는다.
    # 달력상 반일장 외에 빠진 날이 있으면 연구 전체를 중지한다.
    missing = [(date, why) for date, why in excluded if date >= "2026-01-02" and why != "half_day"]
    if missing or days.index[-1] != pd.Timestamp("2026-12-11"):
        raise ValueError(f"정규장 자료 누락 {missing}")
    for variant, length, threshold in (("base", 5, 0), ("sma3", 3, 0), ("sma7", 7, 0), ("plus05", 5, .005)):
        # 직전 완전 정규장까지의 종가만 사용한다. 2025년은 평균 준비에만 사용한다.
        cfg = dict(lookback=length, threshold=threshold, exit_et="close")
        tr = DAY.trades_for(days, "sma", cfg).loc["2026-01-02":]
        yield pd.DataFrame(dict(rule="day", variant=variant,
                                entry=tr.entry_ts.dt.as_unit("ns").astype("int64"),
                                exit=tr.exit_ts.dt.as_unit("ns").astype("int64"),
                                entry_px=tr.entry_price, ret=tr["return"], reason="close"))


def gap_ledgers(folder):
    manifest.verify(GAP.CANDS / "soxl-pre-gap3-soxs-0945/inputs_manifest.json")

    def bars(sym, delta):
        # SOXL 증분의 겹치는 12/10은 기존 연구 입력을 유지한다.
        original = M.load_bars(sym, delta)
        extra = M.read_bars(folder / f"{sym}.parquet").loc["2026-12-11":"2026-12-11"]
        if extra.empty or extra.index.has_duplicates:
            raise ValueError(f"{sym} 12/11 증분 오류")
        return pd.concat([original, extra], verify_integrity=True)

    soxs, soxl = bars("SOXS", GAP.DELTA_SOXS), bars("SOXL", GAP.DELTA_SOXL)
    for variant, pct, when in (("base", 3, "09:45"), ("gap5", 5, "09:45"),
                               ("late", 3, "09:59"), ("late5", 5, "09:59")):
        # 기존 연구는 양쪽 청산 봉 존재를 진입 필터에 썼다. Pine 미러는
        # 08:59 판정과 두 종목의 09:00 실제 봉까지만 확인하고 진입한다.
        run = M.mirror(soxs, soxl, gap_pct=pct, exit_min=GAP.minute(when) - 1,
                       count_from=pd.Timestamp(GAP.YEAR_START, tz=GAP.ET))
        if run.entry_price is not None:
            raise ValueError(f"{variant} 시간 청산 누락")
        tr = pd.DataFrame(run.trades).rename(columns={"entry_ns": "entry", "exit_ns": "exit"})
        tr["reason"] = np.where(tr.reason == "시간 청산", "time", "next_open")
        yield tr.assign(rule="gap", variant=variant)[COLUMNS]


def main(folder):
    rows = pd.concat([*day_ledgers(folder), *gap_ledgers(folder)], ignore_index=True)
    # 두 규칙 모두 당일 청산이므로 반기를 넘는 거래가 없어야 한다.
    if not ((START <= rows.entry) & (rows.entry < rows.exit) & (rows.exit <= END)
            & ((rows.entry < HALF) == (rows.exit < HALF))).all():
        raise ValueError("원장 시각 또는 반기 경계 오류")
    for rule, key in (("day", "sma5"), ("gap", "gap3")):
        old = rows[(rows.rule == rule) & (rows.variant == "base") & (rows.entry >= HALF) & (rows.exit <= PRIOR)]
        size, expected = EXPECT[key]
        cum = (1 + old.ret).prod() - 1
        if len(old) != size or abs(cum - expected) > 1e-10:
            raise ValueError(f"{rule} 기존 원장 재현 실패 {len(old)}건 {cum:.8%}")
        print(f"{rule} 7/1~12/10 {len(old)}건 {cum:.8%}")
    rows[COLUMNS].to_csv(folder / "day_gap.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
