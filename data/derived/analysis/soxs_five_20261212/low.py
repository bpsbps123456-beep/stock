"""SOXS 안죽었다 4개 고정 조합. py -B low.py <SIP 증분을 둔 임시 폴더>"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "soxs_early_low_hold_20261211" / "code"))
import vol as V  # noqa: E402

H = V.Hd
HALF = V.et_ns("2026-07-01", "00:00")
PRIOR = V.et_ns("2026-12-10", "20:00")
END = V.et_ns("2026-12-11", "20:00")
PENDING = np.iinfo(np.int64).max
COLUMNS = ["rule", "variant", "entry", "exit", "entry_px", "ret", "reason"]


def load(folder, scratch):
    H.check_manifest()
    delta = pd.read_parquet(folder / "SOXS.parquet")
    ns = delta.start.dt.as_unit("ns").astype("int64")
    delta = delta.loc[(delta.feed == "sip") & (ns >= PRIOR) & (ns < END)]
    bars = pd.concat([*(pd.read_parquet(p) for p in H.SRC), delta], ignore_index=True)
    bars = bars.sort_values("start").reset_index(drop=True)
    if delta.empty or bars.duplicated(["start", "feed"]).any():
        raise ValueError("SOXS 증분 누락 또는 중복 봉")
    # 정본의 적재·청산 계산을 그대로 쓰되, 공유 캐시에 쓰지 않는다.
    H.COMBINED = H.S.CACHE = scratch / "low.parquet"
    bars.to_parquet(H.COMBINED)
    H.START, H.LAST = "2026-01-02", "2026-12-11"
    H.S.END = pd.Timestamp(H.LAST)
    H.EXAMPLE = "2026-12-14"  # 마지막 진입의 다음 거래일 기한만 구한다.
    days = H.S.load()
    if days["dates"][-1] != H.S.END:
        raise ValueError("12/11 정규장 분봉 부족")
    H.add_exits(days, bars)
    minute, sessions = V.bars(), V.sessions()
    V.session_prices(sessions, minute)
    return days, minute, sessions


def events(days, minute, sessions):
    # vol.detect의 정규장 분기. 분봉이 비어도 첫 확정 시각과 실제 진입 시각을 따로 확인한다.
    ev = H.detect(days, 0.07, 120)
    for day, sig, j, px, low in zip(*(ev[k] for k in ("day", "sig", "j", "p0", "low"))):
        opened = int(days["open_ns"][day])
        confirm = opened + (int(sig) + 1) * V.MIN
        entry = opened + int(j) * V.MIN
        kst = all(pd.Timestamp(t, tz="UTC").tz_convert(H.KST).hour >= 8 for t in (confirm, entry))
        sma = V.day_features(days, sessions, day, low, px)["sma20_up"]
        path = V.path(days, minute, sessions, day, j)
        ret, hit, _ = V.exits(path, px)["C1", 0.02, 0.10, "reg"]
        # 정규장 분봉은 마감 시각, 종가 경매는 단일 시점 체결이다.
        exit_ns = hit if hit in (path["c0_t"], path["c1_t"]) else hit + V.MIN
        if exit_ns > END:
            exit_ns, ret, reason = PENDING, np.nan, "open"
        elif not np.isfinite(ret):
            raise ValueError(f"기한 내 청산가 누락 {entry}")
        else:
            reason = "close" if hit == path["c1_t"] else ("target" if ret > 0 else "stop")
        yield entry, exit_ns, px, ret, reason, sma, kst


def ledger(rows):
    data = pd.DataFrame(rows, columns=COLUMNS[2:] + ["sma20", "kst"])
    out = []
    for variant, ok in (("base", data.index >= 0), ("sma20", data.sma20),
                        ("kst", data.kst), ("both", data.sma20 & data.kst)):
        for period in (data.entry < HALF, data.entry >= HALF):
            # 시간·추세 조건을 먼저 걸고 각 반기마다 빈 자리로 시작한다.
            df = data.loc[ok & period]
            # 직전 체결 봉이 닫힌 시각의 다음 봉 시가 진입도 허용한다.
            df = df.loc[V.kept_ns(df.entry, df.exit - 1)]
            df = df.loc[(df.entry >= HALF) | (df.exit < HALF)]
            out.append(df.assign(rule="low", variant=variant)[COLUMNS])
    return pd.concat(out, ignore_index=True)


def main(folder):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        df = ledger(events(*load(folder, Path(tmp))))
    prior = df.loc[(df.variant == "base") & (df.entry >= HALF) & (df.exit <= PRIOR)]
    cum = (1 + prior.ret).prod() - 1
    if len(prior) != 55 or abs(cum - 1.0823759069736676) > 1e-10:
        raise ValueError(f"안죽었다 기존 기본 원장 재현 실패 {len(prior)}건 {cum:.8%}")
    print(f"low 7/1~12/10 {len(prior)}건 {cum:.8%}")
    df.to_csv(folder / "low.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
