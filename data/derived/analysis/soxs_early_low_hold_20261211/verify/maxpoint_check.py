"""maxpoint 독립 재계산(2026-12-11). hold.py·raw.py·maxpoint.py를 불러오지 않고 BRIEF.md §3 정의대로 사건을 다시 만든다.

- 자료: cache/m1_SOXS_combined.parquet, feed == "sip"만. 정규장·반일장은 exchange_calendars XNYS.
- 사건: 09:30부터 달리는 저점, 저점 봉(처음 나온 봉)이 첫 W분 안, 종가 ≥ 달리는 저점 × (1 + X)인 첫 봉(하루 한 건).
  진입 = 신호 봉 다음 실제 정규장 1분봉 시가(신호 봉 ≤ 15:58, 진입 봉은 종가 전). 15:59 신호는 그날 매매 없음.
- 청산: C0 그날 종가 경매가(종가 시각 시작 봉 시가, 없으면 마지막 정규장 봉 종가) / A0 종가 뒤 20:00 ET 전 시작 마지막 봉 종가(없으면 C0)
  / O1 다음 세션 첫 정규장 봉 시가 / C1 다음 세션 종가 경매가.
- 진입일 2026-07-01~12-09, 반일장 제외. 한 자리: C1 거래는 다음 세션 신호를 막는다(다른 청산은 겹치지 않음).
- 격자 전체(X 1~12% 0.5% 간격 23 × W 60·90·120 × 청산 4 = 276)를 다시 계산해 maxpoint_grid.csv와 비교하고,
  같은 일별 수익 행렬로 gbrc.overfit.report_line을 다시 돌려 maxpoint.json의 overfit 줄과 맞춘다.
py data/derived/analysis/soxs_early_low_hold_20261211/verify/maxpoint_check.py   → verify/maxpoint_check.json
"""
import json
import sys
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[3]
sys.path.insert(0, str(ROOT))
from gbrc import overfit  # noqa: E402

ET = "America/New_York"
FIRST, LAST = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-09")
XS = [round(1.0 + 0.5 * k, 1) / 100 for k in range(23)]
WS = (60, 90, 120)
EXITS = ("C0", "A0", "O1", "C1")
TARGETS = ["W120_X4|C1", "W60_X6|C1", "W120_X4.5|C1", "W120_X3|C1", "W120_X3.5|C1", "W60_X6|A0", "W120_X1.5|C0"]
TOL = 1e-6


def xs(x):
    v = round(x * 100, 1)
    return str(int(v)) if v == int(v) else str(v)


def load_sessions():
    df = pd.read_parquet(BASE / "cache/m1_SOXS_combined.parquet")
    df = df[df["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    t_ns = pd.DatetimeIndex(df["start"].dt.tz_convert("UTC")).as_unit("ns").asi8
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sch = xc.get_calendar("XNYS").schedule.loc["2026-06-01":"2026-12-10"]
    sess = []
    for d, row in sch.iterrows():
        op = pd.Timestamp(row["open"]).as_unit("ns").value
        cl = pd.Timestamp(row["close"]).as_unit("ns").value
        ah_end = pd.Timestamp(d.strftime("%Y-%m-%d") + " 20:00", tz=ET).tz_convert("UTC").as_unit("ns").value
        a, b = np.searchsorted(t_ns, [op, cl])
        e = np.searchsorted(t_ns, ah_end)
        reg = slice(a, b)
        minute = (t_ns[reg] - op) // 60_000_000_000
        close_auction = o[b] if b < len(t_ns) and t_ns[b] == cl else (c[b - 1] if b > a else np.nan)
        ah_last = c[e - 1] if e > b else close_auction
        half = (cl - op) < 6.5 * 3600 * 1e9
        sess.append(dict(date=pd.Timestamp(d.date()), half=bool(half), m=minute.astype(int), o=o[reg], h=h[reg],
                         l=l[reg], c=c[reg], C=float(close_auction), A=float(ah_last), n_close=int((cl - op) // 60_000_000_000)))
    return sess


def detect_day(s, X, W):
    """첫 신호 봉 인덱스와 진입 봉 인덱스. 없으면 None."""
    lo, m, c = s["l"], s["m"], s["c"]
    if len(lo) == 0:
        return None
    rl = np.minimum.accumulate(lo)
    # 달리는 저점이 처음 나온 봉의 분: 새 최저(엄격히 작아질 때)에만 갱신
    newlow = np.r_[True, lo[1:] < rl[:-1]]
    lb_idx = np.maximum.accumulate(np.where(newlow, np.arange(len(lo)), 0))
    lb_m = m[lb_idx]
    ok = (lb_m <= W - 1) & (c >= rl * (1 + X))
    hit = np.flatnonzero(ok)
    if not len(hit):
        return None
    i = int(hit[0])
    close_m = s["n_close"]
    if m[i] > close_m - 2:  # 15:59(반일장 12:59) 신호 봉: 다음 정규장 봉 없음
        return None
    if i + 1 >= len(lo):  # 종가 전 실제 봉 없음
        return None
    return i, i + 1, float(rl[i])


def build():
    S = load_sessions()
    idx = {s["date"]: k for k, s in enumerate(S)}
    days = [s for s in S if FIRST <= s["date"] <= LAST and not s["half"]]
    day_pos = {s["date"]: k for k, s in enumerate(days)}
    nodata = [str(s["date"].date()) for s in days if len(s["l"]) == 0]
    rows, cols, names, trades = [], [], [], {}
    for W in WS:
        for X in XS:
            ev = []
            for s in days:
                r = detect_day(s, X, W)
                if r is None:
                    continue
                i, j, rl = r
                nx = S[idx[s["date"]] + 1]
                p0 = float(s["o"][j])
                R = dict(C0=s["C"] / p0 - 1, A0=s["A"] / p0 - 1, O1=float(nx["o"][0]) / p0 - 1, C1=nx["C"] / p0 - 1)
                ev.append(dict(date=s["date"], next_date=nx["date"], sig_m=int(s["m"][i]), entry_m=int(s["m"][j]),
                               low=rl, p0=p0, **R))
            for e in EXITS:
                kept, blocked = [], None
                for t in ev:
                    if e == "C1" and blocked is not None and t["date"] == blocked:
                        continue
                    kept.append(t)
                    if e == "C1":
                        blocked = t["next_date"]
                R = np.array([t[e] for t in kept])
                ym = np.array([t["date"].year * 100 + t["date"].month for t in kept])
                eq = np.cumprod(1 + R) if len(R) else np.array([1.0])
                peak = np.maximum.accumulate(np.r_[1.0, eq])
                mdd = float(np.min(np.r_[1.0, eq] / peak - 1))
                srt = np.sort(R)
                q = ym >= 202610
                name = f"W{W}_X{xs(X)}|{e}"
                rows.append(dict(name=name, W=W, X=X, exit=e, n=len(R), signals=len(ev),
                                 cum=float(np.prod(1 + R) - 1), mdd=mdd,
                                 mean=float(R.mean()) if len(R) else None,
                                 win=float((R > 0).mean()) if len(R) else None,
                                 Q4_cum=float(np.prod(1 + R[q]) - 1), A_cum=float(np.prod(1 + R[~q]) - 1),
                                 cum_wo_top3=float(np.prod(1 + srt[:-3]) - 1) if len(R) > 3 else None,
                                 top3=[float(x) for x in srt[::-1][:3]]))
                col = np.zeros(len(days))
                for t in kept:
                    col[day_pos[t["date"]]] = t[e]
                cols.append(col)
                names.append(name)
                if name in TARGETS:
                    trades[name] = kept
    return pd.DataFrame(rows), np.column_stack(cols), names, days, nodata, trades


def main():
    G, Rm, names, days, nodata, trades = build()
    ref = pd.read_csv(BASE / "results/maxpoint_grid.csv")
    mj = json.load(open(BASE / "results/maxpoint.json", encoding="utf-8"))
    M = G.merge(ref, on="name", suffixes=("", "_f"), how="outer", indicator=True)
    num = ["n", "signals", "cum", "mdd", "mean", "win", "Q4_cum", "A_cum", "cum_wo_top3"]
    # 격자 CSV는 %.6g로 저장 → 상대 오차 1e-5 허용
    def close(a, b):
        if pd.isna(a) and pd.isna(b):
            return True
        if pd.isna(a) or pd.isna(b):
            return False
        return abs(a - b) <= 1e-5 * max(1.0, abs(b)) + 1e-9

    mism = []
    for _, r in M.iterrows():
        if r["_merge"] != "both":
            mism.append(dict(name=r["name"], why=str(r["_merge"])))
            continue
        bad = {k: (r[k], r[k + "_f"]) for k in num if not close(r[k], r[k + "_f"])}
        if bad:
            mism.append(dict(name=r["name"], bad={k: [float(v[0]) if v[0] is not None else None,
                                                    float(v[1])] for k, v in bad.items()}))
    # 대상 7개 상세 비교(파일 값: 격자 CSV, best는 maxpoint.json 원값도)
    jsrc = {mj["best"]["name"]: mj["best"]}
    for t in mj["top10"]:
        jsrc.setdefault(t["name"], t)
    for e, t in mj["best_by_exit"].items():
        jsrc.setdefault(t["name"], {**jsrc.get(t["name"], {}), **t})
    targets = {}
    for nm in TARGETS:
        mine = G[G.name == nm].iloc[0]
        f = ref[ref.name == nm].iloc[0]
        cmp = {}
        for k in ("n", "signals", "cum", "mdd", "win", "Q4_cum", "cum_wo_top3"):
            fv = jsrc.get(nm, {}).get(k, f[k])
            cmp[k] = dict(mine=None if mine[k] is None else float(mine[k]), file=float(fv),
                          match=bool(close(mine[k], float(fv))))
        targets[nm] = dict(fields=cmp, all_match=all(v["match"] for v in cmp.values()),
                           trades=[dict(date=str(t["date"].date()), sig_min=t["sig_m"], entry_min=t["entry_m"],
                                        low=t["low"], p0=t["p0"], R=float(t[nm.split("|")[1]]))
                                   for t in trades[nm]])
    # best의 top3·월별
    b = G[G.name == "W120_X4|C1"].iloc[0]
    top3_match = bool(np.allclose(b["top3"], mj["best"]["top3"], rtol=0, atol=1e-9))
    # 최대값
    my_max = G.loc[G["cum"].idxmax(), "name"]
    file_max = ref.loc[ref["cum"].idxmax(), "name"]
    second = ref.sort_values("cum", ascending=False).iloc[1][["name", "cum"]].to_dict()
    # overfit: 문자열 확인 + 같은 행렬로 재계산
    ov_file = mj["overfit"]
    expect_parts = ["PBO 77%", "유효 시행 17/276", "DSR 0.74", "같은 창 탐색 6세대"]
    ov_str_ok = ov_file.startswith("PBO 77%") and all(p in ov_file for p in expect_parts)
    live = np.flatnonzero((Rm != 0).sum(0) >= 5)
    bi = names.index("W120_X4|C1")
    ov_mine = overfit.report_line(Rm[:, live], int(np.flatnonzero(live == bi)[0]), generation=6)
    out = dict(
        script="verify/maxpoint_check.py", independent="hold.py·raw.py·maxpoint.py 미사용, BRIEF §3에서 다시 구현",
        eval_days=len(days), first=str(days[0]["date"].date()), last=str(days[-1]["date"].date()),
        days_without_regular_bars=nodata,
        grid=dict(configs_mine=len(G), configs_file=len(ref), mismatched=len(mism), mismatches=mism[:30],
                  tolerance="상대 1e-5(CSV %.6g 저장)"),
        targets=targets, best_top3_match=top3_match,
        max_cum=dict(mine=my_max, file_csv=file_max, file_json_best=mj["best"]["name"], second_file=second,
                     match=bool(my_max == file_max == mj["best"]["name"] == "W120_X4|C1")),
        overfit=dict(file=ov_file, string_ok=bool(ov_str_ok), recomputed=ov_mine, recomputed_match=bool(ov_mine == ov_file),
                     live_columns=int(len(live))),
    )
    out["verdict"] = ("일치" if (not mism and all(t["all_match"] for t in targets.values()) and out["max_cum"]["match"]
                               and ov_str_ok and out["overfit"]["recomputed_match"] and top3_match) else "불일치 있음")
    json.dump(out, open(HERE / "maxpoint_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    for nm, t in targets.items():
        print(nm, {k: (round(v["mine"], 6) if v["mine"] is not None else None, round(v["file"], 6), v["match"])
                   for k, v in t["fields"].items()})
    print("grid mismatches:", len(mism), mism[:5])
    print("max:", out["max_cum"])
    print("overfit file:", ov_file)
    print("overfit mine:", ov_mine)
    print("verdict:", out["verdict"])


if __name__ == "__main__":
    main()
