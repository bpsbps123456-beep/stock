"""지표 D 추세선 독립 검토 (2026-12-09). eval_tline.py의 선 상태(run_engine)만 빌려 쓰고,
닿음·수익·지킴·위약·돌파 통계는 여기서 따로 다시 센다. 그 위에 겹침 진단, 날짜 묶음 p, 하락 추세 기준선, 위약 장세 차이를 본다.
정의는 BRIEF.md §2 D와 eval_tline.py 문서 문자열 그대로(바꾸지 않음). 사후 변형은 '민감도'로만 적는다.
결과: results/verify_tline.json (요약 줄은 summary 키, TV 서버 대조는 tv_server 키)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import eval_tline as E  # noqa: E402

OUT = os.path.abspath(D.OUT)
RNG = np.random.default_rng(91209)
N = 2000
SH = (0, -2, -1, 1, 2)
W0, W1 = D.EVAL0, D.EVAL1


def win_idx(T):
    dd = T.tz_localize(None).normalize()
    return np.nonzero(np.asarray((dd >= pd.Timestamp(W0)) & (dd <= pd.Timestamp(W1))))[0]


def live(R, k, d):
    if k == 0 or R["snaps"][k - 1] is None:
        return None
    t, est = R["snaps"][k - 1][d]
    return t if (t is not None and est) else None


def my_touches(sym, R):
    H, L, C, T, A = R["H"], R["L"], R["C"], R["T"], R["atr"]
    n = R["n"]
    rows = []
    for k in win_idx(T):
        for d in (-1, 1):
            t = live(R, k, d)
            if t is None:
                continue
            a_b = A[t.ib]
            v = lambda j: t.ya + (t.yb - t.ya) * (j - t.ia) / (t.ib - t.ia)
            for s in SH:
                lv, lv0 = v(k) + s * a_b, v(k - 1) + s * a_b
                hit = (L[k] <= lv and L[k - 1] > lv0) if d > 0 else (H[k] >= lv and H[k - 1] < lv0)
                if not hit:
                    continue
                sg = 1 if d > 0 else -1
                r = dict(sym=sym, shift=s, d=d, line=t.id, k=int(k), t=T[k], date=T[k].strftime("%Y-%m-%d"))
                for h in (6, 12):
                    j = min(k + h, n - 1)
                    r[f"r{h}"] = sg * (C[j] / C[k] - 1)
                r["hold6"] = all((C[j] >= v(j) + s * a_b) if d > 0 else (C[j] <= v(j) + s * a_b) for j in range(k, min(k + 6, n - 1) + 1))
                # 장세 진단: 닿기 전 6봉 수익(닿는 쪽 부호), 실제 선 대비 위치(ATR), 그 시점 종가가 실제 선을 이미 넘었나
                jb = max(k - 6, 0)
                r["pre6"] = sg * (C[k - 1] / C[jb] - 1)
                r["real_side_broken"] = bool((C[k - 1] < v(k - 1)) if d > 0 else (C[k - 1] > v(k - 1)))
                rows.append(r)
    return pd.DataFrame(rows)


def drift_base(R, h):
    """창 안 모든 봉의 h봉 뒤 수익(부호 없음) 평균."""
    C = R["C"]
    ks = win_idx(R["T"])
    j = np.minimum(ks + h, R["n"] - 1)
    return float((C[j] / C[ks] - 1).mean()), ks, C[j] / C[ks] - 1


def boot_ev(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = RNG.integers(0, len(a), (N, len(a)))
    ib = RNG.integers(0, len(b), (N, len(b)))
    return float(((a[ia].mean(1) - b[ib].mean(1)) <= 0).mean())


def boot_cluster(df, key, grp="date"):
    """날짜 묶음 부트스트랩: 날짜를 단위로 뽑고(복원), 뽑힌 날짜의 실제 사건 평균 − 위약 사건 평균. p = 차이 ≤ 0 비율."""
    dates = sorted(df[grp].unique())
    by = {dt: (df[(df[grp] == dt) & (df["shift"] == 0)][key].to_numpy(float), df[(df[grp] == dt) & (df["shift"] != 0)][key].to_numpy(float)) for dt in dates}
    diffs = []
    for _ in range(N):
        pick = RNG.integers(0, len(dates), len(dates))
        ra = np.concatenate([by[dates[i]][0] for i in pick])
        pb = np.concatenate([by[dates[i]][1] for i in pick])
        if len(ra) == 0 or len(pb) == 0:
            continue
        diffs.append(ra.mean() - pb.mean())
    diffs = np.asarray(diffs)
    return float((diffs <= 0).mean()), len(dates), len(diffs)


def boot_datemeans(df, key):
    """날짜마다 한 값(그날 사건 평균)으로 접은 뒤 실제·위약 두 묶음을 따로 복원 추출."""
    r = df[df["shift"] == 0].groupby("date")[key].mean()
    p = df[df["shift"] != 0].groupby("date")[key].mean()
    return boot_ev(r.to_numpy(), p.to_numpy()), int(len(r)), int(len(p)), float(r.mean()), float(p.mean())


def stats(df, tag):
    re, pl = df[df["shift"] == 0], df[df["shift"] != 0]
    o = {"tag": tag, "n_real": int(len(re)), "n_plc": int(len(pl))}
    for key in ("r6", "r12", "hold6"):
        a, b = re[key].astype(float), pl[key].astype(float)
        o[f"real_{key}"], o[f"plc_{key}"] = float(a.mean()), float(b.mean())
        o[f"diff_{key}"] = o[f"real_{key}"] - o[f"plc_{key}"]
        o[f"p_event_{key}"] = boot_ev(a, b) if len(a) > 1 and len(b) > 1 else None
        d2 = df.assign(**{key: df[key].astype(float)})
        o[f"p_dateclust_{key}"], o["n_dates"], _ = boot_cluster(d2, key)
        o[f"p_datemean_{key}"], o["n_real_dates"], o["n_plc_dates"], o[f"real_datemean_{key}"], o[f"plc_datemean_{key}"] = boot_datemeans(d2, key)
    return o


def main():
    conf = pd.Timestamp("2026-06-01", tz=D.ET)
    runs, tdfs = {}, []
    lines_ref = pd.read_csv(os.path.join(OUT, "tline_lines.csv"))
    line_check = {}
    for s in D.SYMS:
        R = E.run_engine(E.reg_bars(s, 60), conf)
        runs[s] = R
        tdfs.append(my_touches(s, R))
        # tline_lines.csv의 live 값이 이 실행과 같은가
        ref = lines_ref[lines_ref["sym"] == s].reset_index(drop=True)
        ks = win_idx(R["T"])
        bad = 0
        for i, k in enumerate(ks):
            for d, nm in ((1, "sup"), (-1, "res")):
                t = live(R, k, d)
                mine = round(t.val(k), 4) if t else None
                rv = ref.loc[i, f"{nm}_live"]
                rv = None if (rv is None or (isinstance(rv, float) and math.isnan(rv)) or rv == "") else float(rv)
                if (mine is None) != (rv is None) or (mine is not None and abs(mine - rv) > 1e-3):
                    bad += 1
        line_check[s] = f"live 칸 {2*len(ks)}개 중 다른 칸 {bad}"
    T = pd.concat(tdfs, ignore_index=True)
    res = {"line_csv_check": line_check,
           "tv_server": ("못 잼: 2026-12-09 23:2x·23:38 ET 두 번 mcp-tv-run-pine-indicator(AMEX:SOXL, 1h, return_bars 200, code = code/tv_tline_check.pine의 계산부)를 "
                         "불렀으나 둘 다 ToolQuotaPlugin이 막음(1차 '10분 쿨다운', 2차 '일일 한도 도달'). 성공 호출 0회, KORU·MU·SOXS도 못 돌림. "
                         "평가자 요약의 'SOXL·SOXS 179봉 기준점 가격 전부 일치'는 대조 코드·결과 파일이 폴더에 없어 재현 불가(검증 안 됨). "
                         "대신 tline_lines.csv live 값이 run_engine 재실행과 4종목 1,432칸 전부 같음(내부 일관성만)."),
           }

    # 1) 평가 숫자 재현
    res["event_level"] = stats(T, "사건 단위(평가와 같은 정의)")
    real = T[T["shift"] == 0].copy()
    res["real_events"] = real.assign(t=real["t"].dt.strftime("%Y-%m-%d %H:%M"))[["sym", "t", "d", "line", "r6", "r12", "hold6", "pre6"]].round(4).to_dict("records")
    res["by_sym"] = {}
    for s in D.SYMS:
        x = T[T["sym"] == s]
        if (x["shift"] == 0).sum() and (x["shift"] != 0).sum():
            res["by_sym"][s] = {k: v for k, v in stats(x, s).items() if not k.startswith("p_dateclust")}

    # 2) 겹침 진단
    ov = {}
    ov["real_dates"] = int(real["date"].nunique())
    ov["real_lines"] = int(real.groupby(["sym", "line"]).ngroups)
    ov["real_per_line"] = {f"{a}#{b}": int(c) for (a, b), c in real.groupby(["sym", "line"]).size().items()}
    same_bar = real.groupby("t").filter(lambda g: g["sym"].nunique() > 1)
    ov["real_same_bar_multi_sym"] = same_bar.assign(t=same_bar["t"].dt.strftime("%Y-%m-%d %H:%M"))[["sym", "t", "d", "r6"]].round(4).to_dict("records")
    ov["real_same_date_multi_sym_dates"] = sorted(real.groupby("date").filter(lambda g: g["sym"].nunique() > 1)["date"].unique().tolist())
    plc = T[T["shift"] != 0]
    ov["plc_dates"] = int(plc["date"].nunique())
    ov["plc_lines"] = int(plc.groupby(["sym", "line"]).ngroups)
    ov["plc_max_per_line_shift"] = int(plc.groupby(["sym", "line", "shift"]).size().max())
    ov["plc_same_bar_dup"] = int(plc.duplicated(["sym", "k"]).sum())
    # SOXL·SOXS 거울: 같은 봉, 반대 방향 선
    mir = real[real["sym"].isin(["SOXL", "SOXS"])]
    pairs = mir.groupby("t").filter(lambda g: set(g["sym"]) == {"SOXL", "SOXS"})
    ov["soxl_soxs_mirror_same_bar"] = pairs.assign(t=pairs["t"].dt.strftime("%Y-%m-%d %H:%M"))[["sym", "t", "d", "r6", "r12"]].round(4).to_dict("records")
    res["overlap"] = ov

    # 3) 날짜 묶음·첫 닿음만·거울 한쪽 빼기
    res["first_touch_per_line"] = stats(T.sort_values("k").groupby(["sym", "line", "shift"], as_index=False).head(1), "선·이동마다 첫 닿음만")
    res["drop_soxs"] = stats(T[T["sym"] != "SOXS"], "SOXS 빼기(SOXL 거울)")

    # 4) 하락 추세 기준선: 같은 종목 창 안 모든 봉의 6·12봉 수익에 닿음 쪽 부호를 곱한 기대값
    base = {}
    for h in (6, 12):
        mb = {s: drift_base(runs[s], h)[0] for s in D.SYMS}
        base[f"uncond_mean_r{h}"] = {s: round(v, 5) for s, v in mb.items()}
        T[f"base{h}"] = [(1 if d > 0 else -1) * mb[s] for s, d in zip(T["sym"], T["d"])]
        T[f"ex{h}"] = T[f"r{h}"] - T[f"base{h}"]
    rr, pp = T[T["shift"] == 0], T[T["shift"] != 0]
    dr = {}
    for h in (6, 12):
        dr[f"real_r{h}"] = float(rr[f"r{h}"].mean())
        dr[f"real_base{h}"] = float(rr[f"base{h}"].mean())
        dr[f"real_excess{h}"] = float(rr[f"ex{h}"].mean())
        dr[f"plc_base{h}"] = float(pp[f"base{h}"].mean())
        dr[f"plc_excess{h}"] = float(pp[f"ex{h}"].mean())
        # 실제 사건이 '무조건 같은 쪽 방향'을 이기는가: 날짜 묶음 부트스트랩 평균 초과 ≤ 0 비율
        g = rr.groupby("date")[f"ex{h}"].apply(list)
        vals = list(g.values)
        bs = []
        for _ in range(N):
            pick = RNG.integers(0, len(vals), len(vals))
            bs.append(np.mean(np.concatenate([vals[i] for i in pick])))
        dr[f"p_dateclust_real_vs_base{h}"] = float((np.asarray(bs) <= 0).mean())
    # 실제 저항 쪽만: 아무 봉 공매도 기대값
    for side, dd in (("저항", -1), ("지지", 1)):
        x = rr[rr["d"] == dd]
        dr[f"{side}_n"] = int(len(x))
        dr[f"{side}_real_r6"] = float(x["r6"].mean()) if len(x) else None
        dr[f"{side}_base6"] = float(x["base6"].mean()) if len(x) else None
    # 같은 쪽 방향 '아무 봉' 귀무(날짜 묶음: 같은 날 실제 닿음은 같은 무작위 시각으로 함께 옮김)
    tser = {s: pd.Series(np.arange(runs[s]["n"]), index=runs[s]["T"]) for s in D.SYMS}
    grid = [g for g in runs["SOXL"]["T"][win_idx(runs["SOXL"]["T"])] if all(g in tser[s].index for s in D.SYMS)]
    cl = list(rr.groupby("date"))
    for h in (6, 12):
        nul = np.zeros(N)
        for it in range(N):
            tot = 0.0
            for _, g in cl:
                tt = grid[RNG.integers(0, len(grid))]
                for s, d in zip(g["sym"], g["d"]):
                    k = int(tser[s][tt])
                    j = min(k + h, runs[s]["n"] - 1)
                    tot += (1 if d > 0 else -1) * (runs[s]["C"][j] / runs[s]["C"][k] - 1)
            nul[it] = tot / len(rr)
        dr[f"null_sameside_dateclust_mean_r{h}"] = float(nul.mean())
        dr[f"p_null_ge_real_r{h}"] = float((nul >= dr[f"real_r{h}"]).mean())
    res["drift_baseline"] = {"uncond": base, **dr}

    # 5) 위약 장세: 이동별 닿기 전 6봉 흐름, 실제 선을 이미 넘은 비율, 같은 쪽 이동(지지 +·저항 −)만 쓴 위약
    reg = {}
    for s_ in SH:
        x = T[T["shift"] == s_]
        reg[f"shift{s_:+d}"] = dict(n=int(len(x)), r6=float(x["r6"].mean()) if len(x) else None, pre6=float(x["pre6"].mean()) if len(x) else None,
                                    real_line_already_broken=float(x["real_side_broken"].mean()) if len(x) else None,
                                    n_dates=int(x["date"].nunique()))
    T["toward"] = ((T["d"] > 0) & (T["shift"] > 0)) | ((T["d"] < 0) & (T["shift"] < 0))
    T["away"] = ((T["d"] > 0) & (T["shift"] < 0)) | ((T["d"] < 0) & (T["shift"] > 0))
    reg["placebo_toward_price_only"] = stats(T[(T["shift"] == 0) | T["toward"]], "위약 = 가격 쪽 이동만(실제 선 안 넘은 장세)")
    reg["placebo_away_only"] = stats(T[(T["shift"] == 0) | T["away"]], "위약 = 바깥 이동만(실제 선 넘은 장세)")
    reg["placebo_drift_adjusted"] = dict(real_ex6=dr["real_excess6"], plc_ex6=dr["plc_excess6"], diff6=dr["real_excess6"] - dr["plc_excess6"],
                                         p_event6=boot_ev(rr["ex6"], pp["ex6"]), real_ex12=dr["real_excess12"], plc_ex12=dr["plc_excess12"],
                                         p_event12=boot_ev(rr["ex12"], pp["ex12"]))
    res["placebo_regime"] = reg

    # 6) 돌파 확정 재계산 + 날짜 묶음
    brk = []
    for s in D.SYMS:
        R = runs[s]
        for e in R["events"]:
            if e["kind"] == "확립" and e["event"] in (E.EV_NAME[6], E.EV_NAME[7]):
                k = e["i"]
                dt = R["T"][k]
                if not (pd.Timestamp(W0) <= dt.tz_localize(None).normalize() <= pd.Timestamp(W1)):
                    continue
                sg = 1 if e["side"].startswith("저항") else -1
                r = dict(sym=s, t=dt.strftime("%Y-%m-%d %H:%M"), date=dt.strftime("%Y-%m-%d"), dir=sg)
                for h in (6, 12):
                    j = min(k + h, R["n"] - 1)
                    r[f"r{h}"] = sg * (R["C"][j] / R["C"][k] - 1)
                    r[f"base{h}"] = sg * drift_base(R, h)[0]
                brk.append(r)
    B = pd.DataFrame(brk)
    bo = {"n": int(len(B)), "n_dates": int(B["date"].nunique()) if len(B) else 0, "events": B.round(4).to_dict("records")}
    for h in (6, 12):
        if len(B):
            bo[f"real_r{h}"] = float(B[f"r{h}"].mean())
            bo[f"base_r{h}"] = float(B[f"base{h}"].mean())
            vals = list(B.assign(ex=B[f"r{h}"] - B[f"base{h}"]).groupby("date")["ex"].apply(list).values)
            bs = [np.mean(np.concatenate([vals[i] for i in RNG.integers(0, len(vals), len(vals))])) for _ in range(N)]
            bo[f"p_dateclust_r{h}"] = float((np.asarray(bs) <= 0).mean())
            # 날짜 묶음 귀무: 같은 날 사건은 같은 무작위 시각(4종목 공통 60분 격자)으로 함께 옮긴다 → 동시 사건의 상관을 보존
            tser = {s: pd.Series(np.arange(runs[s]["n"]), index=runs[s]["T"]) for s in D.SYMS}
            grid = runs["SOXL"]["T"][win_idx(runs["SOXL"]["T"])]
            grid = [g for g in grid if all(g in tser[s].index for s in D.SYMS)]
            clusters = list(B.groupby("date"))
            nul = np.zeros(N)
            for it in range(N):
                tot = 0.0
                for _, g in clusters:
                    tt = grid[RNG.integers(0, len(grid))]
                    for s, sg in zip(g["sym"], g["dir"]):
                        k = int(tser[s][tt])
                        j = min(k + h, runs[s]["n"] - 1)
                        tot += sg * (runs[s]["C"][j] / runs[s]["C"][k] - 1)
                nul[it] = tot / len(B)
            bo[f"null_dateclust_mean_r{h}"] = float(nul.mean())
            bo[f"p_better_null_dateclust_r{h}"] = float((nul >= bo[f"real_r{h}"]).mean())
            bo[f"p_worse_null_dateclust_r{h}"] = float((nul <= bo[f"real_r{h}"]).mean())
    res["breakout"] = bo
    res["notes"] = [
        "p_event = 평가와 같은 사건 단위 독립 복원 추출(실제·위약 따로). p_dateclust = 날짜 단위 묶음 부트스트랩(같은 날 실제·위약 사건을 함께 뽑음).",
        "p_datemean = 날짜마다 평균 하나로 접은 뒤 실제·위약 날짜 평균을 따로 복원 추출.",
        "기준선 = 같은 종목 11/2~12/8 정규장 60분봉 모든 봉의 h봉 뒤 수익 × 닿음 쪽 부호(저항 −1).",
        "정의 변경 없음. 첫 닿음만·SOXS 빼기·위약 방향 나누기는 민감도(사후).",
    ]
    with open(os.path.join(OUT, "verify_tline.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    def P(x):
        return "못 잼" if x is None else f"{x*100:+.2f}%"
    L = []
    for nm in ("event_level", "first_touch_per_line", "drop_soxs"):
        o = res[nm] if nm in res else None
        L.append(f"[{o['tag']}] 실제 {o['n_real']} 위약 {o['n_plc']} 날짜 {o['n_dates']}")
        for key in ("r6", "r12", "hold6"):
            L.append(f"  {key}: 실제 {P(o[f'real_{key}'])} 위약 {P(o[f'plc_{key}'])} 차이 {P(o[f'diff_{key}'])} p사건 {o[f'p_event_{key}']} p날짜묶음 {o[f'p_dateclust_{key}']:.3f} p날짜평균 {o[f'p_datemean_{key}']:.3f}")
    L.append(f"겹침: 실제 {ov['real_lines']}개 선·{ov['real_dates']}개 날짜, 같은 봉 여러 종목 {len(ov['real_same_bar_multi_sym'])}건, 같은 날 여러 종목 날짜 {ov['real_same_date_multi_sym_dates']}, 거울 {len(ov['soxl_soxs_mirror_same_bar'])}건")
    L.append(f"하락 기준선: 실제 6봉 {P(dr['real_r6'])} 기준 {P(dr['real_base6'])} 초과 {P(dr['real_excess6'])} p {dr['p_dateclust_real_vs_base6']:.3f}; 12봉 {P(dr['real_r12'])} 기준 {P(dr['real_base12'])} 초과 {P(dr['real_excess12'])} p {dr['p_dateclust_real_vs_base12']:.3f}")
    L.append(f"  같은 쪽 아무 봉 날짜 묶음 귀무: 6봉 평균 {P(dr['null_sameside_dateclust_mean_r6'])} P(귀무≥실제) {dr['p_null_ge_real_r6']:.3f}; 12봉 {P(dr['null_sameside_dateclust_mean_r12'])} P {dr['p_null_ge_real_r12']:.3f}")
    for k_, v in reg.items():
        if k_.startswith("shift"):
            L.append(f"  {k_}: n{v['n']} r6 {P(v['r6'])} 닿기 전 6봉 {P(v['pre6'])} 실제 선 이미 넘음 {v['real_line_already_broken']}")
    for k_ in ("placebo_toward_price_only", "placebo_away_only"):
        o = reg[k_]
        L.append(f"  {o['tag']}: 위약 n{o['n_plc']} 6봉 {P(o['plc_r6'])} 차이 {P(o['diff_r6'])} p날짜묶음 {o['p_dateclust_r6']:.3f}; 12봉 차이 {P(o['diff_r12'])}; 지킴 차이 {P(o['diff_hold6'])}")
    a = reg["placebo_drift_adjusted"]
    L.append(f"  기준선 뺀 6봉: 실제 {P(a['real_ex6'])} 위약 {P(a['plc_ex6'])} p {a['p_event6']:.3f}")
    for h in (6, 12):
        L.append(f"돌파 확정 {bo['n']}건·{bo['n_dates']}일 {h}봉: 실제 {P(bo.get(f'real_r{h}'))} 기준 {P(bo.get(f'base_r{h}'))} | 실제 표본 날짜 부트스트랩 P(초과≤0) {bo.get(f'p_dateclust_r{h}')} | 날짜 묶음 무작위 시각 귀무 평균 {P(bo.get(f'null_dateclust_mean_r{h}'))} P(귀무≥실제) {bo.get(f'p_better_null_dateclust_r{h}')} P(귀무≤실제) {bo.get(f'p_worse_null_dateclust_r{h}')}")
    L.append("lines.csv 대조: " + "; ".join(f"{k} {v}" for k, v in line_check.items()))
    res["summary"] = L
    with open(os.path.join(OUT, "verify_tline.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
