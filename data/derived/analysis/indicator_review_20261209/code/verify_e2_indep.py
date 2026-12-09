"""E2 독립 재계산 (2026-12-09 검토자). BRIEF2.md 'E2'와 Pine 두 개(soxl_lines.pine core(), trend_5zone.pine zoneCalc())만 보고 쓴 코드.
평가 코드 e2_grid.py는 이 파일을 쓰기 전에 읽지 않았다.

정의(Pine 그대로):
- 정규장 일봉 EMA10·EMA20(ta.ema: 앞 len-1봉 na, 첫 값 SMA 씨앗). 대피선 w = min×(1−띠), 재매수선 r = max×(1+띠).
- inPos 시작 true. 보유 중 종가 < w(확인 k일: k일 연속)이면 대피, 대피 중 종가 > r(k일 연속)이면 재매수. 한 봉에 한 번만 바뀐다.
- 체결: t일 종가로 정한 비중을 t+1 정규장 시가에 적용. 손익 = 시가→다음 시가(밤사이 갭 포함).
- M: 보유 중 t일 종가 기준 추세 5단계 ≤ 0이면 비중 0.5(매일 시가에 0.5로 맞춤), ≥ 1이면 1. 대피면 0.
- 추세 5단계: RSI14(Wilder) ≥70 → 2, ≤30 → −2, 그 밖 z ≥0.5 → 1, z ≤ −0.5 → −1, 사이 0.
  z = (lnC − SMA20(lnC)) / (stdev20(로그수익, 표본) × k), k = √((N−1)(2N−1)/(6N)). bar_index < 129면 na(→ M 미적용 = 1로 둠).
- SOXS 거울: SOXL 기본 상태(띠0·1일)가 대피인 날만 SOXS 보유(같은 시점: SOXL t일 종가 상태 → t+1 시가).
구간 귀속: 시가→다음 시가 구간을 시작일로 귀속(그 날짜가 구간 안이면 셈). 자료 끝 12/08은 다음 시가가 없어 시가→종가로 닫는다
(변형 V2: 12/08 구간 제외 / V3: 마지막 구간 끝을 종가로 / V4 본값: BRIEF.md '창 밖 청산은 12/08 19:59 ET까지' → 12/08 시가→19:59 애프터 종가).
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

OUT = os.path.join(HERE, "..", "results")
LONGS = ["SOXL", "KORU", "MU"]
WIN = {"SEL": ("2026-01-02", "2026-10-30"), "CONF": ("2026-11-02", "2026-12-08"),
       "RQ": ("2026-09-01", "2026-12-08"), "Y2026": ("2026-01-02", "2026-12-08")}


def ema_tv(x: pd.Series, n: int) -> pd.Series:
    a = 2.0 / (n + 1)
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        out[n - 1] = v[:n].mean()
        for i in range(n, len(v)):
            out[i] = a * v[i] + (1 - a) * out[i - 1]
    return pd.Series(out, index=x.index)


def rma_tv(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    a = 1.0 / n
    start = None
    for i in range(len(x)):
        if start is None:
            if i >= n and not np.isnan(x[i - n + 1:i + 1]).any():
                out[i] = np.mean(x[i - n + 1:i + 1])
                start = i
        else:
            out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def zone_series(d: pd.DataFrame, N: int = 20, th: float = 0.5) -> pd.Series:
    c = d["Close"].to_numpy(float)
    lc = np.log(c)
    lr = np.r_[np.nan, np.diff(lc)]
    sd = pd.Series(lr).rolling(N).std(ddof=1).to_numpy()
    sma = pd.Series(lc).rolling(N).mean().to_numpy()
    k = math.sqrt((N - 1.0) * (2.0 * N - 1.0) / (6.0 * N))
    z = (lc - sma) / (sd * k)
    ch = np.r_[np.nan, np.diff(c)]
    up = np.where(np.isnan(ch), np.nan, np.maximum(ch, 0))
    dn = np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0))
    au, ad = rma_tv(up, 14), rma_tv(dn, 14)
    rsi = np.where(ad == 0, 100.0, np.where(au == 0, 0.0, 100 - 100 / (1 + au / ad)))
    rsi = np.where(np.isnan(au) | np.isnan(ad), np.nan, rsi)
    zn = np.full(len(c), np.nan)
    for i in range(len(c)):
        if np.isnan(z[i]) or np.isnan(rsi[i]) or i < 129:
            continue
        zn[i] = 2 if rsi[i] >= 70 else -2 if rsi[i] <= 30 else 1 if z[i] >= th else -1 if z[i] <= -th else 0
    return pd.Series(zn, index=d.index)


def state_series(d: pd.DataFrame, band: float, k: int) -> pd.Series:
    """t일 종가 뒤 상태(True=보유)."""
    c = d["Close"]
    ea, eb = ema_tv(c, 10), ema_tv(c, 20)
    w = np.minimum(ea, eb) * (1 - band / 100)
    r = np.maximum(ea, eb) * (1 + band / 100)
    inpos = True
    nb = na_ = 0
    out = []
    for cc, ww, rr in zip(c.to_numpy(), w.to_numpy(), r.to_numpy()):
        below = (not np.isnan(ww)) and cc < ww
        above = (not np.isnan(rr)) and cc > rr
        nb = nb + 1 if below else 0
        na_ = na_ + 1 if above else 0
        if inpos:
            if nb >= k:
                inpos = False
        elif na_ >= k:
            inpos = True
        out.append(inpos)
    return pd.Series(out, index=d.index)


def weights(d: pd.DataFrame, band: float, k: int, M: bool) -> pd.Series:
    st = state_series(d, band, k).astype(float)
    if M:
        zn = zone_series(d)
        half = (zn <= 0) & zn.notna()
        st = st.where(~((st == 1) & half), 0.5)
    return st  # t일 종가 뒤 비중 → t+1 시가부터


def interval_returns(d: pd.DataFrame, variant: str = "V1") -> pd.DataFrame:
    o = d["Open"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    nxt = np.r_[o[1:], np.nan]
    r = nxt / o - 1
    if variant in ("V1", "V3"):
        r[-1] = c[-1] / o[-1] - 1
    if variant == "V4":  # BRIEF.md: 창 밖 청산은 12/08 19:59 ET 자료로 끝낸다 → 마지막 구간 = 12/08 시가 → 19:59 애프터 종가
        r[-1] = d.attrs["ah_last"] / o[-1] - 1
    return pd.DataFrame({"r": r, "intra": c / o - 1}, index=d.index)


def path_stats(d: pd.DataFrame, wt_prev: pd.Series, a: str, b: str, variant: str = "V1", cost: float = 0.0) -> dict:
    """wt_prev: t일 종가 뒤 비중. t일 구간(시가 t→시가 t+1)의 비중 = wt_prev[t-1]."""
    rr = interval_returns(d, variant)
    w_apply = wt_prev.shift(1).fillna(1.0)
    m = (d.index >= a) & (d.index <= b)
    if variant == "V2":
        m &= ~np.isnan(rr["r"].to_numpy())
    idx = d.index[m]
    w = w_apply[idx].to_numpy()
    r = rr["r"][idx].to_numpy()
    intra = rr["intra"][idx].to_numpy()
    # 비용: 비중 변화량 × 편도 비용(창 첫날 진입 비용은 세지 않음 = 상태를 이어 옴)
    w_before = np.r_[w_apply.shift(1).fillna(1.0)[idx[0]], w[:-1]]
    turn = np.abs(w - w_before)
    g = (1 + w * r) * (1 - cost * turn)
    logsum = float(np.sum(np.log(g)))
    bh = float(np.sum(np.log(1 + r)))
    eq_open = np.r_[1.0, np.cumprod(g)]
    eq_close = np.r_[1.0, np.cumprod(g)[:-1]] * (1 - cost * turn) * (1 + w * intra)
    def mdd(x):
        pk = np.maximum.accumulate(np.r_[1.0, x])
        return float(np.min(np.r_[1.0, x] / pk - 1))
    bh_close = np.r_[1.0, np.cumprod(1 + r)[:-1]] * (1 + intra)
    # 전환·대피·헛대피(비중 0으로 가는 대피 뒤 재매수 시가가 대피 시가보다 높음)
    o = d["Open"]
    changes = int(np.sum(w != w_before))
    exits = []
    for i in range(len(idx)):
        if w_before[i] > 0 and w[i] == 0:
            exits.append(i)
    false_exit = 0
    allw = w_apply.to_numpy()
    allidx = list(d.index)
    for i in exits:
        gi = allidx.index(idx[i])
        j = gi + 1
        while j < len(allw) and allw[j] == 0:
            j += 1
        if j < len(allw) and o.iloc[j] > o.iloc[gi]:
            false_exit += 1
    return {"log%p": round(logsum * 100, 2), "simple%": round((math.exp(logsum) - 1) * 100, 2),
            "bh_log%p": round(bh * 100, 2), "bh_simple%": round((math.exp(bh) - 1) * 100, 2),
            "mdd_close%": round(mdd(eq_close) * 100, 2), "mdd_open%": round(mdd(eq_open[1:]) * 100, 2),
            "bh_mdd_close%": round(mdd(bh_close) * 100, 2), "changes": changes, "exits": len(exits),
            "false_exits": false_exit, "exposure%": round(float(np.mean(w)) * 100, 1), "n_days": int(len(idx)),
            "first": str(idx[0].date()), "last": str(idx[-1].date())}


def cand_name(b, k, M):
    return f"띠{b}%·확인{k}일·M{'켬' if M else '끔'}"


def main():
    dd = {s: D.daily(s).copy() for s in LONGS + ["SOXS"]}
    for s_, df_ in dd.items():
        mm = D.minutes(s_)
        df_.attrs["ah_last"] = float(mm[mm.index.strftime("%Y-%m-%d") == "2026-12-08"]["Close"].iloc[-1])
    grid = [(b, k, M) for b in (0, 1, 2, 3) for k in (1, 2) for M in (False, True)]
    res = {}
    for variant in ("V1", "V2", "V3", "V4"):
        rows = []
        for b, k, M in grid:
            row = {"cand": cand_name(b, k, M)}
            for wn, (a, e) in WIN.items():
                per = {s: path_stats(dd[s], weights(dd[s], b, k, M), a, e, variant) for s in LONGS}
                row[wn] = {"sum_log%p": round(sum(p["log%p"] for p in per.values()), 2),
                           "sum_bh_log%p": round(sum(p["bh_log%p"] for p in per.values()), 2), "per": per}
                if wn in ("SEL", "CONF") and variant in ("V1", "V4"):
                    row[f"{wn}_cost"] = {f"{c*100:.2f}%": round(sum(path_stats(dd[s], weights(dd[s], b, k, M), a, e, variant, c)["log%p"] for s in LONGS), 2) for c in D.COST_SENS}
            rows.append(row)
        rows_sorted = sorted(rows, key=lambda x: -x["SEL"]["sum_log%p"])
        conf_vals = sorted([x["CONF"]["sum_log%p"] for x in rows], reverse=True)
        best = rows_sorted[0]
        res[variant] = {
            "sel_order": [(i + 1, x["cand"], x["SEL"]["sum_log%p"], x["CONF"]["sum_log%p"], x["RQ"]["sum_log%p"]) for i, x in enumerate(rows_sorted)],
            "best": best, "baseline": rows[0],
            "best_conf_rank_competition": 1 + sum(v > best["CONF"]["sum_log%p"] for v in conf_vals),
            "best_conf_rank_worst_tie": sum(v >= best["CONF"]["sum_log%p"] for v in conf_vals),
            "conf_dist": {"min": min(conf_vals), "median": float(np.median(conf_vals)), "max": max(conf_vals), "n_distinct": len(set(conf_vals))},
        }
        # SOXS
        soxl_base = weights(dd["SOXL"], 0, 1, False)
        sel_b, sel_k = int(best["cand"][1]), int(best["cand"].split("확인")[1][0])
        self_w = weights(dd["SOXS"], sel_b, sel_k, False)
        mirror_w = (1 - soxl_base).reindex(dd["SOXS"].index)
        res[variant]["SOXS"] = {
            "self_band": {wn: path_stats(dd["SOXS"], self_w, a, e, variant) for wn, (a, e) in WIN.items()},
            "mirror": {wn: path_stats(dd["SOXS"], mirror_w, a, e, variant) for wn, (a, e) in WIN.items()},
        }
    # 날짜 단위 상태 열(대조용)
    st_out = {}
    for s in LONGS:
        w = weights(dd[s], 0, 1, False)
        st_out[s] = {str(t.date()): float(v) for t, v in w.items() if t >= pd.Timestamp("2025-12-01")}
        wm = weights(dd[s], 0, 1, True)
        st_out[s + "_M"] = {str(t.date()): float(v) for t, v in wm.items() if t >= pd.Timestamp("2025-12-01")}
    res["state_after_close_default"] = st_out
    with open(os.path.join(OUT, "verify_e2_indep_raw.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    for v in ("V4", "V1"):
        r = res[v]
        print(f"== {v}")
        for row in r["sel_order"][:4]:
            print("  ", row)
        b = r["best"]
        print("  best", b["cand"], "SEL", b["SEL"]["sum_log%p"], "bh", b["SEL"]["sum_bh_log%p"], {s: (p["simple%"], p["mdd_close%"], p["changes"], p["false_exits"]) for s, p in b["SEL"]["per"].items()})
        print("  best CONF", b["CONF"]["sum_log%p"], "bh", b["CONF"]["sum_bh_log%p"], {s: (p["simple%"], p["bh_simple%"], p["mdd_close%"], p["mdd_open%"], p["bh_mdd_close%"], p["changes"], p["false_exits"]) for s, p in b["CONF"]["per"].items()})
        print("  cost", b.get("SEL_cost"), "conf rank", r["best_conf_rank_competition"], r["best_conf_rank_worst_tie"], r["conf_dist"])
        for m in ("self_band", "mirror"):
            for wn in ("SEL", "CONF"):
                p = r["SOXS"][m][wn]
                print("  SOXS", m, wn, p["log%p"], p["simple%"], p["bh_simple%"], p["mdd_close%"], p["mdd_open%"], p["changes"], p["false_exits"], p["exposure%"])


def false_exits_5d(d: pd.DataFrame, wt_prev: pd.Series, a: str, b: str) -> tuple[int, int]:
    """1단계·e2_grid 정의로 다시 셈: 창 안 대피 체결 뒤 5거래일 안에 더 높은 시가로 재매수."""
    h = (wt_prev.shift(1).fillna(1.0) > 0).to_numpy()
    o = d["Open"].to_numpy(float)
    n_ex = n_f = 0
    for i in range(1, len(h)):
        if h[i - 1] and not h[i] and a <= str(d.index[i].date()) <= b:
            n_ex += 1
            j = next((j for j in range(i + 1, len(h)) if h[j]), None)
            if j is not None and j - i <= 5 and o[j] > o[i]:
                n_f += 1
    return n_ex, n_f


def review():
    """2단계: e2_grid.py를 읽은 뒤 날짜 단위 대조와 반박 점검."""
    raw = json.load(open(os.path.join(OUT, "verify_e2_indep_raw.json"), encoding="utf-8"))
    e2 = json.load(open(os.path.join(OUT, "e2.json"), encoding="utf-8"))
    import e2_grid as G
    dd = {s: D.daily(s).copy() for s in LONGS + ["SOXS"]}
    for s_, df_ in dd.items():
        mm = D.minutes(s_)
        df_.attrs["ah_last"] = float(mm[mm.index.strftime("%Y-%m-%d") == "2026-12-08"]["Close"].iloc[-1])
    grid = [(b, k, M) for b in (0, 1, 2, 3) for k in (1, 2) for M in (False, True)]
    out = {}
    # 1) 날짜 단위 비중 대조(그날 시가에 적용되는 비중), 2024-06~2026-12-08 전체와 2026만
    mism_all, mism_26, n_all, n_26, first_diff = 0, 0, 0, 0, []
    for b, k, M in grid:
        for s in LONGS:
            mine = weights(dd[s], b, k, M).shift(1).fillna(1.0)
            theirs = G.run(s, b / 100, k, M)["w"]
            mine = mine.reindex(theirs.index)
            diff = (np.abs(mine.to_numpy() - theirs.to_numpy()) > 1e-12)
            m26 = theirs.index >= "2026-01-02"
            mism_all += int(diff.sum()); n_all += len(diff)
            mism_26 += int(diff[m26].sum()); n_26 += int(m26.sum())
            if diff.any():
                first_diff.append((cand_name(b, k, M), s, str(theirs.index[np.argmax(diff)].date())))
    mir_mine = (1 - weights(dd["SOXL"], 0, 1, False)).shift(1).fillna(0.0)
    mir_theirs = G.mirror_soxs()["w"]
    mir_diff = int((np.abs(mir_mine.reindex(mir_theirs.index).to_numpy() - mir_theirs.to_numpy()) > 1e-12).sum())
    self_mine = weights(dd["SOXS"], 0, 1, False).shift(1).fillna(1.0)
    self_theirs = G.run("SOXS", 0.0, 1, False)["w"]
    self_diff = int((np.abs(self_mine.reindex(self_theirs.index).to_numpy() - self_theirs.to_numpy()) > 1e-12).sum())
    out["date_level_match"] = {"long3_16cands_days": n_all, "mismatch_days": mism_all, "days_2026": n_26, "mismatch_2026": mism_26,
                               "first_diffs": first_diff[:10], "soxs_mirror_mismatch_days": mir_diff, "soxs_self_mismatch_days": self_diff,
                               "note": "차이는 EMA 씨앗(내 SMA 씨앗 대 ewm adjust=False 첫 값)에서만 생길 수 있다. 2024-06 앞부분."}
    # 2) 이동 전방 검증 독립 재계산
    months = []
    for m in range(1, 13):
        a = "2026-01-02" if m == 1 else f"2026-{m:02d}-01"
        z = min((pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"), "2026-12-08")
        months.append((f"2026-{m:02d}", a, z))
    W = {(b, k, M): {s: weights(dd[s], b, k, M) for s in LONGS} for b, k, M in grid}
    msum = {g: {mn: sum(path_stats(dd[s], W[g][s], a, z, "V4")["log%p"] for s in LONGS) for mn, a, z in months} for g in grid}
    wf, tot, base = [], 0.0, 0.0
    for mi in range(3, 12):
        prev = [months[j][0] for j in range(mi - 3, mi)]
        lb = {g: sum(msum[g][p] for p in prev) for g in grid}
        top = max(grid, key=lambda g: (round(lb[g], 6), -grid.index(g)))
        mn = months[mi][0]
        tot += msum[top][mn]; base += msum[grid[0]][mn]
        wf.append((mn, cand_name(*top), round(msum[top][mn], 2), round(msum[grid[0]][mn], 2)))
    out["walk_forward_indep"] = {"rows": wf, "wf_sum%p": round(tot, 2), "base_sum%p": round(base, 2), "diff%p": round(tot - base, 2),
                                 "reported": [e2["walk_forward"]["wf_sum_log%p"], e2["walk_forward"]["base_sum_log%p"]],
                                 "monthly_base": {mn: round(msum[grid[0]][mn], 2) for mn, _, _ in months}}
    # 3) 헛대피를 1단계 5거래일 정의로
    fe = {}
    for wn in ("SEL", "CONF"):
        a, z = WIN[wn]
        fe[wn] = {s: false_exits_5d(dd[s], W[grid[0]][s], a, z) for s in LONGS}
        fe[wn]["SOXS_self"] = false_exits_5d(dd["SOXS"], weights(dd["SOXS"], 0, 1, False), a, z)
    out["false_exits_5d_def(exits,false)"] = fe
    # 4) M 짝(내 숫자)
    v4 = raw["V4"]
    rows = {}
    for row in v4["sel_order"]:
        rows[row[1]] = row
    pairs = []
    for b in (0, 1, 2, 3):
        for k in (1, 2):
            off, on = rows[cand_name(b, k, False)], rows[cand_name(b, k, True)]
            pairs.append({"pair": f"띠{b}%·확인{k}일", "SEL_diff": round(on[2] - off[2], 2), "CONF_diff": round(on[3] - off[3], 2)})
    out["M_pairs_indep"] = {"rows": pairs, "M_wins_SEL": sum(p["SEL_diff"] > 0 for p in pairs), "M_wins_CONF": sum(p["CONF_diff"] > 0 for p in pairs),
                            "M_wins_both": sum(p["SEL_diff"] > 0 and p["CONF_diff"] > 0 for p in pairs)}
    # 5) 롱 3종목 상관(2026, 시가→다음 시가)과 상태 일치
    rr = pd.DataFrame({s: interval_returns(dd[s], "V4")["r"] for s in LONGS}).loc["2026-01-02":"2026-12-08"]
    st = pd.DataFrame({s: W[grid[0]][s].shift(1).fillna(1.0) for s in LONGS}).loc["2026-01-02":"2026-12-08"]
    rule = rr * st
    agree = float((st.nunique(axis=1) == 1).mean())
    pair_agree = {f"{a}-{b}": round(float((st[a] == st[b]).mean()), 3) for a, b in (("SOXL", "KORU"), ("SOXL", "MU"), ("KORU", "MU"))}
    out["long3_dependence_2026"] = {"ret_corr": rr.corr().round(3).to_dict(), "rule_ret_corr": rule.corr().round(3).to_dict(),
                                    "state_all3_same_share": round(agree, 3), "state_pair_same_share": pair_agree,
                                    "SEL_share_by_symbol%p": {s: v4["baseline"]["SEL"]["per"][s]["log%p"] for s in LONGS}}
    # 6) SEL 1위 여유와 이웃
    so = v4["sel_order"]
    out["selection"] = {"top3": so[:3], "margin_1_vs_2%p": round(so[0][2] - so[1][2], 2),
                        "best_conf_rank": v4["best_conf_rank_competition"], "conf_dist": v4["conf_dist"],
                        "conf_rank_of_sel_order": [r[3] for r in so]}
    with open(os.path.join(OUT, "verify_e2_review_raw.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "review":
        review()
    else:
        main()
