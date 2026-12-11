"""완결성 반박(critic_completeness) — 결론 '문턱 없음, 크게 빠질수록 방향이 아니라 출렁임'을 뒤집을 수 있는 빈칸 점검.

py data/derived/analysis/soxs_drawdown_odds_20261211/verify/critic_completeness.py  → verify/critic_completeness.json

1) 튄 값(1분봉 고가 스파이크)이 만든 가짜 고점·가짜 낙폭: 사건 수·제외·정리 뒤 재계산
2) 종가 기준 낙폭(꼬리 무시: 종가 누적 고점, 몸통 누적 고점) vs 본안(고가 누적 고점)
3) 2026-11 제외, 상위 5개 |효과| 날 제외, 둘 다
4) 방아쇠 시점에 전일 정규장 종가 대비 아래/위로 나눈 서술(무조건 대조 + 같은 부호 대조)
5) 추가: 닿음 비대칭 (DN3−UP3)−대조 — '방향이 아니라 출렁임' 직접 검정
6) 추가: 자료 무결성(큰 갭·큰 하루 폭 날 목록)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import study as S  # noqa: E402

NB = S.NB
KEYS = ("RC", "CONT", "UP3", "DN3", "RACE3")
OUT = HERE / "critic_completeness.json"
B = 5000


def f(x, nd=6):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return x
    return None if np.isnan(x) else round(x, nd)


def eff_block(x, tag, keys=KEYS, null="N_"):
    """x: 사건 DataFrame(이미 기간·부분집합 적용). 칸별 사건·대조 평균, 효과 [95%], 주 묶음 p."""
    out = {"days": int(len(x))}
    for k in keys:
        if null + k not in x:
            continue
        e = x[k] - x[null + k]
        b = S.boot(e, x["week"], S.seed_of("critic_c", tag, k, null)) if len(x) else dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
        out[k] = dict(n=int(b["n"]), event=f(x[k].mean()) if len(x) else None,
                      null=f(x.loc[x[k].notna(), null + k].mean()) if len(x) else None,
                      eff=f(b["mean"]), lo=f(b["lo"]), hi=f(b["hi"]), p=f(b["p"], 4))
    return out


def in26(df):
    return df[S.in_period(df["date"], "2026")]


def boot_diff(e1, w1, e2, w2, seed):
    """두 부분집합 평균 차(e1 − e2)를 주 묶음으로 함께 재표집."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    w1, w2 = np.asarray(w1), np.asarray(w2)
    k1, k2 = ~np.isnan(e1), ~np.isnan(e2)
    e1, w1, e2, w2 = e1[k1], w1[k1], e2[k2], w2[k2]
    if len(e1) < 3 or len(e2) < 3:
        return dict(diff=f(e1.mean() - e2.mean()) if len(e1) and len(e2) else None, lo=None, hi=None, p=None)
    u = np.unique(np.concatenate([w1, w2]))
    i1, i2 = np.searchsorted(u, w1), np.searchsorted(u, w2)
    s1, c1 = np.bincount(i1, e1, len(u)), np.bincount(i1, minlength=len(u))
    s2, c2 = np.bincount(i2, e2, len(u)), np.bincount(i2, minlength=len(u))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = s1[idx].sum(1) / c1[idx].sum(1)
        m2 = s2[idx].sum(1) / c2[idx].sum(1)
    d = m1 - m2
    d = d[~np.isnan(d)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return dict(diff=f(e1.mean() - e2.mean()), lo=f(np.quantile(d, .025)), hi=f(np.quantile(d, .975)), p=f(min(p, 1.0), 4))


def prev_close(D):
    """전일 정규장 종가(반일장 포함 직전 거래일의 종가 경매가). posthoc_critic.prev_close와 같은 정의를 다시 씀."""
    import exchange_calendars as xc
    d = pd.read_parquet(S.CACHE)
    d = d[d["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, c = d["open"].to_numpy(float), d["close"].to_numpy(float)
    s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":str(S.END.date())]
    opens = s["open"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = s["close"].dt.as_unit("ns").astype("int64").to_numpy()
    px = {}
    for k, day in enumerate(pd.to_datetime(np.array(s.index.date))):
        a, b = np.searchsorted(ns, [opens[k], closes[k]])
        if b <= a:
            continue
        j = b
        px[day] = o[j] if j < len(ns) and ns[j] == closes[k] else c[b - 1]
    days = sorted(px)
    prev = {days[i]: px[days[i - 1]] for i in range(1, len(days))}
    return np.array([prev.get(pd.Timestamp(x), np.nan) for x in D["dates"]])


# ───────────────────────── 1) 스파이크 ─────────────────────────

def spike_masks(D, th):
    O, H, L, C = (D[k][:, :NB] for k in ("O", "H", "L", "C"))
    auc = D["O"][:, NB:NB + 1]
    nH = np.concatenate([H[:, 1:], auc], axis=1)
    nL = np.concatenate([L[:, 1:], auc], axis=1)
    pH = np.concatenate([np.full((len(H), 1), np.nan), H[:, :-1]], axis=1)
    pL = np.concatenate([np.full((len(L), 1), np.nan), L[:, :-1]], axis=1)
    bh, bl = np.maximum(O, C), np.minimum(O, C)
    with np.errstate(invalid="ignore"):
        hs = (H > (1 + th) * bh) & (H > (1 + th) * nH)
        hs_iso = hs & ((H > (1 + th) * pH) | np.isnan(pH))
        ls = (L < (1 - th) * bl) & (L < (1 - th) * nL)
        ls_iso = ls & ((L < (1 - th) * pL) | np.isnan(pL))
    return hs, hs_iso, ls, ls_iso, bh, bl


def cleaned(D, hs, ls, bh, bl):
    H2, L2 = D["H"].copy(), D["L"].copy()
    H2[:, :NB] = np.where(hs, bh, D["H"][:, :NB])
    L2[:, :NB] = np.where(ls, bl, D["L"][:, :NB])
    G = dict(dates=D["dates"], O=D["O"], H=H2, L=L2, C=D["C"], atr=D["atr"], m_mid=D["m_mid"])
    S.finish(G)
    return G


# ───────────────────────── 2) 종가·몸통 기준 낙폭 ─────────────────────────

def detect_ref(D, refarr, d, delay=1):
    """방아쇠: 봉 종가 ≤ refarr_i × (1 − d)인 첫 봉(본안과 같은 하루 한 사건·다음 봉 시가)."""
    O, C = D["O"], D["C"]
    with np.errstate(invalid="ignore"):
        cond = (C[:, :NB] <= refarr * (1 - d)) & ~np.isnan(O[:, :NB])
    has = cond.any(1)
    sig = np.where(has, cond.argmax(1), -1)
    out = dict(day=[], sig=[], j=[], p0=[], refv=[])
    for kk in np.flatnonzero(has):
        i = sig[kk]
        m = i + delay
        if m >= NB:
            continue
        j = D["nxt"][kk, m]
        if j < 0:
            continue
        out["day"].append(kk); out["sig"].append(i); out["j"].append(j); out["p0"].append(O[kk, j])
        out["refv"].append(refarr[kk, i])
    dt = dict(day=int, sig=int, j=int, p0=float, refv=float)
    return {key: np.array(v, dtype=dt[key]) for key, v in out.items()}


def main():
    t0 = time.time()
    man = S.check_manifest()
    D = S.load()
    M = json.loads((S.RESULTS / "main.json").read_text(encoding="utf-8"))
    res = dict(manifest=man, notes={})

    # 기준선: 본 묶음 사건과 효과(재현 점검: main.json rc_eff와 같아야 함)
    base, base_ev = {}, {}
    repro = {}
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        ev = S.primary_events(D, d)
        df = S.outcomes(D, ev, vm=True)
        base[dk], base_ev[dk] = df, ev
        x = in26(df)
        mine = float((x["RC"] - x["N_RC"]).mean())
        repro[dk] = dict(n=int(len(x)), rc_eff=f(mine), main_json=f(M["judge"][dk]["rc_eff"]),
                         same=bool(abs(mine - M["judge"][dk]["rc_eff"]) < 1e-9 and len(x) == M["judge"][dk]["n"]))
    res["repro_baseline"] = repro
    assert all(v["same"] for v in repro.values()), repro
    res["baseline_2026"] = {dk: eff_block(in26(df), f"base{dk}") for dk, df in base.items()}

    # ── 1) 스파이크 ──
    sp = {}
    for th in (0.01, 0.02, 0.03):
        hs, hs_iso, ls, ls_iso, bh, bl = spike_masks(D, th)
        d26 = np.asarray(S.in_period(pd.Series(D["dates"]), "2026"))
        blk = dict(
            bars_high_spike_2026=int(hs[d26].sum()), days_with_high_spike_2026=int(hs[d26].any(1).sum()),
            bars_high_spike_iso_2026=int(hs_iso[d26].sum()),
            high_spike_bar0_2026=int(hs[d26, 0].sum()),
            bars_low_spike_2026=int(ls[d26].sum()), days_with_low_spike_2026=int(ls[d26].any(1).sum()),
            days_2026=int(d26.sum()), per_D={})
        for d in S.D_GRID:
            dk = f"{d*100:g}"
            df, ev = base[dk], base_ev[dk]
            hb = D["HT"][ev["day"], ev["sig"]]
            flag = hs[ev["day"], hb]
            flag_iso = hs_iso[ev["day"], hb]
            # 스파이크 크기: 고점 봉 고가 / max(몸통 위, 다음 봉 고가) − 1
            auc = D["O"][ev["day"], NB]
            nxtH = np.where(hb + 1 < NB, D["H"][ev["day"], np.minimum(hb + 1, NB - 1)], auc)
            mag = D["H"][ev["day"], hb] / np.maximum(bh[ev["day"], hb], nxtH) - 1
            df = df.assign(spk=flag, spk_iso=flag_iso, spk_mag=mag)
            x = in26(df)
            row = dict(events_2026=int(len(x)), high_set_by_spike=int(x["spk"].sum()),
                       high_set_by_isolated_spike=int(x["spk_iso"].sum()),
                       spike_dates=[str(t.date()) for t in x.loc[x["spk"], "date"]][:30],
                       spike_mag_median=f(x.loc[x["spk"], "spk_mag"].median()) if x["spk"].any() else None)
            if th == 0.02:
                row["excluded"] = eff_block(x[~x["spk"]], f"spkx{dk}")
                det = []
                for r in x[x["spk"]].itertuples():
                    kk, i = int(r.day), int(D["HT"][r.day, base_ev[dk]["sig"][list(base_ev[dk]["day"]).index(r.day)]])
                    sg = int(base_ev[dk]["sig"][list(base_ev[dk]["day"]).index(r.day)])
                    real_hi = float(np.nanmax(np.where(hs[kk, :sg + 1], bh[kk, :sg + 1], D["H"][kk, :sg + 1])))
                    det.append(dict(date=str(r.date.date()), spike_bar=i, bar_ohlc=[f(D[c][kk, i], 4) for c in "OHLC"],
                                    next_high=f(D["H"][kk, i + 1], 4), trigger_close=f(D["C"][kk, sg], 4),
                                    drawdown_vs_spike_high=f(1 - D["C"][kk, sg] / D["H"][kk, i], 4),
                                    drawdown_vs_clean_high=f(1 - D["C"][kk, sg] / real_hi, 4)))
                row["spike_event_detail"] = det
            blk["per_D"][dk] = row
        if th in (0.01, 0.02):
            G = cleaned(D, hs, ls, bh, bl)
            cl = {}
            for d in S.D_GRID:
                dk = f"{d*100:g}"
                ev2 = S.primary_events(G, d)
                df2 = S.outcomes(G, ev2, vm=False)
                x2, x0 = in26(df2), in26(base[dk])
                s0, s2 = set(x0["day"]), set(x2["day"])
                same_day = x0.merge(x2[["day", "j"]], on="day", suffixes=("", "_2"))
                cl[dk] = dict(events_2026=int(len(x2)), lost_days=int(len(s0 - s2)), new_days=int(len(s2 - s0)),
                              same_day_entry_moved=int((same_day["j"] != same_day["j_2"]).sum()),
                              eff=eff_block(x2, f"clean{th}{dk}"))
            blk["cleaned_rerun"] = cl
        sp[f"{th*100:g}%"] = blk
    res["1_spikes"] = sp

    # ── 2) 종가·몸통 기준 낙폭 ──
    Cn = np.where(np.isnan(D["C"][:, :NB]), -np.inf, D["C"][:, :NB])
    CM = np.maximum.accumulate(Cn, axis=1)
    BT = np.maximum.accumulate(np.where(np.isnan(D["O"][:, :NB]), -np.inf, np.maximum(D["O"][:, :NB], D["C"][:, :NB])), axis=1)
    cb = {}
    for lab, ref in (("close_runmax", CM), ("body_runmax", BT)):
        cb[lab] = {}
        for d in S.D_GRID:
            dk = f"{d*100:g}"
            ev = detect_ref(D, ref, d)
            df = S.outcomes(D, ev, vm=False)
            x, x0 = in26(df), in26(base[dk])
            s0, s1 = set(x0["day"]), set(x["day"])
            both = x0.merge(x[["day", "j"]], on="day", suffixes=("", "_c"))
            # 같은 날의 고가 기준 실제 낙폭(종가 기준 사건 시점)
            dd_high = 1 - D["C"][ev["day"], ev["sig"]] / D["HM"][ev["day"], ev["sig"]]
            cb[lab][dk] = dict(events_2026=int(len(x)), primary_events_2026=int(len(x0)),
                               overlap_days=int(len(s0 & s1)), only_primary=int(len(s0 - s1)), only_this=int(len(s1 - s0)),
                               median_entry_delay_vs_primary_min=f(np.median(both["j_c"] - both["j"])) if len(both) else None,
                               median_drawdown_from_high_at_trigger=f(np.median(dd_high[S.in_period(pd.Series(D["dates"][ev["day"]]), "2026").to_numpy()])),
                               eff=eff_block(x, f"{lab}{dk}"))
        ps = [cb[lab][f"{d*100:g}"]["eff"]["RC"]["p"] for d in S.D_GRID]
        adj = S.holm([1.0 if p is None else p for p in ps])
        for d, a in zip(S.D_GRID, adj):
            cb[lab][f"{d*100:g}"]["eff"]["RC"]["p_holm"] = f(a, 4)
    res["2_close_based"] = cb

    # ── 3) 2026-11 제외·상위 5 |효과| 제외 ──
    sens = {}
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        x = in26(base[dk]).copy()
        x["e"] = x["RC"] - x["N_RC"]
        nov = (x["date"].dt.month == 11).to_numpy()
        top5 = x["e"].abs().nlargest(5).index
        is_top = x.index.isin(top5)
        sens[dk] = dict(
            nov_days=int(nov.sum()),
            nov_only=eff_block(x[nov], f"novonly{dk}"),
            excl_nov=eff_block(x[~nov], f"exnov{dk}"),
            excl_top5_abs=eff_block(x[~is_top], f"extop{dk}"),
            excl_both=eff_block(x[~nov & ~is_top], f"exboth{dk}"),
            top5=[dict(date=str(r.date.date()), j=int(r.j), eff=f(r.e)) for r in x.loc[top5].itertuples()])
        # 달별 기여
        g = x.groupby(x["date"].dt.month)["e"].agg(["count", "sum", "mean"])
        sens[dk]["by_month_RC"] = {int(m): dict(n=int(r["count"]), sum=f(r["sum"]), mean=f(r["mean"])) for m, r in g.iterrows()}
        gd = x.assign(dn=x["DN3"] - x["N_DN3"]).groupby(x["date"].dt.month)["dn"].agg(["count", "mean"])
        sens[dk]["by_month_DN3"] = {int(m): dict(n=int(r["count"]), mean=f(r["mean"])) for m, r in gd.iterrows()}
    for var in ("excl_nov", "excl_top5_abs", "excl_both"):
        ps = [sens[f"{d*100:g}"][var]["RC"]["p"] for d in S.D_GRID]
        adj = S.holm([1.0 if p is None else p for p in ps])
        for d, a in zip(S.D_GRID, adj):
            sens[f"{d*100:g}"][var]["RC"]["p_holm"] = f(a, 4)
    res["3_sensitivity"] = sens

    # ── 4) 전일 종가 대비 아래/위 ──
    pc = prev_close(D)
    T = D["T"]
    pcs = {}
    res["notes"]["prev_close_nan_days"] = int(np.isnan(pc).sum())
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        df = base[dk].copy()
        ev = base_ev[dk]
        df["vs_pc"] = D["C"][ev["day"], ev["sig"]] / pc[ev["day"]] - 1
        df["vs_open"] = D["C"][ev["day"], ev["sig"]] / D["O"][ev["day"], 0] - 1
        # 같은 부호 대조: 같은 묶음 다른 날 중 진입 직전 봉 종가가 전일 종가 대비 같은 쪽인 날
        cond_null = {k: np.full(len(df), np.nan) for k in KEYS}
        npool = np.zeros(len(df), int)
        for e, (a, m, s) in enumerate(zip(df["day"].to_numpy(), df["j"].to_numpy(), df["vs_pc"].to_numpy())):
            mem = D["pools"][int(D["month"][a])]
            mem = mem[mem != a]
            sb = D["C"][mem, m - 1] / pc[mem] - 1
            ok = ~np.isnan(sb)
            pick = mem[ok & ((sb < 0) == (s < 0))] if not np.isnan(s) else mem[:0]
            npool[e] = len(pick)
            for k in KEYS:
                v = T[k][pick, m]
                v = v[~np.isnan(v)]
                cond_null[k][e] = v.mean() if len(v) else np.nan
        for k in KEYS:
            df["C_" + k] = cond_null[k]
        df["npool_same_sign"] = npool
        x = in26(df)
        dn, up = x[x["vs_pc"] < 0], x[x["vs_pc"] >= 0]
        row = dict(net_down_days=int(len(dn)), net_up_days=int(len(up)),
                   median_pool_same_sign=f(np.median(x["npool_same_sign"])),
                   net_down=dict(vs_all=eff_block(dn, f"pcdn{dk}"), vs_same_sign=eff_block(dn, f"pcdnC{dk}", null="C_")),
                   net_up=dict(vs_all=eff_block(up, f"pcup{dk}"), vs_same_sign=eff_block(up, f"pcupC{dk}", null="C_")))
        diffs = {}
        for k in ("RC", "CONT", "DN3", "RACE3"):
            diffs[k] = boot_diff((dn[k] - dn["N_" + k]).to_numpy(), dn["week"].to_numpy(),
                                 (up[k] - up["N_" + k]).to_numpy(), up["week"].to_numpy(),
                                 S.seed_of("pcdiff", dk, k))
        row["down_minus_up_effect_vs_all"] = diffs
        # 위(전일 종가 위) 묶음이 어디에 몰렸는가: 구간·11월·장 초반·갭 상승
        upx = up.copy()
        gap_up = (D["O"][upx["day"].to_numpy(), 0] > pc[upx["day"].to_numpy()])
        conc = dict(early_entry_before_1030=int((upx["j"] < 60).sum()), gap_up_open=int(gap_up.sum()),
                    nov=int((upx["date"].dt.month == 11).sum()),
                    dates=[str(t.date()) for t in upx["date"]][:60])
        for per in ("H1", "H2", "Q4"):
            conc[per] = eff_block(upx[S.in_period(upx["date"], per)], f"pcup{per}{dk}", keys=("RC", "CONT", "DN3"))
        conc["excl_nov"] = eff_block(upx[upx["date"].dt.month != 11], f"pcupxn{dk}", keys=("RC", "CONT", "DN3"))
        conc["late_entry_after_1030"] = eff_block(upx[upx["j"] >= 60], f"pcuplate{dk}", keys=("RC", "CONT", "DN3"))
        row["net_up_concentration"] = conc
        pcs[dk] = row
    allp = [(dk, k, v["p"]) for dk, r in pcs.items() for k, v in r["down_minus_up_effect_vs_all"].items() if v["p"] is not None]
    adj = S.holm([p for _, _, p in allp])
    pcs["family_holm_down_minus_up"] = dict(
        tests=len(allp), min_raw_p=f(min(p for _, _, p in allp), 4),
        min_holm_p=f(float(np.min(adj)), 4),
        smallest=[dict(D=a, outcome=b, p=f(p, 4), p_holm=f(q, 4)) for (a, b, p), q in sorted(zip(allp, adj), key=lambda z: z[0][2])[:5]])
    res["4_prev_close_split"] = pcs

    # ── 5) 닿음 비대칭: (DN3 − UP3) − 대조 ──
    asym = {}
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        x = in26(base[dk]).copy()
        x["A"] = x["DN3"] - x["UP3"]
        x["N_A"] = x["N_DN3"] - x["N_UP3"]
        x["V_A"] = x["V_DN3"] - x["V_UP3"]
        asym[dk] = dict(vs_same_minute=eff_block(x, f"asymN{dk}", keys=("A",)),
                        vs_vol_matched=eff_block(x, f"asymV{dk}", keys=("A",), null="V_"),
                        q4_vs_same_minute=eff_block(x[S.in_period(x["date"], "Q4")], f"asymQ{dk}", keys=("A",)))
    res["5_touch_asymmetry"] = asym

    # ── 6) 자료 무결성 ──
    gap = D["O"][:, 0] / pc - 1
    rngd = np.nanmax(D["H"][:, :NB], 1) / np.nanmin(D["L"][:, :NB], 1) - 1
    big = np.flatnonzero((np.abs(gap) > 0.15) | (rngd > 0.30))
    res["6_integrity"] = dict(
        big_gap_or_range_days=[dict(date=str(D["dates"][k].date()), gap=f(gap[k], 4), range=f(rngd[k], 4)) for k in big],
        max_abs_gap=f(np.nanmax(np.abs(gap)), 4), max_range=f(np.nanmax(rngd), 4))
    # ── 요약: 변형마다 RC 효과 부호·최소 Holm p, 최소 검출 효과(80% 검정력) ──
    var_rc = {}
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        v = {"baseline": res["baseline_2026"][dk]["RC"]["eff"],
             "clean1%": sp["1%"]["cleaned_rerun"][dk]["eff"]["RC"]["eff"],
             "clean2%": sp["2%"]["cleaned_rerun"][dk]["eff"]["RC"]["eff"],
             "close_runmax": cb["close_runmax"][dk]["eff"]["RC"]["eff"],
             "body_runmax": cb["body_runmax"][dk]["eff"]["RC"]["eff"],
             "excl_nov": sens[dk]["excl_nov"]["RC"]["eff"],
             "excl_top5": sens[dk]["excl_top5_abs"]["RC"]["eff"],
             "excl_both": sens[dk]["excl_both"]["RC"]["eff"]}
        lo, hi = res["baseline_2026"][dk]["RC"]["lo"], res["baseline_2026"][dk]["RC"]["hi"]
        se = (hi - lo) / 3.92
        var_rc[dk] = dict(effects=v, all_negative=bool(all(x < 0 for x in v.values())),
                          mde80_unadjusted=f(2.80 * se), mde80_bonferroni10=f((2.807 + 0.842) * se))
    holm_min = {}
    for name, block in (("close_runmax", cb["close_runmax"]), ("body_runmax", cb["body_runmax"])):
        holm_min[name] = f(min(block[f"{d*100:g}"]["eff"]["RC"]["p_holm"] for d in S.D_GRID), 4)
    for var in ("excl_nov", "excl_top5_abs", "excl_both"):
        holm_min[var] = f(min(sens[f"{d*100:g}"][var]["RC"]["p_holm"] for d in S.D_GRID), 4)
    res["summary"] = dict(rc_effect_by_variant=var_rc, min_holm_p_by_variant=holm_min)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT, res["seconds"], "s")


if __name__ == "__main__":
    main()
