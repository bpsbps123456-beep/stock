"""SOXL·SOXS 롱숏 연구 — 숏 다리(SOXS) 고정 규칙 사건표 (2026-12-08, protocol.md §4, 관문 G6·G7·G8 입력).

앞 연구(red_run_short_20261207)의 고정 규칙 R1·U3_C0_kst·U4_C0_kst·J1(bear25.frozen_rules)을 엔진 그대로 불러,
순차로 거르기 전 '모든' 체결 가능한 신호 사건을 표로 남긴다. 결합 엔진이 다시 순차로 고르고, 반대 신호 때 아무 5분봉에서
일찍 닫을 수 있도록 실행 종목·진입 5분봉 번호(ej = engine.exec_arrays('SOXS') 의 행 번호, 같은 era·cutoff 세계)를 함께 둔다.

변형
- main     : era 'live', cutoff 2026-12-07 20:00 ET(12/7 세션 끝), 세션 2025-09-02 ~ 2026-12-07
- aux2025  : era '2025a', 기본 cutoff(2026-12-04 20:00 ET). 판정 창은 2025-01-02 ~ 2025-12-31
- off10/20/30 : main 세계에서 40분(J1은 30분) 시간봉 경계를 +10·+20·+30분(gates.set_offset = engine.set_bar_offset + 캐시 비우기)
- stress   : main 세계, 진입 10분 지연(verify3_fill.attach 와 같다: t_sig+10분 뒤 첫 봉, kst 확인도 미룬 시각) + 반 호가 3배
             (verify3_fill.simulate cost_mult=3: 매수가·손절·기한 청산의 반 호가 3배, 목표 체결 문턱은 엔진 1배 그대로)

청산은 verify3_fill.simulate(엔진 at_close·손절·목표 판정을 독립으로 다시 짠 것, 모듈 전역을 세계마다 다시 묶는다)로 계산하고,
지연·비용 없는 세계마다 엔진 exit_matrix(scan.load) 결과와 사건·수익률·청산 시각이 같은지 확인한다.

결과: ../results/short_events_{main,aux2025,off10,off20,off30,stress}.parquet, ../results/short_summary.json
사용: py short_leg.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RR = STUDY.parent / "red_run_short_20261207" / "code"
sys.path.insert(0, str(RR))

import atoms_ma as AM          # noqa: E402
import atoms_regime as AR      # noqa: E402
import bear25 as B             # noqa: E402
import engine as E             # noqa: E402
import gates as G              # noqa: E402
import h2_gates as H           # noqa: E402
import scan as S               # noqa: E402
import verify3_fill as V3      # noqa: E402  (import 시점 EX 는 기본 세계 → bind_v3 로 다시 묶는다)

OUT = STUDY / "results"
MAIN_CUTOFF = pd.Timestamp("2026-12-07 20:00", tz=E.ET)
RULES = ("R1", "U3_C0_kst", "U4_C0_kst", "J1")
EXEC_SYM = "SOXS"

WINDOWS = {   # protocol §0 (세션일, 끝 포함)
    "y2026": ("2026-01-02", "2026-12-07"),
    "A_sel_H1": ("2026-01-02", "2026-06-30"),
    "A_conf_H2": ("2026-07-01", "2026-12-07"),
    "B_sel_JulSep": ("2026-07-01", "2026-09-30"),
    "B_conf_Oct_Dec7": ("2026-10-01", "2026-12-07"),
    "recent_q": ("2026-09-08", "2026-12-07"),
}
AUX_WINDOWS = {"aux2025": ("2025-01-02", "2025-12-31"), "aux2025_sep_dec": ("2025-09-02", "2025-12-31")}

VARIANTS = {   # 이름: (era, cutoff, bar_offset, delay_min, cost_mult)
    "main": ("live", MAIN_CUTOFF, 0, 0, 1.0),
    "aux2025": ("2025a", None, 0, 0, 1.0),
    "off10": ("live", MAIN_CUTOFF, 10, 0, 1.0),
    "off20": ("live", MAIN_CUTOFF, 20, 0, 1.0),
    "off30": ("live", MAIN_CUTOFF, 30, 0, 1.0),
    "stress": ("live", MAIN_CUTOFF, 0, 10, 3.0),
}


def rules():
    fr = {r["name"]: r for r in B.frozen_rules()}
    return {n: fr[n] for n in RULES}


# ---------------------------------------------------------------- 세계
def bind_v3():
    """verify3_fill 의 모듈 전역(실행 종목 배열)을 지금 세계의 exec_arrays('SOXS') 로 다시 묶는다."""
    ex = E.exec_arrays(EXEC_SYM)
    V3.EX = ex
    V3.T, V3.O, V3.HH, V3.L, V3.C, V3.V, V3.HS, V3.PH, V3.WALL, V3.SD = (
        ex[k] for k in ("t", "o", "h", "l", "c", "v", "hs", "ph", "wall", "sd"))
    V3.NEX = len(V3.T)
    V3.DAYS, V3.OPENS, V3.CLOSES, V3.ENDS = E.calendar()


def world(era, cutoff, offset):
    E.set_era(era)
    E.set_cutoff(cutoff)
    G.set_offset(offset)          # 시간봉·사건·원자 캐시와 scan.load 를 비운다
    bind_v3()


def spec_of(c):
    e = E.EXITS[E.EXIT_NAMES.index(c["exit"])]
    dl = e["dl"]
    assert dl.startswith("C") and dl[1:].isdigit(), dl      # 네 규칙 모두 LOC 기한(C0·C1·C2) 청산
    return e["sl"], e["tp"], int(dl[1:])


# ---------------------------------------------------------------- 사건표
def raw_events(c):
    """체결 전 신호(k·필터 적용). 필터는 h2_gates.mask_of(연구가 쓴 것과 같은 함수), 원래 신호 시각 기준."""
    src = E.PAIRS[c["pair"]][0]
    ev = E.events(src, int(c["size"]), c["mode"], c["red"], c["entry"])
    ev = ev[ev.k == int(c["k"])].reset_index(drop=True)
    m = H.mask_of(c, ev)
    return ev[m].reset_index(drop=True), int(len(ev))


def build(name, c, delay_min=0, cost_mult=1.0):
    raw, n_k = raw_events(c)
    ev2 = raw.copy()
    ev2["t_sig_orig"] = ev2["t_sig"]
    ev2["t_sig"] = ev2["t_sig"] + delay_min * E.NS_MIN            # verify3_fill.attach 와 같다
    ev2 = ev2[ev2["t_sig"] < E.CUTOFF_NS].reset_index(drop=True)
    att = E.attach_entry(ev2, E.PAIRS[c["pair"]][1], c["exec"])
    sl, tp, cap = spec_of(c)
    ret, xt, mae, how = V3.simulate(att, sl, tp, cap, cost_mult=cost_mult)
    T, CL = V3.T, V3.CLOSES
    ej = att["ej"].to_numpy()
    sdi = V3.SD[ej]
    base_sd = sdi + (T[ej] >= CL[np.clip(sdi, 0, len(CL) - 1)] - 5 * E.NS_MIN).astype(np.int64)
    t_deadline = CL[np.clip(base_sd + cap, 0, len(CL) - 1)]
    exit_j = np.full(len(att), -1, np.int64)
    for i in range(len(att)):
        if xt[i] < 0:
            continue
        if how[i] in ("SL", "TP"):
            exit_j[i] = int(np.searchsorted(T, xt[i] - 5 * E.NS_MIN, side="left"))
        else:  # LOC: 시각 Tc 에 시작하는 봉이 있으면 그 봉(시가), 없으면 직전 봉(종가)
            k = int(np.searchsorted(T, xt[i], side="left"))
            exit_j[i] = k if (k < len(T) and T[k] == xt[i]) else k - 1
    days = E.calendar()[0]
    df = pd.DataFrame({
        "rule": name, "exec_symbol": EXEC_SYM, "direction": "short",
        "src": E.PAIRS[c["pair"]][0], "size": int(c["size"]), "k": att["k"].to_numpy(),
        "t_sig": att["t_sig_orig"].to_numpy().astype(np.int64),       # 원래 신호 시각(지연 전)
        "t_sig_eff": att["t_sig"].to_numpy().astype(np.int64),        # 지연 반영 주문 시각
        "t_entry": att["t_entry"].to_numpy().astype(np.int64),
        "ej": ej.astype(np.int64),
        "entry_open": V3.O[ej], "entry_hs": V3.HS[ej],
        "epx": V3.O[ej] * (1 + cost_mult * V3.HS[ej]),               # 반 호가(×cost_mult) 포함 매수가
        "sd_entry": att["sd_entry"].to_numpy().astype(np.int64),
        "session_date": days[np.clip(att["sd_entry"].to_numpy(), 0, len(days) - 1)].astype(str),
        "ph_entry": np.array(E.PHASES)[att["ph_entry"].to_numpy()],
        "t_deadline": t_deadline.astype(np.int64),
        "t_exit": xt.astype(np.int64), "exit_j": exit_j,
        "exit_how": np.where(how == "CAP", "LOC", how).astype(str),
        "ret": ret, "mae": mae, "resolved": ~np.isnan(ret),
        "exit_rule": c["exit"], "exec_mode": c["exec"],
        "delay_min": delay_min, "cost_mult": cost_mult, "bar_offset": int(E._OFFSET["min"]),
    })
    df["exit_how"] = np.where(df["resolved"], df["exit_how"], "OPEN_AT_CUTOFF")
    meta = {"signals_k": n_k, "signals_filtered": int(len(raw)), "filled": int(len(att)),
            "resolved": int(df.resolved.sum())}
    return df, meta


def engine_check(c, df):
    """지연·비용 없는 세계: 엔진 exit_matrix(scan.load)와 사건·수익률·청산 시각이 같은지."""
    ev, R, XT = S.load(H.base_of(c))
    s = E.EXIT_NAMES.index(c["exit"])
    m = (ev.k.to_numpy() == int(c["k"])) & H.mask_of(c, ev)
    te = ev[m].t_entry.to_numpy()
    r_eng, x_eng = R[m, s], XT[m, s]
    same = len(te) == len(df) and np.array_equal(te, df.t_entry.to_numpy())
    out = {"n_engine": int(m.sum()), "n_mine": int(len(df)), "same_t_entry": bool(same)}
    if same:
        out["max_abs_ret_diff"] = float(np.nanmax(np.abs(r_eng - df.ret.to_numpy()))) if len(df) else 0.0
        out["same_nan"] = bool(np.array_equal(np.isnan(r_eng), np.isnan(df.ret.to_numpy())))
        ok = ~np.isnan(r_eng)
        out["same_t_exit"] = bool(np.array_equal(x_eng[ok], df.t_exit.to_numpy()[ok]))
    return out


# ---------------------------------------------------------------- 순차 성과
def _idx_range(a, b):
    return E.session_index(a), E.session_index(b)


def seq_window(df, a, b, local=True):
    """창 [a,b](세션일) 순차 성과. local=True: 창 안에서 새로 순차(빈손 시작), False: 전체 순차 뒤 창으로 자름(engine.strategy_report)."""
    lo, hi = _idx_range(a, b)
    sd = df.sd_entry.to_numpy()
    wm = (sd >= lo) & (sd <= hi)
    r = df.ret.to_numpy()
    if local:
        take = np.zeros(len(df), bool)
        idx = np.flatnonzero(wm)
        take[idx[E.sequential(df.t_entry.to_numpy()[idx], df.t_exit.to_numpy()[idx], r[idx])]] = True
    else:
        take = E.sequential(df.t_entry.to_numpy(), df.t_exit.to_numpy(), r) & wm
    rr = r[take]
    o = {"n": int(len(rr)), "compound": float(np.prod(1 + rr) - 1) if len(rr) else None,
         "mean": float(rr.mean()) if len(rr) else None, "win": float((rr > 0).mean()) if len(rr) else None,
         "worst": float(rr.min()) if len(rr) else None, "events_in_window": int(wm.sum()),
         "unresolved_in_window": int((wm & np.isnan(r)).sum())}
    return o, take


def monthly(df, take):
    sd = df.sd_entry.to_numpy()
    mon = E.month_of(sd[take])
    r = df.ret.to_numpy()[take]
    g = pd.Series(r).groupby(mon)
    return {m: {"n": int(len(x)), "compound": float(np.prod(1 + x) - 1)} for m, x in g}


def r4(o):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}


# ---------------------------------------------------------------- 검증(연구 원래 설정)
def validate():
    out = {}
    world(None, None, 0)
    R_ = rules()
    ref = {
        "R1": {"y2026": (169, 2.417), "h1": (38, 0.275), "h2": (131, 1.679), "q4": (77, 1.033), "aux2025": (24, -0.009)},
        "U3_C0_kst": {"s1": (54, 0.24569831414894305), "s2": (40, 0.24935361026025515), "h2": (94, 0.5563176860770949)},
        "U4_C0_kst": {"s1": (36, 0.7761257323486712), "s2": (25, 0.5664934708143272), "h2": (61, 1.7822893630695078)},
        "J1": {"s1": (11, 1.1577894314712451), "s2": (11, 0.8131332200396191), "h2": (22, 2.9123597000509167)},
    }
    src_ref = {"R1": "regime/report.md §1 표, regime/verify2_indep_stress.json base(전체 순차 뒤 창 자름, engine.strategy_report)",
               "U3_C0_kst": "h2/gates.json detail(h2_gates.seq: 전체 순차 뒤 창 자름)",
               "U4_C0_kst": "h2/gates.json detail", "J1": "h2/gates.json detail"}
    for name, c in R_.items():
        df, meta = build(name, c)
        d = {"engine_check": engine_check(c, df), "reference_source": src_ref[name], "windows": {}}
        for w, (n_ref, cum_ref) in ref[name].items():
            a, b = E.WINDOWS[w]
            g, _ = seq_window(df, a, b, local=False)
            loc, _ = seq_window(df, a, b, local=True)
            d["windows"][w] = {"range": [a, b], "ref_n": n_ref, "ref_compound": cum_ref,
                               "mine_global_seq": [g["n"], round(g["compound"], 6) if g["compound"] is not None else None],
                               "mine_window_local_seq": [loc["n"], round(loc["compound"], 6) if loc["compound"] is not None else None],
                               "match_global": bool(g["n"] == n_ref and g["compound"] is not None
                                                    and abs(g["compound"] - cum_ref) < (5e-4 if name == "R1" else 1e-6))}
        out[name] = d
    # 2025 하락장 확인(bear25/rules.csv: era 2025a, 창 안에서 새로 순차)
    world("2025a", None, 0)
    rc = pd.read_csv(B.OUT / "rules.csv")
    for name, c in rules().items():
        df, _ = build(name, c)
        row = rc[rc.name == name].iloc[0]
        d = {"engine_check": engine_check(c, df), "reference_source": "bear25/rules.csv(창 안 순차)"}
        for w in ("bear25", "below25"):
            a, b = E.WINDOWS[w]
            loc, _ = seq_window(df, a, b, local=True)
            d[w] = {"ref": [int(row[f"{w}_n"]), float(row[f"{w}_cum"])],
                    "mine_window_local_seq": [loc["n"], loc["compound"]],
                    "match": bool(loc["n"] == int(row[f"{w}_n"]) and abs(loc["compound"] - float(row[f"{w}_cum"])) < 1e-9)}
        out[name + "_2025a"] = d
    return out


# ---------------------------------------------------------------- 미래정보 점검
def causality():
    """main 세계에서 R1(일봉 전제)·J1(EMA60 기울기) 필터를 신호 시각에서 자료를 잘라 다시 계산해도 같은지(engine.causality_check)."""
    world("live", MAIN_CUTOFF, 0)
    r1 = E.causality_check(lambda ctx: {"reg.ema20.close": AR.regime_masks(ctx.t)["reg.ema20.close"]},
                           pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", n_cuts=30)
    j1 = E.causality_check(lambda ctx: {"ma.slope_flip_ema60_j6": AM.atoms(ctx)["ma.slope_flip_ema60_j6"]},
                           pair="SOXX>SOXS", size=30, mode="24h", red="co", entry="break", n_cuts=30)
    world("live", MAIN_CUTOFF, 0)
    return {"R1_filter_bad": r1, "J1_filter_bad": j1}


def timing_checks(df):
    ok = df.resolved.to_numpy()
    return {"entry_after_signal": bool((df.t_entry >= df.t_sig_eff).all()),
            "entry_within_15m": bool(((df.t_entry - df.t_sig_eff) <= 15 * E.NS_MIN).all()),
            "exit_after_entry": bool((df.t_exit[ok] > df.t_entry[ok]).all()),
            "exit_j_after_ej": bool((df.exit_j[ok] > df.ej[ok]).all()),
            "exit_before_cutoff": bool((df.t_exit[ok] <= E.CUTOFF_NS).all()),
            "kst_entries": bool(E.kst_open(df.t_entry.to_numpy()).all())}


# ---------------------------------------------------------------- 본 실행
def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    summary = {"protocol": "soxl_soxs_longshort_20261208/protocol.md §4 (숏 다리), 관문 G6·G7·G8 입력",
               "rules": {n: {k: c[k] for k in ("pair", "size", "mode", "red", "entry", "exec", "k", "filt", "exit")}
                         for n, c in rules().items()},
               "windows": {**WINDOWS, **AUX_WINDOWS}}
    print("검증(연구 원래 설정)…", flush=True)
    summary["validation"] = validate()
    print(json.dumps(summary["validation"], ensure_ascii=False, default=str)[:3000], flush=True)
    summary["causality"] = causality()
    print("미래정보", summary["causality"], flush=True)
    summary["variants"] = {}
    for vname, (era, cut, off, delay, cm) in VARIANTS.items():
        world(era, cut, off)
        frames, vs = [], {"era": era, "cutoff_et": (pd.Timestamp(E.CUTOFF_NS, tz="UTC").tz_convert(E.ET).strftime("%Y-%m-%d %H:%M")),
                          "bar_offset_min": off, "entry_delay_min": delay, "half_spread_mult": cm, "rules": {}}
        for name, c in rules().items():
            df, meta = build(name, c, delay, cm)
            df["variant"] = vname
            df["era"] = era or "default"
            d = {"counts": meta, "timing": timing_checks(df)}
            if delay == 0 and cm == 1.0:
                d["engine_check"] = engine_check(c, df)
            wins = AUX_WINDOWS if vname == "aux2025" else WINDOWS
            d["seq_window_local"] = {}
            for w, (a, b) in wins.items():
                o, take = seq_window(df, a, b, local=True)
                d["seq_window_local"][w] = r4(o)
                if w in ("y2026", "aux2025"):
                    d["monthly_" + w] = {m: r4(v) for m, v in monthly(df, take).items()}
            if vname != "aux2025":
                g, _ = seq_window(df, *WINDOWS["y2026"], local=False)
                d["y2026_global_seq"] = r4(g)
                d["events_after_1207_close"] = int((df.t_sig.to_numpy() >= pd.Timestamp("2026-12-07 16:00", tz=E.ET).value).sum())
            vs["rules"][name] = d
            frames.append(df)
            print(vname, name, meta, {w: (v["n"], v["compound"]) for w, v in d["seq_window_local"].items()}, flush=True)
        if vname == "stress":   # 지연만·비용만 분해(y2026)
            vs["decompose_y2026"] = {}
            for nm, (dl, cmm) in {"delay10_only": (10, 1.0), "cost3x_only": (0, 3.0)}.items():
                vs["decompose_y2026"][nm] = {}
                for name, c in rules().items():
                    df2, _ = build(name, c, dl, cmm)
                    o, _ = seq_window(df2, *WINDOWS["y2026"], local=True)
                    vs["decompose_y2026"][nm][name] = r4(o)
        allv = pd.concat(frames, ignore_index=True)
        allv.to_parquet(OUT / f"short_events_{vname}.parquet", index=False)
        vs["file"] = f"results/short_events_{vname}.parquet"
        vs["rows"] = int(len(allv))
        summary["variants"][vname] = vs
    world("live", MAIN_CUTOFF, 0)
    # 관문 입력 요약
    g = {}
    for name in RULES:
        g[name] = {"y2026_main": summary["variants"]["main"]["rules"][name]["seq_window_local"]["y2026"]["compound"],
                   "G6_off10": summary["variants"]["off10"]["rules"][name]["seq_window_local"]["y2026"]["compound"],
                   "G6_off20": summary["variants"]["off20"]["rules"][name]["seq_window_local"]["y2026"]["compound"],
                   "G6_off30": summary["variants"]["off30"]["rules"][name]["seq_window_local"]["y2026"]["compound"],
                   "G7_stress": summary["variants"]["stress"]["rules"][name]["seq_window_local"]["y2026"]["compound"],
                   "G8_aux2025": summary["variants"]["aux2025"]["rules"][name]["seq_window_local"]["aux2025"]["compound"]}
        v = g[name]
        g[name]["G6_pass_alone"] = bool(all((v[k] or -1) > 0 for k in ("G6_off10", "G6_off20", "G6_off30")))
        g[name]["G7_pass_alone"] = bool((v["G7_stress"] or -1) > 0)
        g[name]["G8_pass_alone"] = bool(v["G8_aux2025"] is not None and v["G8_aux2025"] >= -0.30)
    summary["gate_inputs_short_alone"] = g
    summary["notes"] = [
        "순차 성과는 창 안에서 빈손으로 새로 순차(bear25.run_rule 방식). 검증의 '전체 순차 뒤 창 자름'은 engine.strategy_report·h2_gates.seq 방식.",
        "사건표에는 체결 가능한(attach_entry 통과) 모든 신호가 있다. kst 밖·15분 안 봉 없음은 엔진처럼 버렸다(counts.signals_filtered − filled).",
        "ret NaN(resolved=False, exit_how=OPEN_AT_CUTOFF)은 청산 기한이 cutoff 뒤인 사건. 결합 엔진은 ej·exec_symbol 로 표시가 평가 가능.",
        "ej·exit_j 는 같은 세계(era·cutoff)의 engine.exec_arrays('SOXS') 행 번호. main·off*·stress 는 같은 배열, aux2025 는 era 2025a 배열.",
        "stress: verify3_fill 방식 — t_sig+10분 뒤 첫 봉 진입(kst 확인도 미룬 시각), 매수·손절·LOC 청산 반 호가×3, 목표 체결 문턱은 엔진 1배. 일찍 닫을 때도 cost_mult 열을 곱해 쓴다.",
        "봉 경계 이동은 신호 시간봉(R1·U3·U4 SOXL 40분, J1 SOXX 30분)에만 적용(gates.set_offset). R1 일봉 전제는 영향 없음.",
        "R1 일봉 전제(daily_yf.parquet)는 2026-12-04 종가까지. 12/7 16:00 ET 뒤 신호는 12/4 기준 전제를 쓰지만, 그 사건은 청산 기한이 cutoff 뒤라 성과에 들어가지 않는다(events_after_1207_close).",
        "J1 은 30분봉이라 +30분 이동이 경계 0과 같은 봉을 만든다(off30 = main, 퇴화). J1 의 G6 은 사실상 +10·+20 두 개로 판정된다.",
        "G6/G7/G8 입력은 창 안 순차(local) y2026 복리. off10 R1 은 전체 순차로 자르면 175건 +56.5%(2025 거래가 2026 첫날로 넘어오는 차이).",
        "지연만(delay10_only) R1 y2026 172건 +165.9% 는 앞 연구 독립 코드 verify2_indep_stress delay10(172, +165.9%)과 같다 — 지연 방식 교차 확인.",
        "aux2025 사건표는 era 2025a 전체(2025-01-02~2026-12-04) 사건을 담고, 판정 창은 2025-01-02~12-31.",
    ]
    summary["seconds"] = round(time.time() - t0)
    json.dump(summary, open(OUT / "short_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating,)) else int(o) if isinstance(o, np.integer) else str(o))
    print("끝", summary["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
