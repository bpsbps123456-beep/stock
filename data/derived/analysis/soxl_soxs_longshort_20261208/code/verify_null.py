"""SOXL·SOXS 롱숏 — 무작위 대조·탐색 폭 보정·'전제만' 대조 (2026-12-08, protocol.md §6 G4·마지막 줄, 검증 V2).

longshort.py(E1 결합 엔진)의 API·내부 함수를 import 해서 쓴다(그 파일과 다른 연구 폴더는 고치지 않는다).
세계: main(era live, cutoff 2026-12-07 20:00 ET).

(a) G4 무작위 진입 — 후보 41개(분할 A·B 상위 20 + 사용자 본안 2) × 분할 A·B 확인 창
    - 각 다리(롱 SOXL·숏 SOXS)의 '사건'(순차 전, 청산 결과가 있는 것, 진입 세션이 확인 창 안) 수를 진입 세션 달마다 센다.
    - 같은 달·같은 다리 실행 종목의 5분봉 중 한국 08:00~24:00(engine.kst_open)에 시작하고 04:00 ET 첫 봉이 아닌 봉을
      비복원으로 그만큼 뽑아 진입(그 봉 시가 + 반 호가, 신호 시각 = 그 봉 시작)으로 삼는다.
    - 청산은 같은 규칙: 롱은 longshort._long_matrix_build(엔진 deadlines/_simulate, RL 경고 마스크는 실제 그대로)로 모든
      후보 봉에 대해 미리 계산, LH 는 '진입 세션 뒤 첫 비 RS 세션의 첫 봉 시가'(LH 정의를 진입 시각만 바꿔 적용),
      숏은 엔진 deadlines(C0·C1·C2 LOC)·_simulate 와 규칙의 손절·목표(R1 SL5TP5|C1, U3/U4 C0, J1 SL0TP8|C2).
    - 결합은 같은 방식(longshort._seq, F/X), 창 안 순차. 500벌. p = 무작위 확인 창 복리 ≥ 실제 의 비율.
(b) 탐색 폭 보정 — RS 이름표를 ISO 주 블록으로 섞은 가짜 세계 200벌
    - RS 정의·종목·모드(8개)마다 따로(독립) 2026-01-02~12-07 세션의 이름표를 주 블록 순서만 섞어 다시 깐다.
      세션의 하락·절반 회복 시각(사건)은 그 세션에 그대로 붙어 있고, 켜짐/꺼짐만 바뀐다.
    - 회복력 약화 경고(RL 청산): 실제 세계의 warn_at 은 RS2 세션의 warn_any_at 과 같다(점검). 가짜 세계에서는 같은 종목·모드의
      가짜 RS2 세션의 warn_any_at 을 쓴다.
    - S1 거르기·LH 도 가짜 이름표로. 숏 다리는 그대로.
    - 같은 조합 우주(29,516개) 전체로 선택 창 점수(창 안 순차 로그합, 거래 ≥ 10) 1위를 고르고, 그 조합의 확인 창 복리(가짜 세계 안)를 적는다.
    - 이름표를 섞지 않은 세계(항등)에서 모든 조합의 점수가 grid_summary.parquet 과 같은지 먼저 확인한다.
(c) '전제만' 대조 — 세션 단위 보유: RS 세션이면 SOXL, 아니고 R1 전제(SOXX 마지막 완성 일봉 종가 < EMA20, atoms_regime
    reg.ema20.close, 세션 시작 20:00 ET 에 알 수 있는 값)면 SOXS, 아니면 현금. 세션 첫 봉 시가(04:00 첫 봉이면 04:05)에 바꾼다(LH 와 같은 체결).

사용: py verify_null.py g4 | sw <시작> <끝> | swfix | premise | report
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
sys.path.insert(0, str(HERE))
import longshort as LS  # noqa: E402

E = LS.E
RES = LS.RES
CACHE = LS.CACHE
RR = LS.RR
sys.path.insert(0, str(RR))
import atoms_regime as AR  # noqa: E402
import bear25 as B  # noqa: E402

N_G4 = 500
N_SW = 200
SEED_G4 = 20261208
SEED_SW = 20261209
CONF = {"A": ("2026-07-01", "2026-12-07"), "B": ("2026-10-01", "2026-12-07")}
SEL = {"A": ("2026-01-02", "2026-06-30"), "B": ("2026-07-01", "2026-09-30")}
SW_WINDOWS = [("A_sel",) + SEL["A"], ("A_conf",) + CONF["A"], ("B_sel",) + SEL["B"], ("B_conf",) + CONF["B"]]


def _jd(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def candidates():
    cj = json.loads((RES / "candidates.json").read_text(encoding="utf-8"))
    return cj["candidates"], cj["selection"]


def seq_compound(A, policy, lo, hi):
    N = len(A["dir"])
    take, rr, tx, how = np.empty(N, np.int64), np.empty(N), np.empty(N, np.int64), np.empty(N, np.int64)
    pol = 1 if policy == "X" else 0
    n = LS._seq(A["dir"], A["sd"], A["t_entry"], A["t_exit"], A["ret"], A["epx"], A["cm"], A["fpx0"], A["fhs0"],
                A["fpx1"], A["fhs1"], pol, lo, hi, take, rr, tx, how)
    return int(n), float(np.prod(1 + rr[:n]) - 1), take[:n].copy(), rr[:n].copy(), tx[:n].copy()


# ================================================================ (a) G4
def _pool_bars(sym, lo, hi):
    """실행 종목 5분봉 중 세션 lo..hi, 한국 낮(kst_open), 04:00 ET 첫 봉 아님."""
    ex = E.exec_arrays(sym)
    m = (ex["sd"] >= lo) & (ex["sd"] <= hi) & E.kst_open(ex["t"]) & (ex["wall"] != 240)
    return np.flatnonzero(m)


def long_pool(sym, mode, lo, hi):
    """후보 봉 전부를 '신호'로 둔 롱 사건 × 108 청산(엔진 그대로, RL 경고 마스크 = 실제 warn_at)."""
    ex = E.exec_arrays("SOXL")
    j = _pool_bars("SOXL", lo, hi)
    t = ex["t"][j]
    sig = pd.DataFrame({"t_sig": t, "sd_sig": ex["sd"][j], "date": LS.days()[ex["sd"][j]]})
    orig = LS._signal_table
    LS._signal_table = lambda kind, rs, s, m: sig
    try:
        mat = LS._long_matrix_build("LC", "RS1", sym, mode, 0, 1.0)
    finally:
        LS._signal_table = orig
    ev = mat["ev"]
    assert (ev.t_entry.to_numpy() == ev.t_sig.to_numpy()).all(), "후보 봉 진입이 그 봉 시가가 아니다"
    return mat


def lh_pool(rs, sym, mode, lo, hi, on=None):
    """LH 규칙을 후보 봉 진입에 적용: 진입 세션 뒤 첫 비 RS 세션의 첫 봉 시가(04:00 첫 봉이면 04:05) − 반 호가."""
    on = LS.rs_on(rs, sym, mode) if on is None else on
    ex = E.exec_arrays("SOXL")
    t_ex, o, hs, sd_ex = ex["t"], ex["o"], ex["hs"], ex["sd"]
    ends = E.calendar()[3]
    led = LS.ledger()
    sds = np.sort(led[(led.symbol == sym) & (led["mode"] == mode)].sd.to_numpy())
    j = _pool_bars("SOXL", lo, hi)
    sde = sd_ex[j]
    # 세션 s 뒤 첫 비 RS 세션
    off = sds[~on[sds]]
    k = np.searchsorted(off, sde, side="right")
    ret = np.full(len(j), np.nan)
    tx = np.full(len(j), -1, np.int64)
    ok = k < len(off)
    s2 = off[np.clip(k, 0, len(off) - 1)]
    tx0 = ends[np.clip(s2 - 1, 0, len(ends) - 1)]
    jx = np.searchsorted(t_ex, tx0, side="left")
    jxc = np.clip(jx, 0, len(t_ex) - 1)
    bump = (ex["wall"][jxc] == 240) & (jxc + 1 < len(t_ex))
    jxc = np.where(bump, jxc + 1, jxc)
    ok &= (jx < len(t_ex)) & (tx0 < E.CUTOFF_NS)
    epx = o[j] * (1 + hs[j])
    ret[ok] = o[jxc[ok]] * (1 - hs[jxc[ok]]) / epx[ok] - 1
    tx[ok] = t_ex[jxc[ok]]
    df = pd.DataFrame({"t_sig": t_ex[j], "t_entry": t_ex[j], "ej": j, "epx": epx, "sd_entry": sde, "sd_sig": sde,
                       "t_exit": tx, "ret": ret, "cost_mult": 1.0})
    return df


def short_rule_spec(name):
    c = {r["name"]: r for r in B.frozen_rules()}[name]
    e = E.EXITS[E.EXIT_NAMES.index(c["exit"])]
    return c, e["sl"], e["tp"], e["dl"]


def short_exits(rule, ej):
    """숏 규칙의 청산(엔진 deadlines LOC 기한 + _simulate 손절·목표)을 SOXS 진입 봉 ej 에 적용."""
    c, sl, tp, dl = short_rule_spec(rule)
    ex = E.exec_arrays("SOXS")
    src, _ = E.PAIRS[c["pair"]]
    ev = pd.DataFrame({"ej": np.asarray(ej, np.int64), "i_bar": np.zeros(len(ej), np.int64)})
    old = E.DEADLINES
    E.DEADLINES = [dl]
    try:
        d = E.deadlines(src, int(c["size"]), c["mode"], c["entry"], ev, ex, c["exec"])[dl]
    finally:
        E.DEADLINES = old
    se, fj, fp, fh, ft = d
    n = len(ej)
    ret = np.empty((n, 1))
    xj = np.empty((n, 1), np.int64)
    E._simulate(ev.ej.to_numpy(), ex["o"][ev.ej.to_numpy()] * (1 + ex["hs"][ev.ej.to_numpy()]), se[:, None],
                fp[:, None], fh[:, None], np.array([sl]), np.array([tp]), np.array([0.0]), ex["h"], ex["l"], ex["o"],
                ex["hs"], ret, xj)
    ret = ret[:, 0]
    xj = xj[:, 0]
    XT = np.where(xj >= 0, ex["t"][np.clip(xj, 0, len(ex["t"]) - 1)] + 5 * E.NS_MIN, ft)
    XT = np.where(np.isnan(ret), -1, XT)
    return ret, XT


def short_pool(rule, lo, hi):
    ex = E.exec_arrays("SOXS")
    j = _pool_bars("SOXS", lo, hi)
    ret, XT = short_exits(rule, j)
    return pd.DataFrame({"t_sig": ex["t"][j], "t_entry": ex["t"][j], "ej": j, "epx": ex["o"][j] * (1 + ex["hs"][j]),
                         "sd_entry": ex["sd"][j], "sd_sig": ex["sd"][j], "t_exit": XT, "ret": ret, "cost_mult": 1.0})


def check_short_exits():
    """short_exits 를 실제 숏 사건(main 표)의 진입 봉에 적용하면 표의 수익·청산 시각과 같아야 한다."""
    tab = LS.load_short_table("main")
    out = {}
    for r in LS.SHORT_RULES:
        d = tab[tab.rule == r]
        ret, XT = short_exits(r, d.ej.to_numpy())
        a, b = d.ret.to_numpy(), ret
        same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        ok = ~np.isnan(a)
        out[r] = {"n": int(len(d)), "same_nan": same_nan, "max_abs_ret_diff": float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0,
                  "same_t_exit": bool(np.array_equal(d.t_exit.to_numpy()[ok], XT[ok]))}
    return out


def check_long_pool(pool, sym, mode):
    """후보 봉 롱 사건 표에서 실제 LC 사건과 같은 진입 봉의 행은 신호 봉에 기대지 않는 청산(C·SL/TP·TR·K)에서 같은 값이어야 한다."""
    out = {}
    names = LS.LONG_EXIT_NAMES
    indep = [i for i, n in enumerate(names) if not (n.startswith("H") or n.startswith("RL") or n == "K_NEXT")]
    pj = pool["ev"].ej.to_numpy()
    pos = {int(v): i for i, v in enumerate(pj)}
    worst, n = 0.0, 0
    for rs in ("RS1", "RS2"):
        for kind in ("LC", "LB"):
            m = LS._long_matrix(kind, rs, sym, mode)
            ej = m["ev"].ej.to_numpy()
            idx = [(k, pos[int(v)]) for k, v in enumerate(ej) if int(v) in pos]
            if not idx:
                continue
            a = np.array([m["R"][k, indep] for k, _ in idx])
            b = np.array([pool["R"][p, indep] for _, p in idx])
            both = ~np.isnan(a) & ~np.isnan(b)
            n += len(idx)
            if both.any():
                worst = max(worst, float(np.max(np.abs(a[both] - b[both]))))
            out[f"{kind}|{rs}_nan_mismatch"] = int((np.isnan(a) != np.isnan(b)).sum())
    out["events_compared"] = n
    out["max_abs_diff_signal_independent_exits"] = worst
    return out


def leg_counts(df, lo, hi):
    """사건표(dict 열) → 진입 세션 달별 사건 수(창 안, 청산 결과 있음)."""
    sd = df["sd"]
    ok = (sd >= lo) & (sd <= hi) & ~np.isnan(df["ret"]) & (df["t_exit"] >= 0)
    mon = E.month_of(sd[ok])
    u, c = np.unique(mon, return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def run_g4():
    t0 = time.time()
    LS.set_world("main")
    cands, _ = candidates()
    rng = np.random.default_rng(SEED_G4)
    lo_all, hi_all = LS.win_bounds(*CONF["A"])
    checks = {"short_exits_vs_table": check_short_exits()}
    pools_long, pools_lh, pools_short = {}, {}, {}
    month_groups = {}
    out = []
    for ci, cand in enumerate(cands):
        spec = cand["spec"]
        lg = spec["long"]
        res = {"id": cand["id"], "label": cand["label"], "why": cand["why"], "splits": {}}
        # 실제 다리 사건
        L_real = S_real = None
        if lg is not None:
            L_real, _ = LS._long_arrays(lg)
        if spec["short"]:
            S_real = LS._short_arrays(spec["short"])
            if spec["filt"] == "S1":
                S_real = LS._subset(S_real, LS._s1_mask(S_real, lg["rs"], lg["sym"], lg["mode"]))
        # 무작위 후보 봉 표
        Lp = Sp = None
        if lg is not None:
            if lg["kind"] == "LH":
                key = (lg["rs"], lg["sym"], lg["mode"])
                if key not in pools_lh:
                    pools_lh[key] = LS._order(LS._leg_arrays(lh_pool(*key, lo_all, hi_all), 0))
                Lp = pools_lh[key]
            else:
                key = (lg["sym"], lg["mode"])
                if key not in pools_long:
                    pools_long[key] = long_pool(lg["sym"], lg["mode"], lo_all, hi_all)
                    checks[f"long_pool_vs_real|{key[0]}|{key[1]}"] = check_long_pool(pools_long[key], *key)
                    checks[f"long_pool_diag|{key[0]}|{key[1]}"] = pools_long[key]["diag"]
                mat = pools_long[key]
                s = LS.LONG_EXIT_NAMES.index(lg["exit"])
                ev = mat["ev"].copy()
                ev["ret"] = mat["R"][:, s]
                ev["t_exit"] = mat["XT"][:, s]
                Lp = LS._order(LS._leg_arrays(ev, 0))
        if spec["short"]:
            r = spec["short"]
            if r not in pools_short:
                pools_short[r] = LS._order(LS._leg_arrays(short_pool(r, lo_all, hi_all), 1))
            Sp = pools_short[r]
        for split, (a, b) in CONF.items():
            lo, hi = LS.win_bounds(a, b)
            actual = LS.combo_windows(spec, windows=[("conf", a, b)])["conf"]
            need_L = leg_counts(L_real, lo, hi) if lg is not None else {}
            need_S = leg_counts(S_real, lo, hi) if spec["short"] else {}

            def groups(P):
                key = id(P), lo, hi
                if key not in month_groups:
                    ok = (P["sd"] >= lo) & (P["sd"] <= hi) & ~np.isnan(P["ret"]) & (P["t_exit"] >= 0)
                    ii = np.flatnonzero(ok)
                    mon = E.month_of(P["sd"][ii])
                    month_groups[key] = {m: ii[mon == m] for m in np.unique(mon)}
                return month_groups[key]

            gL = groups(Lp) if Lp is not None else {}
            gS = groups(Sp) if Sp is not None else {}
            vals, ns = np.empty(N_G4), np.empty(N_G4, np.int64)
            both = Lp is not None and Sp is not None
            vL, vS = np.full(N_G4, np.nan), np.full(N_G4, np.nan)   # 한쪽 다리만 무작위(다른 다리는 실제 사건)
            for d in range(N_G4):
                parts = []
                if Lp is not None:
                    idx = [rng.choice(gL[m], size=min(c, len(gL[m])), replace=False) for m, c in need_L.items() if m in gL]
                    idx = np.sort(np.concatenate(idx)) if idx else np.array([], np.int64)
                    parts.append(LS._subset(Lp, idx))
                if Sp is not None:
                    idx = [rng.choice(gS[m], size=min(c, len(gS[m])), replace=False) for m, c in need_S.items() if m in gS]
                    idx = np.sort(np.concatenate(idx)) if idx else np.array([], np.int64)
                    parts.append(LS._subset(Sp, idx))
                A = parts[0] if len(parts) == 1 else LS._merge(parts[0], parts[1])
                n, comp, _, _, _ = seq_compound(A, spec["policy"], lo, hi)
                vals[d], ns[d] = comp, n
                if both:
                    vL[d] = seq_compound(LS._merge(parts[0], S_real), spec["policy"], lo, hi)[1]
                    vS[d] = seq_compound(LS._merge(L_real, parts[1]), spec["policy"], lo, hi)[1]
            short_of = {m: (c, int(len(gL.get(m, [])))) for m, c in need_L.items() if len(gL.get(m, [])) < c}
            short_of.update({f"S{m}": (c, int(len(gS.get(m, [])))) for m, c in need_S.items() if len(gS.get(m, [])) < c})
            res["splits"][split] = {
                "confirm_window": [a, b], "actual": actual["compound"], "actual_n": actual["n"],
                "p": float((vals >= actual["compound"]).mean()), "G4_pass_p_le_0.10": bool((vals >= actual["compound"]).mean() <= 0.10),
                "random_median": float(np.median(vals)), "random_q10_q90": [float(np.quantile(vals, 0.1)), float(np.quantile(vals, 0.9))],
                "random_mean": float(vals.mean()), "random_median_trades": float(np.median(ns)),
                "events_per_month_long": need_L, "events_per_month_short": need_S,
                "pool_too_small_months": short_of}
            if both:
                act = actual["compound"]
                res["splits"][split]["p_long_leg_random_short_real"] = float((vL >= act).mean())
                res["splits"][split]["median_long_leg_random_short_real"] = float(np.median(vL))
                res["splits"][split]["p_short_leg_random_long_real"] = float((vS >= act).mean())
                res["splits"][split]["median_short_leg_random_long_real"] = float(np.median(vS))
        out.append(res)
        print(ci, cand["id"], {s: (round(v["actual"], 3), v["p"], round(v["random_median"], 3)) for s, v in res["splits"].items()},
              round(time.time() - t0), "s", flush=True)
    pool_sizes = {f"long|{k[0]}|{k[1]}": int(len(v["ev"])) for k, v in pools_long.items()}
    pool_sizes.update({f"short|{k}": int(len(v["dir"])) for k, v in pools_short.items()})
    pool_sizes.update({f"LH|{'|'.join(k)}": int(len(v["dir"])) for k, v in pools_lh.items()})
    js = {"n_random": N_G4, "seed": SEED_G4, "results": out, "checks": checks, "pool_sizes_jul_dec7": pool_sizes,
          "runtime_s": round(time.time() - t0)}
    CACHE.mkdir(exist_ok=True)
    json.dump(js, open(CACHE / "vn_g4.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jd)


# ================================================================ (b) 탐색 폭
class FakeWorld:
    """RS 이름표를 바꾼 세계에서 조합 우주 전체의 창 점수를 낸다."""

    def __init__(self):
        LS.set_world("main")
        self.C = LS.combos()
        self.led = LS.ledger()
        self.days = LS.days()
        self.lo26, self.hi26 = LS.win_bounds("2026-01-02", "2026-12-07")
        self.real_on = {s: LS.rs_on(*s).copy() for s in LS.RS_SETTINGS}
        names, los, his = [], [], []
        for n, a, b in SW_WINDOWS:
            lo, hi = LS.win_bounds(a, b)
            names.append(n), los.append(lo), his.append(hi)
        self.wnames, self.los, self.his = names, np.array(los, np.int64), np.array(his, np.int64)
        self.mon_of = LS._mon_of_sd()
        self.shorts = {r: LS._short_arrays(r) for r in LS.SHORT_RULES}
        self.bend = {s: E.bars(s, 5, "24h")["end"].to_numpy() for s in ("SOXX", "QQQ")}
        # 모든 세션(RS 무관) 신호의 롱 사건 × 108 청산
        self.allmat = {}
        for kind in LS.ENTRIES:
            for sym in ("SOXX", "QQQ"):
                for mode in ("pre", "full"):
                    self.allmat[(kind, sym, mode)] = self._all_matrix(kind, sym, mode)
        # ISO 주 블록
        d = pd.to_datetime(self.days[self.lo26:self.hi26 + 1])
        iso = d.isocalendar()
        wk = (iso.year.to_numpy() * 100 + iso.week.to_numpy())
        self.blocks = [np.flatnonzero(wk == w) + self.lo26 for w in pd.unique(wk)]

    def _all_matrix(self, kind, sym, mode):
        led = self.led
        g = led[(led.symbol == sym) & (led["mode"] == mode)]
        col = "confirmed_at" if kind == "LC" else "dip_at"
        g = g[g.available.to_numpy() & g[col].notna().to_numpy()]
        t = LS._ns(g[col])
        keep = t < E.CUTOFF_NS
        sig = pd.DataFrame({"t_sig": t[keep], "sd_sig": g.sd.to_numpy()[keep], "date": g.date.to_numpy()[keep]})
        orig = LS._signal_table
        LS._signal_table = lambda k, r, s, m: sig
        try:
            mat = LS._long_matrix_build(kind, "RS1", sym, mode, 0, 1.0)     # RL 열은 세계마다 다시 계산
        finally:
            LS._signal_table = orig
        ev = mat["ev"].copy()
        ev["sd_led"] = ev["sd_sig"].to_numpy()
        ev["t_sig"] = ev["t_sig_orig"]
        ev["sd_sig"] = LS.sd_of_signal(ev.t_sig.to_numpy())
        ev["ret"] = np.nan
        ev["t_exit"] = -1
        base = LS._leg_arrays(ev, 0)
        o = np.lexsort((base["dir"], base["t_sig"], base["t_entry"]))
        return {"ev": ev, "base": base, "order": o, "R": mat["R"], "XT": mat["XT"], "sd_led": ev.sd_led.to_numpy()}

    def warn_mask(self, sym, mode, rs2_on):
        led = self.led
        g = led[(led.symbol == sym) & (led["mode"] == mode) & led.warn_any_at.notna()]
        g = g[rs2_on[g.sd.to_numpy()]]
        bend = self.bend[sym]
        w = LS._ns(g.warn_any_at)
        w = w[w < E.CUTOFF_NS]
        i = np.searchsorted(bend, w, side="left")
        ic = np.clip(i, 0, len(bend) - 1)
        ok = (i < len(bend)) & (bend[ic] - w <= 15 * E.NS_MIN)
        m = np.zeros(len(bend), bool)
        m[i[ok]] = True
        return m

    def rl_cols(self, kind, sym, mode, rs2_on):
        mat = self.allmat[(kind, sym, mode)]
        ev = mat["ev"]
        ex = E.exec_arrays("SOXL")
        LS._RL["mask"] = self.warn_mask(sym, mode, rs2_on)
        old = E.DEADLINES
        E.DEADLINES = ["C1", "C2", "RL|C1", "RL|C2"]
        try:
            dls = E.deadlines(sym, 5, "24h", "close", ev, ex, "kst")
        finally:
            E.DEADLINES = old
            LS._RL["mask"] = None
        epx = ev.epx.to_numpy()
        out = {}
        for nm in ("RL|C1", "RL|C2"):
            se, fj, fp, fh, ft = dls[nm]
            bad = (se < 0) | np.isnan(fp) | np.isnan(epx)
            r = np.where(bad, np.nan, fp * (1 - fh) / epx - 1)
            out[nm] = (r, np.where(bad, -1, ft))
        return out

    def permute(self, rng):
        """설정마다 독립으로 주 블록 순서를 섞어 2026 세션 이름표를 다시 깐다."""
        fake = {}
        for s in LS.RS_SETTINGS:
            on = self.real_on[s].copy()
            lab = [on[b] for b in self.blocks]
            perm = rng.permutation(len(self.blocks))
            seq = np.concatenate([lab[p] for p in perm])
            on[self.lo26:self.hi26 + 1] = seq
            fake[s] = on
        return fake

    def grid(self, on_map, windows_only=True):
        """on_map: {(rs, sym, mode): bool[세션]} → stats[C, 4창, 4]."""
        orig_rs_on = LS.rs_on
        LS.rs_on = lambda rs, sym, mode: on_map[(rs, sym, mode)]
        try:
            rl = {}
            for kind in LS.ENTRIES:
                for sym in ("SOXX", "QQQ"):
                    for mode in ("pre", "full"):
                        rl[(kind, sym, mode)] = self.rl_cols(kind, sym, mode, on_map[("RS2", sym, mode)])
            lh = {s: LS._order(LS._leg_arrays(LS._lh_build(*s, 0, 1.0), 0)) for s in LS.RS_SETTINGS}
            s1 = {(r, s): LS._subset(self.shorts[r], LS._s1_mask(self.shorts[r], *s)) for r in LS.SHORT_RULES for s in LS.RS_SETTINGS}
        finally:
            LS.rs_on = orig_rs_on
        rl_idx = {LS.LONG_EXIT_NAMES.index("RL|C1"): "RL|C1", LS.LONG_EXIT_NAMES.index("RL|C2"): "RL|C2"}
        subsets = {}
        for (kind, sym, mode), mat in self.allmat.items():
            for rs in ("RS1", "RS2"):
                on = on_map[(rs, sym, mode)]
                o = mat["order"]
                keep = on[mat["sd_led"][o]]
                subsets[(kind, rs, sym, mode)] = (o[keep], mat)
        W = len(self.wnames)
        stats = np.full((len(self.C), W, 4), np.nan)
        om = np.zeros((12, 2))
        cache_key, cache_L = None, None
        for ci, c in enumerate(self.C):
            lv = c["long"]
            L = None
            if lv is not None:
                key = (lv["kind"], lv["rs"], lv["sym"], lv["mode"], lv["exit"])
                if key != cache_key:
                    if lv["kind"] == "LH":
                        cache_L = lh[(lv["rs"], lv["sym"], lv["mode"])]
                    else:
                        idx, mat = subsets[(lv["kind"], lv["rs"], lv["sym"], lv["mode"])]
                        s = LS.LONG_EXIT_NAMES.index(lv["exit"])
                        A = {k: v[idx] for k, v in mat["base"].items()}
                        if s in rl_idx:
                            r, x = rl[(lv["kind"], lv["sym"], lv["mode"])][rl_idx[s]]
                            A["ret"], A["t_exit"] = r[idx], x[idx]
                        else:
                            A["ret"], A["t_exit"] = mat["R"][idx, s], mat["XT"][idx, s]
                        cache_L = A
                    cache_key = key
                L = cache_L
            S_ = None
            if c["short"]:
                S_ = self.shorts[c["short"]] if c["filt"] == "S0" else s1[(c["short"], (lv["rs"], lv["sym"], lv["mode"]))]
            A = LS._merge(L, S_)
            out = np.zeros((W, 4))
            LS._multi(A["dir"], A["sd"], A["t_entry"], A["t_exit"], A["ret"], A["epx"], A["cm"], A["fpx0"], A["fhs0"],
                      A["fpx1"], A["fhs1"], 1 if c["policy"] == "X" else 0, self.los, self.his, self.mon_of, out, om)
            stats[ci] = out
        return stats

    def winners(self, stats):
        res = {}
        wi = {n: i for i, n in enumerate(self.wnames)}
        for split in ("A", "B"):
            ws, wc = wi[f"{split}_sel"], wi[f"{split}_conf"]
            sc = stats[:, ws, 2].copy()
            sc[stats[:, ws, 0] < LS.MIN_TRADES] = -np.inf
            i = int(np.argmax(sc))
            res[split] = {"id": LS._cid(i), "label": LS.spec_label(self.C[i]), "sel_n": int(stats[i, ws, 0]),
                          "sel_ret": float(stats[i, ws, 1]), "sel_slog": float(sc[i]), "conf_n": int(stats[i, wc, 0]),
                          "conf_ret": float(stats[i, wc, 1]),
                          "G1": bool(stats[i, ws, 1] > 0), "G2": bool(stats[i, wc, 1] > 0),
                          "has_long": self.C[i]["long"] is not None}
        return res


def run_sw(a, b):
    t0 = time.time()
    fw = FakeWorld()
    print("준비", round(time.time() - t0), "s", flush=True)
    CACHE.mkdir(exist_ok=True)
    if a == 0:
        # 항등 세계 = 실제: grid_summary 와 같은지
        st = fw.grid(fw.real_on)
        G = pd.read_parquet(RES / "grid_summary.parquet")
        chk = {}
        for wi, w in enumerate(fw.wnames):
            d_slog = np.abs(st[:, wi, 2] - G[f"slog_{w}"].to_numpy(float))
            d_ret = np.abs(st[:, wi, 1] - G[f"ret_{w}"].to_numpy(float))
            d_n = (st[:, wi, 0].astype(int) != G[f"n_{w}"].to_numpy(int)).sum()
            chk[w] = {"max_abs_slog_diff": float(np.nanmax(d_slog)), "max_abs_ret_diff": float(np.nanmax(d_ret)),
                      "n_mismatch": int(d_n), "nan_mismatch": int((np.isnan(st[:, wi, 1]) != np.isnan(G[f"ret_{w}"].to_numpy(float))).sum())}
        real_w = fw.winners(st)
        # 실제 warn_at = RS2 세션의 warn_any_at
        wm = {}
        for sym in ("SOXX", "QQQ"):
            for mode in ("pre", "full"):
                m1, _ = LS._warn_mask(sym, mode, fw.bend[sym])
                m2 = fw.warn_mask(sym, mode, fw.real_on[("RS2", sym, mode)])
                wm[f"{sym}|{mode}"] = bool(np.array_equal(m1, m2))
        json.dump({"identity_vs_grid_summary": chk, "identity_winners": real_w, "warn_mask_identity": wm,
                   "n_blocks_2026": len(fw.blocks), "block_sizes": np.bincount([len(x) for x in fw.blocks]).tolist(),
                   "seconds_identity_grid": round(time.time() - t0)},
                  open(CACHE / "vn_sw_identity.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jd)
        print("항등", chk, real_w, wm, round(time.time() - t0), "s", flush=True)
    for k in range(a, b):
        f = CACHE / f"vn_sw_{k:03d}.json"
        if f.exists():
            continue
        rng = np.random.default_rng([SEED_SW, k])
        on_map = fw.permute(rng)
        st = fw.grid(on_map)
        w = fw.winners(st)
        share_on = {"|".join(s): float(on_map[s][fw.lo26:fw.hi26 + 1].mean()) for s in LS.RS_SETTINGS}
        json.dump({"world": k, "winners": w, "share_on_2026": share_on}, open(f, "w", encoding="utf-8"), default=_jd)
        print(k, {s: (v["id"], round(v["sel_ret"], 3), round(v["conf_ret"], 3)) for s, v in w.items()},
              round(time.time() - t0), "s", flush=True)


def run_swfix(nw=50):
    """대조: 같은 가짜 세계(시드 같음) 앞 nw 벌에서 고정 조합(실제 1위·사용자 본안·LH 롱만)과 격자 전체 분포가 실제보다 어디 있나."""
    t0 = time.time()
    fw = FakeWorld()
    C = fw.C
    lab = {LS.spec_label(c): i for i, c in enumerate(C)}
    fixed = {"A_real_top1": "K25760", "B_real_top1": "K15504", "user_R1": "K03865", "user_U3": "K03869",
             "LH_RS2_SOXX_full_long_only": LS._cid(lab["L[LH|RS2|SOXX|full|LH] S[none|S0] P[NA]"]),
             "LH_RS1_SOXX_full_long_only": LS._cid(lab["L[LH|RS1|SOXX|full|LH] S[none|S0] P[NA]"])}
    real = fw.grid(fw.real_on)
    wi = {n: i for i, n in enumerate(fw.wnames)}
    has_long = np.array([c["long"] is not None for c in C])
    rec = {k: [] for k in fixed}
    grid_med = {w: [] for w in fw.wnames}
    for k in range(nw):
        rng = np.random.default_rng([SEED_SW, k])
        st = fw.grid(fw.permute(rng))
        for nm, cid in fixed.items():
            i = int(cid[1:])
            rec[nm].append({w: float(st[i, wi[w], 1]) for w in fw.wnames})
        for w in fw.wnames:
            grid_med[w].append(float(np.nanmedian(st[has_long, wi[w], 1])))
    out = {"n_worlds": nw, "fixed": {}, "grid_median_ret_long_combos": {}}
    for nm, cid in fixed.items():
        i = int(cid[1:])
        o = {"id": cid, "label": LS.spec_label(C[i])}
        for w in fw.wnames:
            v = np.array([r[w] for r in rec[nm]])
            o[w] = {"real": float(real[i, wi[w], 1]), "fake_median": float(np.median(v)),
                    "real_percentile_strict": float((v < real[i, wi[w], 1]).mean())}
        out["fixed"][nm] = o
    for w in fw.wnames:
        v = np.array(grid_med[w])
        r = float(np.nanmedian(real[has_long, wi[w], 1]))
        out["grid_median_ret_long_combos"][w] = {"real": r, "fake_median": float(np.median(v)),
                                                 "real_percentile_strict": float((v < r).mean())}
    out["runtime_s"] = round(time.time() - t0)
    json.dump(out, open(CACHE / "vn_swfix.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jd)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=_jd))


# ================================================================ (c) 전제만
def premise_on_sessions():
    """세션 s 시작(전날 20:00 ET)에 알 수 있는 R1 전제(reg.ema20.close)."""
    days = LS.days()
    ends = E.calendar()[3]
    s = np.arange(1, len(days))
    t = ends[s - 1]
    m = AR.regime_masks(t)["reg.ema20.close"]
    out = np.zeros(len(days), bool)
    out[s] = m
    return out


def session_first_bar(sym):
    ex = E.exec_arrays(sym)
    sd = ex["sd"]
    first = {}
    u, idx = np.unique(sd, return_index=True)
    for s, j in zip(u, idx):
        if ex["wall"][j] == 240 and j + 1 < len(sd) and sd[j + 1] == s:
            j += 1
        first[int(s)] = int(j)
    return first


def hold_path(state, lo, hi):
    """세션별 상태(0 현금, 1 SOXL, 2 SOXS)를 세션 첫 봉 시가에 바꾸며 보유. 마지막 세션은 다음 세션 첫 봉 시가까지
    (자료 끝을 넘으면 자료 끝 직전 봉 종가). 반 호가는 바꿀 때만. 반환 (복리, 바꾼 횟수, 보유 세션 수 L·S)."""
    ex = {1: E.exec_arrays("SOXL"), 2: E.exec_arrays("SOXS")}
    first = {k: session_first_bar(s) for k, s in ((1, "SOXL"), (2, "SOXS"))}
    eq, prev, switches = 1.0, 0, 0
    held = {1: 0, 2: 0}
    cur_px = None
    for s in range(lo, hi + 2):
        st = int(state[s]) if s <= hi else 0
        if st == prev:
            continue
        # 바꾸는 시점: 세션 s 의 첫 봉
        if prev:
            e = ex[prev]
            j = first[prev].get(s)
            if j is None:      # 자료 끝(또는 그 세션 봉 없음): 자료 끝 직전 봉 종가
                jj = int(np.searchsorted(e["t"], E.CUTOFF_NS, side="left")) - 1
                px = e["c"][jj] * (1 - e["hs"][jj])
            else:
                px = e["o"][j] * (1 - e["hs"][j])
            eq *= px / cur_px
            switches += 1
        if st and s <= hi:
            e = ex[st]
            j = first[st].get(s)
            if j is None:
                st = 0
            else:
                cur_px = e["o"][j] * (1 + e["hs"][j])
                switches += 1
        prev = st
    for s in range(lo, hi + 1):
        if state[s]:
            held[int(state[s])] += 1
    return eq - 1, switches, held


def run_premise():
    t0 = time.time()
    LS.set_world("main")
    cands, _ = candidates()
    prem = premise_on_sessions()
    wins = [(w, a, b) for w, a, b in LS.MAIN_WINDOWS]
    out = {"definition": "세션 시작(전날 20:00 ET) 상태: RS 켜짐 → SOXL, 아니고 SOXX 마지막 완성 일봉 종가 < EMA20(reg.ema20.close) → SOXS, 아니면 현금. "
                         "세션 첫 봉 시가(04:00 첫 봉이면 04:05)에 반 호가를 내고 바꾼다. 창 첫날 빈손에서 시작, 창 마지막 세션 다음 첫 봉에 정리.",
           "premise_share_on_y2026": None, "settings": {}}
    lo26, hi26 = LS.win_bounds("2026-01-02", "2026-12-07")
    out["premise_share_on_y2026"] = float(prem[lo26:hi26 + 1].mean())
    # 전제 미래정보 점검: 상태는 세션 시작 이전에 알려진 일봉만(known ≤ 전날 20:00 ET)
    d = AR.soxx_daily()
    ends = E.calendar()[3]
    j = E.asof_index(d["known"], ends[lo26 - 1:hi26])
    out["premise_causality_known_le_session_start"] = bool((d["known"][j] <= ends[lo26 - 1:hi26]).all())
    out["premise_last_daily_used"] = str(d["dates"][j[-1]].date())
    variants = {
        "RS_then_premise": lambda on: np.where(on, 1, np.where(prem, 2, 0)),
        "premise_then_RS": lambda on: np.where(prem, 2, np.where(on, 1, 0)),
        "premise_only_SOXS": lambda on: np.where(prem, 2, 0),
        "RS_only_SOXL": lambda on: np.where(on, 1, 0),
    }
    for s in LS.RS_SETTINGS:
        on = LS.rs_on(*s)
        row = {"rs_share_on_y2026": float(on[lo26:hi26 + 1].mean()),
               "overlap_rs_and_premise_y2026": float((on & prem)[lo26:hi26 + 1].mean())}
        for vn, f in variants.items():
            st = f(on)
            row[vn] = {}
            for w, a, b in wins:
                lo, hi = LS.win_bounds(a, b)
                r, sw, held = hold_path(st, lo, hi)
                row[vn][w] = {"ret": r, "switch_fills": sw, "sessions_SOXL": held[1], "sessions_SOXS": held[2]}
        out["settings"]["|".join(s)] = row
    # 후보와 비교(같은 RS 설정의 RS_then_premise 와 확인 창·y2026·최근 분기)
    comp = []
    for c in cands:
        lg = c["spec"]["long"]
        row = {"id": c["id"], "label": c["label"], "why": c["why"]}
        for w in ("y2026", "A_conf", "B_conf", "recent_q"):
            row[f"combo_{w}"] = c["windows"][w]["ret"]
        if lg is not None:
            ps = out["settings"][f"{lg['rs']}|{lg['sym']}|{lg['mode']}"]
            for w in ("y2026", "A_conf", "B_conf", "recent_q"):
                row[f"premise_{w}"] = ps["RS_then_premise"][w]["ret"]
            row["timing_adds_A_conf"] = bool(row["combo_A_conf"] > row["premise_A_conf"])
            row["timing_adds_B_conf"] = bool(row["combo_B_conf"] > row["premise_B_conf"])
        comp.append(row)
    out["candidates_vs_premise"] = comp
    # 숏 다리만 vs 전제만 SOXS
    so = {}
    for r in LS.SHORT_RULES:
        cw = LS.combo_windows(dict(long=None, short=r, filt="S0", policy="F"))
        so[r] = {w: cw[w]["compound"] for w, _, _ in wins}
    so["premise_only_SOXS_hold"] = {w: out["settings"]["RS1|SOXX|full"]["premise_only_SOXS"][w]["ret"] for w, _, _ in wins}
    out["short_leg_alone_vs_premise_hold"] = so
    out["runtime_s"] = round(time.time() - t0)
    json.dump(out, open(CACHE / "vn_premise.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jd)
    print(json.dumps(so, default=_jd)[:2000])


# ================================================================ 보고
def run_report():
    cands, sel = candidates()
    g4 = json.loads((CACHE / "vn_g4.json").read_text(encoding="utf-8"))
    idj = json.loads((CACHE / "vn_sw_identity.json").read_text(encoding="utf-8"))
    worlds = []
    for f in sorted(CACHE.glob("vn_sw_[0-9][0-9][0-9].json")):
        worlds.append(json.loads(f.read_text(encoding="utf-8")))
    prem = json.loads((CACHE / "vn_premise.json").read_text(encoding="utf-8"))
    swfix = json.loads((CACHE / "vn_swfix.json").read_text(encoding="utf-8")) if (CACHE / "vn_swfix.json").exists() else None
    cmap = {c["id"]: c for c in cands}
    sw = {"n_worlds": len(worlds), "seed": SEED_SW, "universe_combos": len(LS.combos()),
          "identity_check": idj, "splits": {}, "fixed_combos_in_fake_worlds": swfix}
    for split in ("A", "B"):
        real_id = sel[split]["picked"][0]
        wc = f"{split}_conf"
        real_conf = float(cmap[real_id]["windows"][wc]["ret"])
        real_sel = float(cmap[real_id]["windows"][f"{split}_sel"]["ret"])
        conf = np.array([w["winners"][split]["conf_ret"] for w in worlds])
        selr = np.array([w["winners"][split]["sel_ret"] for w in worlds])
        g12 = np.array([w["winners"][split]["G1"] and w["winners"][split]["G2"] for w in worlds])
        has_long = np.array([w["winners"][split]["has_long"] for w in worlds])
        ids = pd.Series([w["winners"][split]["label"] for w in worlds]).value_counts().head(10)
        sw["splits"][split] = {
            "real_winner": {"id": real_id, "label": cmap[real_id]["label"], "sel_ret": real_sel, "conf_ret": real_conf},
            "fake_winner_conf_ret": {"median": float(np.median(conf)), "mean": float(conf.mean()),
                                     "q10": float(np.quantile(conf, 0.1)), "q25": float(np.quantile(conf, 0.25)),
                                     "q75": float(np.quantile(conf, 0.75)), "q90": float(np.quantile(conf, 0.9)),
                                     "share_pos": float((conf > 0).mean())},
            "fake_winner_sel_ret": {"median": float(np.median(selr)), "q10": float(np.quantile(selr, 0.1)),
                                    "q90": float(np.quantile(selr, 0.9)), "real": real_sel,
                                    "real_sel_percentile": float((selr < real_sel).mean())},
            "real_conf_percentile_strict": float((conf < real_conf).mean()),
            "real_conf_percentile_le": float((conf <= real_conf).mean()),
            "p_fake_ge_real": float((conf >= real_conf).mean()),
            "share_fake_winner_passes_G1_G2": float(g12.mean()),
            "share_fake_winner_has_long_leg": float(has_long.mean()),
            "top_fake_winner_labels": ids.to_dict(),
        }
    g4s = {}
    for split in ("A", "B"):
        ps = [r["splits"][split]["p"] for r in g4["results"]]
        g4s[split] = {"pass_p_le_0.10": int(sum(p <= 0.10 for p in ps)), "of": len(ps),
                      "pass_ids": [r["id"] for r in g4["results"] if r["splits"][split]["p"] <= 0.10]}
    table = []
    for r in g4["results"]:
        c = cmap[r["id"]]
        row = {"id": r["id"], "why": "+".join(r["why"]), "label": r["label"]}
        for split in ("A", "B"):
            s = r["splits"][split]
            row[f"{split}_conf"] = s["actual"]
            row[f"{split}_p"] = s["p"]
            row[f"{split}_rand_med"] = s["random_median"]
            row[f"{split}_p_long_random_only"] = s.get("p_long_leg_random_short_real")
            row[f"{split}_p_short_random_only"] = s.get("p_short_leg_random_long_real")
            g = c["gates"][split]
            row[f"{split}_gates_E1_passed"] = g["passed_so_far"]
            row[f"{split}_passed_with_G4"] = bool(g["passed_so_far"] and s["p"] <= 0.10)
        table.append(row)
    pd.DataFrame(table).to_csv(RES / "verify_null_g4.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"world": w["world"], **{f"{s}_{k}": v for s in ("A", "B") for k, v in w["winners"][s].items()}}
                  for w in worlds]).to_csv(RES / "verify_null_searchwidth_worlds.csv", index=False, float_format="%.6f")
    notes = [
        "G4 무작위: 다리마다 '사건'(순차 전, 청산 결과 있음, 진입 세션이 확인 창 안; S1 이면 거른 뒤) 수를 진입 세션 달별로 맞췄다. 실제로 잡힌 거래 수가 아니다(문자 그대로 '진입 수'를 사건 수로 읽음). 무작위 결과의 거래 수 중앙값은 random_median_trades.",
        "G4 무작위 진입 봉: 실행 종목(롱 SOXL·숏 SOXS) 5분봉 중 한국 08:00~24:00(engine.kst_open, UTC 23:00~15:00)에 시작하는 봉, 04:00 ET 첫 봉 제외(엔진이 그 시가로 체결하지 않음). 신호 시각 = 그 봉 시작이라 진입가 = 그 봉 시가 + 반 호가.",
        "G4 롱 청산은 E1 과 같은 longshort._long_matrix_build(엔진 deadlines·_simulate)로 계산했다. H{n}·RL 청산의 '신호 봉' = 진입 시각에 끝나는 신호 종목 5분봉, RL 경고는 실제 warn_at 그대로.",
        "G4 LH 청산: 진입 세션 뒤 첫 비 RS 세션의 첫 봉 시가(LH 정의). 진입 세션 자신이 비 RS 여도 같다.",
        "G4 숏 청산: 엔진 deadlines(LOC 기한)·_simulate 그대로, 실제 숏 사건 표 재현 점검 checks.short_exits_vs_table.",
        "탐색 폭: 2026-01-02~12-07 세션을 ISO 주(블록 50여 개)로 나눠 블록 순서만 섞고 이름표를 차례로 다시 깔았다(블록 길이가 달라 경계가 조금 밀린다). RS 정의·종목·모드 8개 설정마다 독립. 2026 밖 세션 이름표는 그대로(판정 창 밖).",
        "탐색 폭: 가짜 세계의 확인 창 성적도 같은 가짜 세계 안에서 쟀다(이름표가 정보 없는 세계에서 고른 1위가 확인 창에서 내는 성적의 분포).",
        "탐색 폭 RL 청산: 실제 warn_at 은 RS2 세션의 warn_any_at 과 같아(identity_check.warn_mask_identity) 가짜 세계에서는 같은 종목·모드의 가짜 RS2 세션의 warn_any_at 을 쓴다.",
        "탐색 폭: 1위는 선택 창 로그합 최대(거래 ≥ 10), 동점이면 조합 번호가 작은 것(E1 과 같은 안정 정렬). 숏만 조합 4개는 이름표와 무관해 모든 세계에서 같다.",
        "전제만 대조: 상태는 세션 시작 시각(전날 20:00 ET)에 알려진 일봉으로 정한다. 일봉 캐시(daily_yf)가 2026-12-04 까지라 12/7 세션 상태는 12/4 종가(그 시각에 알 수 있는 마지막 값)로 맞다. RS 와 전제가 겹치는 세션은 RS 우선(RS_then_premise)과 전제 우선(premise_then_RS) 둘 다 냈다.",
        "전제만 대조의 마지막 세션(12/7)은 자료 끝 직전 봉 종가에 정리했다. SOXL 반 호가는 E1 과 같은 SOXS 대리값.",
        "전제만 대조의 RS_only_SOXL(y2026)은 마지막 RS 구간이 12/7 전에 끝난 설정(RS1 SOXX pre·full, RS1 QQQ full)에서 E1 LH 롱만 엔진 값과 같다(+0.8%·−9.0%·−13.5%). 12/7 까지 이어진 설정은 E1 LH 가 그 구간을 미청산으로 빼고 이 대조는 자료 끝 종가로 정리해 다르다(RS1 QQQ pre, RS2 4개).",
        "G4 한쪽 다리만 무작위(p_long_leg_random_short_real 등): 다른 다리는 실제 사건 그대로 두고 한 다리만 같은 방식으로 섞었다. 롱 다리 사건이 확인 창에 0건이면(예: K03865·K29427 분할 B) 롱만 섞은 세계가 실제와 같아 p = 1.0 이다(정보 없음).",
        "G4 롱 후보 봉 중 신호 종목(SOXX·QQQ) 5분봉 끝 격자에 없는 봉(롱 다리 진단 signal_off_5m_grid)은 i_bar 가 다음 봉이라 H·RL 청산이 그만큼 늦다(E1 과 같은 처리).",
    ]
    out = {"protocol": "protocol.md §6 G4 · 탐색 폭 보정, 검증 V2", "world": "main (era live, cutoff 2026-12-07 20:00 ET)",
           "G4": {"n_random": g4["n_random"], "seed": g4["seed"], "summary": g4s, "results": g4["results"],
                  "checks": g4["checks"], "pool_sizes_jul_dec7": g4["pool_sizes_jul_dec7"]},
           "search_width": sw, "premise_only": prem, "notes": notes}
    json.dump(out, open(RES / "verify_null.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jd)
    print(json.dumps({"G4": g4s, "sw": {k: {kk: v[kk] for kk in ("real_winner", "fake_winner_conf_ret", "real_conf_percentile_strict",
                                                                  "p_fake_ge_real", "share_fake_winner_passes_G1_G2")}
                                         for k, v in sw["splits"].items()}}, ensure_ascii=False, indent=1, default=_jd))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "g4":
        run_g4()
    elif cmd == "sw":
        run_sw(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "swfix":
        run_swfix()
    elif cmd == "premise":
        run_premise()
    elif cmd == "report":
        run_report()
