"""반박 검증(2026-12-07): 체결·봉 정렬 강건성. engine/scan/gates/atoms 는 고치지 않고, 이 프로세스 안에서만
E.bars 를 기준점 이동판으로 바꿔 끼우고(지표·사건·필터·청산 기한 모두 그 봉으로 다시 계산), 진입·청산·비용을 바꿔 다시 잰다.

조건
  base      엔진 그대로(gates.evaluate 와 같은 숫자인지 먼저 확인)
  shift+X   24h 봉 기준점 20:00 ET → +X분(세션 첫 X분은 짧은 봉 하나). 09:30 기준 차트 = 40분·20분봉에서 +10분과 같다
  delay+X   신호 뒤 X분 늦게 진입(실행 종목 5분봉 시가)
  cost2x/3x 반 호가(월별 실측) 배수 — 진입·청산·목표 체결 문턱 모두
  noLOC_a   정규장 종가 청산(C0·C2 상한) 불가 → 16:05 애프터 첫 봉 시가(애프터 반 호가)
  noLOC_k   정규장 종가 청산 불가 → 다음 한국 08:00(UTC 23:00) 이후 첫 봉 시가
  nightSL   20:00~04:00 ET 야간 봉에서는 손절·목표 판정 안 함(다음 프리장 봉에서 판정, 갭은 시가 체결)
  kst/free  실행 모드 바꿈
  stress    shift+10 · delay+5 · cost2x · noLOC_a · nightSL 동시
실행: py verify_fill_align.py → ../results/verify_fill_align.json, .csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from functools import lru_cache

import numpy as np
import pandas as pd

import engine as E
import gates as G
import atoms_ma
import atoms_htf
import atoms_mkt

CANDS = {
    "P1": dict(pair="QQQ>SQQQ", size=20, mode="24h", red="co", entry="break", exec="kst", k=2,
               filt="mkt.vix_lt18 & htf.w_below_ema10", exit="SL8TP8|C2"),
    "U1": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=4,
               filt="ma.slope_flip_ema60_j6", exit="C0"),
    "U2": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="break", exec="free", k=4,
               filt="ma.dead_20_60_j20", exit="C0"),
    "U3": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="break", exec="free", k=4,
               filt="htf.d_last_green", exit="K_NEXT"),
    "U4": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=4,
               filt="ma.body_thru_ema60", exit="C0"),
    "U0": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=3,
               filt="ALL", exit="C0"),
}

# ---------------------------------------------------------------- 기준점 이동 봉(원래 E.bars 를 대체)
_ORIG_BARS = E.bars
_STATE = {"off": 0}


@lru_cache(None)
def _bars_shift(sym, size, mode, off):
    if off == 0 or mode != "24h" or sym in E.CRYPTO:
        return _ORIG_BARS(sym, size, mode)
    b = E.base5(sym)
    _, _, closes, ends = E.calendar()
    rows = np.arange(len(b["t"]))
    m = (b["wall"] - 1200) % 1440
    grp = b["sd"]
    sess_end = ends[np.clip(grp, 0, len(ends) - 1)]
    t = b["t"]
    binno = (m + size - off) // size              # 경계 = 세션 시작 + off + n·size, 첫 off 분은 짧은 봉
    key = grp * 100000 + binno
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    if np.any(np.diff(key[starts]) <= 0):
        raise ValueError("봉 열쇠가 시간순이 아니다")
    bstart_m = binno * size - (size - off)        # 봉 시작 분(세션 기준, 첫 봉은 음수)
    st_raw = t[starts] - (m[starts] - bstart_m[starts]) * E.NS_MIN
    st = t[starts] - (m[starts] - np.maximum(bstart_m[starts], 0)) * E.NS_MIN
    end = np.minimum(st_raw + size * E.NS_MIN, sess_end[starts])
    o = b["o"][starts]
    h = np.maximum.reduceat(b["h"], starts)
    lo = np.minimum.reduceat(b["l"], starts)
    last = np.r_[starts[1:] - 1, len(rows) - 1]
    df = pd.DataFrame({"start": st, "end": end, "open": o, "high": h, "low": lo, "close": b["c"][last],
                       "volume": np.add.reduceat(b["v"], starts), "trades": np.add.reduceat(b["n"], starts),
                       "sd": b["sd"][starts], "ph": b["ph"][starts], "n5": np.diff(np.r_[starts, len(rows)])})
    df.attrs["sub_bar"] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))
    df.attrs["sub_rows"] = rows
    return df


def _bars_patched(sym, size, mode):
    return _bars_shift(sym, size, mode, _STATE["off"])


def set_offset(off):
    if off == _STATE["off"]:
        return
    _STATE["off"] = off
    E.events.cache_clear()
    E._ind.cache_clear()
    atoms_mkt._MEMO.clear()


E.bars = _bars_patched   # engine 안의 bars(...) 호출(events·_ind·deadlines·Ctx)이 모두 이걸 쓴다


# ---------------------------------------------------------------- 필터(필요한 원자만)
def filt_mask(c, ev):
    if c["filt"] == "ALL":
        return np.ones(len(ev), bool)
    ctx = E.Ctx(c["pair"], int(c["size"]), c["mode"], c["red"], c["entry"], ev)
    cache = {}
    out = np.ones(len(ev), bool)
    for name in c["filt"].split(" & "):
        if name == "mkt.vix_lt18":
            vc = atoms_mkt._vix_asof(ctx, "close")
            v = np.where(np.isnan(vc), False, vc < 18)
        else:
            fam = name.split(".")[0]
            if fam not in cache:
                cache[fam] = {"ma": atoms_ma, "htf": atoms_htf}[fam].atoms(ctx)
            v = np.asarray(cache[fam][name])
            v = np.where(np.isnan(v.astype(float)), False, v.astype(bool))
        out &= v
    return out


# ---------------------------------------------------------------- 진입·청산·시뮬레이션
def attach(ev, exe, execmode, cost, delay):
    ex = dict(E.exec_arrays(exe))
    ex["hs"] = ex["hs"] * cost
    t_ex = ex["t"]
    t = ev["t_sig"].to_numpy() + delay * E.NS_MIN
    j = np.searchsorted(t_ex, t, side="left")
    jc = np.clip(j, 0, len(t_ex) - 1)
    bump = (ex["wall"][jc] == 240) & (jc + 1 < len(t_ex))
    jc = np.where(bump, jc + 1, jc)
    ok = (j < len(t_ex)) & (t_ex[jc] - t <= E.MAX_ENTRY_DELAY)
    if execmode == "kst":
        ok &= E.kst_open(t) & E.kst_open(t_ex[jc])
    ev = ev[ok].copy()
    jj = jc[ok]
    ev["ej"] = jj
    ev["t_entry"] = t_ex[jj]
    ev["epx"] = ex["o"][jj] * (1 + ex["hs"][jj])
    ev["ph_entry"] = ex["ph"][jj]
    ev["sd_entry"] = ex["sd"][jj]
    return ev.reset_index(drop=True), ex


def noloc_override(dl, ev, ex, how):
    """C<n> 기한(LOC)을 시장가 애프터 청산으로 바꾼다."""
    t_ex, o, hs, sd_ex = ex["t"], ex["o"], ex["hs"], ex["sd"]
    _, _, closes, _ = E.calendar()
    ej = ev["ej"].to_numpy()
    t_entry = t_ex[ej]
    n_ex = len(t_ex)
    base_sd = sd_ex[ej] + (t_entry >= closes[np.clip(sd_ex[ej], 0, len(closes) - 1)] - 5 * E.NS_MIN)
    T = closes[np.clip(base_sd + int(dl[1:]), 0, len(closes) - 1)]
    T2 = T + 5 * E.NS_MIN if how == "a" else E.next_kst_open(T)
    jm = np.searchsorted(t_ex, T2, side="left")
    ok = (jm < n_ex) & (jm > ej) & (T <= E.CUTOFF_NS)
    jm_c = np.clip(jm, 0, n_ex - 1)
    ok &= t_ex[jm_c] - T2 <= 3 * E.NS_HOUR      # 그 시각 근처 봉이 있어야 한다
    return (np.where(ok, jm_c - 1, -1), np.where(ok, jm_c, -1), np.where(ok, o[jm_c], np.nan),
            np.where(ok, hs[jm_c], np.nan), np.where(ok, t_ex[jm_c], -1))


def simulate(ev, ex, se, fp, fh, sl, tp, tr, night):
    n = len(ev)
    ret = np.full(n, np.nan)
    xt = np.full(n, -1, np.int64)
    h, lo, o, hs, ph, t_ex = ex["h"], ex["l"], ex["o"], ex["hs"], ex["ph"], ex["t"]
    ej, epx = ev["ej"].to_numpy(), ev["epx"].to_numpy()
    for e in range(n):
        if se[e] < 0 or np.isnan(fp[e]) or np.isnan(epx[e]):
            continue
        paid = epx[e]
        stop = paid * (1 - sl) if sl > 0 else -1.0
        tgt = paid * (1 + tp) if tp > 0 else np.inf
        peak = paid
        done = False
        for j in range(ej[e] + 1, se[e] + 1):
            if night and ph[j] == E.OVERNIGHT:
                continue
            lvl = stop
            if tr > 0:
                lvl = max(lvl, peak * (1 - tr))
            if lvl > 0 and lo[j] <= lvl:
                ret[e] = min(o[j], lvl) * (1 - hs[j]) / paid - 1
                xt[e] = t_ex[j] + 5 * E.NS_MIN
                done = True
                break
            if tgt < np.inf and h[j] >= tgt * (1 + max(0.0002, hs[j])):
                ret[e] = max(o[j], tgt) / paid - 1
                xt[e] = t_ex[j] + 5 * E.NS_MIN
                done = True
                break
            peak = max(peak, h[j])
        if not done:
            ret[e] = fp[e] * (1 - fh[e]) / paid - 1
            xt[e] = -1  # 아래에서 기한 시각
    return ret, xt


def run(c, off=0, delay=0, cost=1.0, noloc=None, night=False, execmode=None):
    set_offset(off)
    execmode = execmode or c["exec"]
    src, exe = E.PAIRS[c["pair"]]
    size, mode = int(c["size"]), c["mode"]
    ev = E.events(src, size, mode, c["red"], c["entry"])
    ev = ev[ev["k"].to_numpy() == int(c["k"])].reset_index(drop=True)
    ev = ev[filt_mask(c, ev)].reset_index(drop=True)
    ev, ex = attach(ev, exe, execmode, cost, delay)
    spec = E.EXITS[E.EXIT_NAMES.index(c["exit"])]
    if len(ev) == 0:
        return None, ev
    dls = E.deadlines(src, size, mode, c["entry"], ev, ex, execmode)
    dl = spec["dl"]
    tup = dls[dl]
    if noloc and dl.startswith("C") and dl[1:].isdigit():
        tup = noloc_override(dl, ev, ex, noloc)
    se, fj, fp, fh, ft = tup
    ret, xt = simulate(ev, ex, se, fp, fh, spec["sl"], spec["tp"], spec["tr"], night)
    xt = np.where(xt >= 0, xt, ft)
    xt = np.where(np.isnan(ret), -1, xt)
    rep, take = E.strategy_report(ev, ret, xt)
    tr_ = ev[take].assign(ret=ret[take], t_exit=xt[take])
    return rep, tr_


def summ(rep):
    if rep is None:
        return {w: {"n": 0, "compound": np.nan, "mean": np.nan} for w in ("y2026", "h1", "h2", "q4")}
    return {w: {"n": int(rep[w]["n"]), "compound": rep[w]["compound"], "mean": rep[w]["mean"]}
            for w in ("y2026", "h1", "h2", "q4")}


def vol_profile(trades, exe):
    """진입 5분봉(실행 종목)의 거래량: 야간 진입 비율, 2026 전체 5분봉 대비 하위 10% 비율, 같은 시간대 대비 하위 10%."""
    b = E.base5(exe)
    in26 = E.window_mask(b["sd"], "y2026")
    v26, ph26 = b["v"][in26], b["ph"][in26]
    t26 = trades[E.window_mask(trades["sd_entry"].to_numpy(), "y2026")]
    if len(t26) == 0:
        return {}
    ej = t26["ej"].to_numpy()
    v = b["v"][ej]
    dv = v * b["o"][ej]
    ph = b["ph"][ej]
    p10 = np.percentile(v26, 10)
    low_same = np.array([v[i] <= np.percentile(v26[ph26 == ph[i]], 10) for i in range(len(v))])
    pct_all = np.array([(v26 <= x).mean() for x in v])
    return {"n": int(len(t26)),
            "phase_share": {E.PHASES[p]: float((ph == p).mean()) for p in range(4)},
            "overnight_share": float((ph == E.OVERNIGHT).mean()),
            "vol_median": float(np.median(v)), "vol_min": float(v.min()),
            "dollar_vol_median": float(np.median(dv)), "dollar_vol_min": float(dv.min()),
            "share_below_p10_all2026": float((v <= p10).mean()), "p10_all2026": float(p10),
            "share_below_p10_samephase": float(low_same.mean()),
            "median_pctile_all2026": float(np.median(pct_all)),
            "overnight_ret_mean": float(t26.loc[ph == E.OVERNIGHT, "ret"].mean()) if (ph == E.OVERNIGHT).any() else None,
            "nonovernight_ret_mean": float(t26.loc[ph != E.OVERNIGHT, "ret"].mean()) if (ph != E.OVERNIGHT).any() else None}


def conditions(c):
    size = int(c["size"])
    shifts = (10, 20, 30) if size == 40 else (5, 10)
    out = [("base", {})]
    out += [(f"shift+{s}", {"off": s}) for s in shifts]
    out += [("delay+5", {"delay": 5}), ("delay+10", {"delay": 10}),
            ("cost2x", {"cost": 2.0}), ("cost3x", {"cost": 3.0})]
    if c["exit"].startswith("C") or "|C" in c["exit"]:
        out += [("noLOC_a(16:05)", {"noloc": "a"}), ("noLOC_k(KST08)", {"noloc": "k"})]
    out += [("nightSL", {"night": True})]
    out += [("exec_kst" if c["exec"] == "free" else "exec_free",
             {"execmode": "kst" if c["exec"] == "free" else "free"})]
    stress = {"off": 10, "delay": 5, "cost": 2.0, "night": True}
    if c["exit"].startswith("C") or "|C" in c["exit"]:
        stress["noloc"] = "a"
    out += [("stress", stress)]
    return out


def main():
    rows, js = [], {}
    for cid, c in CANDS.items():
        # 기준 일치 확인
        g, _ = G.evaluate(c)
        rep0, tr0 = run(c)
        chk = {w: (int(g[w]["n"]), round(float(g[w]["compound"]), 6), int(rep0[w]["n"]), round(float(rep0[w]["compound"]), 6))
               for w in ("y2026", "h1", "h2", "q4")}
        match = all(a == cc and b == d for a, b, cc, d in chk.values())
        print(cid, "base match gates.evaluate:", match, chk, flush=True)
        # 이동 봉 코드 점검: off = size(한 바퀴)는 원래 봉과 같아야 한다
        repS, _ = run(c, off=int(c["size"]))
        self_ok = all(int(repS[w]["n"]) == int(rep0[w]["n"]) and np.isclose(repS[w]["compound"], rep0[w]["compound"])
                      for w in ("y2026", "h1", "h2", "q4"))
        set_offset(0)
        print(cid, "shift code self-check (off=size == base):", self_ok, flush=True)
        js[cid] = {"combo": c, "base_match": match, "base_check": chk, "shift_selfcheck": self_ok, "conds": {}}
        for name, kw in conditions(c):
            rep, tr = run(c, **kw)
            s = summ(rep)
            js[cid]["conds"][name] = s
            row = {"cand": cid, "cond": name}
            for w in ("y2026", "h1", "h2", "q4"):
                row[f"{w}_n"] = s[w]["n"]
                row[f"{w}_comp"] = s[w]["compound"]
                row[f"{w}_mean"] = s[w]["mean"]
            rows.append(row)
            print(cid, name, {w: (s[w]["n"], None if np.isnan(s[w]["compound"]) else round(s[w]["compound"], 4))
                              for w in s}, flush=True)
            if name == "base":
                js[cid]["volume"] = vol_profile(tr, E.PAIRS[c["pair"]][1])
                print(cid, "volume", js[cid]["volume"], flush=True)
        set_offset(0)
    df = pd.DataFrame(rows)
    base = df[df.cond == "base"].set_index("cand")
    for w in ("y2026", "h1", "h2", "q4"):
        df[f"{w}_signflip"] = [np.sign(r[f"{w}_comp"]) != np.sign(base.loc[r["cand"], f"{w}_comp"]) for _, r in df.iterrows()]
    df.to_csv(E.RESULTS / "verify_fill_align.csv", index=False, encoding="utf-8-sig")
    (E.RESULTS / "verify_fill_align.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float),
                                                      encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df[["cand", "cond"] + [f"{w}_{x}" for w in ("y2026", "h1", "h2", "q4") for x in ("n", "comp")]].round(4).to_string())


if __name__ == "__main__":
    main()
