"""엔진 손검산: 원자료(5분봉)에서 순수 파이썬 반복문으로 봉 묶기·B·신호·보유 수익·설정 수익을 다시 계산해 엔진 출력과 대조한다.
엔진(engine.py)의 배열 코드를 쓰지 않는다. run_engine.py가 끝에 부른다(단독 실행도 가능: 엔진 결과 파일이 있어야 함)."""
from __future__ import annotations

import math
import os
import random
import statistics
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(F, "results", "engine")
SIZE = {"15m": 15, "40m": 40, "60m": 60, "240m": 240}
BPD = {"15m": 26, "40m": 10, "60m": 7, "240m": 2, "1d": 1}
TOL = 1e-9

_RAW = {}


def raw(sym):
    """date -> {분: (open, close)} (04:00~20:00 전부)."""
    if sym not in _RAW:
        df = pd.read_parquet(os.path.join(CACHE, f"{sym}.parquet"))
        d = {}
        for ts, o, c in zip(df.index, df["Open"].tolist(), df["Close"].tolist()):
            d.setdefault(ts.date(), {})[ts.hour * 60 + ts.minute] = (o, c)
        _RAW[sym] = d
    return _RAW[sym]


def sessions_loop():
    out = []
    for d, rows in sorted(raw("SPY").items()):
        if any(570 <= m < 960 for m in rows):
            out.append(d)
    return out


def close_min(d):
    return 780 if d == date(2026, 11, 27) else 960


def session_close(sym, d):
    rows = raw(sym).get(d, {})
    ms = [m for m in rows if 570 <= m < close_min(d)]
    return rows[max(ms)][1] if ms else None


def session_bar_closes(sym, d, bar, prev_close):
    rows = raw(sym).get(d, {})
    cm = close_min(d)
    if not any(570 <= m < cm for m in rows):
        return None
    size = (cm - 570) if bar == "1d" else SIZE[bar]
    out, last, start = [], prev_close, 570
    while start < cm:
        end = min(start + size, cm)
        for m in range(start, end, 5):
            if m in rows:
                last = rows[m][1]
        out.append(last)
        start = end
    return out


def window_closes(sym, sess, t, W, bar):
    """[창 시작 직전 종가, 봉 1..n 종가] (결측은 None), 세션 결측이면 None 칸."""
    pre_s = t - W
    if pre_s < 0:
        return None
    seq = [session_close(sym, sess[pre_s])]
    prev = seq[0]
    for s in range(t - W + 1, t + 1):
        bc = session_bar_closes(sym, sess[s], bar, prev)
        if bc is None:
            n = len(session_bar_closes("SPY", sess[s], bar, 0.0))
            bc = [None] * n
            prev = None
        else:
            prev = session_close(sym, sess[s])
        seq.extend(bc)
    return seq


def loop_inputs(univ, sym, sess, t, W, bar):
    seqs = {u: window_closes(u, sess, t, W, bar) for u in univ}
    n = len(seqs[sym]) - 1
    B = []
    for k in range(1, n + 1):
        rs = []
        for u in univ:
            a, b = seqs[u][k - 1], seqs[u][k]
            if a is not None and b is not None:
                rs.append(b / a - 1.0)
        B.append(sum(rs) / len(rs))
    P = seqs[sym]
    return P, B


def loop_signal(code, bar, P, B):
    n = len(B)
    if any(v is None for v in P):
        return float("nan")
    r = [P[k] / P[k - 1] - 1.0 for k in range(1, n + 1)]
    x = [math.log(1 + r[k]) - math.log(1 + B[k]) for k in range(n)]
    L, s = [], 0.0
    for v in x:
        s += v
        L.append(s)
    if code == "S0":
        return sum(x)
    if code == "S1":
        ks = list(range(1, n + 1))
        km, lm = sum(ks) / n, sum(L) / n
        num = sum((ks[i] - km) * (L[i] - lm) for i in range(n))
        den = sum((ks[i] - km) ** 2 for i in range(n))
        return num / den * BPD[bar]
    if code in ("S3", "S4"):
        up = [i for i in range(n) if B[i] > 0]
        dn = [i for i in range(n) if B[i] < 0]
        if len(up) < 3:
            return float("nan")
        s3 = sum(r[i] for i in up) / sum(B[i] for i in up)
        if code == "S3":
            return s3
        if len(dn) < 3:
            return float("nan")
        return s3 - sum(r[i] for i in dn) / sum(B[i] for i in dn)
    if code == "S5":
        I = [1.0]
        for b in B:
            I.append(I[-1] * (1 + b))
        tau = 0
        for i in range(n):
            if I[i] < I[tau]:
                tau = i
        return math.log(P[n] / P[tau]) - math.log(I[n] / I[tau])
    if code == "S6":
        return math.log(P[n] / min(P))
    if code == "S7":
        pos = 0
        for i in range(n + 1):
            if P[i] < P[pos]:
                pos = i
        Lo, H = P[pos], max(P[:pos + 1])
        if H - Lo < 0.005 * Lo:
            return 1.5
        return min(1.5, max(0.0, (P[n] - Lo) / (H - Lo)))
    if code == "S8":
        if n <= 2:
            return float("nan")
        sd = statistics.stdev(x)
        return float("nan") if sd == 0 else sum(x) / (sd * math.sqrt(n))
    if code == "S9":
        return L[-1] - max([0.0] + L)
    raise ValueError(code)


def loop_value(univ, sym, sess, t, sid):
    code, bar, w = sid.split("|")
    W = int(w[1:])
    if code == "S0":
        bar = "1d"
    if code == "S2":
        P1, B1 = loop_inputs(univ, sym, sess, t, W, bar)
        P0, B0 = loop_inputs(univ, sym, sess, t - W, W, bar) if t - W >= W else (None, None)
        if P0 is None:
            return float("nan"), {}
        v = loop_signal("S1", bar, P1, B1) - loop_signal("S1", bar, P0, B0)
        return v, {"P": P1, "B": B1, "P_prev_window": P0, "B_prev_window": B0}
    P, B = loop_inputs(univ, sym, sess, t, W, bar)
    return loop_signal(code, bar, P, B), {"P": P, "B": B}


def _short(v, nd=6):
    if v is None:
        return None
    if isinstance(v, list):
        vv = [None if a is None else round(a, nd) for a in v]
        return vv if len(vv) <= 30 else {"n": len(vv), "head": vv[:8], "tail": vv[-8:]}
    return round(v, nd)


def _close(a, b):
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def run_checks(cal, sig51, U51, n_detail=3, n_extra=40, seed=20261218, sigfile="signals_u51.parquet"):
    """sig51/U51 = 대조할 유니버스의 엔진 신호 dict와 종목 목록(core40도 같은 함수로 대조)."""
    sess = sessions_loop()
    assert sess == list(cal.sessions)
    sigdf = pd.read_parquet(os.path.join(OUT, sigfile))
    rng = random.Random(seed)
    ids = list(sig51)
    picks = []
    while len(picks) < n_detail:          # 완전 무작위 3개(결측 아닌 칸)
        sid, t, j = rng.choice(ids), rng.randrange(cal.n), rng.randrange(len(U51))
        if not math.isnan(sig51[sid][t, j]):
            picks.append((sid, t, j, True))
    fams = [f"S{i}" for i in range(10)]
    per = max(1, n_extra // len(fams))
    for fam in fams:                      # 계열별 추가 무작위(결측 칸 포함 시험 1개씩)
        fid = [s for s in ids if s.startswith(fam + "|")]
        got = 0
        while got < per:
            sid, t, j = rng.choice(fid), rng.randrange(cal.n), rng.randrange(len(U51))
            if got == 0 or not math.isnan(sig51[sid][t, j]):
                picks.append((sid, t, j, False))
                got += 1
    detail, n_ok, fails = [], 0, []
    for sid, t, j, show in picks:
        sym = U51[j]
        eng = float(sigdf.loc[(pd.Timestamp(cal.sessions[t]), sym), sid])
        lv, inp = loop_value(U51, sym, sess, t, sid)
        ok = _close(lv, eng)
        n_ok += ok
        if not ok:
            fails.append({"sid": sid, "date": str(cal.sessions[t]), "ticker": sym, "engine": eng, "loop": lv})
        if show:
            detail.append({"decision_date": str(cal.sessions[t]), "ticker": sym, "signal": sid,
                           "engine_value": eng, "loop_value": lv, "equal": bool(ok),
                           "raw_inputs": {k: _short(v) for k, v in inp.items()},
                           "note": "P = [창 시작 직전 종가, 봉 종가...], B = 봉별 유니버스 평균 수익률(반복문으로 51종목 원자료에서 다시 계산)"})
    return {"n_checked": len(picks), "n_equal": n_ok, "all_ok": n_ok == len(picks), "fails": fails,
            "tolerance": TOL, "detail_examples": detail}


def loop_open(sym, d):
    rows = raw(sym).get(d, {})
    for m in range(570, 600, 5):
        if m in rows:
            return rows[m][0]
    return None


def loop_p10(sym, d):
    rows = raw(sym).get(d, {})
    for m in range(595, 565, -5):
        if m in rows:
            return rows[m][1]
    return None


def check_returns(cal, U51, n=60, seed=7):
    sess = sessions_loop()
    so = pd.read_parquet(os.path.join(OUT, "stock_ret_open.parquet"))
    s10 = pd.read_parquet(os.path.join(OUT, "stock_ret_10.parquet"))
    rng = random.Random(seed)
    res, ok_all = [], True
    cases = [(len(sess) - 1, s) for s in ("ALAB", "CRDO", "GLW")] + \
            [(rng.randrange(len(sess)), rng.choice(U51)) for _ in range(n)]
    for i, s in cases:
        d = sess[i]
        o0, p0 = loop_open(s, d), loop_p10(s, d)
        if i == len(sess) - 1:
            o1 = p1 = session_close(s, d)
        else:
            o1, p1 = loop_open(s, sess[i + 1]), loop_p10(s, sess[i + 1])
        lo = (o1 / o0 - 1) if (o0 and o1) else float("nan")
        l10 = (p1 / p0 - 1) if (p0 and p1) else float("nan")
        eo, e10 = float(so.loc[pd.Timestamp(d), s]), float(s10.loc[pd.Timestamp(d), s])
        ok = _close(lo, eo) and _close(l10, e10)
        ok_all &= ok
        if i == len(sess) - 1 or not ok:
            res.append({"entry": str(d), "ticker": s, "open_loop": lo, "open_engine": eo,
                        "t10_loop": l10, "t10_engine": e10, "ok": ok})
    # 설정 수익 손검산: 신호 파일 순위(파이썬 sorted)와 원자료 시가로 u51_open 설정 수익을 다시 계산
    cr = pd.read_parquet(os.path.join(OUT, "config_returns_u51_open.parquet"))
    tv = pd.read_parquet(os.path.join(OUT, "turnover_u51_open.parquet"))
    sigdf = pd.read_parquet(os.path.join(OUT, "signals_u51.parquet"))
    cfgs = [c for c in cr.columns if c not in ("EW", "SOXX")]
    cfg_cases, cfg_ok = [], True
    for _ in range(30):
        cfg = rng.choice(cfgs)
        di = rng.randrange(1, len(cr.index))
        d = cr.index[di]
        i = sess.index(d.date())
        sid = "|".join(cfg.split("|")[:3])
        K = int(cfg.split("|")[3][1:])
        side = cfg.split("|")[4]

        def held_for(ii):
            t = sess[ii - 1]
            sub = sigdf.loc[pd.Timestamp(t)]
            s0 = "S0|na|" + sid.split("|")[2]
            rows = [(tk, float(sub.loc[tk, sid]), float(sub.loc[tk, s0])) for tk in sub.index]
            rows = [rw for rw in rows if not math.isnan(rw[1])]
            rows.sort(key=lambda z: z[0])
            rows.sort(key=lambda z: -z[2] if not math.isnan(z[2]) else math.inf)
            rows.sort(key=lambda z: -z[1])
            sel = rows[:K] if side == "TOP" else rows[::-1][:K]
            return [tk for tk, _, _ in sel if loop_open(tk, sess[ii]) is not None]

        held = held_for(i)
        rets = []
        for tk in held:
            o0 = loop_open(tk, d.date())
            o1 = session_close(tk, d.date()) if i == len(sess) - 1 else loop_open(tk, sess[i + 1])
            rets.append(o1 / o0 - 1)
        lv = sum(rets) / len(rets) if rets else 0.0
        prev = held_for(i - 1) if di > 0 else []
        w_new = {tk: 1 / len(held) for tk in held}
        w_old = {tk: 1 / len(prev) for tk in prev}
        ltv = sum(abs(w_new.get(tk, 0) - w_old.get(tk, 0)) for tk in set(w_new) | set(w_old))
        ok = _close(lv, float(cr.loc[d, cfg])) and _close(ltv, float(tv.loc[d, cfg]))
        cfg_ok &= ok
        cfg_cases.append({"cfg": cfg, "entry": str(d.date()), "held": held, "loop": lv,
                          "engine": float(cr.loc[d, cfg]), "turnover_loop": ltv,
                          "turnover_engine": float(tv.loc[d, cfg]), "ok": ok})
    return {"stock_returns_checked": len(cases), "stock_ret_ok": bool(ok_all), "stock_examples": res,
            "config_checked": len(cfg_cases), "config_ok": bool(cfg_ok), "config_examples": cfg_cases[:5],
            "config_fails": [c for c in cfg_cases if not c["ok"]], "all_ok": bool(ok_all and cfg_ok)}
