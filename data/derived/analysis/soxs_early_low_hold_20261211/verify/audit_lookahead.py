"""(a) detect() 미래 정보 감사: 신호 봉(종가) / 닿음 봉(닿음) 뒤를 모두 NaN으로 지운 사본에서 같은 신호가 나오는지.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_lookahead.py  → verify/audit_lookahead.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hold as Hd  # noqa: E402

NB = Hd.NB


def nxt_row(o):
    out = np.full(NB + 1, -1, int)
    cur = -1
    for m in range(NB - 1, -1, -1):
        if not np.isnan(o[m]):
            cur = m
        out[m] = cur
    return out


def one_day(D, k):
    """D의 하루 k만 담은 작은 D(사본)."""
    return dict(O=D["O"][k:k + 1].copy(), H=D["H"][k:k + 1].copy(), L=D["L"][k:k + 1].copy(),
                C=D["C"][k:k + 1].copy(), nxt=D["nxt"][k:k + 1].copy())


def truncate(d, i, j, trig):
    O, H, L, C = d["O"][0], d["H"][0], d["L"][0], d["C"][0]
    if trig == "close":
        keep_o = O[j]
        H[i + 1:] = np.nan; L[i + 1:] = np.nan; C[i + 1:] = np.nan; O[i + 1:] = np.nan
        O[j] = keep_o                       # 진입 봉 시가만 남김(진입 순간에 아는 값)
    else:
        H[i + 1:] = np.nan; L[i + 1:] = np.nan; C[i + 1:] = np.nan; O[i + 1:] = np.nan
        L[i] = np.nan; C[i] = np.nan        # 닿음 봉은 시가·고가만 남김(저가·종가는 봉이 끝나야 앎)
    d["nxt"][0] = nxt_row(O)
    return d


def ref_detect(o, h, l, c, X, W, trig, delay):
    """BRIEF §3·§5를 그대로 옮긴 느린 루프(독립 구현)."""
    rl, lb = np.inf, -1
    for i in range(NB):
        if trig == "touch" and i >= 1:
            # 직전 봉까지의 상태(rl, lb)로 건 스탑
            if lb != -1 and lb <= W - 1 and np.isfinite(rl) and not np.isnan(h[i]) and h[i] >= rl * (1 + X):
                return i, i, max(o[i], rl * (1 + X)), rl, lb
        if not np.isnan(l[i]) and l[i] < rl:
            rl, lb = l[i], i
        if trig == "close" and lb != -1 and lb <= W - 1 and not np.isnan(c[i]) and c[i] >= rl * (1 + X):
            m = i + delay
            if m > NB - 1:
                return None
            jj = next((t for t in range(m, NB) if not np.isnan(o[t])), -1)
            if jj < 0:
                return None
            return i, jj, o[jj], rl, lb
    return None


def main():
    D = Hd.load()
    days = Hd.eval_days(D)
    res, fails, ref_fail = [], [], []
    for W in (60, 90, 120):
        for X in Hd.X_GRID:
            for trig in ("close", "touch"):
                for delay in ((1, 2) if trig == "close" else (1,)):
                    if W != 90 and (trig != "close" or delay != 1):
                        continue
                    ev = Hd.detect(D, X, W=W, trig=trig, delay=delay)
                    n_ok = 0
                    for t, k in enumerate(ev["day"]):
                        i, j = int(ev["sig"][t]), int(ev["j"][t])
                        d = truncate(one_day(D, k), i, j, trig)
                        e2 = Hd.detect(d, X, W=W, trig=trig, delay=delay, days=np.array([0]))
                        same = len(e2["day"]) == 1 and e2["sig"][0] == i and e2["j"][0] == j and \
                            e2["p0"][0] == ev["p0"][t] and e2["low"][0] == ev["low"][t] and \
                            e2["lowbar"][0] == ev["lowbar"][t]
                        n_ok += bool(same)
                        if not same:
                            fails.append(dict(W=W, X=X, trig=trig, delay=delay, date=str(D["dates"][k].date()), sig=i))
                    # 독립 느린 구현과 전 날 비교(사건이 없는 날도)
                    mism = 0
                    got = {int(k): t for t, k in enumerate(ev["day"])}
                    for k in days:
                        r = ref_detect(D["O"][k], D["H"][k], D["L"][k], D["C"][k], X, W, trig, delay)
                        if r is None:
                            if k in got:
                                mism += 1; ref_fail.append(dict(W=W, X=X, trig=trig, delay=delay, k=int(k), why="extra"))
                            continue
                        t = got.get(int(k))
                        if t is None or (int(ev["sig"][t]), int(ev["j"][t])) != (r[0], r[1]) or \
                                abs(ev["p0"][t] - r[2]) > 1e-12 or abs(ev["low"][t] - r[3]) > 1e-12 or ev["lowbar"][t] != r[4]:
                            mism += 1
                            ref_fail.append(dict(W=W, X=X, trig=trig, delay=delay, date=str(D["dates"][k].date()),
                                                 code=None if t is None else [int(ev["sig"][t]), int(ev["j"][t]), float(ev["p0"][t])],
                                                 ref=[r[0], r[1], float(r[2])]))
                    res.append(dict(W=W, X=X, trig=trig, delay=delay, events=int(len(ev["day"])), trunc_same=n_ok,
                                    ref_mismatch=mism))
    # 동률·NaN·컷오프 단위 시험(합성 하루): 저점 뒤 봉은 9.2(신호 선 9.45 아래), 방아쇠 봉만 9.5
    unit = {}
    def mk(lowbar, trig_bar=None, extra_low=None, touch=False):
        o = np.full(NB + 1, 10.0); h = o.copy(); l = o.copy(); c = o.copy()
        o[lowbar:] = h[lowbar:] = l[lowbar:] = c[lowbar:] = 9.2
        l[lowbar] = 9.0
        for m, v in (extra_low or {}).items():
            l[m] = v
        if trig_bar is not None:
            if touch:
                h[trig_bar] = 9.5
            else:
                h[trig_bar] = c[trig_bar] = 9.5
        return dict(O=o[None], H=h[None], L=l[None], C=c[None], nxt=nxt_row(o)[None])
    def run(d, **kw):
        e = Hd.detect(d, 0.05, days=np.array([0]), **kw)
        return dict(sig=e["sig"].tolist(), j=e["j"].tolist(), p0=e["p0"].tolist(), low=e["low"].tolist(), lowbar=e["lowbar"].tolist())
    unit["low_at_89(10:59)"] = run(mk(89, 120))
    unit["low_at_90(11:00)"] = run(mk(90, 120))
    unit["tie_after_cutoff"] = run(mk(50, 200, {150: 9.0}))
    unit["new_low_after_cutoff"] = run(mk(50, 200, {150: 8.9}))
    d = mk(11, 30)
    for a in ("O", "H", "L", "C"):
        d[a][0, :11] = np.nan
    d["nxt"][0] = nxt_row(d["O"][0])
    unit["leading_nan_0_10"] = run(d)
    d = mk(50, 60)
    for a in ("O", "H", "L", "C"):
        d[a][0, 61:64] = np.nan
    d["nxt"][0] = nxt_row(d["O"][0])
    unit["gap_61_63_after_signal60"] = run(d)
    unit["signal_389"] = run(mk(50, 389))
    unit["signal_388"] = run(mk(50, 388))
    unit["signal_388_delay2"] = run(mk(50, 388), delay=2)
    unit["touch_fill_9.45"] = run(mk(50, 60, touch=True), trig="touch")
    unit["touch_same_bar_newlow_8.5"] = run(mk(50, 60, {60: 8.5}, touch=True), trig="touch")
    d = mk(50, 60, touch=True); d["O"][0, 60] = 9.6; d["H"][0, 60] = 9.7
    unit["touch_gap_open_9.6"] = run(d, trig="touch")
    unit["touch_low_at_89_touch_90"] = run(mk(89, 90, touch=True), trig="touch")
    unit["touch_low_at_90"] = run(mk(90, 100, touch=True), trig="touch")
    out = dict(summary=res, trunc_fail=fails[:50], trunc_fail_n=len(fails), ref_mismatch_n=len(ref_fail),
               ref_fail=ref_fail[:50], unit=unit)
    json.dump(out, open(HERE / "audit_lookahead.json", "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps(dict(trunc_fail_n=len(fails), ref_mismatch_n=len(ref_fail), unit=unit), default=float))
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
