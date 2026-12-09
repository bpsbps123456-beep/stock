"""독립 재계산 (2026-12-09 검토자). BRIEF.md와 두 Pine만 보고 만든다. 평가 코드(eval_trend5.py·eval_exitband.py)는 읽지 않고 썼다.

C 추세 5단계(trend_zones/trend_5zone.pine zoneCalc):
  lc = ln C, lr = lc - lc[1], sd = 표본 표준편차(lr, 20) (ta.stdev biased=false), k = sqrt((N-1)(2N-1)/(6N)),
  z = (lc - SMA(lc,20)) / (sd*k), r = RSI14(Wilder). 단계: r>=70 → 2, r<=30 → -2, z>=0.5 → 1, z<=-0.5 → -1, 아니면 0.
  bar_index < 129 는 na.
  앞으로 수익: t 종가 단계 → t+1 시가 진입, h거래일 뒤 시가 청산(시가→시가). t+1이 11/2~12/8.
  변형: (a) 청산이 창 밖이면 버림 (b) 창 밖 청산을 12/8 정규장 종가로 끝냄 (c) 시가→t+h 종가.
E 경고·대피·재매수(soxl_escape_20261120/lines/soxl_lines.pine core(), 기본값 EMA10·20, 띠 0, 종가 확인):
  inPos 시작 true(자료 첫 봉 2024-06-03). 보유 중 종가 < min(EMA10,EMA20) → 대피, 대피 중 종가 > max → 재매수. 다음 정규장 시가 체결.
  d일 로그수익 = s(d-2)*ln(O_d/C_{d-1}) + s(d-1)*ln(C_d/O_d). 창 = d가 11/2~12/8.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

SYMS = data.SYMS
EXTRA: dict = {}
E0, E1 = pd.Timestamp(data.EVAL0), pd.Timestamp(data.EVAL1)


def rma(x: pd.Series, n: int) -> pd.Series:
    out = np.full(len(x), np.nan)
    v = x.values
    # Pine ta.rma: 첫 값 = 처음 n개 SMA, 이후 alpha=1/n
    start = None
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        if start is None:
            start = i
        if i - start + 1 == n:
            out[i] = np.nanmean(v[start:i + 1])
        elif i - start + 1 > n:
            out[i] = out[i - 1] + (v[i] - out[i - 1]) / n
    return pd.Series(out, index=x.index)


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    ch = c.diff()
    up = rma(ch.clip(lower=0), n)
    dn = rma((-ch).clip(lower=0), n)
    r = 100 - 100 / (1 + up / dn)
    r[dn == 0] = 100
    r[up == 0] = 0
    return r


def ema_pine(x: pd.Series, n: int) -> pd.Series:
    v = x.values
    out = np.full(len(v), np.nan)
    a = 2 / (n + 1)
    for i in range(len(v)):
        if i < n - 1:
            continue
        if np.isnan(out[i - 1]) if i > 0 else True:
            out[i] = v[i - n + 1:i + 1].mean()
        else:
            out[i] = a * v[i] + (1 - a) * out[i - 1]
    return pd.Series(out, index=x.index)


def zones(d: pd.DataFrame, N: int = 20) -> pd.DataFrame:
    c = d["Close"]
    lc = np.log(c)
    lr = lc.diff()
    sd = lr.rolling(N).std(ddof=1)
    k = np.sqrt((N - 1) * (2 * N - 1) / (6 * N))
    z = (lc - lc.rolling(N).mean()) / (sd * k)
    r = rsi(c, 14)
    zn = pd.Series(np.nan, index=d.index)
    zn[z <= -0.5] = -1
    zn[z >= 0.5] = 1
    zn[(z > -0.5) & (z < 0.5)] = 0
    zn[r <= 30] = -2
    zn[r >= 70] = 2
    zn[z.isna() | r.isna()] = np.nan
    zn.iloc[:129] = np.nan
    return pd.DataFrame({"z": z, "rsi": r, "zone": zn})


def close_1959(sym: str, day: pd.Timestamp) -> float:
    m = data.minutes(sym)
    dd = m[m.index.tz_localize(None).normalize() == day]
    dd = dd[(dd.index.hour * 60 + dd.index.minute) < 1200]
    return float(dd["Close"].iloc[-1])


# ───────────────────────── C ─────────────────────────
def c_rows(variant: str, lo: pd.Timestamp = E0, hi: pd.Timestamp = E1):
    rows = []
    for s in SYMS:
        d = data.daily(s)
        zz = zones(d)
        o, c = d["Open"].values, d["Close"].values
        idx = d.index
        last = idx.get_loc(hi) if hi in idx else len(idx) - 1
        for i in range(len(idx) - 1):
            t1 = i + 1
            if not (lo <= idx[t1] <= hi):
                continue
            for h in (1, 5):
                j = t1 + h
                if variant == "oo_drop":
                    if j > last:
                        continue
                    ret = o[j] / o[t1] - 1
                elif variant == "oo_trunc":
                    ret = (o[j] / o[t1] - 1) if j <= last else (c[last] / o[t1] - 1)
                elif variant == "oc":
                    jj = t1 + h - 1
                    if jj > last:
                        continue
                    ret = c[jj] / o[t1] - 1
                rows.append(dict(sym=s, t=idx[i].date().isoformat(), t1=idx[t1].date().isoformat(), h=h,
                                 zone=zz["zone"].iloc[i], ret=ret))
    return pd.DataFrame(rows)


def side_diff(df: pd.DataFrame, zcol: str = "zone"):
    up = df[df[zcol] >= 1]["ret"]
    dn = df[df[zcol] <= -1]["ret"]
    if len(up) == 0 or len(dn) == 0:
        return np.nan, len(up), len(dn), np.nan, np.nan
    return up.mean() - dn.mean(), len(up), len(dn), up.mean(), dn.mean()


def c_placebo(df: pd.DataFrame, h: int):
    sub = df[df.h == h]
    per = {s: sub[sub.sym == s].sort_values("t1").reset_index(drop=True) for s in SYMS}
    n = len(per[SYMS[0]])
    shifts = list(range(5, n - 4))
    actual = side_diff(sub)[0]
    zarr = {s: per[s]["zone"].values for s in SYMS}
    rarr = {s: per[s]["ret"].values for s in SYMS}
    allz = []
    for combo in itertools.product(shifts, repeat=len(SYMS)):
        zs = np.concatenate([np.roll(zarr[s], k) for s, k in zip(SYMS, combo)])
        rs = np.concatenate([rarr[s] for s in SYMS])
        up, dn = rs[zs >= 1], rs[zs <= -1]
        if len(up) and len(dn):
            allz.append(up.mean() - dn.mean())
    allz = np.array(allz)
    common = []
    for k in shifts:
        zs = np.concatenate([np.roll(zarr[s], k) for s in SYMS])
        rs = np.concatenate([rarr[s] for s in SYMS])
        up, dn = rs[zs >= 1], rs[zs <= -1]
        if len(up) and len(dn):
            common.append(up.mean() - dn.mean())
    common = np.array(common)
    return dict(n_rows_per_sym=n, shifts=f"{shifts[0]}..{shifts[-1]} ({len(shifts)})", actual=actual,
                indep_n=len(allz), indep_mean=allz.mean(), indep_p05=np.percentile(allz, 5), indep_p95=np.percentile(allz, 95),
                indep_p=float((allz >= actual).mean()), common_n=len(common), common_mean=common.mean(),
                common_p=float((common >= actual).mean()))


def c_section():
    out = {}
    base = c_rows("oo_drop")
    out["rows_oo_drop"] = {f"h{h}": int((base.h == h).sum() / 4) for h in (1, 5)}
    for v in ("oo_drop", "oo_trunc", "oc"):
        df = c_rows(v)
        res = {}
        for h in (1, 5):
            sub = df[df.h == h]
            diff, nu, nd, mu, md = side_diff(sub)
            persym = {}
            for s in SYMS:
                ss = sub[sub.sym == s]
                persym[s] = dict(zip(["diff", "n_up", "n_dn", "up", "dn"], [None if pd.isna(x) else round(float(x), 5) for x in side_diff(ss)]))
            byz = {int(z): dict(n=int((sub.zone == z).sum()), mean=round(float(sub[sub.zone == z].ret.mean()), 5) if (sub.zone == z).any() else None) for z in (2, 1, 0, -1, -2)}
            up_syms = sub[sub.zone >= 1].sym.value_counts().to_dict()
            pl = c_placebo(df, h)
            # SOXS 제외
            sub_x = sub[sub.sym != "SOXS"]
            res[f"h{h}"] = dict(n_up=nu, n_dn=nd, up=mu, dn=md, diff=diff, per_sym=persym, by_zone=byz,
                                up_side_by_sym=up_syms, diff_ex_SOXS=side_diff(sub_x)[0], placebo=pl)
            # 하루 쏠림: 각 t1 하루씩 빼고 차이
            loo = {}
            for day in sorted(sub.t1.unique()):
                dd = side_diff(sub[sub.t1 != day])[0]
                loo[day] = dd
            vals = pd.Series(loo)
            res[f"h{h}"]["leave_one_day_out"] = dict(min=(vals.idxmin(), vals.min()), max=(vals.idxmax(), vals.max()),
                                                     d1105=loo.get("2026-11-05"), d1117=loo.get("2026-11-17"), d1119=loo.get("2026-11-19"))
        out[v] = res
    # 2026 1~10월 방향(BRIEF 판정 조건 3)
    pre = c_rows("oo_drop", pd.Timestamp("2026-01-02"), pd.Timestamp("2026-10-30"))
    out["y2026_jan_oct"] = {f"h{h}": dict(zip(["diff", "n_up", "n_dn", "up", "dn"], side_diff(pre[pre.h == h]))) for h in (1, 5)}
    # 보조: '+1 이상일 때만 보유' 시점 값 (시가→다음 시가 1일)
    sub = base[base.h == 1].copy()
    sub["lr"] = np.log1p(sub.ret)
    tv = {}
    for s in SYMS:
        ss = sub[sub.sym == s]
        pos = (ss.zone >= 1).astype(float)
        rule = float((pos * ss.lr).sum()); hold = float(ss.lr.sum()); f = float(pos.mean())
        tv[s] = dict(rule=rule, hold=hold, exposure=f, tv=rule - f * hold)
    tv["sum_tv"] = sum(v["tv"] for v in tv.values() if isinstance(v, dict))
    out["hold_if_up_tv"] = tv
    zone_tab = []
    for s in SYMS:
        d = data.daily(s); zz = zones(d)
        w = zz.loc["2026-10-29":"2026-12-08"]
        for t, r in w.iterrows():
            zone_tab.append(dict(sym=s, date=t.date().isoformat(), zone=r.zone, z=r.z, rsi=r.rsi))
    return out, pd.DataFrame(zone_tab)


# ───────────────────────── E ─────────────────────────
def e_state(d: pd.DataFrame) -> pd.DataFrame:
    c = d["Close"]
    ea, eb = ema_pine(c, 10), ema_pine(c, 20)
    w = np.minimum(ea, eb); r = np.maximum(ea, eb)
    st = []
    inpos = True
    for i in range(len(d)):
        if inpos:
            if not np.isnan(w.iloc[i]) and c.iloc[i] < w.iloc[i]:
                inpos = False
        elif not np.isnan(r.iloc[i]) and c.iloc[i] > r.iloc[i]:
            inpos = True
        st.append(inpos)
    return pd.DataFrame({"ema10": ea, "ema20": eb, "w": w, "r": r, "state": np.array(st, dtype=int)}, index=d.index)


def e_returns(d: pd.DataFrame, s: np.ndarray, gap_first: bool = True, end_px: float | None = None):
    idx = d.index
    O, C = d["Open"].values, d["Close"].values
    wi = [i for i in range(len(idx)) if E0 <= idx[i] <= E1]
    rule, hold, pin = [], [], []
    for n, i in enumerate(wi):
        ci = C[i] if (end_px is None or i != wi[-1]) else end_px
        r_on = np.log(O[i] / C[i - 1]) if (gap_first or n > 0) else 0.0
        r_in = np.log(ci / O[i])
        rule.append(s[i - 2] * r_on + s[i - 1] * r_in)
        hold.append(r_on + r_in)
        pin.append(s[i - 1])
    return np.array(rule), np.array(hold), np.array(pin), wi


def mdd(lr: np.ndarray) -> float:
    eq = np.exp(np.cumsum(np.r_[0, lr]))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def e_section():
    out = {}; tabs = []
    paths = {}
    for s in SYMS:
        d = data.daily(s)
        es = e_state(d)
        st = es["state"].values
        for gapv in (True, False):
            rule, hold, pin, wi = e_returns(d, st, gap_first=gapv)
            key = "gap_incl" if gapv else "gap_excl"
            f = float(pin.mean())
            out.setdefault(key, {})[s] = dict(rule=float(rule.sum()), hold=float(hold.sum()), exposure=f,
                                              tv=float(rule.sum() - f * hold.sum()), mdd_rule=mdd(rule), mdd_hold=mdd(hold))
        rule, hold, pin, wi = e_returns(d, st, True)
        # 19:59 ET 종가로 끝내는 변형
        px = close_1959(s, E1)
        r2, h2, _, _ = e_returns(d, st, True, end_px=px)
        out.setdefault("end_1959", {})[s] = dict(rule=float(r2.sum()), hold=float(h2.sum()), close_1959=px)
        r3, h3, p3, _ = e_returns(d, st, False, end_px=px)
        out.setdefault("gap_excl_end_1959", {})[s] = dict(rule=float(r3.sum()), hold=float(h3.sum()), exposure=float(p3.mean()),
                                                         tv=float(r3.sum() - p3.mean() * h3.sum()), mdd_rule=mdd(r3), mdd_hold=mdd(h3))
        trans = [(d.index[i].date().isoformat(), "대피" if st[i] == 0 else "재매수") for i in range(wi[0] - 1, wi[-1] + 1) if st[i] != st[i - 1]]
        out.setdefault("transitions_decided_10_30_to_12_08", {})[s] = trans
        out.setdefault("start_state", {})[s] = dict(state_10_29=int(st[wi[0] - 2]), state_10_30=int(st[wi[0] - 1]))
        paths[s] = dict(st=st, wi=wi, d=d)
        for i in range(wi[0] - 3, wi[-1] + 1):
            tabs.append(dict(sym=s, date=d.index[i].date().isoformat(), close=d["Close"].iloc[i], ema10=es.ema10.iloc[i],
                             ema20=es.ema20.iloc[i], state_after_close=int(st[i])))
    for key in ("gap_incl", "gap_excl", "gap_excl_end_1959"):
        g = out[key]
        g["SUM"] = {k: sum(g[s][k] for s in SYMS) for k in ("rule", "hold", "tv")}
        g["SUM_ex_SOXS"] = {k: sum(g[s][k] for s in SYMS if s != "SOXS") for k in ("rule", "hold", "tv")}
        g["tv_sign"] = {s: int(np.sign(round(g[s]["tv"], 10))) for s in SYMS}

    # 위약: 창 안의 장중 포지션 벡터 P(d)=s(d-1)를 원형 이동. 밤사이 포지션 = 이동된 P(d-1)(첫날은 이동된 마지막 값).
    def rule_with(P, d, wi, gap=True):
        O, C = d["Open"].values, d["Close"].values
        tot = 0.0
        for n, i in enumerate(wi):
            pon = P[n - 1]  # 원형
            tot += pon * np.log(O[i] / C[i - 1]) + P[n] * np.log(C[i] / O[i])
        return tot

    base_P = {s: np.array([paths[s]["st"][i - 1] for i in paths[s]["wi"]]) for s in SYMS}
    n = len(base_P[SYMS[0]])
    # 실제값(원형 아님: 첫날 밤사이는 s(10/29)) 과 위약 정의 맞추기 위해 실제도 원형 정의로 한 번 더 계산
    actual_true = out["gap_incl"]["SUM"]["rule"]
    actual_circ = sum(rule_with(base_P[s], paths[s]["d"], paths[s]["wi"]) for s in SYMS)
    per_shift = {s: [rule_with(np.roll(base_P[s], k), paths[s]["d"], paths[s]["wi"]) for k in range(1, n)] for s in SYMS}
    common = np.array([sum(per_shift[s][k] for s in SYMS) for k in range(n - 1)])
    arrs = [np.array(per_shift[s]) for s in SYMS]
    tot = arrs[0][:, None, None, None] + arrs[1][None, :, None, None] + arrs[2][None, None, :, None] + arrs[3][None, None, None, :]
    tot = tot.ravel()
    # 같은 평균 비중 보유(시점 값) 차감은 위약에서도 같은 비중이라 순위 불변
    persym_p = {s: float((np.array(per_shift[s]) >= rule_with(base_P[s], paths[s]["d"], paths[s]["wi"])).mean()) for s in SYMS}
    out["placebo"] = dict(n_days=n, shifts=f"1..{n-1}", actual_rule_sum=actual_true, actual_rule_sum_circular_def=actual_circ,
                          common_n=len(common), common_mean=float(common.mean()), common_p_ge=float((common >= actual_true).mean()),
                          common_p_le=float((common <= actual_true).mean()),
                          indep_n=int(tot.size), indep_mean=float(tot.mean()), indep_p_ge=float((tot >= actual_true).mean()),
                          indep_p_le=float((tot <= actual_true).mean()), per_sym_p_ge=persym_p,
                          per_sym_placebo_mean={s: float(np.mean(per_shift[s])) for s in SYMS})
    # 시작 상태 반박: 10/30 상태를 반대로 뒤집고 이어지는 경로를 다시 돌림 (같은 규칙)
    flip = {}
    for s in SYMS:
        d = paths[s]["d"]; wi = paths[s]["wi"]
        es = e_state(d)
        c, w, r = d["Close"].values, es.w.values, es.r.values
        st = paths[s]["st"].copy()
        for start_val in (0, 1):
            st2 = st.copy()
            st2[wi[0] - 1] = start_val
            st2[wi[0] - 2] = start_val
            inpos = bool(start_val)
            for i in range(wi[0], len(st2)):
                if inpos:
                    if c[i] < w[i]:
                        inpos = False
                elif c[i] > r[i]:
                    inpos = True
                st2[i] = int(inpos)
            rule, hold, pin, _ = e_returns(d, st2, True)
            flip.setdefault(s, {})[f"start_{start_val}"] = dict(rule=float(rule.sum()), exposure=float(pin.mean()),
                                                                 tv=float(rule.sum() - pin.mean() * hold.sum()))
    out["start_state_test"] = flip
    return out, pd.DataFrame(tabs)


def refute():
    out = {}
    # 상태기계·단계 시작일 민감도(트레이딩뷰는 더 긴 이력에서 시작)
    sens = {}
    for s in SYMS:
        d = data.daily(s)
        base = e_state(d).state.loc["2026-10-28":"2026-12-08"]
        sens[s] = {st: int((e_state(d.loc[st:]).state.loc["2026-10-28":"2026-12-08"] != base).sum())
                   for st in ("2025-01-02", "2025-06-02", "2025-10-01", "2026-01-02", "2026-06-01")}
    out["E_state_start_date_mismatch_days"] = sens
    r = pd.DataFrame({s: np.log(data.daily(s).Close).diff().loc[E0:E1] for s in SYMS})
    out["daily_logret_corr_window"] = r.corr().round(3).to_dict()
    # 평가 관례(11/2 시가부터, 12/8 19:59 끝)로 E 하루별 시점 값
    tot = {}
    for s in SYMS:
        d = data.daily(s); st = e_state(d).state.values
        rule, hold, pin, wi = e_returns(d, st, False, end_px=close_1959(s, E1))
        tot[s] = (rule, hold, pin.mean(), [d.index[i].date().isoformat() for i in wi])
    days = tot[SYMS[0]][3]
    ser = pd.Series(sum(tot[s][0] - tot[s][2] * tot[s][1] for s in SYMS), index=days)
    out["E_tv_by_day"] = dict(sum=float(ser.sum()), worst4=ser.nsmallest(4).round(4).to_dict(), best3=ser.nlargest(3).round(4).to_dict(),
                             d1105=float(ser["2026-11-05"]), d1117=float(ser["2026-11-17"]), d1119=float(ser["2026-11-19"]),
                             leave_one_day_out_range=[float((ser.sum() - ser).min()), float((ser.sum() - ser).max())])
    return out


def compare_eval():
    """2단계: 평가 결과(trend5_zones.csv·exitband_state.csv)와 날짜 단위 대조."""
    R = data.OUT
    t = pd.read_csv(os.path.join(R, "trend5_zones.csv"), parse_dates=["date"])
    e = pd.read_csv(os.path.join(R, "exitband_state.csv"), parse_dates=["date"])
    out = {"C_zone": {}, "E_state": {}}
    df = c_rows("oo_drop"); df["t"] = pd.to_datetime(df.t)
    for s in SYMS:
        d = data.daily(s)
        ts = t[t.sym == s].set_index("date")
        mine = zones(d).zone.reindex(ts.index)
        same = (mine == ts.zone) | (mine.isna() & ts.zone.isna())
        w = same.loc["2026-10-30":"2026-12-08"]
        es = e[e.sym == s].set_index("date")
        st = e_state(d).state.reindex(es.index)
        their = (es.state_after_close == "보유").astype(int)
        ew = (st == their).loc["2026-10-30":"2026-12-08"]
        hold_ok = (es.hold.loc["2026-11-02":"2026-12-08"] == e_state(d).state.shift(1).reindex(es.index).loc["2026-11-02":"2026-12-08"])
        out["C_zone"][s] = f"2026 전체 {int(same.sum())}/{len(same)}, 10/30~12/8 {int(w.sum())}/{len(w)}"
        out["E_state"][s] = f"2026 전체 {int((st == their).sum())}/{len(es)}, 10/30~12/8 {int(ew.sum())}/{len(ew)}, 창 안 장중 포지션 {int(hold_ok.sum())}/{len(hold_ok)}"
    for h in (1, 5):
        m = t[t.in_main_window == True][["date", "sym", f"fwd{h}"]].dropna()
        a = df[df.h == h].merge(m, left_on=["t", "sym"], right_on=["date", "sym"], how="outer", indicator=True)
        out[f"C_fwd{h}"] = f"행 일치 {int((a._merge == 'both').sum())}, 한쪽만 {int((a._merge != 'both').sum())}, 최대 절대 차 {float(np.nanmax(np.abs(a.ret - a[f'fwd{h}']))):.1e}"
    return out


def main():
    EXTRA["compare_eval"] = compare_eval()
    EXTRA["tv_server"] = "못 함: mcp-tv-run-pine-indicator 첫 호출(AMEX:SOXL 1D)이 TOOL_QUOTA_EXCEEDED(일일 한도, 10분 대기)로 막힘. 보낸 코드 code/tv_state_check.pine. 대신 상태기계 시작일 민감도(2025-01~2026-06 시작 5개)로 긴 이력 차이를 점검."
    cres, ctab = c_section()
    eres, etab = e_section()
    rres = refute()
    res = os.environ.get('VERIFY_OUT', data.OUT)
    conv = lambda x: x.item() if isinstance(x, (np.floating, np.integer)) else str(x)
    with open(os.path.join(res, "verify_state.json"), "w", encoding="utf-8") as f:
        json.dump(dict(note="독립 재계산(BRIEF·Pine만 보고 작성) + 평가 결과와 날짜 단위 대조 + 반박. 트레이딩뷰 서버 대조는 MCP 일일 한도 초과로 못 함.",
                       C=cres, E=eres, refute=rres, extra=EXTRA,
                       zone_table=ctab.round(5).to_dict("records"), state_table=etab.round(5).to_dict("records")),
                  f, ensure_ascii=False, indent=1, default=conv)
    print(json.dumps(dict(C=cres, E=eres), ensure_ascii=False, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))


if __name__ == "__main__":
    main()
