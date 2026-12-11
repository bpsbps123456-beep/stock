"""SOXS 첫 90분 안 저점 뒤 X% 오르면 종가·애프터·다음 날까지 수익인가 (BRIEF.md, 사전 등록 0880deb7). 7월 이후만.

py data/derived/analysis/soxs_early_low_hold_20261211/code/hold.py main     # 본 계산 → results/
py data/derived/analysis/soxs_early_low_hold_20261211/code/hold.py rw 100   # 무작위 걸음 점검 → results/rw_null.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data/derived/analysis/soxs_drawdown_odds_20261211/code"))
import study as S  # noqa: E402  앞 연구의 정규장 391자리 적재·대조 묶음·부트스트랩·무작위 걸음

RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
SRC = [REPO / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet", CACHE / "m1_SOXS_delta.parquet"]
COMBINED = CACHE / "m1_SOXS_combined.parquet"
NB, ET, KST = S.NB, S.ET, S.KST
START, LAST, EXAMPLE = "2026-07-01", "2026-12-09", "2026-12-10"
X_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10)
X_PREV = {0.02: 0.01, 0.03: 0.02, 0.04: 0.03, 0.05: 0.04, 0.06: 0.05, 0.07: 0.06, 0.08: 0.07, 0.10: 0.08}
EXITS = ("C0", "A0", "O1", "C1")
EXIT_KO = {"C0": "그날 종가", "A0": "그날 애프터 끝", "O1": "다음 날 시가", "C1": "다음 날 종가"}
W_MAIN, W_ALT = 90, (60, 120)
CURVE = tuple(float(x) for x in np.round(np.arange(0.01, 0.12001, 0.005), 4))
PER = {"H2": (START, LAST), "A": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", LAST)}
B_SF = 20000
DIP = 0.03


def xs(x):
    return f"{x * 100:g}"


# ───────────────────────── 자료 ─────────────────────────

def check_manifest():
    from gbrc import manifest
    return manifest.sha12(manifest.verify(ROOT / "inputs_manifest.json", REPO))


def raw():
    d = pd.concat([pd.read_parquet(p) for p in SRC], ignore_index=True)
    d = d.sort_values("start").drop_duplicates(["start", "feed"], keep="first").reset_index(drop=True)
    CACHE.mkdir(exist_ok=True)
    d.to_parquet(COMBINED)
    return d


def load(end=LAST):
    """정규장 391자리(S.load) + 청산가 4종(EX)·같은 분 대조 표(RET·NS)."""
    d = raw()
    S.CACHE, S.END = COMBINED, pd.Timestamp(end)
    D = S.load()
    add_exits(D, d)
    null_tables(D)
    return D


def add_exits(D, d):
    import exchange_calendars as xc
    sip = d[d["feed"] == "sip"].sort_values("start")
    ns = sip["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, c = sip["open"].to_numpy(float), sip["close"].to_numpy(float)
    sch = xc.get_calendar("XNYS").schedule.loc["2025-01-01":EXAMPLE]
    opens = sch["open"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = sch["close"].dt.as_unit("ns").astype("int64").to_numpy()
    sdates = pd.to_datetime(np.array(sch.index.date))
    q_n = len(sch)
    op, cl, ah = (np.full(q_n, np.nan) for _ in range(3))
    for q in range(q_n):
        a, b = np.searchsorted(ns, [opens[q], closes[q]])
        if b <= a:
            continue
        op[q] = o[a]                                                   # 첫 정규장 봉 시가(보통 09:30 봉)
        cl[q] = o[b] if b < len(ns) and ns[b] == closes[q] else c[b - 1]   # 종가 경매
        e20 = (pd.Timestamp(sdates[q]).tz_localize(ET) + pd.Timedelta(hours=20)).tz_convert("UTC").value
        z = np.searchsorted(ns, e20)
        ah[q] = c[z - 1] if z > b else cl[q]                           # 종가~20:00 ET 마지막 봉 종가
    q = np.searchsorted(opens, D["open_ns"])
    assert (opens[q] == D["open_ns"]).all()
    nxt = q + 1
    has = nxt < q_n
    nq = np.where(has, nxt, 0)
    D["EX"] = dict(C0=D["close"].copy(), A0=ah[q],
                   O1=np.where(has, op[nq], np.nan), C1=np.where(has, cl[nq], np.nan))
    D["next_date"] = np.where(has, sdates[nq].strftime("%Y-%m-%d"), "")
    D["cl_check"] = float(np.nanmax(np.abs(cl[q] / D["close"] - 1)))


def null_tables(D, exits=EXITS):
    """같은 달(10일 미만이면 직전 달 더함) 날들의 '자리 m 시가에 사서 청산 e' 수익 합·개수."""
    D["RET"], D["NS"] = {}, {}
    for e in exits:
        with np.errstate(invalid="ignore", divide="ignore"):
            R = D["EX"][e][:, None] / D["O"][:, :NB] - 1
        D["RET"][e] = R
        D["NS"][e] = {g: (np.nansum(R[mem], 0), (~np.isnan(R[mem])).sum(0)) for g, mem in D["pools"].items()}


def null(D, e, day, j):
    s_all, R = D["NS"][e], D["RET"][e]
    out = np.full(len(day), np.nan)
    for t, (k, m) in enumerate(zip(day, j)):
        g = int(D["month"][k])
        s, c = s_all[g][0][m], s_all[g][1][m]
        own = R[k, m]
        if not np.isnan(own):
            s, c = s - own, c - 1
        if c > 0:
            out[t] = s / c
    return out


def eval_days(D):
    return np.flatnonzero((D["dates"] >= START) & (D["dates"] <= LAST))


# ───────────────────────── 사건 ─────────────────────────

def detect(D, X, W=W_MAIN, trig="close", delay=1, days=None):
    """첫 W분 안 저점(달리는 저점 봉 ≤ W−1)에서 X% 오른 첫 봉. 하루 한 건. 반환 dict(day, sig, j, p0, low, lowbar)."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    days = eval_days(D) if days is None else days
    ar = np.arange(NB)
    out = dict(day=[], sig=[], j=[], p0=[], low=[], lowbar=[])
    for k in days:
        lo = np.where(np.isnan(L[k, :NB]), np.inf, L[k, :NB])
        RL = np.minimum.accumulate(lo)
        new = np.r_[True, lo[1:] < RL[:-1]]
        LB = np.maximum.accumulate(np.where(new, ar, 0))
        with np.errstate(invalid="ignore"):
            if trig == "close":
                c = C[k, :NB]
                cond = (LB <= W - 1) & np.isfinite(RL) & ~np.isnan(c) & (c >= RL * (1 + X))
                if not cond.any():
                    continue
                i = int(cond.argmax())
                m = i + delay
                if m > NB - 1:
                    continue
                j = int(D["nxt"][k, m])
                if j < 0:
                    continue
                p0, rl, lb = O[k, j], RL[i], LB[i]
            else:   # 닿음: 직전 봉까지 저점 × (1+X) 매수 스탑, 그 봉 안 체결
                lv = RL[:-1] * (1 + X)
                h = H[k, 1:NB]
                cond = (LB[:-1] <= W - 1) & np.isfinite(lv) & ~np.isnan(h) & (h >= lv)
                if not cond.any():
                    continue
                i = 1 + int(cond.argmax())
                j = i
                p0, rl, lb = max(O[k, i], lv[i - 1]), RL[i - 1], LB[i - 1]
        out["day"].append(k); out["sig"].append(i); out["j"].append(j); out["p0"].append(p0)
        out["low"].append(rl); out["lowbar"].append(lb)
    dt = dict(day=int, sig=int, j=int, p0=float, low=float, lowbar=int)
    return {key: np.array(v, dtype=dt[key]) for key, v in out.items()}


def outcomes(D, ev, exits=EXITS):
    day, j, p0 = ev["day"], ev["j"], ev["p0"]
    df = pd.DataFrame(dict(date=D["dates"][day], day=day, sig=ev["sig"], j=j, p0=p0, low=ev["low"],
                           lowbar=ev["lowbar"], week=D["week"][day], next_date=D["next_date"][day]))
    for e in exits:
        R = D["EX"][e][day] / p0 - 1
        N = null(D, e, day, j)
        df[f"R_{e}"], df[f"N_{e}"], df[f"E_{e}"] = R, N, R - N
    return df


# ───────────────────────── 통계 ─────────────────────────

def signflip(eff, wk, seed, B=B_SF):
    eff = np.asarray(eff, float); ok = ~np.isnan(eff)
    eff, wk = eff[ok], np.asarray(wk)[ok]
    if len(eff) < 3:
        return np.nan
    _, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, eff)
    obs = abs(s.sum())
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(B, len(s)))
    return float(((np.abs(sg @ s) >= obs - 1e-15).sum() + 1) / (B + 1))


def pmask(dates, per):
    a, b = PER[per]
    return (dates >= a) & (dates <= b)


def kept(dates, nexts, e):
    """한 번에 한 자리만 든다고 볼 때 실제로 잡히는 거래(검증 지적 2026-12-11: 다음 날 종가 청산은 이튿날 신호와 겹친다).
    시각 순서: (날, 0) 다음 날 시가 < (날, 1) 장중 진입 < (날, 2) 종가 < (날, 3) 애프터 끝."""
    out = np.zeros(len(dates), bool)
    last = ("", 9)
    for i, (d, nx) in enumerate(zip(dates, nexts)):
        if (d, 1) > last:
            out[i] = True
            last = {"C0": (d, 2), "A0": (d, 3), "O1": (nx, 0), "C1": (nx, 2)}[e]
    return out


def dstr(dates):
    return np.array(pd.DatetimeIndex(dates).strftime("%Y-%m-%d"))


def cell_stats(df, e, tag):
    out = {}
    kk = kept(dstr(df["date"]), df["next_date"].to_numpy(), e)
    for per in PER:
        m = pmask(df["date"], per).to_numpy()
        R, N, E = (df[f"{k}_{e}"].to_numpy()[m] for k in "RNE")
        ok = ~np.isnan(E)
        R, N, E, wk = R[ok], N[ok], E[ok], df["week"].to_numpy()[m][ok]
        Rk = df[f"R_{e}"].to_numpy()[m & kk]
        b = S.boot(E, wk, S.seed_of("boot", tag, per))
        out[per] = dict(n=int(len(E)), R=float(R.mean()) if len(R) else None,
                        win=float((R > 0).mean()) if len(R) else None,
                        sum=float(R.sum()) if len(R) else None,
                        cum=float(np.prod(1 + Rk) - 1) if len(Rk) else None, n_kept=int(len(Rk)),
                        N=float(N.mean()) if len(N) else None, E=b["mean"] if len(E) else None,
                        lo=b["lo"], hi=b["hi"],
                        p_sf=signflip(E, wk, S.seed_of("sf", tag, per)) if per == "H2" else None)
    return out


def joint_diff(a, b, seed, B=5000):
    """평균 E(a) − 평균 E(b), 주 단위로 함께 복원 추출. a·b = (E, week)."""
    (ea, wa), (eb, wb) = a, b
    oka, okb = ~np.isnan(ea), ~np.isnan(eb)
    ea, wa, eb, wb = ea[oka], wa[oka], eb[okb], wb[okb]
    if len(ea) < 3 or len(eb) < 3:
        return dict(diff=None, lo=None, hi=None)
    U = np.union1d(wa, wb)
    ia, ib = np.searchsorted(U, wa), np.searchsorted(U, wb)
    sa, ca = np.bincount(ia, ea, len(U)), np.bincount(ia, None, len(U))
    sb, cb = np.bincount(ib, eb, len(U)), np.bincount(ib, None, len(U))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(U), (B, len(U)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    d = d[np.isfinite(d)]
    return dict(diff=float(ea.mean() - eb.mean()), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)))


# ───────────────────────── 매매 번역 ─────────────────────────

def score(r, floor=0.01, nmin=3):
    r = r[r != 0]
    if len(r) < nmin:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


def trading(D):
    """한 자리 회계(kept): 다음 날 종가 청산은 들고 있는 동안 새 신호를 건너뛴다. 학습 창은 청산일이 시험 달 전인 거래만."""
    days = eval_days(D)
    pos = {d: i for i, d in enumerate(days)}
    cols, exd, names, evs = [], [], [], {}
    for W in (60, 90, 120):
        for X in X_GRID:
            ev = detect(D, X, W)
            ds, nx = dstr(D["dates"][ev["day"]]), D["next_date"][ev["day"]]
            for e in EXITS:
                k = kept(ds, nx, e)
                evs[(W, X, e)] = {key: v[k] for key, v in ev.items()}
                rows = np.array([pos[x] for x in ev["day"][k]], int)
                col = np.zeros(len(days)); xd = np.full(len(days), "", dtype="<U10")
                col[rows] = np.nan_to_num(D["EX"][e][ev["day"][k]] / ev["p0"][k] - 1)
                xd[rows] = nx[k] if e in ("O1", "C1") else ds[k]
                cols.append(col); exd.append(xd); names.append((W, X, e))
    R, XD = np.column_stack(cols), np.column_stack(exd)
    ym = D["dates"][days].year * 100 + D["dates"][days].month
    nm = lambda t: f"W{t[0]}_X{xs(t[1])}|{t[2]}"  # noqa: E731

    def train(mask, test_start):
        return np.where(mask[:, None] & (XD < test_start), R, 0.0)

    def ev_stats(key, m_from, m_to, seed):
        ev = evs[key]; e = key[2]
        ymd = D["dates"][ev["day"]].year * 100 + D["dates"][ev["day"]].month
        m = (ymd >= m_from) & (ymd <= m_to)
        t = D["EX"][e][ev["day"][m]] / ev["p0"][m] - 1
        nl = null(D, e, ev["day"][m], ev["j"][m])
        return t, nl, D["week"][ev["day"][m]]

    a = ym <= 202609
    Ra = train(a, "2026-10-01")
    sc = np.array([score(Ra[:, c]) for c in range(R.shape[1])])
    b = int(np.argmax(sc))
    e = names[b][2]
    t, nl, wk = ev_stats(names[b], 202610, 202612, None)
    qd = days[D["dates"][days] >= "2026-10-01"]
    kq = kept(dstr(D["dates"][qd]), D["next_date"][qd], e)
    every = D["EX"][e][qd[kq]] / D["O"][qd[kq], 0] - 1
    every = every[~np.isnan(every)]
    fwd = dict(pick=nm(names[b]), A_trades=int((Ra[:, b] != 0).sum()), A_ret=float(np.prod(1 + Ra[:, b]) - 1),
               Q4_trades=int(len(t)), Q4_ret=float(np.prod(1 + t) - 1), Q4_trade=float(t.mean()) if len(t) else None,
               Q4_null=float(np.nanmean(nl)) if len(t) else None,
               Q4_null_cum=float(np.prod(1 + np.nan_to_num(nl)) - 1) if len(t) else None,
               Q4_diff_p=signflip(t - nl, wk, S.seed_of("fwd")) if len(t) >= 3 else None,
               Q4_every_open=float(np.prod(1 + every) - 1), Q4_every_days=int(len(every)),
               Q4_cost={str(c): float(np.prod(1 + t - 2 * c) - 1) for c in (0.001, 0.0025)})
    res = []
    for cur in (202609, 202610, 202611, 202612):
        tr = (ym >= cur - 2) & (ym < cur)
        Rt = train(tr, f"{cur // 100}-{cur % 100:02d}-01")
        s2 = np.array([score(Rt[:, c]) for c in range(R.shape[1])])
        bb = int(np.argmax(s2)); r = R[ym == cur, bb]
        t2, nl2, wk2 = ev_stats(names[bb], cur, cur, None)
        res.append(dict(month=cur, pick=nm(names[bb]), trades=int(len(t2)), ret=float(np.prod(1 + r) - 1),
                        trade_mean=float(t2.mean()) if len(t2) else None,
                        null_mean=float(np.nanmean(nl2)) if len(t2) else None,
                        null_cum=float(np.prod(1 + np.nan_to_num(nl2)) - 1),
                        cost={str(c): float(np.prod(1 + t2 - 2 * c) - 1) for c in (0.001, 0.0025)}))
    wf = dict(months=res, total=float(np.prod([1 + x["ret"] for x in res]) - 1),
              q4=float(np.prod([1 + x["ret"] for x in res if x["month"] >= 202610]) - 1),
              null_total=float(np.prod([1 + x["null_cum"] for x in res]) - 1),
              null_q4=float(np.prod([1 + x["null_cum"] for x in res if x["month"] >= 202610]) - 1))
    from gbrc import overfit
    live = np.flatnonzero((R != 0).sum(0) >= 5)
    sc_all = np.array([score(R[:, c], nmin=5) for c in range(R.shape[1])])
    ch = int(np.argmax(sc_all)); chl = int(np.flatnonzero(live == ch)[0])
    ov = dict(line=overfit.report_line(R[:, live], chl, generation=5), chosen=nm(names[ch]),
              chosen_total=float(np.prod(1 + R[:, ch]) - 1), chosen_trades=int((R[:, ch] != 0).sum()),
              live=int(len(live)), configs=len(names))
    return dict(fwd=fwd, wf=wf, overfit=ov)


# ───────────────────────── 12/10 예시 ─────────────────────────

def example():
    D = load(end=EXAMPLE)
    k = int(np.flatnonzero(D["dates"] == EXAMPLE)[0])
    O, H, L, C = D["O"][k], D["H"][k], D["L"][k], D["C"][k]
    t0 = pd.Timestamp(int(D["open_ns"][k]), tz="UTC")
    tm = lambda m: f"{(t0 + pd.Timedelta(minutes=int(m))).tz_convert(ET):%H:%M} ET / " \
                   f"{(t0 + pd.Timedelta(minutes=int(m))).tz_convert(KST):%H:%M} KST"  # noqa: E731
    lo = np.where(np.isnan(L[:NB]), np.inf, L[:NB])
    lb90 = int(np.argmin(lo[:90])); low90 = float(lo[lb90])
    lbd = int(np.argmin(lo)); lowd = float(lo[lbd])
    hi_after = float(np.nanmax(H[lb90:NB]))
    out = dict(date=EXAMPLE, open=float(O[0]), low90=low90, low90_time=tm(lb90), low90_vs_open=low90 / O[0] - 1,
               day_low=lowd, day_low_time=tm(lbd), max_rise_from_low90=hi_after / low90 - 1,
               close=float(D["close"][k]), close_vs_low90=float(D["close"][k]) / low90 - 1,
               ah=float(D["EX"]["A0"][k]), open_to_close=float(D["close"][k]) / O[0] - 1, rows=[])
    for X in (0.01,) + X_GRID:
        ev = detect(D, X, days=np.array([k]))
        if not len(ev["day"]):
            out["rows"].append(dict(X=X, signal=None))
            continue
        df = outcomes(D, ev, exits=("C0", "A0"))
        r = df.iloc[0]
        out["rows"].append(dict(X=X, signal=tm(r["sig"]), entry=tm(r["j"]), p0=float(r["p0"]),
                                low=float(r["low"]), low_time=tm(r["lowbar"]),
                                R_C0=float(r["R_C0"]), N_C0=float(r["N_C0"]),
                                R_A0=float(r["R_A0"]), N_A0=float(r["N_A0"])))
    return out


# ───────────────────────── 본 계산 ─────────────────────────

def main():
    h = check_manifest()
    D = load()
    RESULTS.mkdir(exist_ok=True)
    evs = {X: detect(D, X) for X in (0.01,) + X_GRID}
    dfs = {X: outcomes(D, ev) for X, ev in evs.items()}
    rows, pvals = [], []
    for X in X_GRID:
        df = dfs[X]
        for e in EXITS:
            tag = f"X{xs(X)}|{e}"
            st = cell_stats(df, e, tag)
            pr = dfs[X_PREV[X]]
            g3 = joint_diff((df[f"E_{e}"].to_numpy(), df["week"].to_numpy()),
                            (pr[f"E_{e}"].to_numpy(), pr["week"].to_numpy()), S.seed_of("g3", tag))
            early = float((df["j"].to_numpy() < D["m_mid"][df["day"].to_numpy()]).mean()) if len(df) else None
            rows.append(dict(X=X, exit=e, tag=tag, st=st, g3=g3, early_share=early,
                             sig_median=float(np.median(df["sig"])) if len(df) else None))
            pvals.append(st["H2"]["p_sf"])
    holm = S.holm(np.array(pvals, float))
    # 견고성: 2분 지연·닿음·W 60·120
    var = {"delay2": dict(delay=2), "touch": dict(trig="touch"), "W60": dict(W=60), "W120": dict(W=120)}
    rob = {}
    for vn, kw in var.items():
        for X in X_GRID:
            df = outcomes(D, detect(D, X, **kw))
            for e in EXITS:
                rob[(vn, X, e)] = dict(n=int(df[f"E_{e}"].notna().sum()), E=float(df[f"E_{e}"].mean()))
    out_cells = []
    for r, ph in zip(rows, holm):
        h2, a, q = r["st"]["H2"], r["st"]["A"], r["st"]["Q4"]
        g1 = (h2["E"] or -1) > 0 and (h2["lo"] or -1) > 0 and ph < 0.05
        g2 = (a["E"] or -1) > 0 and (q["E"] or -1) > 0
        g3 = r["g3"]["diff"] is not None and r["g3"]["diff"] > 0 and r["g3"]["lo"] > 0
        rb = {vn: rob[(vn, r["X"], r["exit"])] for vn in var}
        g4 = all(v["E"] > 0 for v in rb.values()) and (h2["E"] or -1) > 0
        out_cells.append(dict(cell=r["tag"], X=r["X"], exit=r["exit"], p_holm=float(ph), G1=bool(g1), G2=bool(g2),
                              G3=bool(g3), G4=bool(g4), hold_rule=bool(g1 and g2 and g4),
                              accel=bool(g1 and g2 and g4 and g3), stats=r["st"], step=r["g3"], robust=rb,
                              early_share=r["early_share"], sig_median=r["sig_median"]))
    # 설명용 곡선·급락 뒤 날
    curve = []
    for X in CURVE:
        df = dfs.get(X) if X in dfs else outcomes(D, detect(D, X))
        for e in EXITS:
            q4 = pmask(df["date"], "Q4").to_numpy()
            curve.append(dict(X=X, exit=e, n=int(df[f"E_{e}"].notna().sum()), E=float(df[f"E_{e}"].mean()),
                              R=float(df[f"R_{e}"].mean()), n_q4=int(q4.sum()),
                              E_q4=float(df[f"E_{e}"][q4].mean()) if q4.any() else None))
    dip = []
    for X in X_GRID:
        df = dfs[X]
        m = (df["low"].to_numpy() <= D["O"][df["day"].to_numpy(), 0] * (1 - DIP))
        for e in EXITS:
            E = df[f"E_{e}"].to_numpy()[m]
            dip.append(dict(X=X, exit=e, n=int((~np.isnan(E)).sum()), E=float(np.nanmean(E)) if m.any() else None,
                            p_sf=signflip(E, df["week"].to_numpy()[m], S.seed_of("dip", X, e))))
    tr = trading(D)
    ex = example()
    # 저장
    ev_all = pd.concat([dfs[X].assign(X=X) for X in X_GRID], ignore_index=True)
    t0 = pd.Series(pd.to_datetime(D["open_ns"][ev_all["day"]], utc=True))
    ev_all["sig_et"] = (t0 + pd.to_timedelta(ev_all["sig"], "min")).dt.tz_convert(ET).dt.strftime("%H:%M")
    ev_all["entry_et"] = (t0 + pd.to_timedelta(ev_all["j"], "min")).dt.tz_convert(ET).dt.strftime("%H:%M")
    ev_all["next_date"] = D["next_date"][ev_all["day"]]
    ev_all.drop(columns=["day"]).to_csv(RESULTS / "events.csv", index=False, float_format="%.6g")
    flat = []
    for c in out_cells:
        row = dict(cell=c["cell"], G1=c["G1"], G2=c["G2"], G3=c["G3"], G4=c["G4"], hold_rule=c["hold_rule"],
                   accel=c["accel"], p_holm=c["p_holm"], step=c["step"]["diff"], step_lo=c["step"]["lo"],
                   early_share=c["early_share"])
        for per, st in c["stats"].items():
            for kk, v in st.items():
                if v is not None:
                    row[f"{per}_{kk}"] = v
        flat.append(row)
    pd.DataFrame(flat).to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    judge = dict(hold_rules=[c["cell"] for c in out_cells if c["hold_rule"]],
                 accel=[c["cell"] for c in out_cells if c["accel"]],
                 G1=sum(c["G1"] for c in out_cells), G2=sum(c["G2"] for c in out_cells),
                 G3=sum(c["G3"] for c in out_cells), G4=sum(c["G4"] for c in out_cells), cells=len(out_cells))
    meta = dict(manifest=h, days=int(len(eval_days(D))), dropped=D["dropped"], close_check=D["cl_check"],
                last_next=str(D["next_date"][eval_days(D)][-1]))
    json.dump(dict(meta=meta, judge=judge, cells=out_cells, curve=curve, dip=dip, trading=tr, example=ex),
              open(RESULTS / "main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(dict(meta=meta, judge=judge), ensure_ascii=False))


def rw(reps=100):
    check_manifest()
    D = load()
    days = eval_days(D)
    acc = {X: [] for X in X_GRID}
    for r in range(reps):
        G = S.synth(D, S.seed_of("rw", r))
        G["EX"] = dict(C0=G["close"])
        null_tables(G, exits=("C0",))
        for X in X_GRID:
            df = outcomes(G, detect(G, X, days=days), exits=("C0",))
            acc[X].append(float(df["E_C0"].mean()) if len(df) else np.nan)
    m = json.load(open(RESULTS / "main.json", encoding="utf-8"))
    real = {c["X"]: c["stats"]["H2"]["E"] for c in m["cells"] if c["exit"] == "C0"}
    out = {xs(X): dict(rw_mean=float(np.nanmean(v)), rw_sd=float(np.nanstd(v)), real=real[X],
                       real_pct=float((np.array(v) < real[X]).mean())) for X, v in acc.items()}
    json.dump(dict(reps=reps, cells=out), open(RESULTS / "rw_null.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "main":
        main()
    elif cmd == "rw":
        rw(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
