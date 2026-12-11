"""원래 수익(기술적) 재판정 독립 검증 (BRIEF_raw.md). hold.py·raw.py·study.py를 import하지 않는다.

A부: results/events.csv(W 90 사건)만으로 칸 지표·달별·한 자리 누적·낙폭·R1(재표본)·R2·R3를 다시 잰다.
B부: 원 1분봉(입력 목록 두 파일)에서 사건을 새로 찾아 events.csv 대조, X 곡선, 견고성(R4), 문턱(R5),
     매일 시가 매수 참고, 96설정 앞→뒤·이동 전방을 다시 잰다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/raw_check.py → verify/raw_check.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[3]
RES = ROOT / "results"
SRC = [REPO / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet",
       ROOT / "cache/m1_SOXS_delta.parquet"]
ET = "America/New_York"
EXITS = ("C0", "A0", "O1", "C1")
XG = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10)
MONTHS = (202607, 202608, 202609, 202610, 202611, 202612)
FOCUS = [f"X{x}|{e}" for x in (3, 6, 10) for e in ("C0", "C1")] + ["X6|A0", "X5|O1"]


def tag(X, e):
    return f"X{X * 100:g}|{e}"


# ───────── 공용 ─────────

def one_position(dates, nexts, e):
    """한 자리: 같은 날 청산(C0·A0)은 겹치지 않음. O1은 다음 세션 시가에 비므로 그날 장중 신호 허용.
    C1은 다음 세션 종가까지 들고 있으므로 그날 신호를 건너뜀. dates·nexts는 'YYYY-MM-DD' 문자열."""
    keep = np.zeros(len(dates), bool)
    busy_until = ""          # 이 날짜(포함)까지 장중 신호 불가(C1), O1은 그 날짜 전까지만 불가
    busy_incl = False
    for i, (d, nx) in enumerate(zip(dates, nexts)):
        blocked = (d < busy_until) or (busy_incl and d == busy_until)
        if blocked:
            continue
        keep[i] = True
        if e == "C1":
            busy_until, busy_incl = nx, True
        elif e == "O1":
            busy_until, busy_incl = nx, False
        else:
            busy_until, busy_incl = d, False
    return keep


def curve_stats(r):
    r = np.asarray(r, float)
    if len(r) == 0:
        return 0.0, 0.0
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(eq[-1] - 1), float(min(0.0, (eq / peak - 1).min()))


def wk_boot(r, wk, seed, B=5000):
    u, inv = np.unique(wk, return_inverse=True)
    s, c = np.bincount(inv, r), np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def wk_signflip(r, wk, seed, B=20000):
    u, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, r)
    sg = np.random.default_rng(seed).choice([-1.0, 1.0], size=(B, len(s)))
    return float(((np.abs(sg @ s) >= abs(s.sum()) - 1e-15).sum() + 1) / (B + 1))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def joint_step(ra, wa, rb, wb, seed, B=5000):
    U = np.union1d(wa, wb)
    ia, ib = np.searchsorted(U, wa), np.searchsorted(U, wb)
    sa, ca = np.bincount(ia, ra, len(U)), np.bincount(ia, None, len(U))
    sb, cb = np.bincount(ib, rb, len(U)), np.bincount(ib, None, len(U))
    idx = np.random.default_rng(seed).integers(0, len(U), (B, len(U)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    d = d[np.isfinite(d)]
    return float(ra.mean() - rb.mean()), float(np.quantile(d, .025))


def cell_metrics(dates, nexts, wk, R, e, seed):
    ym = np.array([int(d[:4]) * 100 + int(d[5:7]) for d in dates])
    kk = one_position(dates, nexts, e)
    gain, loss = R[R > 0].sum(), -R[R < 0].sum()
    cum, mdd = curve_stats(R[kk])
    lo, hi = wk_boot(R, wk, seed)
    out = dict(n=int(len(R)), mean=float(R.mean()), median=float(np.median(R)), win=float((R > 0).mean()),
               pf=float(gain / loss) if loss > 0 else None, worst=float(R.min()), best=float(R.max()),
               n_kept=int(kk.sum()), mean_kept=float(R[kk].mean()), cum=cum, mdd=mdd, lo=lo, hi=hi,
               p_sf=wk_signflip(R, wk, seed + 1),
               A=float(R[ym <= 202609].mean()), Q4=float(R[ym >= 202610].mean()),
               Q4_n=int((ym >= 202610).sum()), Q4_cum=curve_stats(R[(ym >= 202610) & kk])[0])
    mon = {}
    for m in MONTHS:
        s = ym == m
        mon[str(m)] = dict(n=int(s.sum()), mean=float(R[s].mean()) if s.any() else None,
                           cum=curve_stats(R[s & kk])[0])
    out["months"] = mon
    out["pos_months"] = int(sum(1 for v in mon.values() if v["mean"] is not None and v["mean"] > 0))
    out["months_with_trades"] = int(sum(1 for v in mon.values() if v["n"] > 0))
    return out


# ───────── A부: events.csv ─────────

def part_a(raw):
    ev = pd.read_csv(RES / "events.csv", dtype={"date": str, "next_date": str})
    summ = pd.read_csv(RES / "raw_summary.csv")
    monthly = pd.read_csv(RES / "raw_monthly.csv")
    rc = {c["cell"]: c for c in raw["cells"]}
    mine, cmp_rows = {}, []
    for i, X in enumerate(XG):
        g = ev[np.isclose(ev["X"], X)].sort_values("date")
        for k, e in enumerate(EXITS):
            t = tag(X, e)
            m = cell_metrics(g["date"].to_numpy(), g["next_date"].to_numpy(), g["week"].to_numpy(),
                             g[f"R_{e}"].to_numpy(float), e, seed=1000 + 10 * i + k)
            mine[t] = m
            f = rc[t]
            sr = summ[summ["cell"] == t].iloc[0]
            diffs = {}
            for key in ("n", "mean", "median", "win", "pf", "worst", "best", "cum", "mdd", "n_kept", "A", "Q4",
                        "Q4_cum", "Q4_n", "pos_months"):
                diffs[key] = abs((m[key] or 0) - (f[key] or 0))
                diffs[key + "_csv"] = abs((m[key] or 0) - float(sr[key]))
            for mo, v in m["months"].items():
                fv = f["months"][mo]
                mr = monthly[(monthly["cell"] == t) & (monthly["month"] == int(mo))].iloc[0]
                diffs[f"m{mo}_n"] = abs(v["n"] - fv["n"]) + abs(v["n"] - int(mr["n"]))
                diffs[f"m{mo}_mean"] = abs((v["mean"] or 0) - (fv["mean"] or 0)) + \
                    (0 if pd.isna(mr["mean"]) and v["mean"] is None else abs((v["mean"] or 0) - float(mr["mean"])))
                diffs[f"m{mo}_cum"] = abs(v["cum"] - fv["cum"]) + abs(v["cum"] - float(mr["cum"]))
            worst_key = max(diffs, key=diffs.get)
            cmp_rows.append(dict(cell=t, max_abs_diff=float(diffs[worst_key]), at=worst_key,
                                 boot_lo_mine=m["lo"], boot_lo_file=f["lo"], p_sf_mine=m["p_sf"], p_sf_file=f["p_sf"]))
    ph = holm([mine[t]["p_sf"] for t in mine])
    for t, p in zip(mine, ph):
        mine[t]["p_holm"] = float(p)
        mine[t]["R1"] = bool(mine[t]["mean"] > 0 and mine[t]["lo"] > 0 and p < 0.05)
        mine[t]["R2"] = bool(mine[t]["A"] > 0 and mine[t]["Q4"] > 0)
        mine[t]["R3"] = bool(mine[t]["pos_months"] >= 5)
    counts = {g: int(sum(mine[t][g] for t in mine)) for g in ("R1", "R2", "R3")}
    counts_file = {g: raw["judge"][g] for g in ("R1", "R2", "R3", "R4", "R5")}
    # 달별 양(+) 칸 수
    month_pos = {mo: dict(pos=int(sum(1 for t in mine if (mine[t]["months"][mo]["mean"] or 0) > 0)),
                          with_trades=int(sum(1 for t in mine if mine[t]["months"][mo]["n"] > 0)))
                 for mo in map(str, MONTHS)}
    pos_hist = pd.Series([mine[t]["pos_months"] for t in mine]).value_counts().sort_index().to_dict()
    empty_months = {t: [mo for mo, v in mine[t]["months"].items() if v["n"] == 0] for t in mine}
    empty_months = {t: v for t, v in empty_months.items() if v}
    thin = {t: {mo: v["n"] for mo, v in mine[t]["months"].items() if 0 < v["n"] <= 3} for t in mine}
    thin = {t: v for t, v in thin.items() if v}
    focus = {t: {k: mine[t][k] for k in ("n", "mean", "win", "pf", "worst", "cum", "mdd", "n_kept", "mean_kept",
                                         "pos_months", "months_with_trades")} |
             {"months": {mo: dict(n=v["n"], mean=v["mean"]) for mo, v in mine[t]["months"].items()}}
             for t in FOCUS}
    c0 = [mine[tag(x, "C0")] for x in XG]
    c1 = [mine[tag(x, "C1")] for x in XG]
    ranges = dict(mdd_C0C1=[min(m["mdd"] for m in c0 + c1), max(m["mdd"] for m in c0 + c1)],
                  worst_C0=[min(m["worst"] for m in c0), max(m["worst"] for m in c0)],
                  worst_C1=[min(m["worst"] for m in c1), max(m["worst"] for m in c1)],
                  cum_C1=[min(m["cum"] for m in c1), max(m["cum"] for m in c1)],
                  cum_C0=[min(m["cum"] for m in c0), max(m["cum"] for m in c0)])
    neg_mean = [t for t in mine if mine[t]["mean"] <= 0]
    return dict(compare=cmp_rows, max_diff=max(r["max_abs_diff"] for r in cmp_rows), counts_mine=counts,
                counts_file=counts_file, holm_focus={t: mine[t]["p_holm"] for t in ("X6|C1", "X10|C1")},
                p_sf_focus={t: mine[t]["p_sf"] for t in ("X6|C1", "X10|C1")},
                lo_pos=[t for t in mine if mine[t]["lo"] > 0], neg_mean=neg_mean, month_pos=month_pos,
                pos_hist=pos_hist, empty_months=empty_months, thin_months=thin, ranges=ranges, focus=focus,
                C1_kept_vs_all={tag(x, "C1"): dict(n=mine[tag(x, "C1")]["n"], n_kept=mine[tag(x, "C1")]["n_kept"],
                                                   mean_all=mine[tag(x, "C1")]["mean"],
                                                   mean_kept=mine[tag(x, "C1")]["mean_kept"],
                                                   cum=mine[tag(x, "C1")]["cum"]) for x in XG})


# ───────── B부: 1분봉에서 새로 ─────────

def load_minutes():
    import exchange_calendars as xc
    d = pd.concat([pd.read_parquet(p) for p in SRC], ignore_index=True)
    d = d[d["feed"] == "sip"].drop_duplicates("start", keep="first").sort_values("start").reset_index(drop=True)
    ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sch = xc.get_calendar("XNYS").schedule.loc["2026-06-01":"2026-12-10"]
    sd = [str(x.date()) for x in sch.index]
    op_ns = sch["open"].dt.as_unit("ns").astype("int64").to_numpy()
    cl_ns = sch["close"].dt.as_unit("ns").astype("int64").to_numpy()
    sess = []
    for q in range(len(sd)):
        a, b = np.searchsorted(ns, [op_ns[q], cl_ns[q]])
        full = (cl_ns[q] - op_ns[q]) == 390 * 60_000_000_000
        auc = o[b] if b < len(ns) and ns[b] == cl_ns[q] else (c[b - 1] if b > a else np.nan)
        first_open = o[a] if b > a else np.nan
        e20 = pd.Timestamp(sd[q]).tz_localize(ET) + pd.Timedelta(hours=20)
        z = np.searchsorted(ns, e20.tz_convert("UTC").value)
        ah = c[z - 1] if z > b else auc
        O, H, L, C = (np.full(390, np.nan) for _ in range(4))
        if full and b > a:
            mi = ((ns[a:b] - op_ns[q]) // 60_000_000_000).astype(int)
            O[mi], H[mi], L[mi], C[mi] = o[a:b], h[a:b], l[a:b], c[a:b]
        sess.append(dict(date=sd[q], full=full, nb=int(b - a), O=O, H=H, L=L, C=C, close=auc, open=first_open,
                         ah=ah))
    for q in range(len(sess)):
        nx = sess[q + 1] if q + 1 < len(sess) else None
        sess[q]["next"] = nx["date"] if nx else ""
        sess[q]["EX"] = dict(C0=sess[q]["close"], A0=sess[q]["ah"], O1=nx["open"] if nx else np.nan,
                             C1=nx["close"] if nx else np.nan)
    days = [s for s in sess if "2026-07-01" <= s["date"] <= "2026-12-09" and s["full"] and s["nb"] >= 300
            and not np.isnan(s["O"][0]) and not np.isnan(s["close"])]
    return days


def detect_day(s, X, W=90, trig="close", delay=1):
    L = np.where(np.isnan(s["L"]), np.inf, s["L"])
    run_low = np.inf
    low_bar = -1
    prev_low, prev_bar = np.inf, -1
    for i in range(390):
        # 달리는 저점(봉 i 포함) — 처음 그 값이 된 봉
        if L[i] < run_low:
            run_low, low_bar = L[i], i
        if trig == "close":
            c = s["C"][i]
            if low_bar >= 0 and low_bar <= W - 1 and np.isfinite(run_low) and not np.isnan(c) and c >= run_low * (1 + X):
                m = i + delay
                if m > 389:
                    return None
                ex = np.flatnonzero(~np.isnan(s["O"][m:390]))
                if not len(ex):
                    return None
                j = m + int(ex[0])
                return dict(sig=i, j=j, p0=float(s["O"][j]))
        else:  # 닿음: 직전 봉까지 저점 선, 봉 i 고가가 닿으면 max(시가, 선)
            if i >= 1 and 0 <= prev_bar <= W - 1 and np.isfinite(prev_low) and not np.isnan(s["H"][i]):
                lv = prev_low * (1 + X)
                if s["H"][i] >= lv:
                    return dict(sig=i, j=i, p0=float(max(s["O"][i], lv)))
            prev_low, prev_bar = run_low, low_bar
    return None


def events(days, X, **kw):
    rows = []
    for s in days:
        r = detect_day(s, X, **kw)
        if r is None:
            continue
        iso = pd.Timestamp(s["date"]).isocalendar()
        rows.append(dict(date=s["date"], next=s["next"], week=iso[0] * 100 + iso[1], sig=r["sig"], j=r["j"],
                         p0=r["p0"], **{f"R_{e}": s["EX"][e] / r["p0"] - 1 for e in EXITS}))
    return pd.DataFrame(rows)


def score(r):
    r = r[r != 0]
    if len(r) < 3:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), 0.01) * np.sqrt(len(r))


def part_b(raw):
    days = load_minutes()
    out = dict(eval_days=len(days))
    ev_file = pd.read_csv(RES / "events.csv", dtype={"date": str, "next_date": str})
    # 1) events.csv 재현
    rep = {}
    E = {}
    for X in (0.01,) + XG:
        E[X] = events(days, X)
    for X in XG:
        f = ev_file[np.isclose(ev_file["X"], X)].sort_values("date").reset_index(drop=True)
        m = E[X]
        same_dates = list(f["date"]) == list(m["date"])
        dmax = float(np.max(np.abs(f[[f"R_{e}" for e in EXITS]].to_numpy() - m[[f"R_{e}" for e in EXITS]].to_numpy()))) \
            if same_dates else None
        rep[f"{X * 100:g}"] = dict(n_mine=len(m), n_file=len(f), same_dates=same_dates, max_R_diff=dmax,
                                   same_sig_j=bool(same_dates and (f["sig"].to_numpy() == m["sig"].to_numpy()).all()
                                                   and (f["j"].to_numpy() == m["j"].to_numpy()).all()))
    out["events_replication"] = rep
    # 2) 곡선(C0, C1)
    curve = []
    fc = {(round(c["X"], 4), c["exit"]): c for c in raw["curve"]}
    for X in np.round(np.arange(0.01, 0.12001, 0.005), 4):
        df = E[X] if X in E else events(days, float(X))
        for e in ("C0", "C1"):
            r = df[f"R_{e}"].to_numpy()
            fv = fc[(float(X), e)]
            curve.append(dict(X=float(X), exit=e, n=len(r), mean=float(r.mean()), win=float((r > 0).mean()),
                              d_mean=abs(float(r.mean()) - fv["mean"]), d_win=abs(float((r > 0).mean()) - fv["win"]),
                              d_n=len(r) - fv["n"]))
    out["curve"] = curve
    out["curve_max_diff"] = max(max(c["d_mean"], c["d_win"], abs(c["d_n"])) for c in curve)
    # 3) 견고성(R4)
    rc = {c["cell"]: c for c in raw["cells"]}
    var = {"delay2": dict(delay=2), "touch": dict(trig="touch"), "W60": dict(W=60), "W120": dict(W=120)}
    rob, rob_diff = {}, 0.0
    for vn, kw in var.items():
        for X in XG:
            df = events(days, X, **kw)
            for e in EXITS:
                v = float(df[f"R_{e}"].mean())
                rob[(vn, tag(X, e))] = v
                rob_diff = max(rob_diff, abs(v - rc[tag(X, e)]["robust"][vn]))
    r4 = {t: all(rob[(vn, t)] > 0 for vn in var) for t in rc}
    r4_with_main = {t: r4[t] and E[float(rc[t]["X"])][f"R_{rc[t]['exit']}"].mean() > 0 for t in rc}
    out["R4"] = dict(count=int(sum(r4.values())), count_incl_main=int(sum(r4_with_main.values())),
                     fail=[t for t in r4 if not r4[t]], max_diff_vs_file=rob_diff)
    # 4) 문턱(R5)
    prev = {0.02: 0.01, 0.03: 0.02, 0.04: 0.03, 0.05: 0.04, 0.06: 0.05, 0.07: 0.06, 0.08: 0.07, 0.10: 0.08}
    r5 = {}
    for i, X in enumerate(XG):
        a, b = E[X], E[prev[X]]
        for k, e in enumerate(EXITS):
            d, lo = joint_step(a[f"R_{e}"].to_numpy(), a["week"].to_numpy(), b[f"R_{e}"].to_numpy(),
                               b["week"].to_numpy(), seed=7000 + 10 * i + k)
            r5[tag(X, e)] = dict(diff=d, lo=lo, pass_=bool(d > 0 and lo > 0),
                                 d_diff_file=abs(d - rc[tag(X, e)]["step"]["diff"]))
    out["R5"] = dict(count=int(sum(v["pass_"] for v in r5.values())),
                     max_lo=max(v["lo"] for v in r5.values()),
                     max_diff_vs_file=max(v["d_diff_file"] for v in r5.values()))
    # 5) 매일 시가 매수 → 같은 청산
    dd = np.array([s["date"] for s in days])
    nn = np.array([s["next"] for s in days])
    every = {}
    for e in EXITS:
        r = np.array([s["EX"][e] / s["O"][0] - 1 for s in days])
        kk = one_position(dd, nn, e)
        cum, mdd = curve_stats(r[kk])
        q = dd >= "2026-10-01"
        every[e] = dict(n=int(len(r)), mean=float(np.nanmean(r)), n_kept=int(kk.sum()), cum=cum, mdd=mdd,
                        Q4_cum=curve_stats(r[kk & q])[0], d_cum=abs(cum - raw["every_day"][e]["cum"]),
                        d_mdd=abs(mdd - raw["every_day"][e]["mdd"]), d_mean=abs(float(np.nanmean(r)) - raw["every_day"][e]["mean"]))
    out["every_day"] = every
    # 6) 96설정 앞→뒤·이동 전방
    pos = {d: i for i, d in enumerate(dd)}
    ym = np.array([int(d[:4]) * 100 + int(d[5:7]) for d in dd])
    names, cols, xds, kept_ev = [], [], [], {}
    for W in (60, 90, 120):
        for X in XG:
            df = E[X] if W == 90 else events(days, X, W=W)
            for e in EXITS:
                kk = one_position(df["date"].to_numpy(), df["next"].to_numpy(), e)
                sub = df[kk]
                kept_ev[(W, X, e)] = sub
                col = np.zeros(len(dd)); xd = np.full(len(dd), "", dtype="<U10")
                for _, row in sub.iterrows():
                    col[pos[row["date"]]] = row[f"R_{e}"]
                    xd[pos[row["date"]]] = row["next"] if e in ("O1", "C1") else row["date"]
                names.append((W, X, e)); cols.append(col); xds.append(xd)
    R, XD = np.column_stack(cols), np.column_stack(xds)
    nm = lambda t: f"W{t[0]}_X{t[1] * 100:g}|{t[2]}"  # noqa: E731

    def train(mask, start):
        return np.where(mask[:, None] & (XD < start), R, 0.0)

    Ra = train(ym <= 202609, "2026-10-01")
    sc = np.array([score(Ra[:, c]) for c in range(R.shape[1])])
    b = int(np.argmax(sc))
    sub = kept_ev[names[b]]
    sym = np.array([int(d[:4]) * 100 + int(d[5:7]) for d in sub["date"]])
    t = sub[f"R_{names[b][2]}"].to_numpy()[sym >= 202610]
    fwd = dict(pick=nm(names[b]), A_trades=int((Ra[:, b] != 0).sum()), A_ret=float(np.prod(1 + Ra[:, b]) - 1),
               Q4_trades=int(len(t)), Q4_ret=float(np.prod(1 + t) - 1),
               Q4_cost={c: float(np.prod(1 + t - 2 * c) - 1) for c in (0.001, 0.0025)},
               runner_up=[(nm(names[i]), float(sc[i])) for i in np.argsort(-sc)[:5]])
    roll, held = [], []
    for cur in (202609, 202610, 202611, 202612):
        Rt = train((ym >= cur - 2) & (ym < cur), f"{cur // 100}-{cur % 100:02d}-01")
        s2 = np.array([score(Rt[:, c]) for c in range(R.shape[1])])
        bb = int(np.argmax(s2))
        r = R[ym == cur, bb]
        nz = np.flatnonzero((ym == cur) & (R[:, bb] != 0))
        roll.append(dict(month=cur, pick=nm(names[bb]), trades=int(len(nz)), ret=float(np.prod(1 + r) - 1),
                         trade_mean=float(R[nz, bb].mean()) if len(nz) else None,
                         trade_sd=float(R[nz, bb].std(ddof=1)) if len(nz) > 1 else None))
        held.append((cur, names[bb], [(dd[i], XD[i, bb]) for i in nz]))
    # 달 경계에서 앞 달 마지막 거래가 아직 열려 있는데 다음 달 첫 거래가 들어가는지
    overlaps = []
    for (c1, n1, tr1), (c2, n2, tr2) in zip(held[:-1], held[1:]):
        if tr1 and tr2:
            last_exit, e1 = tr1[-1][1], n1[2]
            first_entry = tr2[0][0]
            if (e1 == "C1" and first_entry <= last_exit) or (e1 == "O1" and first_entry < last_exit):
                overlaps.append(dict(prev_month=c1, prev_last=tr1[-1], next_month=c2, next_first=tr2[0]))
    wf = dict(months=roll, total=float(np.prod([1 + x["ret"] for x in roll]) - 1),
              q4=float(np.prod([1 + x["ret"] for x in roll if x["month"] >= 202610]) - 1),
              boundary_overlaps=overlaps)
    ftr = raw["trading"]
    out["trading"] = dict(fwd=fwd, wf=wf,
                          d_fwd=dict(pick_same=fwd["pick"] == ftr["fwd"]["pick"],
                                     A_ret=abs(fwd["A_ret"] - ftr["fwd"]["A_ret"]),
                                     Q4_ret=abs(fwd["Q4_ret"] - ftr["fwd"]["Q4_ret"]),
                                     Q4_trades=fwd["Q4_trades"] - ftr["fwd"]["Q4_trades"]),
                          d_wf=dict(total=abs(wf["total"] - ftr["wf"]["total"]), q4=abs(wf["q4"] - ftr["wf"]["q4"]),
                                    picks_same=[a["pick"] == b2["pick"] for a, b2 in zip(roll, ftr["wf"]["months"])]))
    return out


def part_c(raw, b):
    """읽는 사람 맥락: 칸 평균 R 대 '매일 시가 매수 → 같은 청산', 한 자리 누적의 상위 거래 의존."""
    ev = pd.read_csv(RES / "events.csv", dtype={"date": str, "next_date": str})
    every = b["every_day"]
    beat = {}
    for c in raw["cells"]:
        beat[c["cell"]] = dict(mean=c["mean"], every_mean=every[c["exit"]]["mean"],
                               above=bool(c["mean"] > every[c["exit"]]["mean"]),
                               cum=c["cum"], every_cum=every[c["exit"]]["cum"],
                               Q4_cum=c["Q4_cum"], every_Q4_cum=every[c["exit"]]["Q4_cum"])
    conc = {}
    for t in ("X6|C0", "X6|C1", "X10|C1", "X5|C0"):
        X, e = float(t[1:t.index("|")]) / 100, t[-2:]
        g = ev[np.isclose(ev["X"], X)].sort_values("date")
        kk = one_position(g["date"].to_numpy(), g["next_date"].to_numpy(), e)
        r = np.sort(g[f"R_{e}"].to_numpy()[kk])[::-1]
        conc[t] = dict(n_kept=int(len(r)), cum=float(np.prod(1 + r) - 1), drop_top1=float(np.prod(1 + r[1:]) - 1),
                       drop_top3=float(np.prod(1 + r[3:]) - 1), top3=[float(x) for x in r[:3]],
                       top_dates=list(g.loc[kk].sort_values(f"R_{e}", ascending=False)["date"].head(3)))
    return dict(cells_vs_every=beat, n_above_every=int(sum(v["above"] for v in beat.values())),
                above_every=[t for t, v in beat.items() if v["above"]],
                cum_negative=[c["cell"] for c in raw["cells"] if c["cum"] <= 0],
                C0_cum_all_below_every=bool(all(v["cum"] < v["every_cum"] for t, v in beat.items() if t.endswith("C0"))),
                concentration=conc)


def main():
    raw = json.load(open(RES / "raw.json", encoding="utf-8"))
    a = part_a(raw)
    b = part_b(raw)
    c = part_c(raw, b)
    print(json.dumps(dict(n_above_every=c["n_above_every"], above=c["above_every"],
                          c0_below=c["C0_cum_all_below_every"], conc=c["concentration"]), indent=1))
    json.dump(dict(part_a=a, part_b=b, part_c=c), open(HERE / "raw_check.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(dict(a_max_diff=a["max_diff"], counts_mine=a["counts_mine"], counts_file=a["counts_file"],
                          holm=a["holm_focus"], p=a["p_sf_focus"], lo_pos=a["lo_pos"], neg=a["neg_mean"],
                          eval_days=b["eval_days"], rep=b["events_replication"], curve_max=b["curve_max_diff"],
                          R4=b["R4"], R5=b["R5"], fwd=b["trading"]["fwd"], d_fwd=b["trading"]["d_fwd"],
                          wf=b["trading"]["wf"], d_wf=b["trading"]["d_wf"]), ensure_ascii=False, indent=1,
                     default=str))


if __name__ == "__main__":
    main()
