"""SOXS 급락 뒤 저점 반등이 일정 이상이면 가속이 붙는가 (BRIEF.md, 사전 등록 ba442f50). 7월 이후만.

py data/derived/analysis/soxs_rebound_accel_20261211/code/accel.py main    # 본 계산 → results/
py data/derived/analysis/soxs_rebound_accel_20261211/code/accel.py rw 200  # 무작위 걸음(G4) + 판정 judgement.json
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
import study as S  # noqa: E402  앞 연구의 자료 적재·결과 표·대조·부트스트랩

RESULTS = ROOT / "results"
NB = S.NB
S.PERIODS["A"] = ("2026-07-01", "2026-09-30")        # 선택 구간
PERS = {"H2": "7월 이후", "A": "7~9월", "Q4": "10~12월"}  # H2 = 2026-07-01~, Q4 = 10-01~
START = "2026-07-01"
D_GRID = (0.05, 0.07, 0.10)
R_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
F_GRID = (0.25, 0.38, 0.50, 0.62)
D_DESC = 0.12
H_FWD = (15, 30, 60)
EXITS = ("close", "f60", "B33", "B53", "B55")
KEYS = ("RC", "RACE3", "F15", "F30", "F60", "UP3", "UP5", "DN3", "FULL")


def check_manifest():
    from gbrc import manifest
    return manifest.sha12(manifest.verify(ROOT / "inputs_manifest.json", REPO))


def price_at(D, k, m):
    """자리 m 봉 시가(정규장 밖이면 종가 경매가)."""
    m = np.minimum(m, NB)
    return np.where(m >= NB, D["close"][k], D["O"][k, m])


def add_fwd(D):
    """같은 달 같은 분 대조용 앞으로 h분 수익 표와 묶음 합."""
    n = D["n"]
    for h in H_FWD:
        m = np.arange(NB)
        tgt = np.minimum(m + h, NB)
        v = D["O"][:, tgt] / D["O"][:, :NB] - 1
        v[:, (m + h) >= NB] = (D["close"][:, None] / D["O"][:, :NB] - 1)[:, (m + h) >= NB]
        D["T"][f"F{h}"] = v
        D["S"][f"F{h}"] = {g: (np.nansum(v[mem], 0), (~np.isnan(v[mem])).sum(0)) for g, mem in D["pools"].items()}
    assert n == len(D["O"])


def detect(D, d, r=None, f=None, trig="close", delay=1):
    """급락(저가 ≤ 고점×(1−d)) 뒤 저점에서 반등한 첫 봉. 7월 이후 날만. 반환 dict(day, sig, j, p0, refv)."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    out = dict(day=[], sig=[], j=[], p0=[], refv=[])
    days = np.flatnonzero(D["dates"] >= START)
    for k in days:
        hm = D["HM"][k]
        lo = np.where(np.isnan(L[k, :NB]), np.inf, L[k, :NB])
        with np.errstate(invalid="ignore"):
            crash = lo <= hm * (1 - d)
        if not crash.any():
            continue
        k0 = int(crash.argmax())
        lm = np.minimum.accumulate(lo[k0:])                  # k0부터 i까지 저점
        c = C[k, k0:NB]
        if trig == "close":
            with np.errstate(invalid="ignore"):
                cond = (c >= lm * (1 + r)) if r is not None else ((c - lm) >= f * (hm[k0] - lm))
            cond &= ~np.isnan(c)
            if not cond.any():
                continue
            i = k0 + int(cond.argmax())
            m = i + delay
            if m >= NB:
                continue
            j = D["nxt"][k, m]
            if j < 0:
                continue
            p0 = O[k, j]
        else:   # 닿음: 직전 봉까지 저점 × (1+r) 매수 스탑, 그 봉 안 체결, 결과는 다음 봉부터
            lv = lm[:-1] * (1 + r)                           # 봉 k0+1.. 의 선
            hh = H[k, k0 + 1:NB]
            with np.errstate(invalid="ignore"):
                cond = hh >= lv
            if not cond.any():
                continue
            i = k0 + 1 + int(cond.argmax())
            if i + 1 >= NB:
                continue
            j = D["nxt"][k, i + 1]
            if j < 0:
                continue
            p0 = max(O[k, i], lv[i - k0 - 1])
        out["day"].append(k); out["sig"].append(i); out["j"].append(j); out["p0"].append(p0)
        out["refv"].append(hm[i])
    dt = dict(day=int, sig=int, j=int, p0=float, refv=float)
    return {key: np.array(v, dtype=dt[key]) for key, v in out.items()}


def outcomes(D, ev, trig="close", vm=False):
    df = S.outcomes(D, ev, trig=trig, vm=vm)
    day, j, p0 = ev["day"], ev["j"], ev["p0"]
    for h in H_FWD:
        df[f"F{h}"] = price_at(D, day, j + h) / p0 - 1
        s_all, T = D["S"][f"F{h}"], D["T"][f"F{h}"]
        nv = np.empty(len(day))
        for e, (a, m) in enumerate(zip(day, j)):
            g = int(D["month"][a])
            s, c = s_all[g][0][m], s_all[g][1][m]
            own = T[a, m]
            if not np.isnan(own):
                s, c = s - own, c - 1
            nv[e] = s / c if c > 0 else np.nan
        df[f"N_F{h}"] = nv
    df["sig"] = ev["sig"]
    return df


def summ(df, tag, keys=KEYS, null="N_"):
    return S.summarize(df, tag, periods=PERS, keys=keys, null=null)


def name(d, r=None, f=None):
    return f"D{d*100:g}_R{r*100:g}" if r is not None else f"D{d*100:g}_F{f*100:g}"


# ───────────────────────── 매매 번역 ─────────────────────────

def trade_returns(D, ev, ex, cost=0.0):
    O = D["O"]
    day, j = ev["day"], ev["j"]
    p0 = O[day, j]
    c = D["close"][day]
    if ex == "close":
        return c / p0 - 1 - 2 * cost
    if ex == "f60":
        return price_at(D, day, j + 60) / p0 - 1 - 2 * cost
    tp, sl = {"B33": (0.03, 0.03), "B53": (0.05, 0.03), "B55": (0.05, 0.05)}[ex]
    fu, fd = D["FUP"][tp][day, j], D["FDN"][sl][day, j]
    out = np.empty(len(day))
    for e in range(len(day)):
        a, b = fu[e], fd[e]
        if b <= NB and b <= a:
            px = min(O[day[e], b], p0[e] * (1 - sl))
        elif a <= NB:
            px = max(O[day[e], a], p0[e] * (1 + tp))
        else:
            px = c[e]
        out[e] = px / p0[e] - 1
    return out - 2 * cost


def null_trade(D, ev, ex):
    """같은 달 다른 날 같은 분 진입에 같은 청산을 쓴 평균 수익(장세 대조)."""
    out = np.full(len(ev["day"]), np.nan)
    for e, (k, j) in enumerate(zip(ev["day"], ev["j"])):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[(mem != k) & ~np.isnan(D["O"][mem, j])]
        if not len(mem):
            continue
        fake = dict(day=mem, j=np.full(len(mem), j))
        out[e] = trade_returns(D, fake, ex).mean()
    return out


def adj_report(D, pick, lo="2026-07-01", hi="2026-12-31"):
    """설정 하나의 거래별 (사건 − 같은 분 대조) 평균과 주 묶음 구간."""
    nm, ex = pick.split("|")
    d = float(nm.split("_")[0][1:]) / 100
    r = f = None
    if "_R" in nm:
        r = float(nm.split("_R")[1]) / 100
    else:
        f = float(nm.split("_F")[1]) / 100
    ev = detect(D, d, r, f)
    dt = D["dates"][ev["day"]]
    keep = (dt >= pd.Timestamp(lo)) & (dt <= pd.Timestamp(hi))
    ev = {k: v[keep] for k, v in ev.items()}
    t = trade_returns(D, ev, ex)
    nl = null_trade(D, ev, ex)
    b = S.boot(t - nl, D["week"][ev["day"]], S.seed_of("adj", pick, lo))
    return dict(pick=pick, period=f"{lo}~{hi}", n=int(len(t)), trade=float(t.mean()), null=float(np.nanmean(nl)),
                diff=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"], total=float(np.prod(1 + t) - 1))


def settings():
    return [(d, r, None) for d in D_GRID for r in R_GRID] + [(d, None, f) for d in D_GRID for f in F_GRID]


def grid(D, cost=0.0):
    days = np.flatnonzero(D["dates"] >= START)
    pos = {d: i for i, d in enumerate(days)}
    cols, names = [], []
    for d, r, f in settings():
        ev = detect(D, d, r, f)
        rows = np.array([pos[x] for x in ev["day"]], int)
        for ex in EXITS:
            col = np.zeros(len(days))
            col[rows] = trade_returns(D, ev, ex, cost)
            cols.append(col)
            names.append(f"{name(d, r, f)}|{ex}")
    return np.column_stack(cols), names, days


def score(r, floor=0.01, nmin=3):
    r = r[r != 0]
    if len(r) < nmin:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


def walk(R, names, days, D):
    ym = D["dates"][days].year * 100 + D["dates"][days].month
    res = []
    for cur in (202609, 202610, 202611, 202612):
        tr = (ym >= cur - 2) & (ym < cur)
        te = ym == cur
        sc = np.array([score(R[tr, c]) for c in range(R.shape[1])])
        b = int(np.argmax(sc))
        r = R[te, b]
        res.append(dict(month=cur, pick=names[b], score=float(sc[b]), trades=int((r != 0).sum()),
                        ret=float(np.prod(1 + r) - 1)))
    tot = float(np.prod([1 + x["ret"] for x in res]) - 1)
    q4 = float(np.prod([1 + x["ret"] for x in res if x["month"] >= 202610]) - 1)
    # 연도 내 전방: 7~9월 1위 → 10~12월
    a = ym <= 202609
    sc = np.array([score(R[a, c]) for c in range(R.shape[1])])
    b = int(np.argmax(sc))
    rb = R[~a, b]
    fwd = dict(pick=names[b], score_A=float(sc[b]), trades_A=int((R[a, b] != 0).sum()),
               ret_A=float(np.prod(1 + R[a, b]) - 1), trades_B=int((rb != 0).sum()), ret_B=float(np.prod(1 + rb) - 1))
    return dict(months=res, total=tot, q4=q4, fwd_A_to_B=fwd)


# ───────────────────────── 실행 ─────────────────────────

def load():
    D = S.load()
    add_fwd(D)
    return D


def main():
    RESULTS.mkdir(exist_ok=True)
    man = check_manifest()
    D = load()
    days = np.flatnonzero(D["dates"] >= START)
    info = dict(manifest=man, days_jul=int(len(days)), days_q4=int((D["dates"][days] >= "2026-10-01").sum()))
    rows, ev_main = [], []
    for d in D_GRID:
        for r in R_GRID:
            tag = f"P|{name(d, r)}"
            ev = detect(D, d, r)
            df = outcomes(D, ev, vm=True)
            df["D"], df["R"] = d, r
            ev_main.append(df)
            rows += summ(df, tag)
            rows += summ(df, tag + "|VM", keys=("RC", "RACE3"), null="V_")
            for dl in (2, 5):
                rows += summ(outcomes(D, detect(D, d, r, delay=dl)), f"{tag}|delay{dl}", keys=("RC", "RACE3"))
            rows += summ(outcomes(D, detect(D, d, r, trig="touch"), trig="touch"), f"{tag}|touch",
                         keys=("RC", "RACE3", "F30", "F60"))
            rows += summ(df[df["j"] < D["m_mid"][df["day"]]], f"{tag}|manual", keys=("RC", "RACE3", "F30"))
        for f in F_GRID:
            rows += summ(outcomes(D, detect(D, d, f=f)), f"S|{name(d, f=f)}")
        print("D", d, flush=True)
    for r in R_GRID:
        rows += summ(outcomes(D, detect(D, D_DESC, r)), f"S|{name(D_DESC, r)}")
    E = pd.concat(ev_main, ignore_index=True)
    E.to_csv(RESULTS / "events_main.csv", index=False, float_format="%.6g")
    Sm = pd.DataFrame(rows)
    Sm.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    J = judge(Sm)
    from gbrc import overfit
    R, names, gdays = grid(D)
    sc = np.array([score(R[:, c], nmin=5) for c in range(R.shape[1])])
    live = np.flatnonzero((R != 0).sum(0) >= 5)
    chosen = int(np.argmax(sc))
    ch_l = int(np.flatnonzero(live == chosen)[0])
    Rl = R[:, live]
    ov = dict(line=overfit.report_line(Rl, ch_l, generation=3), pbo=overfit.cscv_pbo(Rl, 8),
              eff=overfit.effective_trials(Rl), live=int(len(live)), configs=len(names), chosen=names[chosen],
              chosen_total=float(np.prod(1 + R[:, chosen]) - 1), chosen_trades=int((R[:, chosen] != 0).sum()))
    ov["dsr"] = overfit.deflated_sharpe(Rl[:, ch_l], overfit._metric(Rl, "sharpe"), ov["eff"])
    top = [dict(name=names[c], score=float(sc[c]), trades=int((R[:, c] != 0).sum()), total=float(np.prod(1 + R[:, c]) - 1))
           for c in np.argsort(-sc)[:10]]
    wf = walk(R, names, gdays, D)
    costs = {}
    for cost in (0.001, 0.0025):
        Rc, _, _ = grid(D, cost)
        costs[str(cost)] = dict(chosen_total=float(np.prod(1 + Rc[:, chosen]) - 1), wf=walk(Rc, names, gdays, D))
    adj = [adj_report(D, wf["fwd_A_to_B"]["pick"], "2026-10-01"), adj_report(D, wf["fwd_A_to_B"]["pick"], "2026-07-01", "2026-09-30"),
           adj_report(D, names[chosen])] + [adj_report(D, x["pick"], f"{x['month']//100}-{x['month']%100:02d}-01",
                                                       str((pd.Timestamp(f"{x['month']//100}-{x['month']%100:02d}-01")
                                                            + pd.offsets.MonthEnd(0)).date())) for x in wf["months"]]
    np.save(RESULTS / "grid_jul.npy", R)
    out = dict(info=info, judge=J, overfit=ov, top10=top, wf=wf, costs=costs, regime_adjusted=adj)
    (RESULTS / "main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(ov["line"], ov["chosen"], ov["chosen_total"])
    print(json.dumps(wf, ensure_ascii=False, default=float)[:1500])


def judge(Sm):
    def get(tag, per, key):
        x = Sm[(Sm.tag == tag) & (Sm.period == per) & (Sm.outcome == key)]
        return x.iloc[0] if len(x) else None
    cells = [(d, r) for d in D_GRID for r in R_GRID]
    ps = [get(f"P|{name(d, r)}", "H2", "RC")["p"] for d, r in cells]
    adj = S.holm(ps)
    res = {}
    for (d, r), a in zip(cells, adj):
        tag = f"P|{name(d, r)}"
        rc, rc3 = get(tag, "H2", "RC"), get(tag, "H2", "RACE3")
        A, B = get(tag, "A", "RC"), get(tag, "Q4", "RC")
        rob = [get(f"{tag}|{v}", "H2", "RC") for v in ("delay2", "delay5", "touch", "VM")]
        ok = lambda x: x is not None and not pd.isna(x["effect"]) and x["effect"] > 0
        g = dict(G1=bool(rc["effect"] > 0 and rc["lo"] > 0 and a < 0.05),
                 G2=bool(ok(A) and ok(B)),
                 G3=bool(rc3 is not None and rc3["event"] > 0.5 and rc3["effect"] > 0),
                 G5=bool(all(ok(x) for x in rob)))
        res[name(d, r)] = dict(n=int(rc["n"]), rc=rc["event"], rc_null=rc["null"], eff=rc["effect"], lo=rc["lo"],
                               hi=rc["hi"], p=rc["p"], p_holm=float(a), A=None if A is None else A["effect"],
                               nA=None if A is None else int(A["n"]), B=None if B is None else B["effect"],
                               nB=None if B is None else int(B["n"]),
                               race3=rc3["event"], race3_null=rc3["null"],
                               robust=[None if x is None else x["effect"] for x in rob], gates=g)
    return res


def rw(reps=200):
    check_manifest()
    D = load()
    acc = {name(d, r): [] for d in D_GRID for r in R_GRID}
    for rep in range(reps):
        G = S.synth(D, S.seed_of("accel-rw", rep))
        for d in D_GRID:
            for r in R_GRID:
                df = S.outcomes(G, detect(G, d, r))
                acc[name(d, r)].append(float((df["RC"] - df["N_RC"]).mean()) if len(df) else np.nan)
        print("rw", rep, flush=True)
    M = json.loads((RESULTS / "main.json").read_text(encoding="utf-8"))
    out, judg = {}, {}
    for key, v in acc.items():
        v = np.array(v)
        v = v[~np.isnan(v)]
        real = M["judge"][key]["eff"]
        unb = bool(abs(v.mean()) < 3 * v.std(ddof=1) / np.sqrt(len(v)))
        out[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), q95=float(np.quantile(v, .95)),
                        real=real, pct_real=float((v <= real).mean()), unbiased=unb)
        g = dict(M["judge"][key]["gates"])
        g["G4"] = bool(unb and out[key]["pct_real"] > 0.95)
        judg[key] = dict(gates=g, all=bool(all(g.values())))
    thr = {}
    for d in D_GRID:
        ks = [name(d, r) for r in R_GRID]
        thr[f"D{d*100:g}"] = next((k for i, k in enumerate(ks) if all(judg[x]["all"] for x in ks[i:])), None)
    (RESULTS / "rw_null.json").write_text(json.dumps(dict(reps=reps, res=out), indent=1), encoding="utf-8")
    (RESULTS / "judgement.json").write_text(json.dumps(dict(cells=judg, threshold=thr), ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print("threshold", thr)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "main":
        main()
    elif cmd == "rw":
        rw(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
