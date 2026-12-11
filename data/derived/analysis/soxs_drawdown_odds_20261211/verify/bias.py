"""대안 가짜 자료로 본 파이프라인 편향 점검 (검증, study.py·results/ 손대지 않음).

py data/derived/analysis/soxs_drawdown_odds_20261211/verify/bias.py [reps=40] [out=bias.json]   → verify/<out>

모형(날 × 390분 + 종가 경매 자리, 분마다 10 하위 걸음, 하위 걸음 = 분산 1로 맞춘 Student-t(4)):
  a      : 표류 0(로그), 분 변동 = 실제 자료의 '달력 달 × 분' 제곱평균 프로필(분 1~389는 가운데 5분 평활,
           분 0·경매 자리는 그대로). 날 사이·분 사이 의존 없음 → 사건·대조·HALF·FULL 정의의 기계적 편향만 남는다.
  b      : a × 날 배율 s_k = sqrt(실제 그날 정규장 실현분산 / 그 달 프로필 합). 날 단위 변동 군집 유지
           (사건 날은 고변동 날로 남는다), 표류 0, 자기상관 없음.
  b_mart : b와 같은 난수, 하위 걸음마다 −½σ² 표류(가격 기준 대략 마팅게일) — RC의 볼록성 편향 민감도.
같은 replicate 안에서 a·b·b_mart는 같은 난수(공통 난수)를 쓴다.
각 가짜 자료를 study.finish → primary_events → outcomes(vm=True)에 그대로 넣고 2026 사건 평균 효과를 잰다.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import study as S  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

NB = S.NB
NU = 4
NSUB = 10
SMOOTH = 5
DS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15)
REPORT_DS = ("3", "5", "6", "7", "10")
KEYS = ("RC", "CONT", "UP3", "DN3", "RACE3", "HALF", "FULL")
VKEYS = ("RC", "CONT", "UP3", "DN3", "RACE3")
MODELS = ("a", "b", "b_mart")


def dk(d):
    return f"{d*100:g}"


def minute_returns(G):
    """자리 m의 로그 수익: m=0은 log(C0/O0), 1~389는 log(C_m/C_{m-1}), 390(경매)은 log(경매/C_389)."""
    O, C = G["O"], G["C"]
    prev = np.concatenate([O[:, :1], C[:, :NB]], axis=1)
    cur = np.concatenate([C[:, :NB], O[:, NB:NB + 1]], axis=1)
    return np.log(cur / prev)


def vol_model(D):
    R = minute_returns(D)
    assert not np.isnan(R).any(), "실제 자료에 빈 봉이 있으면 프로필 계산을 바꿔야 한다"
    month = D["month"]
    sig2 = np.empty_like(R)
    prof = {}
    for g in np.unique(month):
        rows = month == g
        m2 = (R[rows] ** 2).mean(0)
        sm = m2.copy()
        sm[1:NB] = pd.Series(m2[1:NB]).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()
        prof[int(g)] = sm
        sig2[rows] = sm
    rv2 = (R ** 2).sum(1)
    s = np.sqrt(rv2 / sig2.sum(1))
    return np.sqrt(sig2), s, R


def build(D, sd, z, za, mart=False):
    """sd: 날 × 391 분 표준편차(로그). z: 날 × 390 × NSUB 분산 1 t(4). za: 날 경매 걸음."""
    n = D["n"]
    ssd = sd[:, :NB, None] / np.sqrt(NSUB)
    steps = z * ssd
    if mart:
        steps = steps - 0.5 * ssd ** 2
    cum = np.cumsum(steps.reshape(n, -1), axis=1).reshape(n, NB, NSUB)
    opn = np.concatenate([np.zeros((n, 1)), cum[:, :-1, -1]], axis=1)
    hi = np.maximum(opn, cum.max(2))
    lo = np.minimum(opn, cum.min(2))
    cl = cum[:, :, -1]
    auc = cl[:, -1] + za * sd[:, NB] - (0.5 * sd[:, NB] ** 2 if mart else 0.0)
    lvl = D["O"][:, :1]
    O = np.empty((n, NB + 1)); H = np.empty_like(O); L = np.empty_like(O); C = np.empty_like(O)
    O[:, :NB], H[:, :NB], L[:, :NB], C[:, :NB] = lvl * np.exp(opn), lvl * np.exp(hi), lvl * np.exp(lo), lvl * np.exp(cl)
    O[:, NB] = H[:, NB] = L[:, NB] = C[:, NB] = lvl[:, 0] * np.exp(auc)
    G = dict(dates=D["dates"], O=O, H=H, L=L, C=C, atr=D["atr"], m_mid=D["m_mid"])
    S.finish(G)
    return G


def measure(G, s_day=None):
    """설정별 2026 사건 평균: 사건값·대조값·효과(N_, V_)·사건 수·진입 뒤 실현변동 비(사건/같은 묶음 같은 분)."""
    R = minute_returns(G)
    suf = np.sqrt(np.cumsum((R ** 2)[:, ::-1], axis=1)[:, ::-1])
    out = {}
    for d in DS:
        ev = S.primary_events(G, d)
        df = S.outcomes(G, ev, vm=True)
        x = df[S.in_period(df["date"], "2026")]
        r = dict(n=int(len(x)))
        for k in KEYS:
            r[k] = dict(ev=float(x[k].mean()), null=float(x["N_" + k].mean()),
                        eff=float((x[k] - x["N_" + k]).mean()))
            if k in VKEYS:
                r[k]["vnull"] = float(x["V_" + k].mean())
                r[k]["effV"] = float((x[k] - x["V_" + k]).mean())
        rat = []
        for a, m in zip(x["day"].to_numpy(), x["j"].to_numpy()):
            mem = G["pools"][int(G["month"][a])]
            mem = mem[mem != a]
            rat.append(suf[a, m] / suf[mem, m].mean())
        r["post_rv_ratio"] = float(np.mean(rat)) if rat else float("nan")
        if s_day is not None:
            r["s_event_mean"] = float(s_day[x["day"].to_numpy()].mean()) if len(x) else float("nan")
        out[dk(d)] = r
    return out


def _post(D, k, m):
    """진입 봉 m 시가 P0 대비 로그 경로: 진입 뒤 실현변동(분 종가끼리 + 경매), 봉별 고·저, 종가."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    p0 = O[k, m]
    q = np.concatenate([[np.log(C[k, m] / p0)], np.diff(np.log(C[k, m:NB])), [np.log(O[k, NB] / C[k, NB - 1])]])
    return np.sqrt((q ** 2).sum()), np.log(H[k, m:NB + 1] / p0), np.log(L[k, m:NB + 1] / p0), np.log(O[k, NB] / p0)


def _touch(lh, ll, f, yh, yf):
    up, dn = f * lh >= np.log(1.03), f * ll <= np.log(0.97)
    iu = np.argmax(up) if up.any() else 10 ** 6
    idn = np.argmax(dn) if dn.any() else 10 ** 6
    race = np.nan if iu == idn == 10 ** 6 else (1.0 if iu < idn else 0.0 if iu > idn else 0.5)
    mx = f * lh.max()
    return dict(UP3=float(up.any()), DN3=float(dn.any()), RACE3=race,
                HALF=float(mx >= np.log1p(yh)), FULL=float(mx >= np.log1p(yf)))


def rv_matched(D):
    """보조(서술용, 미래 값 사용 → 매매 근거 아님): 실제 자료에서 대조 날의 진입 뒤 로그 경로를
    사건 날의 진입 뒤 실현변동과 같아지게 늘이거나 줄인 대조. 남는 효과 = 변동 크기로 설명 안 되는 몫(주로 방향)."""
    keys = ("UP3", "DN3", "RACE3", "HALF", "FULL")
    out = {}
    for d in REPORT_DS:
        ev = S.primary_events(D, float(d) / 100)
        df = S.outcomes(D, ev)
        x = df[S.in_period(df["date"], "2026")]
        eff = {k: [] for k in keys}
        eff0 = {k: [] for k in keys}
        ratio = []
        for a, m, p0, rv_ in zip(x["day"].to_numpy(), x["j"].to_numpy(), x["p0"].to_numpy(), x["refv"].to_numpy()):
            yh, yf = 0.5 * (rv_ - p0) / p0, (rv_ - p0) / p0
            rva, lha, lla, _ = _post(D, a, m)
            e = _touch(lha, lla, 1.0, yh, yf)
            mem = D["pools"][int(D["month"][a])]
            mem = mem[mem != a]
            sc, us, rvs = {k: [] for k in keys}, {k: [] for k in keys}, []
            for b in mem:
                rvb, lhb, llb, _ = _post(D, b, m)
                rvs.append(rvb)
                t1, t0 = _touch(lhb, llb, rva / rvb, yh, yf), _touch(lhb, llb, 1.0, yh, yf)
                for k in keys:
                    sc[k].append(t1[k]); us[k].append(t0[k])
            ratio.append(rva / np.mean(rvs))
            for k in keys:
                if not np.isnan(e[k]):
                    eff[k].append(e[k] - np.nanmean(sc[k]))
                    eff0[k].append(e[k] - np.nanmean(us[k]))
        r = dict(n=int(len(x)), post_rv_ratio_mean=float(np.mean(ratio)), post_rv_ratio_median=float(np.median(ratio)))
        for k in keys:
            r[k] = dict(eff_rv_matched=float(np.mean(eff[k])), eff_unscaled_selfcheck=float(np.mean(eff0[k])))
        r["SYM"] = (r["DN3"]["eff_rv_matched"] + r["UP3"]["eff_rv_matched"]) / 2
        r["ASYM"] = (r["DN3"]["eff_rv_matched"] - r["UP3"]["eff_rv_matched"]) / 2
        out[d] = r
    return out


def agg(vals):
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) < 2:
        return dict(reps=int(len(v)), mean=float(v.mean()) if len(v) else None)
    sd = float(v.std(ddof=1))
    se = sd / np.sqrt(len(v))
    return dict(reps=int(len(v)), mean=float(v.mean()), sd=sd, se=se,
                t=float(v.mean() / se) if se > 0 else None,
                q05=float(np.quantile(v, .05)), q95=float(np.quantile(v, .95)),
                unbiased_3se=bool(abs(v.mean()) < 3 * se))


def main(reps=40, out_name="bias.json"):
    t0 = time.time()
    D = S.load()
    sd_a, s_day, _ = vol_model(D)
    sd_b = sd_a * s_day[:, None]
    real = measure(D, s_day)
    # 자기 점검: 이 스크립트의 실제 자료 효과가 results/summary.csv와 같은지
    Sm = pd.read_csv(ROOT / "results/summary.csv")
    chk = 0.0
    for d in REPORT_DS:
        for k in KEYS:
            row = Sm[(Sm.tag == f"P|HIGH_{d}") & (Sm.period == "2026") & (Sm.outcome == k)].iloc[0]
            chk = max(chk, abs(row["effect"] - real[d][k]["eff"]))
        for k in VKEYS:
            row = Sm[(Sm.tag == f"P|HIGH_{d}|VM") & (Sm.period == "2026") & (Sm.outcome == k)].iloc[0]
            chk = max(chk, abs(row["effect"] - real[d][k]["effV"]))
    assert chk < 1e-5, chk
    rvm = rv_matched(D)
    for d in REPORT_DS:       # 늘이지 않은 대조는 study의 N_ 효과와 같아야 한다
        for k in ("UP3", "DN3", "RACE3", "HALF", "FULL"):
            assert abs(rvm[d][k]["eff_unscaled_selfcheck"] - real[d][k]["eff"]) < 1e-9, (d, k)
    print("rv_matched", json.dumps(rvm)[:1500], flush=True)

    raw = {m: [] for m in MODELS}
    for r in range(reps):
        rng = np.random.default_rng(S.seed_of("bias", r))
        z = rng.standard_t(NU, size=(D["n"], NB, NSUB)) / np.sqrt(NU / (NU - 2))
        za = rng.standard_t(NU, size=D["n"]) / np.sqrt(NU / (NU - 2))
        raw["a"].append(measure(build(D, sd_a, z, za), s_day))
        raw["b"].append(measure(build(D, sd_b, z, za), s_day))
        raw["b_mart"].append(measure(build(D, sd_b, z, za, mart=True), s_day))
        print("rep", r, f"{time.time() - t0:.0f}s", flush=True)

    res = {}
    for mdl in MODELS:
        res[mdl] = {}
        for d in DS:
            key = dk(d)
            reps_ = raw[mdl]
            cell = dict(n_events=agg([x[key]["n"] for x in reps_]),
                        post_rv_ratio=agg([x[key]["post_rv_ratio"] for x in reps_]),
                        s_event_mean=agg([x[key]["s_event_mean"] for x in reps_]))
            for k in KEYS:
                cell[k] = dict(eff=agg([x[key][k]["eff"] for x in reps_]),
                               ev=float(np.nanmean([x[key][k]["ev"] for x in reps_])),
                               null=float(np.nanmean([x[key][k]["null"] for x in reps_])))
                if k in VKEYS:
                    cell[k]["effV"] = agg([x[key][k]["effV"] for x in reps_])
                    cell[k]["vnull"] = float(np.nanmean([x[key][k]["vnull"] for x in reps_]))
                if mdl != "a":
                    v = np.array([x[key][k]["eff"] for x in reps_])
                    re = real[key][k]["eff"]
                    m_ = float(v.mean())
                    cell[k]["vs_real"] = dict(real=re, share_explained=(m_ / re) if abs(re) > 1e-12 else None,
                                              residual=re - m_, z=(re - m_) / float(v.std(ddof=1)),
                                              pct_real=float((v <= re).mean()))
                    if k in VKEYS:
                        vv = np.array([x[key][k]["effV"] for x in reps_])
                        reV = real[key][k]["effV"]
                        cell[k]["vs_realV"] = dict(real=reV, residual=reV - float(vv.mean()),
                                                   z=(reV - float(vv.mean())) / float(vv.std(ddof=1)),
                                                   pct_real=float((vv <= reV).mean()))
            # 변동만 키우면 UP3·DN3가 같이 오른다(대칭 몫), 방향은 DN3 − UP3(비대칭 몫)로만 보인다
            for nm, f in (("SYM", lambda x: (x["DN3"]["eff"] + x["UP3"]["eff"]) / 2),
                          ("ASYM", lambda x: (x["DN3"]["eff"] - x["UP3"]["eff"]) / 2)):
                v = np.array([f(x[key]) for x in reps_])
                re = f(real[key])
                cell[nm] = dict(eff=agg(v), real=re, residual=re - float(v.mean()),
                                z=(re - float(v.mean())) / float(v.std(ddof=1)), pct_real=float((v <= re).mean()))
            res[mdl][key] = cell
    # 같은 난수 짝 차이 b − a
    paired = {}
    for d in DS:
        key = dk(d)
        paired[key] = {k: agg([b_[key][k]["eff"] - a_[key][k]["eff"] for a_, b_ in zip(raw["a"], raw["b"])])
                       for k in KEYS}
    flags = [dict(model=m, D=d, key=k, mean=res[m][d][k]["eff"]["mean"], t=res[m][d][k]["eff"]["t"])
             for m in ("a",) for d in res[m] for k in KEYS if not res[m][d][k]["eff"].get("unbiased_3se", True)]
    flagsV = [dict(model=m, D=d, key=k, mean=res[m][d][k]["effV"]["mean"], t=res[m][d][k]["effV"]["t"])
              for m in ("a",) for d in res[m] for k in VKEYS if not res[m][d][k]["effV"].get("unbiased_3se", True)]
    meta = dict(reps=reps, nu=NU, nsub=NSUB, smooth_minutes=SMOOTH, days=int(D["n"]),
                days2026=int(S.in_period(D["dates"], "2026").sum()),
                s_day_quantiles=dict(zip(("min", "q10", "q50", "q90", "max"),
                                         map(float, np.quantile(s_day, [0, .1, .5, .9, 1])))),
                s_day_mean_sq=float((s_day ** 2).mean()),
                real_summary_max_abs_diff=chk, runtime_s=round(time.time() - t0, 1),
                seeds="np.random.default_rng(study.seed_of('bias', r)), r = 0..reps-1; a·b·b_mart 공통 난수")
    out = dict(meta=meta, real=real, real_rv_matched=rvm, models=res, b_minus_a_paired=paired,
               a_bias_flags_N=flags, a_bias_flags_V=flagsV)
    (HERE / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 화면 요약
    for d in REPORT_DS:
        print(f"== D{d}  real n={real[d]['n']}  a n={res['a'][d]['n_events']['mean']:.0f}  b n={res['b'][d]['n_events']['mean']:.0f}"
              f"  postRV real {real[d]['post_rv_ratio']:.2f} a {res['a'][d]['post_rv_ratio']['mean']:.2f} b {res['b'][d]['post_rv_ratio']['mean']:.2f}"
              f"  s_ev real {real[d]['s_event_mean']:.2f} b {res['b'][d]['s_event_mean']['mean']:.2f}")
        for k in KEYS:
            a_, b_, bm = res["a"][d][k]["eff"], res["b"][d][k]["eff"], res["b_mart"][d][k]["eff"]
            line = (f"  {k:5s} real {real[d][k]['eff']*100:+6.2f} | a {a_['mean']*100:+6.2f} (t {a_['t']:+.1f}) | "
                    f"b {b_['mean']*100:+6.2f} sd {b_['sd']*100:.2f} pct {res['b'][d][k]['vs_real']['pct_real']:.2f} | bm {bm['mean']*100:+6.2f}")
            if k in VKEYS:
                line += (f" || V: real {real[d][k]['effV']*100:+6.2f} a {res['a'][d][k]['effV']['mean']*100:+6.2f}"
                         f" b {res['b'][d][k]['effV']['mean']*100:+6.2f}")
            print(line)
        for nm in ("SYM", "ASYM"):
            print(f"  {nm:5s} real {res['b'][d][nm]['real']*100:+6.2f} | a {res['a'][d][nm]['eff']['mean']*100:+6.2f} | "
                  f"b {res['b'][d][nm]['eff']['mean']*100:+6.2f} sd {res['b'][d][nm]['eff']['sd']*100:.2f} pct {res['b'][d][nm]['pct_real']:.2f}")
    print("a flags N:", flags)
    print("a flags V:", flagsV)
    print("runtime", meta["runtime_s"])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40, sys.argv[2] if len(sys.argv) > 2 else "bias.json")
