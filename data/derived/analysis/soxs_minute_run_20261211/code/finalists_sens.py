"""비평 에이전트 보완(2026-12-11, 사전 등록 판정 뒤): 고르는 점수 민감도 관문, 비용 0.1·0.25%·지연 1·2·5분 표,
사후 1위 DSR, SOXX 맥락 종가 시각 경계(t == 종가) 영향.
사용: py finalists_sens.py → results/gates_sens.csv, wf_sens.json, sensitivity_key.csv, posthoc_dsr.json, regime_edge.json
"""
import json
import sys

import numpy as np
import pandas as pd

import engine as E
import finalists as F

sys.path.insert(0, str(F.ROOT_REPO))
from gbrc import overfit  # noqa: E402

R = E.RESULTS


def gates_sens():
    z = np.load(R / "grid_sens_merged.npz")
    rows = []
    for key in ("A2", "A100", "Acum", "B2", "B50", "Bcum"):
        split = key[0]
        for rank, i in enumerate(z[f"top_{key}_i"][:20], 1):
            r = F.gates(F.spec_from_id(int(i)), split)
            r.update(score_key=key, rank=rank, id=int(i), score=float(z[f"top_{key}_s"][rank - 1]))
            rows.append(r)
            print(key, rank, r["spec"], r["passed"], flush=True)
    pd.DataFrame(rows).to_csv(R / "gates_sens.csv", index=False, encoding="utf-8-sig")
    wf = {}
    for key in ("trail2", "trail100"):
        w = z[f"wf_{key}"]
        out = []
        for mth in range(3, 12):
            lo = F.T(f"2026-{mth + 1:02d}-01")
            hi = F.T(f"2026-{mth + 2:02d}-01") if mth < 11 else E.END_NS
            if np.isfinite(w[mth, 0]):
                sp = F.spec_from_id(int(w[mth, 1]))
                st = F.wstats(F.sim(sp, lo=lo, hi=hi))
                out.append(dict(month=f"2026-{mth + 1:02d}", spec=F.describe(sp), fresh_ret=st["cum"], fresh_n=st["n"]))
            else:
                out.append(dict(month=f"2026-{mth + 1:02d}", spec="(없음)", fresh_ret=0.0, fresh_n=0))
        r = np.array([x["fresh_ret"] for x in out])
        wf[key] = dict(rows=out, cum=float(np.prod(1 + r) - 1), cum_q4=float(np.prod(1 + r[-3:]) - 1), months_pos=int((r > 0).sum()))
    json.dump(wf, open(R / "wf_sens.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


def key_specs():
    g = pd.read_csv(R / "gates.csv")
    out = {f"{r.split}{r['rank']}": F.spec_from_id(int(r.id)) for _, r in g[g.passed >= 7].iterrows()}
    z = np.load(R / "grid_merged.npz")
    out["POSTHOC1"] = F.spec_from_id(int(z["top_cumY_i"][0]))
    for nm, (tf, k, col, side, s, d) in {"U1": (1, 3, "r", "S", 0, 1), "U2": (2, 3, "g", "S", 2, 3),
                                         "U3": (3, 4, "r", "L", 0, 2)}.items():
        out[nm] = dict(a=E.TFS.index(tf) * E.NA + E.ATOMS.index(("RUN", col, k)), sb=-1, sc=-1, ctx=0, side=side,
                       x=E.EXITS.index((4, s, d)))
    return out


def sensitivity():
    rows = []
    for nm, sp in key_specs().items():
        conf = "H2" if nm.startswith("A") else ("Q4" if nm.startswith("B") else "Y")
        for d in (0, 1, 2, 5):
            for c in (0.0, 0.001, 0.0025):
                for w in sorted({conf, "Y"}):
                    st = F.wstats(F.sim(sp, lo=F.W[w][0], hi=F.W[w][1], delay=d, cost=c))
                    rows.append(dict(name=nm, spec=F.describe(sp), window=w, delay=d, cost_oneway=c, n=st["n"],
                                     mean=st["mean"], cum=st["cum"]))
        print(nm, flush=True)
    pd.DataFrame(rows).to_csv(R / "sensitivity_key.csv", index=False, encoding="utf-8-sig")


def posthoc_dsr():
    Rw = np.load(R / "overfit_weekly.npy").astype(float)
    z = np.load(R / "grid_merged.npz")
    tr = F.sim(F.spec_from_id(int(z["top_cumY_i"][0])))
    weeks = pd.date_range("2026-01-05", "2026-12-14", freq="W-MON", tz=E.ET).as_unit("ns").asi8
    w = np.searchsorted(weeks, tr.entry_ns.to_numpy(), "right")
    col = np.expm1(np.bincount(w, weights=np.log1p(tr.ret.to_numpy()), minlength=Rw.shape[0])[:Rw.shape[0]])
    sh = Rw.mean(0) / np.where(Rw.std(0, ddof=1) > 0, Rw.std(0, ddof=1), np.inf)
    out = {"sample_configs": int(Rw.shape[1]), "weeks": int(Rw.shape[0])}
    for n_trials, lab in ((17296, "유효 시행(표본)"), (195261584, "거래 1건 이상 전체 설정")):
        out[lab] = overfit.deflated_sharpe(col, sh, n_trials)
    json.dump(out, open(R / "posthoc_dsr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(out, flush=True)


def regime_edge():
    """맥락 조회를 '종가 시각 < t'(엄격)로 바꾸면 B1·B2가 어떻게 바뀌나(누수 크기)."""
    g = pd.read_csv(R / "gates.csv")
    out = {}
    orig = F.events

    def strict_events(sp, offs=(0, 0, 0), lo=F.W["Y"][0], hi=F.W["Y"][1], delay=0):
        cl, below = F.REG
        F.REG = (cl + 1, below)          # t == 종가 시각이면 아직 모르는 것으로
        try:
            return orig(sp, offs, lo, hi, delay)
        finally:
            F.REG = (cl, below)
    for _, r in g[(g.split == "B") & (g["rank"] <= 20)].iterrows():
        sp = F.spec_from_id(int(r.id))
        if sp["ctx"] == 0:
            continue
        a = F.wstats(F.sim(sp))
        F.events = strict_events
        try:
            b = F.wstats(F.sim(sp))
            bq = F.wstats(F.sim(sp, lo=F.W["Q4"][0], hi=F.W["Q4"][1]))
        finally:
            F.events = orig
        out[f"B{r['rank']}"] = dict(spec=r.spec, y_n=a["n"], y_cum=a["cum"], strict_y_n=b["n"], strict_y_cum=b["cum"],
                                    q4_cum=r.conf_cum, strict_q4_cum=bq["cum"])
    json.dump(out, open(R / "regime_edge.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:1500], flush=True)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["dsr", "edge", "sens", "gates"]:
        {"dsr": posthoc_dsr, "edge": regime_edge, "sens": sensitivity, "gates": gates_sens}[step]()
