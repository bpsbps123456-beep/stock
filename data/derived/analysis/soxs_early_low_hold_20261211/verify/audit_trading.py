"""(e)(f) 매매 번역·관문 감사.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_trading.py  → verify/audit_trading.json
- 96설정 날×설정 수익 행렬을 따로 만들고 trading()의 7~9월 1위·10~12월·이동 전방·매일 시가 기준·비용을 다시 잰다.
- 점수 nmin 3(코드) 대 5(앞 연구 study.score), 0 수익 거래 탈락, 훈련 끝 넘는 다음 날 청산(경계 누수), 겹치는 C1 보유.
- main()의 G1~G4·Holm·부호 뒤집기·부트스트랩·G3 공동 부트스트랩을 따로 다시 계산해 main.json과 맞춘다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hold as Hd  # noqa: E402

S = Hd.S
EX = Hd.EXITS


def score(r, nmin, floor=0.01, drop_zero=True):
    r = r[r != 0] if drop_zero else r
    if len(r) < nmin:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


def build(D):
    days = Hd.eval_days(D)
    pos = {int(d): i for i, d in enumerate(days)}
    nxt_date = pd.to_datetime(pd.Series(D["next_date"][days]))
    cols, names, trade_mask, exit_date, zero = [], [], [], [], 0
    for W in (60, 90, 120):
        for X in Hd.X_GRID:
            ev = Hd.detect(D, X, W)
            rows = np.array([pos[int(x)] for x in ev["day"]], int)
            for e in EX:
                col = np.zeros(len(days)); tm = np.zeros(len(days), bool)
                r = D["EX"][e][ev["day"]] / ev["p0"] - 1
                zero += int((r == 0).sum())
                col[rows] = r; tm[rows] = True
                ed = np.array(D["dates"][days], dtype="datetime64[ns]").copy()
                if e in ("O1", "C1"):
                    ed = nxt_date.to_numpy(dtype="datetime64[ns]")
                cols.append(col); names.append((W, X, e)); trade_mask.append(tm); exit_date.append(ed)
    return days, np.column_stack(cols), names, np.column_stack(trade_mask), np.column_stack(exit_date), zero


def nm(t):
    return f"W{t[0]}_X{Hd.xs(t[1])}|{t[2]}"


def nonoverlap(D, days, r, tm, e):
    """C1처럼 다음 날 종가에 파는 설정: 들고 있는 동안 온 신호는 건너뛴 순차 복리."""
    out, busy_until = [], -1
    for i in range(len(days)):
        if not tm[i] or i <= busy_until:
            continue
        out.append(r[i])
        busy_until = i + 1 if e == "C1" else i     # C1: 다음 세션 종가까지 보유 → 다음 날 신호 겹침
    return np.array(out)


def main():
    D = Hd.load()
    days, R, names, TM, ED, zero = build(D)
    dates = D["dates"][days]
    ym = dates.year * 100 + dates.month
    out = dict(zero_return_trades=zero)
    # ── 7~9월 1위 → 10~12월
    a = ym <= 202609
    fw = {}
    for nmin in (3, 5):
        sc = np.array([score(R[a, c], nmin) for c in range(R.shape[1])])
        b = int(np.argmax(sc))
        fw[nmin] = dict(pick=nm(names[b]), score=float(sc[b]))
    # 경계 누수: 훈련 끝(9/30) 뒤에 청산되는 거래 빼고 고르기
    Ra = R.copy(); Ra[~(ED <= np.datetime64("2026-09-30"))] = 0
    sc = np.array([score(Ra[a, c], 3) for c in range(R.shape[1])])
    fw["no_leak_nmin3"] = dict(pick=nm(names[int(np.argmax(sc))]))
    out["fwd_pick"] = fw
    # 코드 결과 재현
    m = json.load(open(Hd.RESULTS / "main.json", encoding="utf-8"))
    tr = m["trading"]
    b = [nm(t) for t in names].index(tr["fwd"]["pick"])
    W, X, e = names[b]
    q4 = dates >= "2026-10-01"
    t = R[q4 & TM[:, b], b]
    every = D["EX"][e][days[q4]] / D["O"][days[q4], 0] - 1
    out["fwd_recalc"] = dict(A_trades=int(((R[a, b]) != 0).sum()), A_ret=float(np.prod(1 + R[a, b]) - 1),
                             Q4_trades=int(len(t)), Q4_ret=float(np.prod(1 + t) - 1), Q4_trade=float(t.mean()),
                             Q4_every_open=float(np.prod(1 + every) - 1),
                             Q4_cost={c: float(np.prod(1 + t - 2 * c) - 1) for c in (0.001, 0.0025)},
                             code=tr["fwd"])
    # ── 이동 전방(직전 2개월)
    wf = []
    for cur in (202609, 202610, 202611, 202612):
        lo = (cur - 2) if cur % 100 > 2 else None
        trn = (ym >= lo) & (ym < cur)
        te = ym == cur
        row = dict(month=cur, train_months=sorted(set(ym[trn].tolist())))
        for tag, nmin, M in (("code_nmin3", 3, R), ("nmin5", 5, R)):
            sc = np.array([score(M[trn, c], nmin) for c in range(R.shape[1])])
            bb = int(np.argmax(sc)); r = R[te, bb]
            row[tag] = dict(pick=nm(names[bb]), trades=int((r != 0).sum()), ret=float(np.prod(1 + r) - 1),
                            train_trades=int((M[trn, bb] != 0).sum()))
        # 경계 누수 제거: 훈련 구간 거래 중 청산일이 시험 달에 들어가면 뺌
        first_te = dates[te].min()
        Rl = R.copy(); Rl[ED >= np.datetime64(first_te)] = 0
        sc = np.array([score(Rl[trn, c], 3) for c in range(R.shape[1])])
        bb = int(np.argmax(sc)); r = R[te, bb]
        row["no_leak_nmin3"] = dict(pick=nm(names[bb]), ret=float(np.prod(1 + r) - 1))
        wf.append(row)
    def tot(key):
        return float(np.prod([1 + x[key]["ret"] for x in wf]) - 1)
    out["wf"] = dict(months=wf, total_code=tot("code_nmin3"), total_nmin5=tot("nmin5"), total_noleak=tot("no_leak_nmin3"),
                     code=dict(total=tr["wf"]["total"], q4=tr["wf"]["q4"], picks=[x["pick"] for x in tr["wf"]["months"]]))
    # ── 겹치는 C1 보유: 전 구간 1위(chosen)·이동 전방 C1 달
    ov = {}
    for key in [tr["overfit"]["chosen"]] + [x["code_nmin3"]["pick"] for x in wf if x["code_nmin3"]["pick"].endswith("C1")]:
        c = [nm(t) for t in names].index(key)
        e = names[c][2]
        r_all = R[TM[:, c], c]
        no = nonoverlap(D, days, R[:, c], TM[:, c], e)
        consec = int((TM[1:, c] & TM[:-1, c]).sum())
        ov[key] = dict(trades=int(TM[:, c].sum()), consecutive_day_pairs=consec,
                       compounded_as_code=float(np.prod(1 + r_all) - 1),
                       nonoverlap_trades=int(len(no)), nonoverlap_compounded=float(np.prod(1 + no) - 1),
                       half_capital_each=float(np.prod(1 + r_all / 2) - 1))
    out["overlap"] = ov
    # PBO·DSR 다시
    from gbrc import overfit
    live = np.flatnonzero((R != 0).sum(0) >= 5)
    sc_all = np.array([score(R[:, c], 5) for c in range(R.shape[1])])
    ch = int(np.argmax(sc_all))
    out["overfit_recalc"] = dict(line=overfit.report_line(R[:, live], int(np.flatnonzero(live == ch)[0]), generation=5),
                                 chosen=nm(names[ch]), code=tr["overfit"]["line"])
    # ── 관문 다시 계산
    cells = m["cells"]
    p = np.array([c["stats"]["H2"]["p_sf"] for c in cells], float)
    order = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for r_, i in enumerate(order):
        run = max(run, (n - r_) * p[i]); adj[i] = min(1, run)
    g = dict(G1=0, G2=0, G3=0, G4=0, hold=0, mism=[])
    for c, ph in zip(cells, adj):
        h2, A, Q = c["stats"]["H2"], c["stats"]["A"], c["stats"]["Q4"]
        g1 = h2["E"] > 0 and h2["lo"] > 0 and ph < 0.05
        g2 = A["E"] > 0 and Q["E"] > 0
        g3 = c["step"]["diff"] is not None and c["step"]["diff"] > 0 and c["step"]["lo"] > 0
        g4 = h2["E"] > 0 and all(v["E"] > 0 for v in c["robust"].values())
        for k_, v_ in (("G1", g1), ("G2", g2), ("G3", g3), ("G4", g4)):
            g[k_] += bool(v_)
            if bool(v_) != c[k_]:
                g["mism"].append((c["cell"], k_))
        if abs(ph - c["p_holm"]) > 1e-12:
            g["mism"].append((c["cell"], "holm"))
        g["hold"] += bool(g1 and g2 and g4)
    g["min_raw_p"] = float(p.min()); g["min_holm"] = float(adj.min())
    g["robust_pos_all4"] = [c["cell"] for c in cells if all(v["E"] > 0 for v in c["robust"].values())]
    g["robust_touch_E"] = {c["cell"]: c["robust"]["touch"]["E"] for c in cells}
    out["gates"] = g
    # 부호 뒤집기·부트스트랩·G3를 따로(다른 난수) 몇 칸
    evs = {X: Hd.outcomes(D, Hd.detect(D, X)) for X in (0.01,) + Hd.X_GRID}
    chk = []
    rng = np.random.default_rng(12345)
    for X in (0.02, 0.06, 0.10):
        for e in ("C0", "C1"):
            df = evs[X]; E = df[f"E_{e}"].to_numpy(); wk = df["week"].to_numpy()
            u, inv = np.unique(wk, return_inverse=True)
            s = np.bincount(inv, E); cnt = np.bincount(inv)
            sg = rng.choice([-1.0, 1.0], size=(20000, len(s)))
            p_sf = float(((np.abs(sg @ s) >= abs(s.sum())).sum() + 1) / 20001)
            idx = rng.integers(0, len(u), (5000, len(u)))
            bm = s[idx].sum(1) / cnt[idx].sum(1)
            pr = evs[Hd.X_PREV[X]]; Eb = pr[f"E_{e}"].to_numpy(); wb = pr["week"].to_numpy()
            U = np.union1d(wk, wb)
            sa = pd.Series(E).groupby(wk).sum().reindex(U, fill_value=0).to_numpy()
            ca = pd.Series(E).groupby(wk).size().reindex(U, fill_value=0).to_numpy()
            sb = pd.Series(Eb).groupby(wb).sum().reindex(U, fill_value=0).to_numpy()
            cb = pd.Series(Eb).groupby(wb).size().reindex(U, fill_value=0).to_numpy()
            ix = rng.integers(0, len(U), (5000, len(U)))
            with np.errstate(invalid="ignore", divide="ignore"):
                dd = sa[ix].sum(1) / ca[ix].sum(1) - sb[ix].sum(1) / cb[ix].sum(1)
            dd = dd[np.isfinite(dd)]
            cell = next(c for c in cells if c["cell"] == f"X{Hd.xs(X)}|{e}")
            chk.append(dict(cell=cell["cell"], p_sf_mine=p_sf, p_sf_code=cell["stats"]["H2"]["p_sf"],
                            lo_mine=float(np.quantile(bm, .025)), lo_code=cell["stats"]["H2"]["lo"],
                            E_mine=float(E.mean()), E_code=cell["stats"]["H2"]["E"],
                            step_mine=float(E.mean() - Eb.mean()), step_code=cell["step"]["diff"],
                            step_lo_mine=float(np.quantile(dd, .025)), step_lo_code=cell["step"]["lo"]))
    out["stat_check"] = chk
    json.dump(out, open(HERE / "audit_trading.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
    print(json.dumps(out, default=str, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
