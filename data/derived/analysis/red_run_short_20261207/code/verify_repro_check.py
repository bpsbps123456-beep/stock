"""반박 검증(독립 재현·미래정보) 2단계: verify_repro(독립 코드) 거래와 gates.evaluate 거래를 거래 단위로 맞추고,
독립 코드로 '신호 시각에서 자료를 잘라' 필터·사건 값이 그대로인지 본다(미래정보 점검).
결과: ../results/verify_repro.json, ../results/verify_repro_compare.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json

import numpy as np
import pandas as pd

import verify_repro as V
import gates as G   # 비교 대상(엔진 결과)만 읽는다

OUT = {}
cmp_rows = []
for cid, c in V.CANDS.items():
    mine, nev = V.trades(c)
    gc = dict(pair=c["pair"], size=c["size"], mode="24h", red=c["red"], entry=c["entry"], exec=c["exec"], k=c["k"],
              filt=" & ".join(c["filt"]) if c["filt"] else "ALL", exit=c["exit"])
    rep, tr = G.evaluate(gc)
    mt = mine[mine["taken"]].reset_index(drop=True)
    e = tr[["t_entry", "t_exit", "epx", "ret"]].reset_index(drop=True)
    j = mt.merge(e, on="t_entry", how="outer", suffixes=("_mine", "_eng"), indicator=True)
    j["d_ret"] = j["ret_mine"] - j["ret_eng"]
    j["d_px"] = j["paid"] - j["epx"]
    j["same_exit"] = j["t_exit_mine"] == j["t_exit_eng"]
    both = j[j["_merge"] == "both"]
    OUT[cid] = {"engine_trades": int(len(e)), "mine_trades": int(len(mt)), "matched": int(len(both)),
                "only_mine": int((j["_merge"] == "left_only").sum()), "only_engine": int((j["_merge"] == "right_only").sum()),
                "max_abs_d_ret": float(both["d_ret"].abs().max()) if len(both) else None,
                "max_abs_d_entry_px": float(both["d_px"].abs().max()) if len(both) else None,
                "exit_time_mismatch": int((~both["same_exit"]).sum()),
                "windows_mine": V.report(mine),
                "windows_engine": {w: {k: rep[w][k] for k in ("n", "mean", "compound")} for w in V.WIN},
                "monthly_engine": rep["monthly"]}
    j["cand"] = cid
    cmp_rows.append(j)
    print(cid, {k: v for k, v in OUT[cid].items() if not k.startswith(("windows", "monthly"))}, flush=True)

# ---------------------------------------------------------------- 미래정보 점검(독립 코드, 자르기)
def cut5(b, cut):
    k = b["t"] < cut
    return {x: (v[k] if isinstance(v, np.ndarray) and len(v) == len(k) else v) for x, v in b.items()}


look = {}
for cid, c in V.CANDS.items():
    src, _ = V.PAIRS[c["pair"]]
    S = V.five(src)
    B, ev = V.events(S, c["size"], c["entry"], c["k"])
    full = {f: V.filt_mask(f, B, ev, S) for f in c["filt"]}
    in26 = np.flatnonzero(ev.sd.to_numpy() >= V.sidx("2026-01-02"))
    picks = in26[np.linspace(0, len(in26) - 1, min(60, len(in26))).astype(int)]
    bad_ev, bad_f, checked = 0, {f: 0 for f in c["filt"]}, 0
    for p in picks:
        t = int(ev.t_sig[p])
        St = cut5(S, t)
        Bt, evt = V.events(St, c["size"], c["entry"], c["k"])
        hit = np.flatnonzero(evt.t_sig.to_numpy() == t)
        checked += 1
        if len(hit) != 1:
            bad_ev += 1
            continue
        sub = evt.iloc[hit].reset_index(drop=True)
        for f in c["filt"]:
            v = V.filt_mask(f, Bt, sub, St)[0]
            if bool(v) != bool(full[f][p]):
                bad_f[f] += 1
    look[cid] = {"checked_events": checked, "event_missing_after_cut": bad_ev, "filter_changed_after_cut": bad_f}
    print("lookahead", cid, look[cid], flush=True)

# P1: 엔진 목표 체결 문턱 max(0.0002, 반 호가) vs 반 호가 그대로 — 차이가 거래를 바꾸는지
res = {"compare": OUT, "lookahead_truncation": look}
(V.RES / "verify_repro.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
pd.concat(cmp_rows).to_csv(V.RES / "verify_repro_compare.csv", index=False, encoding="utf-8-sig")
