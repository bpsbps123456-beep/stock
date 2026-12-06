"""반박 검증(독립 재현) 3단계: 독립 코드로 취약성 확인 — 최고 거래 1·2개 빼기, 진입 5분 늦추기, 창별 t.
결과: ../results/verify_repro_extra.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json

import numpy as np

import verify_repro as V

_orig_events = V.events


def delayed(mins):
    def ev(*a, **kw):
        B, e = _orig_events(*a, **kw)
        e = e.copy()
        e["t_sig"] = e["t_sig"] + mins * V.MIN
        return B, e
    return ev


def win_stats(T, w):
    a, b = V.WIN[w]
    tk = T[T["taken"] & (T.sd_entry >= V.sidx(a)) & (T.sd_entry <= V.sidx(b))]
    r = np.sort(tk.ret.to_numpy())[::-1]
    s = V.stats(r)
    s["compound_minus_best1"] = float(np.prod(1 + r[1:]) - 1) if len(r) > 1 else None
    s["compound_minus_best2"] = float(np.prod(1 + r[2:]) - 1) if len(r) > 2 else None
    return s


out = {}
for cid, c in V.CANDS.items():
    res = {}
    for lag in (0, 5, 10):
        V.events = delayed(lag) if lag else _orig_events
        T, _ = V.trades(c)
        res[f"lag{lag}"] = {w: win_stats(T, w) for w in ("y2026", "h1", "h2", "q4")}
    V.events = _orig_events
    out[cid] = res
    print(cid, {k: {w: (v[w]["n"], round(v[w].get("mean", np.nan), 4), round(v[w].get("compound", np.nan), 3),
                        None if v[w].get("t") is None else round(v[w]["t"], 2),
                        None if v[w].get("compound_minus_best2") is None else round(v[w]["compound_minus_best2"], 3))
                    for w in v} for k, v in res.items()}, flush=True)
(V.RES / "verify_repro_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
