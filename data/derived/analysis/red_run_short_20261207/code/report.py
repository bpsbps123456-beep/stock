"""보고서 표(2026-12-07): combine 결과를 겹치지 않는 순차 거래로 다시 재서 월별·누적 수익률과 관문을 만든다.

1) 고정 분할: combine_<우주>_top 의 h1 1위·상위 20 → h2·q4·월별(순차)
2) 이동 전방: combine_<우주>_walkforward 의 달마다 고른 조합을 그 달 진입 거래에만 적용 → 월별·누적
3) 사용자 본안: results/report_config.json 의 literal 조합들(필터 없음·EMA60 깨기·거래량·RSI·주봉·기울기 등)
4) 관문: 상위 후보(우주별 h1 상위 N, 중복 제거)에 gates.gate
결과: ../results/report_tables.json, report_trades_<이름>.csv
사용: py report.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # 여러 프로세스 동시 실행 때 BLAS 스레드 경합 방지(계열 에이전트 보고)

import json

import numpy as np
import pandas as pd

import engine as E
import gates as G

OUT = E.RESULTS


def pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x) * 100, 2)


def summary(rep):
    s = {w: {"n": rep[w]["n"], "compound%": pct(rep[w]["compound"]), "mean%": pct(rep[w]["mean"]),
             "win": None if np.isnan(rep[w]["win"]) else round(rep[w]["win"], 3),
             "t": None if np.isnan(rep[w]["t"]) else round(rep[w]["t"], 2)}
         for w in ("y2026", "h1", "h2", "q4", "aux2025")}
    s["monthly%"] = {k: pct(v) for k, v in rep["monthly"].items()}
    s["monthly_n"] = rep["monthly_n"]
    return s


def combo_cols(c):
    return {k: (int(c[k]) if k in ("size", "k") else c[k]) for k in ("pair", "size", "mode", "red", "entry", "exec", "k", "filt", "exit")}


def fixed_split(universe, top_n=20):
    top = pd.read_parquet(OUT / f"combine_{universe}_top.parquet").head(top_n)
    rows = []
    for _, row in top.iterrows():
        c = combo_cols(row)
        rep, _ = G.evaluate(c)
        rows.append({**c, "h1_event_t": round(float(row["h1_t"]), 2), "h1_event_n": int(row["h1_n"]),
                     "h2_event_mean%": pct(row["h2_mean"]), "seq": summary(rep)})
    return rows


def walk_forward(universe, which="trailing3"):
    wf = json.load(open(OUT / f"combine_{universe}_walkforward.json", encoding="utf-8"))[which]
    months, chain = {}, []
    for mm, c in wf.items():
        if c is None:
            months[mm] = {"pick": None, "ret%": 0.0, "n": 0}
            continue
        cc = combo_cols(c)
        rep, trades = G.evaluate(cc)
        tm = E.month_of(trades["sd_entry"].to_numpy())
        r = trades["ret"].to_numpy()[tm == mm]
        ret = float(np.prod(1 + r) - 1) if len(r) else 0.0
        months[mm] = {"pick": cc, "lookback_t": round(c["t"], 2), "lookback_n": c["lb_n"], "ret%": pct(ret), "n": int(len(r))}
        chain.append(ret)
    cum = float(np.prod(1 + np.array(chain)) - 1) if chain else 0.0
    q4 = [months[m]["ret%"] / 100 for m in ("2026-09", "2026-10", "2026-11", "2026-12") if m in months]
    return {"months": months, "cumulative%": pct(cum), "q4_cumulative%": pct(float(np.prod(1 + np.array(q4)) - 1))}


def literal(config):
    rows = []
    for item in config.get("literal", []):
        c = combo_cols(item)
        rep, trades = G.evaluate(c)
        trades.assign(t_entry_et=pd.to_datetime(trades.t_entry, utc=True).dt.tz_convert(E.ET),
                      t_exit_et=pd.to_datetime(trades.t_exit, utc=True).dt.tz_convert(E.ET)) \
            .to_csv(OUT / f"report_trades_{item['name']}.csv", index=False, encoding="utf-8-sig")
        ok, d, _, _ = G.gate(c)
        rows.append({"name": item["name"], "label": item.get("label", ""), **c, "seq": summary(rep),
                     "pass": ok, "gates": d["gates"], "detail": {k: v for k, v in d.items() if k != "gates"}})
    return rows


def gate_candidates(universe, n=40):
    top = pd.read_parquet(OUT / f"combine_{universe}_top.parquet")
    seen, rows = set(), []
    for _, c in top.iterrows():
        key = (c["pair"], c["size"], c["mode"], c["entry"], c["k"], c["filt"])
        if key in seen:
            continue
        seen.add(key)
        cc = combo_cols(c)
        ok, d, rep, _ = G.gate(cc)
        rows.append({**cc, "h1_t": round(float(c["h1_t"]), 2), "pass": ok,
                     "gates": d["gates"], "detail": {k: v for k, v in d.items() if k != "gates"}, "seq": summary(rep)})
        if len(rows) >= n:
            break
    return rows


def default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    cfg_path = OUT / "report_config.json"
    cfg = json.load(open(cfg_path, encoding="utf-8")) if cfg_path.exists() else {}
    res = {"literal": literal(cfg)}
    for u in ("focus", "wide"):
        if (OUT / f"combine_{u}_top.parquet").exists():
            res[f"{u}_fixed_split"] = fixed_split(u)
            res[f"{u}_walkforward_trailing3"] = walk_forward(u, "trailing3")
            res[f"{u}_walkforward_expanding"] = walk_forward(u, "expanding")
            res[f"{u}_gates"] = gate_candidates(u, n=cfg.get("gate_n", 40))
            print(u, "done", flush=True)
    json.dump(res, open(OUT / "report_tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=default)
    print("report_tables.json", flush=True)
