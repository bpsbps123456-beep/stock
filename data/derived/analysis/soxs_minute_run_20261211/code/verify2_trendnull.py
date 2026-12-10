"""사후 검증(2026-12-11): 전 관문 통과 9설정의 1분 되돌림 방아쇠가 상위 분봉 추세 상태 이상을 더하는가.

- 상태 맞춤 무작위: 설정의 상태 원자(sb·sc)와 맥락(ctx)이 참인 실행 1분봉 중에서만, 실제 사건의 (월 × 한국 시각) 칸 수만큼
  뽑아 같은 청산·순차로 200회. 실제 누적·평균의 백분위.
- 느슨한 무작위(기존 rand_null과 같은 풀: 한국 08~24시 진입 가능 모든 분)도 같은 방식으로 평균까지 다시 잰다.
- 상태만 변형: 상태 원자 자체의 사건을 방아쇠로(나머지 상태·맥락 유지), 상태 참인 모든 분 진입(순차), 방아쇠만(상태 없음),
  아무 분 진입(순차). 비용 0%.
출력: ../verify/verify2_trendnull.json
"""
import json
import zlib

import numpy as np
import pandas as pd

import engine as E
import finalists as F

DRAWS = 200
WINS = ("Q3", "Q4", "H1")
KEYS = [("A100", 8), ("B50", 3), ("B50", 4), ("B50", 5), ("B50", 9), ("B50", 16), ("B50", 19), ("Bcum", 5), ("Bcum", 8)]


def st(r):
    s = E.stats(np.asarray(r, float))
    return dict(n=int(s["n"]), mean=None if not np.isfinite(s["mean"]) else float(s["mean"]), cum=float(s["cum"]))


def state_mask(sp, ns):
    """시각 ns(실행 1분봉 시작)에 상태 원자·맥락이 모두 참인가."""
    B, S, EV = F.bars((0, 0, 0))
    ok = np.ones(len(ns), bool)
    for g in (sp["sb"], sp["sc"]):
        if g >= 0:
            tg, ag = divmod(g, E.NA)
            ok &= E.asof_states(B[E.TFS[tg]], S[E.TFS[tg]][:, [ag]], ns)[:, 0]
    if sp["ctx"]:
        cl, below = F.REG
        ci = np.searchsorted(cl, ns, "right") - 1
        blw = np.where(ci >= 0, below[np.maximum(ci, 0)], False)
        ok &= blw if sp["ctx"] == 1 else ~blw
    return ok


def null_draws(sp, lo, hi, j, cand, tag):
    """cand(풀 안 위치 bool) 중 실제 사건 칸 분포대로 뽑기 → (누적, 평균, 빠진 사건 수)."""
    elig, r, x, cell = F.pool(sp["side"], lo, hi)
    m = E.load_1m(E.EXEC[sp["side"]])
    want = m["month"][j] * 24 + m["khour"][j]
    idx = np.flatnonzero(cand)
    cs_all = cell[idx]
    order = np.argsort(cs_all, kind="stable")
    cs = cs_all[order]
    rng = np.random.default_rng(zlib.crc32(f"{F.describe(sp)}|{lo}|{hi}|{tag}".encode()))
    uc, cnt = np.unique(want, return_counts=True)
    spans = []
    dropped = 0
    for c, n in zip(uc, cnt):
        a, b = np.searchsorted(cs, c, "left"), np.searchsorted(cs, c, "right")
        if b > a:
            spans.append((a, b, n))
        else:
            dropped += int(n)
    Xrow = x[sp["x"]].astype(np.int64)
    cum, mean = np.empty(DRAWS), np.full(DRAWS, np.nan)
    for d in range(DRAWS):
        if not spans:
            cum[d] = 0.0
            continue
        q = np.sort(np.concatenate([idx[order[a + rng.integers(0, b - a, n)]] for a, b, n in spans]))
        took = F.seq(elig[q].astype(np.int64), q.astype(np.int64), Xrow)
        rr = r[sp["x"], q[took]].astype(float)
        cum[d] = np.prod(1 + rr) - 1
        mean[d] = rr.mean() if len(rr) else np.nan
    return cum, mean, dropped


def pct(null, v):
    null = null[np.isfinite(null)]
    if v is None or not len(null):
        return None
    return float((null < v).mean() * 100 + (null == v).mean() * 50)


def summ(null):
    f = null[np.isfinite(null)]
    return dict(p10=float(np.percentile(f, 10)), med=float(np.median(f)), p90=float(np.percentile(f, 90))) if len(f) else None


def seq_all(sp, lo, hi, cand):
    """cand 분 모두를 진입 후보로 순차."""
    elig, r, x, cell = F.pool(sp["side"], lo, hi)
    q = np.flatnonzero(cand)
    took = F.seq(elig[q].astype(np.int64), q.astype(np.int64), x[sp["x"]].astype(np.int64))
    return st(r[sp["x"], q[took]])


def main():
    g = pd.read_csv(E.RESULTS / "gates_sens.csv")
    out = dict(note="사후 검증. 비용 0%. 상태 맞춤 무작위 = 상태 원자(sb·sc)·맥락 참인 분만, 실제 사건의 월×한국시각 칸 수만큼 "
                    "복원추출, 같은 청산·순차, 200회. 상태는 실행 봉 시작 시각까지 마감된 봉 기준(방아쇠와 같은 as-of 규칙).",
               draws=DRAWS, configs=[])
    for key, rank in KEYS:
        row = g[(g.score_key == key) & (g["rank"] == rank)].iloc[0]
        sp = F.spec_from_id(int(row["id"]))
        name = F.describe(sp)
        rec = dict(key=f"{key}#{rank}", id=int(row["id"]), spec=name, windows={})
        states = [s for s in (sp["sb"], sp["sc"]) if s >= 0]
        for w in WINS:
            lo, hi = F.W[w]
            elig, r, x, cell = F.pool(sp["side"], lo, hi)
            m = E.load_1m(E.EXEC[sp["side"]])
            _, j = F.events(sp, (0, 0, 0), lo, hi)
            act = st(F.trades_from_entries(sp["side"], sp["x"], j)["ret"].to_numpy())
            smask = state_mask(sp, m["ns"][elig])
            jm = state_mask(sp, m["ns"][j]) if len(j) else np.zeros(0, bool)
            ent = dict(actual=act, raw_events=int(len(j)), events_state_true_at_entry=int(jm.sum()),
                       pool_minutes=int(len(elig)), state_true_minutes=int(smask.sum()))
            for tag, cand in (("loose", np.ones(len(elig), bool)), ("state", smask)):
                if len(j) == 0:
                    ent[f"null_{tag}"] = None
                    continue
                nc, nm, dr = null_draws(sp, lo, hi, j, cand, tag)
                ent[f"null_{tag}"] = dict(pct_cum=pct(nc, act["cum"]), pct_mean=pct(nm, act["mean"]),
                                          cum=summ(nc), mean=summ(nm), dropped_events=dr)
            ent["state_any_minute_seq"] = seq_all(sp, lo, hi, smask)
            ent["any_minute_seq"] = seq_all(sp, lo, hi, np.ones(len(elig), bool))
            so = {}
            for k, s in enumerate(states):
                other = [t for t in states if t != s]
                v = dict(sp, a=s, sb=other[0] if other else -1, sc=-1)
                so[F.describe(v)] = st(F.sim(v, lo=lo, hi=hi)["ret"].to_numpy())
            ent["state_trigger_variants"] = so
            v = dict(sp, sb=-1, sc=-1)
            ent["trigger_only_no_state"] = {F.describe(v): st(F.sim(v, lo=lo, hi=hi)["ret"].to_numpy())}
            rec["windows"][w] = ent
            ns_ = ent.get("null_state") or {}
            print(rec["key"], w, act, "state pct", ns_.get("pct_cum"), ns_.get("pct_mean"),
                  "loose pct", (ent.get("null_loose") or {}).get("pct_cum"), flush=True)
        out["configs"].append(rec)
    summary = []
    for rec in out["configs"]:
        for w in ("Q4", "Q3"):
            e = rec["windows"][w]
            ns_ = e["null_state"] or {}
            summary.append(dict(key=rec["key"], window=w, pct_cum_state=ns_.get("pct_cum"), pct_mean_state=ns_.get("pct_mean"),
                                above90_cum=(ns_.get("pct_cum") or 0) >= 90, above90_mean=(ns_.get("pct_mean") or 0) >= 90))
    out["summary"] = summary
    out["q4_above90_cum"] = int(sum(s["above90_cum"] for s in summary if s["window"] == "Q4"))
    out["q4_above90_mean"] = int(sum(s["above90_mean"] for s in summary if s["window"] == "Q4"))
    out["q3_above90_cum"] = int(sum(s["above90_cum"] for s in summary if s["window"] == "Q3"))
    out["q3_above90_mean"] = int(sum(s["above90_mean"] for s in summary if s["window"] == "Q3"))
    p = E.ROOT / "verify" / "verify2_trendnull.json"
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("saved", p, {k: out[k] for k in out if k.startswith("q")})


if __name__ == "__main__":
    main()
