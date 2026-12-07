"""반박 검증 3 — 탐색 폭 보정(2026-12-07, h2 '7월 이후만'). 엔진·관문 코드는 고치지 않고 읽기만 한다.

줄인 우주(전체 3억 2,290만 → 289,920 조합): SOXL·SOXX→SOXS, 24h, 빨간 봉 co, 크기 20·30·40·60, 진입 close·break,
실행 free·kst (base 32) × k 2~6 × 필터 = 없음 + 계열 원자 301 (=302) × 청산 6(SL0TP8|C2·SL0TP5|C2·SL5TP5|C1·C0·C1·C2).
선별: s1(7~9월) 사건 단위 점수(표준편차 하한 2% t값, n≥15, 평균>0), (pair,size,entry,k,filt) 중복 제거 상위 30.
관문(h2_gates 재구현): ① s1·s2 순차 복리>0 ② s2가 같은 base·청산 아무 봉(월 맞춤) 무작위보다 높음 p≤0.10
  ③ s2 ≥ SOXS 보유 s2(+40.3%)의 절반 ⑤ 비용 2배 s2>0 ⑥ kst판 s2>0 ⑧ 10·11·12월 중 2개 이상 플러스. ④ 봉 경계·⑦ 이웃은 생략.
귀무 1(가짜 진입): base·k 사건을 같은 '월 × 한국 시각(시)' 층의 아무 봉 마감으로 바꿈(필터 값은 그 봉에서 다시 계산).
귀무 2(가짜 필터): 사건은 진짜, 필터 행렬의 행을 (맥락·k) 안에서 함께 무작위 재배치(필터별 켜짐 수·필터 간 상관 보존).
사용: py verify3_searchwidth.py family [reps] [workers]
결과: ../h2/verify3_searchwidth.json(family 키), verify3_searchwidth_reps.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

import combine as C
import engine as E

OUT = E.ROOT / "h2"
PAIRS = ("SOXL>SOXS", "SOXX>SOXS")
SIZES = (20, 30, 40, 60)
ENTRIES = ("close", "break")
EXECS = ("free", "kst")
KS = (2, 3, 4, 5, 6)
EXITS = ("SL0TP8|C2", "SL0TP5|C2", "SL5TP5|C1", "C0", "C1", "C2")
SI = [E.EXIT_NAMES.index(x) for x in EXITS]
S_KEEP = E.session_index("2026-06-15")          # 순차 거래 막힘을 재현하려고 6월 중순부터 둔다
S1A, S1B = E.session_index("2026-07-01"), E.session_index("2026-09-30")
S2A, S2B = E.session_index("2026-10-01"), E.session_index("2026-12-04")
MONTHS = [f"2026-{m:02d}" for m in range(7, 13)]
HOLD_HALF = 0.403 / 2
J1 = dict(pair="SOXX>SOXS", size=30, entry="break", exec="kst", k=2, filt="ma.slope_flip_ema60_j6", exit="SL0TP8|C2")


def mon_idx(sd):
    mo = E.month_of(sd)
    return np.array([MONTHS.index(m) if m in MONTHS else -1 for m in mo], np.int64)


def kst_hour(t):
    return ((np.asarray(t, np.int64) // E.NS_HOUR) + 9) % 24


def pack(ev, R, XT, exe):
    o = np.argsort(ev["t_entry"].to_numpy(), kind="stable")
    ev = ev.iloc[o].reset_index(drop=True)
    sd = ev["sd_entry"].to_numpy().astype(np.int64)
    return dict(t_in=ev["t_entry"].to_numpy().astype(np.int64), t_sig=ev["t_sig"].to_numpy().astype(np.int64),
                k=ev["k"].to_numpy().astype(np.int64), sd=sd, mon=mon_idx(sd), kh=kst_hour(ev["t_sig"].to_numpy()),
                r=np.ascontiguousarray(R[o][:, SI]), xt=np.ascontiguousarray(XT[o][:, SI]),
                hs=E.exec_arrays(exe)["hs"][ev["ej"].to_numpy()], ev=ev)


def _mat(A, names):
    return np.column_stack([np.ones(len(next(iter(A.values()))), bool)] +
                           [np.where(np.isnan(np.asarray(A[n], float)), False, np.asarray(A[n]).astype(bool)) for n in names])


def prep_ps(ps):
    p, s = ps
    mods = C.atom_modules()
    src, exe = E.PAIRS[p]
    out = {"bases": {}, "raw": {}, "all": {}}
    names = None
    for e in ENTRIES:
        raw = E.events(src, s, "24h", "co", e)
        A = C.union_atoms(E.Ctx(p, s, "24h", "co", e, raw), mods)
        names = list(A) if names is None else names
        out["raw"][e] = dict(k=raw["k"].to_numpy().astype(np.int64), sd=raw["sd"].to_numpy().astype(np.int64), G=_mat(A, names))
        pos = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.t_sig.values, raw.k.values]))
        for x in EXECS:
            ev, R, XT = E.exit_matrix(p, s, "24h", "co", e, x)
            keep = ev["sd_entry"].to_numpy() >= S_KEEP
            d = pack(ev[keep].reset_index(drop=True), R[keep], XT[keep], exe)
            d["ridx"] = pos.reindex(pd.MultiIndex.from_arrays([d["ev"].t_sig.values, d["ev"].k.values])).to_numpy().astype(int)
            del d["ev"]
            out["bases"][(e, x)] = d
    for x in EXECS:
        ev, R, XT = E.exit_matrix(p, s, "24h", "co", "all", x)
        sd = ev["sd_entry"].to_numpy()
        keep = (sd >= S1A) & (sd <= S2B)
        d = pack(ev[keep].reset_index(drop=True), R[keep], XT[keep], exe)
        if x == "free":
            d["Gk"] = {}
            for k in KS:
                evk = d["ev"].copy()
                evk["k"] = k
                d["Gk"][k] = _mat(C.union_atoms(E.Ctx(p, s, "24h", "co", "close", evk), mods), names)
        del d["ev"]
        out["all"][x] = d
    out["names"] = ["ALL"] + names
    return ps, out


def prep(workers=4):
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for ps, d in ex.map(prep_ps, [(p, s) for p in PAIRS for s in SIZES]):
            res[ps] = d
            print("prep", ps, f"{time.time() - t0:.0f}s", flush=True)
    return res


# ---------------------------------------------------------------- numba
@njit(cache=True)
def seq_take(t_in, xt, r):
    take = np.zeros(len(t_in), np.bool_)
    free = -1
    for e in range(len(t_in)):
        if np.isnan(r[e]) or xt[e] < 0:
            continue
        if t_in[e] >= free:
            take[e] = True
            free = xt[e]
    return take


@njit(cache=True)
def null_draws(pool, offs, need, t_in, xt, r, n_draw, seed):
    """층별 pool 에서 need 개씩 비복원 추출 → 진입 시각 순 겹치지 않는 순차 복리. pool 은 진입 시각 순 표의 위치."""
    np.random.seed(seed)
    G_ = len(need)
    out = np.empty(n_draw)
    tot = 0
    for g in range(G_):
        tot += min(need[g], offs[g + 1] - offs[g])
    buf = np.empty(tot, np.int64)
    for d in range(n_draw):
        q = 0
        for g in range(G_):
            a, b = offs[g], offs[g + 1]
            sz = b - a
            c = min(need[g], sz)
            tmp = pool[a:b].copy()
            for i in range(c):
                j = i + np.random.randint(sz - i)
                tmp[i], tmp[j] = tmp[j], tmp[i]
                buf[q] = tmp[i]
                q += 1
        idx = np.sort(buf[:q])
        free = -1
        c = 1.0
        for e in idx:
            if np.isnan(r[e]) or xt[e] < 0:
                continue
            if t_in[e] >= free:
                free = xt[e]
                c *= 1 + r[e]
        out[d] = c - 1
    return out


def comp(r):
    return float(np.prod(1 + r) - 1) if len(r) else np.nan


# ---------------------------------------------------------------- 세계
def table(d, rows, G):
    sd = d["sd"][rows]
    return dict(t_in=d["t_in"][rows], xt=d["xt"][rows], r=d["r"][rows], hs=d["hs"][rows], sd=sd, mon=d["mon"][rows],
                s1=(sd >= S1A) & (sd <= S1B), s2=(sd >= S2A) & (sd <= S2B), G=G)


def world_real(D, perm_rng=None):
    """perm_rng 가 있으면 귀무 2: (맥락·k) 안에서 필터 행렬 행을 함께 재배치(6월 중순 이후 사건끼리)."""
    W = {}
    for (p, s), dd in D.items():
        for e in ENTRIES:
            raw = dd["raw"][e]
            G = raw["G"]
            if perm_rng is not None:
                src = np.arange(len(G))
                for k in KS:
                    idx = np.flatnonzero((raw["k"] == k) & (raw["sd"] >= S_KEEP - 2))
                    src[idx] = perm_rng.permutation(idx)
                G = G[src]
            for x in EXECS:
                b = dd["bases"][(e, x)]
                for k in KS:
                    rows = np.flatnonzero(b["k"] == k)
                    W[(p, s, e, x, k)] = table(b, rows, G[b["ridx"][rows]])
    return W


def world_fake_entry(D, rng):
    """귀무 1: 각 base·k 의 7~12월 사건을 같은 (월, 한국 시)의 아무 봉 마감으로 바꾼다(free 표 기준 층·개수).
    kst판은 같은 가짜 봉 중 kst 아무 봉 표에 있는 것(실제 세계에서 kst ⊂ free 인 구조를 그대로 둔다)."""
    W = {}
    for (p, s), dd in D.items():
        af, ak = dd["all"]["free"], dd["all"]["kst"]
        if "_groups" not in af:
            strat = af["mon"] * 24 + af["kh"]
            af["_groups"] = {int(g): np.flatnonzero(strat == g) for g in np.unique(strat)}
            kp = np.searchsorted(ak["t_sig"], af["t_sig"])
            kc = np.clip(kp, 0, len(ak["t_sig"]) - 1)
            af["_kpos"] = np.where((kp < len(ak["t_sig"])) & (ak["t_sig"][kc] == af["t_sig"]), kc, -1)
        groups, kpos = af["_groups"], af["_kpos"]
        for e in ENTRIES:
            b = dd["bases"][(e, "free")]
            for k in KS:
                rows = np.flatnonzero((b["k"] == k) & (b["mon"] >= 0))
                st = b["mon"][rows] * 24 + b["kh"][rows]
                gs, cs = np.unique(st, return_counts=True)
                pick = [rng.choice(groups[int(g)], size=min(int(c), len(groups[int(g)])), replace=False)
                        for g, c in zip(gs, cs) if int(g) in groups]
                idx = np.sort(np.concatenate(pick)) if pick else np.array([], int)
                G = af["Gk"][k][idx]
                W[(p, s, e, "free", k)] = table(af, idx, G)
                kj = kpos[idx]
                okk = kj >= 0
                W[(p, s, e, "kst", k)] = table(ak, kj[okk], G[okk])
    return W


# ---------------------------------------------------------------- 선별·관문
def select(W, top=30):
    best = {}
    for key, T in W.items():
        p, s, e, x, k = key
        h2 = T["s1"] | T["s2"]
        if h2.sum() < 15 or len(T["r"]) < 15:
            continue
        V = (~np.isnan(T["r"])).astype(np.float64)
        Rz = np.where(V > 0, T["r"], 0.0)
        m = T["s1"]
        g = T["G"][m].astype(np.float64)
        cnt, s1, s2 = g.T @ V[m], g.T @ Rz[m], g.T @ (Rz[m] ** 2)
        mean, t = C.tstat(cnt, s1, s2, floor=C.SD_FLOOR)
        t = np.where((cnt >= 15) & (mean > 0) & np.isfinite(t), t, -np.inf)
        si = np.argmax(t, axis=1)
        tv = t[np.arange(len(si)), si]
        for f in np.flatnonzero(np.isfinite(tv)):
            kk = (p, s, e, k, int(f))
            if kk not in best or tv[f] > best[kk][0]:
                best[kk] = (float(tv[f]), x, int(si[f]))
    items = sorted(best.items(), key=lambda q: -q[1][0])[:top]
    return [dict(pair=kk[0], size=kk[1], entry=kk[2], k=kk[3], f=kk[4], exec=v[1], si=v[2], score=v[0]) for kk, v in items]


def seq_of(T, f, si):
    sel = T["G"][:, f]
    t_in, xt, r = T["t_in"][sel], T["xt"][sel, si], T["r"][sel, si]
    take = seq_take(t_in, xt, r)
    return dict(r=r[take], hs=T["hs"][sel][take], s1=T["s1"][sel][take], s2=T["s2"][sel][take], mon=T["mon"][sel][take],
                t_in=t_in[take])


class Pools:
    """관문 ②의 아무 봉 무작위(h2_gates.random_null 과 같은 월 층) 표."""

    def __init__(self, D):
        self.D, self.memo = D, {}

    def get(self, p, s, x, si):
        key = (p, s, x, si)
        if key not in self.memo:
            a = self.D[(p, s)]["all"][x]
            ok = (a["sd"] >= S2A) & (a["sd"] <= S2B) & ~np.isnan(a["r"][:, si])
            self.memo[key] = (a, {m: np.flatnonzero(ok & (a["mon"] == m)) for m in (3, 4, 5)})
        return self.memo[key]


def gate(W, P, c, n_draw=2000, seed=0):
    key = (c["pair"], c["size"], c["entry"], c["exec"], c["k"])
    q = seq_of(W[key], c["f"], c["si"])
    s1c, s2c = comp(q["r"][q["s1"]]), comp(q["r"][q["s2"]])
    mons = [comp(q["r"][q["mon"] == m]) for m in (3, 4, 5)]
    r2 = (1 + q["r"]) * (1 - q["hs"]) ** 2 - 1
    c2x = comp(r2[q["s2"]])
    if c["exec"] == "free":
        kk = (c["pair"], c["size"], c["entry"], "kst", c["k"])
        qk = seq_of(W[kk], c["f"], c["si"]) if kk in W else None
        kst = comp(qk["r"][qk["s2"]]) if qk is not None and qk["s2"].any() else np.nan
    else:
        kst = s2c
    g = {"1_s1s2": bool(q["s1"].any() and q["s2"].any() and s1c > 0 and s2c > 0),
         "3_half_hold": bool(q["s2"].any() and s2c >= HOLD_HALF),
         "5_cost2x": bool(np.nan_to_num(c2x, nan=-1) > 0),
         "6_kst": bool(np.nan_to_num(kst, nan=-1) > 0),
         "8_months": bool(sum(np.nan_to_num(v, nan=0) > 0 for v in mons) >= 2)}
    pval = np.nan
    if all(g.values()):
        a, pos = P.get(c["pair"], c["size"], c["exec"], c["si"])
        need_m = q["mon"][q["s2"]]
        pools, need = [], []
        for m in (3, 4, 5):
            nm = int((need_m == m).sum())
            if nm and len(pos[m]):
                pools.append(pos[m])
                need.append(nm)
        offs = np.r_[0, np.cumsum([len(x) for x in pools])].astype(np.int64)
        pool = np.concatenate(pools).astype(np.int64)
        null = null_draws(pool, offs, np.array(need, np.int64), a["t_in"], np.ascontiguousarray(a["xt"][:, c["si"]]),
                          np.ascontiguousarray(a["r"][:, c["si"]]), n_draw, seed)
        pval = float((null >= s2c).mean())
    g["2_random"] = bool(pval <= 0.10) if np.isfinite(pval) else False
    return all(g.values()), dict(s1=s1c, s2=s2c, n1=int(q["s1"].sum()), n2=int(q["s2"].sum()), months=mons, cost2x=c2x,
                                 kst=kst, null_p=pval, gates=g)


def run_world(W, P, n_draw, seed, names=None):
    out = []
    for i, c in enumerate(select(W)):
        ok, d = gate(W, P, c, n_draw, seed + i)
        out.append({**c, "rank": i + 1, "pass": ok, **({"filt": names[c["f"]]} if names else {}), **d})
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save(key, val):
    path = OUT / "verify3_searchwidth.json"
    prev = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    prev[key] = _clean(val)
    json.dump(prev, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def family(reps=200, workers=4, n_draw_null=500):
    t0 = time.time()
    D = prep(workers)
    names = next(iter(D.values()))["names"]
    P = Pools(D)
    real = run_world(world_real(D), P, 2000, 1, names)
    j1f = names.index(J1["filt"])
    for r in real:
        print(r["rank"], r["pass"], r["pair"], r["size"], r["entry"], r["exec"], r["k"], r["filt"], EXITS[r["si"]],
              "score %.2f s1 %.3f s2 %.3f p %s" % (r["score"], r["s1"], r["s2"], r["null_p"]),
              [k for k, v in r["gates"].items() if not v], flush=True)
    real_pass = [r for r in real if r["pass"]]
    j1_real = [r for r in real if r["pair"] == J1["pair"] and r["size"] == J1["size"] and r["entry"] == J1["entry"]
               and r["k"] == J1["k"] and r["f"] == j1f]
    save("family_real", dict(top30=[{**r, "exit": EXITS[r["si"]]} for r in real],
                             J1_rank=j1_real[0]["rank"] if j1_real else None, n_pass=len(real_pass)))
    rows = []
    for null in ("fake_entry", "perm_filter"):
        rng = np.random.default_rng(777 if null == "fake_entry" else 778)
        for rep in range(reps):
            W = world_fake_entry(D, rng) if null == "fake_entry" else world_real(D, perm_rng=rng)
            res = run_world(W, P, n_draw_null, 10_000 * rep + 1)
            ps = [r for r in res if r["pass"]]
            gate_rate = {g: float(np.mean([r["gates"][g] for r in res])) for g in res[0]["gates"]} if res else {}
            rows.append(dict(null=null, rep=rep, n_pass=len(ps), any_pass=bool(ps),
                             max_s2_pass=max([r["s2"] for r in ps]) if ps else np.nan,
                             top1_score=res[0]["score"] if res else np.nan, top1_s2=res[0]["s2"] if res else np.nan,
                             top30_s2_pos=float(np.mean([np.nan_to_num(r["s2"], nan=-1) > 0 for r in res])) if res else np.nan,
                             **{f"rate_{g}": v for g, v in gate_rate.items()},
                             best_pass=(f"{ps[0]['pair']}|{ps[0]['size']}|{ps[0]['entry']}|{ps[0]['exec']}|k{ps[0]['k']}|"
                                        f"{names[ps[0]['f']]}|{EXITS[ps[0]['si']]}|s1 {ps[0]['s1']:.3f}|s2 {ps[0]['s2']:.3f}")
                             if ps else ""))
            if rep % 10 == 0 or rep == reps - 1:
                df = pd.DataFrame(rows)
                print(null, rep, f"{time.time() - t0:.0f}s", df.groupby("null").any_pass.mean().to_dict(), flush=True)
                df.to_csv(OUT / "verify3_searchwidth_reps.csv", index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verify3_searchwidth_reps.csv", index=False, encoding="utf-8-sig")
    j1s2 = j1_real[0]["s2"] if j1_real else 0.8131
    summ = {}
    for null, g in df.groupby("null"):
        mx = g.max_s2_pass.dropna()
        summ[null] = dict(reps=len(g), p_any_pass=float(g.any_pass.mean()), mean_n_pass=float(g.n_pass.mean()),
                          max_s2_pass_quantiles=dict(zip(("q50", "q90", "q95", "max"),
                                                         [float(np.quantile(mx, q)) for q in (0.5, 0.9, 0.95)] + [float(mx.max())]))
                          if len(mx) else None,
                          p_pass_and_s2_ge_J1=float((g.max_s2_pass.fillna(-9) >= j1s2).mean()),
                          top1_score_q50_q95=[float(np.quantile(g.top1_score, q)) for q in (0.5, 0.95)],
                          top30_s2_pos_mean=float(g.top30_s2_pos.mean()))
    save("family", dict(universe=dict(pairs=PAIRS, sizes=SIZES, mode="24h", red="co", entries=ENTRIES, execs=EXECS, ks=KS,
                                      filters=len(names), exits=EXITS,
                                      combos=len(PAIRS) * len(SIZES) * len(ENTRIES) * len(EXECS) * len(KS) * len(names) * len(EXITS),
                                      gates_used="①②③⑤⑥⑧ (④봉 경계·⑦이웃 생략)", n_draw_null=n_draw_null, n_draw_real=2000),
                        J1_s2_real=j1s2, null=summ, seconds=round(time.time() - t0)))
    print(json.dumps(_clean(summ), ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "family"
    if cmd == "family":
        family(int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 4)


# ---------------------------------------------------------------- (2)(3) 단독 검증
U4 = dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="kst", k=4, filt="ALL", exit="C0")
J1C = dict(pair="SOXX>SOXS", size=30, mode="24h", red="co", entry="break", exec="kst", k=2, filt="ma.slope_flip_ema60_j6",
           exit="SL0TP8|C2")
WINS = {"s1": (S1A, S1B), "s2": (S2A, S2B), "h2": (S1A, S2B)}


def anybar(c, exit_name):
    import scan as S
    evA, RA, XTA = S.load((c["pair"], c["size"], c["mode"], c["red"], "all", c["exec"]))
    si = E.EXIT_NAMES.index(exit_name)
    o = np.argsort(evA["t_entry"].to_numpy(), kind="stable")
    sd = evA["sd_entry"].to_numpy()[o]
    return dict(t_in=evA["t_entry"].to_numpy()[o].astype(np.int64), sd=sd, mon=mon_idx(sd),
                kh=kst_hour(evA["t_sig"].to_numpy()[o]), r=np.ascontiguousarray(RA[o, si]),
                xt=np.ascontiguousarray(XTA[o, si]).astype(np.int64))


def strat_null(A, tr, w, n_draw, seed, by_hour=True):
    a, b = WINS[w]
    sd = tr["sd_entry"].to_numpy()
    m = (sd >= a) & (sd <= b)
    tm = mon_idx(sd[m])
    th = kst_hour(tr["t_sig"].to_numpy()[m])
    st = tm * 24 + th if by_hour else tm
    sa = A["mon"] * 24 + A["kh"] if by_hour else A["mon"]
    ok = (A["sd"] >= a) & (A["sd"] <= b) & ~np.isnan(A["r"]) & (A["xt"] >= 0)
    pools, need = [], []
    short = 0
    for g, c in zip(*np.unique(st, return_counts=True)):
        pp = np.flatnonzero(ok & (sa == g))
        if len(pp) == 0:
            short += int(c)
            continue
        short += max(0, int(c) - len(pp))
        pools.append(pp)
        need.append(int(c))
    offs = np.r_[0, np.cumsum([len(x) for x in pools])].astype(np.int64)
    return null_draws(np.concatenate(pools).astype(np.int64), offs, np.array(need, np.int64), A["t_in"], A["xt"], A["r"],
                      n_draw, seed), short


def single_one(c, label, n_draw=5000, n_boot=10000):
    import h2_gates as H
    rng = np.random.default_rng(20261208)
    q = H.seq(c)
    tr = q["trades"]
    sd = tr["sd_entry"].to_numpy()
    r = tr["ret"].to_numpy()
    out = {"label": label, "combo": c, "windows": {}}
    A = anybar(c, c["exit"])
    for i, w in enumerate(("s1", "s2", "h2")):
        a, b = WINS[w]
        rw = r[(sd >= a) & (sd <= b)]
        real = comp(rw)
        nh, short = strat_null(A, tr, w, n_draw, 100 + i, True)
        nm, _ = strat_null(A, tr, w, n_draw, 200 + i, False)
        bs = np.array([comp(rng.choice(rw, len(rw), replace=True)) for _ in range(n_boot)])
        srt = np.sort(rw)
        out["windows"][w] = dict(n=len(rw), compound=real, mean=float(rw.mean()), n_tp8=int(np.isclose(rw, 0.08, atol=5e-4).sum()),
                                 p_month_hour=float((nh >= real).mean()), null_mh_median=float(np.median(nh)),
                                 null_mh_q90=float(np.quantile(nh, 0.9)), strata_shortfall=short,
                                 p_month_only=float((nm >= real).mean()), null_m_median=float(np.median(nm)),
                                 boot_ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                                 boot_p_le0=float((bs <= 0).mean()),
                                 drop_top2=comp(srt[:-2]) if len(srt) > 2 else np.nan,
                                 drop_top2_mean=float(srt[:-2].mean()) if len(srt) > 2 else np.nan)
    h1 = (sd >= E.session_index("2026-01-02")) & (sd <= E.session_index("2026-06-30"))
    out["h1_regime_risk"] = dict(n=int(h1.sum()), compound=comp(r[h1]))
    out["monthly"] = q["monthly"]
    return out


def single():
    import h2_gates as H
    res = {"J1": single_one(J1C, "J1"), "U4": single_one(U4, "U4")}
    ex = {}
    for x in ("SL0TP8|C2", "SL0TP5|C2", "SL0TP12|C2", "SL0TP8|C1", "SL5TP5|C1", "SL8TP8|C2", "C0", "C1", "C2"):
        q = H.seq({**J1C, "exit": x})
        ex[x] = {w: dict(n=q[w]["n"], compound=q[w]["compound"], mean=q[w]["mean"]) for w in ("s1", "s2", "h2")}
    res["J1_exit_swap"] = ex
    q = H.seq({**J1C, "filt": "ALL"})
    res["J1_no_filter"] = {w: dict(n=q[w]["n"], compound=q[w]["compound"], mean=q[w]["mean"]) for w in ("s1", "s2", "h2")}
    # 아무 봉(SOXX 30분 24h kst) 사건 단위: SL0TP8|C2 평균·+8% 도달 비율, 같은 창의 J1 사건 단위와 비교
    A = anybar(J1C, "SL0TP8|C2")
    ab = {}
    for w, (a, b) in WINS.items():
        m = (A["sd"] >= a) & (A["sd"] <= b) & ~np.isnan(A["r"])
        ab[w] = dict(n=int(m.sum()), mean=float(A["r"][m].mean()), tp8_rate=float(np.isclose(A["r"][m], 0.08, atol=5e-4).mean()),
                     kst_hours_only=True)
    res["anybar_SL0TP8C2_event"] = ab
    for w in ("s1", "s2", "h2"):
        res["J1"]["windows"][w]["anybar_SL0TP8C2_median_same_count"] = res["J1"]["windows"][w]["null_mh_median"]
    save("single", res)
    print(json.dumps(_clean(res), ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "single":
    single()


# ---------------------------------------------------------------- 관문 ⑦(이웃) 추가판: 귀무 통과 후보에 이웃(크기 한 칸·k ±1) 절반 이상 s2>0
def nb_gate(W, c):
    i = E.SIZES.index(c["size"])
    keys = [(c["pair"], E.SIZES[j], c["entry"], c["exec"], c["k"]) for j in (i - 1, i + 1) if 0 <= j < len(E.SIZES)]
    keys += [(c["pair"], c["size"], c["entry"], c["exec"], k) for k in (c["k"] - 1, c["k"] + 1) if 2 <= k <= E.KMAX]
    vals = []
    for kk in keys:
        if kk not in W:          # 줄인 우주 밖(크기 80) 이웃은 건너뜀 — 귀무에 유리한 쪽
            continue
        q = seq_of(W[kk], c["f"], c["si"])
        vals.append(comp(q["r"][q["s2"]]) if q["s2"].any() else np.nan)
    return bool(vals) and float(np.mean([np.nan_to_num(v, nan=-1) > 0 for v in vals])) >= 0.5, vals


def family7(reps=200, workers=4, n_draw_null=500):
    t0 = time.time()
    D = prep(workers)
    names = next(iter(D.values()))["names"]
    P = Pools(D)
    Wr = world_real(D)
    real = run_world(Wr, P, 2000, 1, names)
    real7 = [(r["rank"], r["filt"], nb_gate(Wr, r)) for r in real if r["pass"]]
    print("real passers with ⑦:", real7, flush=True)
    rows = []
    for null in ("fake_entry", "perm_filter"):
        rng = np.random.default_rng(877 if null == "fake_entry" else 878)
        for rep in range(reps):
            W = world_fake_entry(D, rng) if null == "fake_entry" else world_real(D, perm_rng=rng)
            res = run_world(W, P, n_draw_null, 10_000 * rep + 7)
            ps = [r for r in res if r["pass"] and nb_gate(W, r)[0]]
            rows.append(dict(null=null, rep=rep, any_pass7=bool(ps), n_pass7=len(ps),
                             max_s2_pass7=max([r["s2"] for r in ps]) if ps else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verify3_searchwidth_reps7.csv", index=False, encoding="utf-8-sig")
    summ = {n: dict(reps=len(g), p_any_pass7=float(g.any_pass7.mean()),
                    p_pass7_s2_ge_J1=float((g.max_s2_pass7.fillna(-9) >= 0.8131).mean()),
                    max_s2_pass7_q50=float(g.max_s2_pass7.median())) for n, g in df.groupby("null")}
    save("family_with_gate7", dict(real_passers_gate7=[[a, b, c[0], c[1]] for a, b, c in real7], null=summ,
                                   note="①②③⑤⑥⑦⑧, ④봉 경계만 생략. 크기 80 이웃은 줄인 우주 밖이라 건너뜀", seconds=round(time.time() - t0)))
    print(json.dumps(_clean(summ), ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "family7":
    family7(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
