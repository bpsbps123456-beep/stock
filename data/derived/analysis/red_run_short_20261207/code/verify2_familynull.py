"""반박 검증(탐색 폭 보정, 2026-12-07) — 대전제 사용자 초점 표 14,400변형 → 2026 상위 12 → 8관문 선택 절차 전체를 귀무 세계에서 다시 돌린다.

(1a) 가짜 전제: 신호 시각을 세션 단위로 D 거래일 원형 이동(2025-09-02~2026-12-04, 318세션)한 시각에서 60개 전제를 잰다.
     → 전제의 켜진 날 수·연속 구간 길이·60개 전제 사이 상관은 그대로, 시장 국면과의 정렬만 깨진다. 보유 대조(②)도 같은 D로 이동.
     8관문 모두(⑤ 봉 경계 +10/+20/+30분 포함 — 이동한 봉 사건표를 미리 만들어 같은 D로 잰다). ③ 무작위는 2,000회(원본과 같음).
(1b) 가짜 진입: 전제는 진짜, 사건(base·k별 개수)을 같은 '월 × 한국 시각(시)' 층의 아무 40분봉 마감으로 바꾼다. ⑤는 제외.
결과: ../regime/verify2_familynull.json, verify2_familynull_reps.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

import atoms_regime as AR
import engine as E
import gates as G
import scan as S

OUT = E.ROOT / "regime"
PAIRS = ("SOXL>SOXS", "SOXX>SOXS")
ENTRIES = ("close", "break")
EXECS = ("free", "kst")
KS = (2, 3, 4, 5, 6)
EXITS = ("C0", "C1", "C2", "K_NEXT", "SL0TP5|C2", "SL5TP5|C1")
SI = [E.EXIT_NAMES.index(x) for x in EXITS]
NAMES = AR.NAMES
_, _, _, ENDS = E.calendar()
S0, S1 = E.session_index("2025-09-02"), E.session_index("2026-12-04")
L = S1 - S0 + 1
BASES = [(p, e, x) for p in PAIRS for e in ENTRIES for x in EXECS]
MONTHS26 = [f"2026-{m:02d}" for m in range(1, 13)]


def shift_t(t, sd, D):
    sd2 = S0 + (sd - S0 + D) % L
    return t + ENDS[sd2] - ENDS[sd]


class Data:
    """한 base 의 사건표(진입 시각 순 정렬)와 6개 청산 열."""

    def __init__(self, ev, R, XT, exe):
        o = np.argsort(ev["t_entry"].to_numpy(), kind="stable")
        ev = ev.iloc[o].reset_index(drop=True)
        self.ev = ev
        self.R = np.ascontiguousarray(R[o][:, SI])
        self.XT = np.ascontiguousarray(XT[o][:, SI])
        self.t_in = ev["t_entry"].to_numpy().astype(np.int64)
        self.t_sig = ev["t_sig"].to_numpy().astype(np.int64)
        self.sd = ev["sd"].to_numpy().astype(np.int64)
        self.k = ev["k"].to_numpy().astype(np.int64)
        sde = ev["sd_entry"].to_numpy()
        self.w26 = E.window_mask(sde, "y2026")
        self.wq4 = E.window_mask(sde, "q4")
        self.wh1 = E.window_mask(sde, "h1")
        self.wh2 = E.window_mask(sde, "h2")
        self.w25 = E.window_mask(sde, "aux2025")
        mo = E.month_of(sde)
        self.month = np.array([MONTHS26.index(m) if m in MONTHS26 else -1 for m in mo], np.int64)
        self.kh = ((self.t_sig // E.NS_HOUR) + 9) % 24
        self.hs = E.exec_arrays(exe)["hs"][ev["ej"].to_numpy()]

    def masks(self, D=0, t=None):
        tt = shift_t(self.t_sig, self.sd, D) if t is None else t
        m = AR.regime_masks(tt)
        return np.ascontiguousarray(np.stack([m[n] for n in NAMES]))


def load(p, e, x, offset=0):
    G.set_offset(offset)
    ev, R, XT = S.load((p, 40, "24h", "co", e, x))
    d = Data(ev, R, XT, E.PAIRS[p][1])
    return d


# ---------------------------------------------------------------- numba 핵심
@njit(cache=True)
def table_kernel(t_in, XT, R, kk, M, w26, wq4):
    F, n = M.shape
    Sx = R.shape[1]
    out = np.zeros((F, 5, Sx, 4))
    for f in range(F):
        for ki in range(5):
            k = ki + 2
            for s in range(Sx):
                free = -1
                c26 = 1.0
                n26 = 0
                cq = 1.0
                nq = 0
                for e in range(n):
                    if not M[f, e] or kk[e] != k:
                        continue
                    r = R[e, s]
                    if np.isnan(r) or XT[e, s] < 0:
                        continue
                    if t_in[e] >= free:
                        free = XT[e, s]
                        if w26[e]:
                            c26 *= 1 + r
                            n26 += 1
                        if wq4[e]:
                            cq *= 1 + r
                            nq += 1
                out[f, ki, s, 0] = c26 - 1
                out[f, ki, s, 1] = n26
                out[f, ki, s, 2] = cq - 1
                out[f, ki, s, 3] = nq
    return out


@njit(cache=True)
def seq_take(t_in, xt, r, sel):
    take = np.zeros(len(t_in), np.bool_)
    free = -1
    for e in range(len(t_in)):
        if not sel[e] or np.isnan(r[e]) or xt[e] < 0:
            continue
        if t_in[e] >= free:
            take[e] = True
            free = xt[e]
    return take


@njit(cache=True)
def null_draws(pool, offs, need, t_in, xt, r, n_draw, seed):
    """pool: 층별로 이어 붙인 사건 위치(진입 시각 순), offs[g]~offs[g+1], need[g] 개씩 비복원 추출 → 순차 복리."""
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
        c26 = 1.0
        for e in idx:
            if np.isnan(r[e]) or xt[e] < 0:
                continue
            if t_in[e] >= free:
                free = xt[e]
                c26 *= 1 + r[e]
        out[d] = c26 - 1
    return out


# ---------------------------------------------------------------- 보유 대조(가짜 전제용)
class Hold:
    def __init__(self):
        d = AR.soxx_daily()
        px = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXS"].dropna()
        px.index = pd.to_datetime(pd.Index(px.index).astype(str))
        days = E.calendar()[0]
        self.sess = np.searchsorted(days, px.index.values.astype("datetime64[D]"))
        self.ret = px.pct_change().fillna(0.0).to_numpy()
        monthly = E.load_monthly_costs().get("SOXS", {}).get("regular", {})
        base = E.load_costs()["SOXS"]["regular"]
        self.hs = np.array([monthly.get(x.strftime("%Y-%m"), base) for x in px.index])
        a, b = pd.Timestamp(E.WINDOWS["y2026"][0]), pd.Timestamp(E.WINDOWS["y2026"][1])
        self.w26 = (px.index >= a) & (px.index <= b)
        self.on = {}
        for kind in AR.KINDS:
            for n in AR.NS:
                m = d["ma"][(kind, n)]
                on = pd.Series(d["close"] < m, index=d["dates"]) & pd.Series(~np.isnan(m), index=d["dates"])
                for trig in ("close", "close2"):
                    o = on & on.shift(1, fill_value=False) if trig == "close2" else on
                    self.on[f"{kind}{n}.{trig}"] = o.reindex(px.index).fillna(False).astype(bool).to_numpy()
        self.pos = {s: i for i, s in enumerate(self.sess)}

    def y2026(self, key, D=0):
        on = self.on[key]
        if D:
            src = np.arange(len(on))
            inw = (self.sess >= S0) & (self.sess <= S1)
            s2 = S0 + (self.sess[inw] - S0 + D) % L
            src[inw] = [self.pos.get(s, i) for s, i in zip(s2, np.flatnonzero(inw))]
            on = on[src]
        held = np.r_[False, on[:-1]]
        r = np.where(held, self.ret, 0.0)
        sw = np.r_[False, on[1:] != on[:-1]]
        r = (1 + r) * (1 - np.where(sw, self.hs, 0.0)) - 1
        return float(np.prod(1 + r[self.w26]) - 1)


# ---------------------------------------------------------------- 표·선택·관문
def build_table(datas, masks):
    rows = []
    for bi, (p, e, x) in enumerate(BASES):
        d = datas[bi]
        T = table_kernel(d.t_in, d.XT, d.R, d.k, masks[bi], d.w26, d.wq4)
        F = len(NAMES)
        fi, ki, si = np.meshgrid(np.arange(F), np.arange(5), np.arange(len(EXITS)), indexing="ij")
        rows.append(pd.DataFrame({"bi": bi, "fi": fi.ravel(), "k": ki.ravel() + 2, "si": si.ravel(),
                                  "y": T[..., 0].ravel(), "n": T[..., 1].ravel(), "q4": T[..., 2].ravel(),
                                  "nq": T[..., 3].ravel()}))
    t = pd.concat(rows, ignore_index=True)
    t["pair"] = [BASES[b][0] for b in t.bi]
    t["entry"] = [BASES[b][1] for b in t.bi]
    t["exec"] = [BASES[b][2] for b in t.bi]
    return t


def select(t):
    v = t[(t.y > 0) & (t.nq > 0) & (t.q4 > 0) & (t.n >= 15)].sort_values("y", ascending=False, kind="stable")
    return v.drop_duplicates(["pair", "entry", "k", "fi"]).head(12)


def neighbor_idx(fi):
    _, kn, trig = NAMES[fi].split(".")
    kind, n = kn[:3], int(kn[3:])
    i = AR.NS.index(n)
    return [NAMES.index(f"reg.{kind}{AR.NS[j]}.{trig}") for j in (i - 1, i + 1) if 0 <= j < len(AR.NS)]


def cand_seq(d, M, fi, k, si, cost_mult=1.0):
    sel = M[fi] & (d.k == k)
    r = d.R[:, si].copy()
    if cost_mult != 1.0:
        r = (1 + r) * (1 - (cost_mult - 1) * d.hs) ** 2 - 1
    take = seq_take(d.t_in, d.XT[:, si], r, sel)
    return take, r


def comp(r):
    return float(np.prod(1 + r) - 1) if len(r) else np.nan


def null_p(alld, Mall, fi, si, d, take, obs, n_draw, seed):
    """③: 같은 전제 안 아무 봉을 거래와 같은 달 분포·개수로 뽑은 순차 2026 복리."""
    r = alld.R[:, si]
    ok = Mall[fi] & alld.w26 & ~np.isnan(r)
    tm = d.month[take & d.w26]
    need_m = pd.Series(tm).value_counts()
    pools, need = [], []
    for m, c in need_m.items():
        idx = np.flatnonzero(ok & (alld.month == m))
        if len(idx):
            pools.append(idx)
            need.append(c)
    if not pools:
        return np.nan, np.nan
    offs = np.r_[0, np.cumsum([len(x) for x in pools])].astype(np.int64)
    nd = null_draws(np.concatenate(pools).astype(np.int64), offs, np.array(need, np.int64), alld.t_in, alld.XT[:, si], r,
                    n_draw, seed)
    return float(np.median(nd)), float((nd >= obs).mean())


def run_gates(t, picks, datas, masks, alls, mall, hold, D, off_datas=None, off_masks_fn=None, n_draw=2000, seed=0):
    res = []
    tix = t.set_index(["bi", "fi", "k", "si"])
    for c in picks.itertuples():
        bi, fi, k, si = int(c.bi), int(c.fi), int(c.k), int(c.si)
        d, M = datas[bi], masks[bi]
        take, r = cand_seq(d, M, fi, k, si)
        g = {}
        y = comp(r[take & d.w26])
        q4 = comp(r[take & d.wq4])
        g["g1"] = bool(y > 0 and (take & d.wq4).sum() > 0 and q4 > 0)
        hk = NAMES[fi].replace("reg.", "").replace(".live", ".close")
        hv = hold.y2026(hk, D)
        g["g2"] = bool(y > hv)
        ai = PAIRS.index(c.pair) * 2 + EXECS.index(c.exec)
        med, p = null_p(alls[ai], mall[ai], fi, si, d, take, y, n_draw, seed + bi * 1000 + fi * 10 + k)
        g["g3"] = bool(p <= 0.10)
        nb = [tix.loc[(bi, j, k, si), "y"] for j in neighbor_idx(fi)]
        g["g4"] = bool(np.mean([v > 0 for v in nb]) >= 0.5)
        if off_datas is not None:
            offv = []
            for off in (10, 20, 30):
                od = off_datas[(off, bi)]
                tk, rr = cand_seq(od, off_masks_fn(off, bi), fi, k, si)
                offv.append(comp(rr[tk & od.w26]))
            g["g5"] = bool(all(np.nan_to_num(v, nan=-1) > 0 for v in offv))
        else:
            offv = None
        tk2, r2 = cand_seq(d, M, fi, k, si, cost_mult=2.0)
        g["g6"] = bool(comp(r2[tk2 & d.w26]) > 0)
        kbi = BASES.index((c.pair, c.entry, "kst"))
        g["g7"] = bool(tix.loc[(kbi, fi, k, si), "y"] > 0)
        m26 = take & d.w26
        mon = pd.Series(r[m26]).groupby(d.month[m26]).apply(lambda z: np.prod(1 + z) - 1)
        g["g8"] = bool(len(mon) > 0 and np.mean(mon.to_numpy() > 0) >= 0.6)
        res.append(dict(pair=c.pair, entry=c.entry, exec=c.exec, k=k, filt=NAMES[fi], exit=EXITS[si], y=y, q4=q4,
                        hold=hv, null_med=med, null_p=p, nb=nb, offs=offv, gates=g))
    return res


def summarize(res, with_g5=True):
    keys7 = ["g1", "g2", "g3", "g4", "g6", "g7", "g8"]
    p7 = [r for r in res if all(r["gates"][q] for q in keys7)]
    p8 = [r for r in p7 if r["gates"].get("g5", False)] if with_g5 else []
    return dict(top1=max(r["y"] for r in res) if res else np.nan,
                n_pass7=len(p7), max_pass7=max([r["y"] for r in p7], default=np.nan),
                n_pass8=len(p8), max_pass8=max([r["y"] for r in p8], default=np.nan),
                fail_counts={q: int(sum(not r["gates"].get(q, True) for r in res)) for q in keys7 + ["g5"]})


def main(n_shift=150, n_entry=100):
    t0 = time.time()
    datas = [load(p, e, x) for (p, e, x) in BASES]
    alls = [load(p, "all", x) for p in PAIRS for x in EXECS]
    off_datas = {}
    for off in (10, 20, 30):
        for bi, (p, e, x) in enumerate(BASES):
            off_datas[(off, bi)] = load(p, e, x, offset=off)
    G.set_offset(0)
    hold = Hold()
    print("loaded", round(time.time() - t0, 1), flush=True)

    # 보유 대조 재현 확인
    hb = pd.read_csv(OUT / "hold_baseline.csv").set_index("regime")
    hold_chk = max(abs(hold.y2026(kk) * 100 - hb.loc[kk, "y2026"]) for kk in hold.on)

    reps = []
    # ---------- (1a) 가짜 전제(원형 이동)
    rng = np.random.default_rng(20261208)
    Ds = [0] + sorted(rng.choice(np.arange(21, L - 20), size=min(n_shift, L - 41), replace=False).tolist())
    for D in Ds:
        masks = [d.masks(D) for d in datas]
        mall = [a.masks(D) for a in alls]
        omask = {}

        def ofn(off, bi):
            if (off, bi) not in omask:
                omask[(off, bi)] = off_datas[(off, bi)].masks(D)
            return omask[(off, bi)]

        t = build_table(datas, masks)
        picks = select(t)
        res = run_gates(t, picks, datas, masks, alls, mall, hold, D, off_datas, ofn, seed=D)
        s = summarize(res)
        reps.append(dict(null="shift", D=D, **{k: v for k, v in s.items() if k != "fail_counts"}, **{f"fail_{k}": v for k, v in s["fail_counts"].items()},
                         top12=";".join(f"{r['pair']}|{r['entry']}|{r['exec']}|{r['k']}|{r['filt']}|{r['exit']}|{r['y']*100:.1f}|"
                                        + "".join("1" if r['gates'].get(q, False) else "0" for q in ("g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"))
                                        for r in res)))
        if D == 0:
            real_res = res
            print("D=0 real:", s, flush=True)
            for r in res:
                print("  ", r["pair"], r["entry"], r["exec"], r["k"], r["filt"], r["exit"], round(r["y"] * 100, 1), round(r["null_p"], 4),
                      [q for q, v in r["gates"].items() if not v], flush=True)
        if len(reps) % 10 == 0:
            print(len(reps), "shift reps", round(time.time() - t0), "s", flush=True)
            pd.DataFrame(reps).to_csv(OUT / "verify2_familynull_reps.csv", index=False, encoding="utf-8-sig")

    # ---------- (1b) 가짜 진입(월 × 한국 시각 층, 전제 진짜)
    mall0 = [a.masks(0) for a in alls]
    rng2 = np.random.default_rng(20261209)
    strata_all = []
    for a in alls:
        key = a.month * 100 + a.kh          # 2025 달은 month=-1 → 음수 키(2025 가을은 한 층으로 묶임: 판정에 안 씀)
        key = np.where(a.month < 0, -10000 + a.kh, key)
        strata_all.append(pd.Series(np.arange(len(key))).groupby(key).apply(lambda z: z.to_numpy()).to_dict())
    for rep in range(n_entry):
        fdatas, fmasks = [], []
        for bi, (p, e, x) in enumerate(BASES):
            d = datas[bi]
            ai = PAIRS.index(p) * 2 + EXECS.index(x)
            a, pools = alls[ai], strata_all[ai]
            key = np.where(d.month < 0, -10000 + d.kh, d.month * 100 + d.kh)
            idx, kk = [], []
            for k in KS:
                km = d.k == k
                for sk, c in pd.Series(key[km]).value_counts().items():
                    pool = pools.get(sk)
                    if pool is None or not len(pool):
                        continue
                    pick = rng2.choice(pool, size=c, replace=c > len(pool))
                    idx.append(pick)
                    kk.append(np.full(c, k))
            idx = np.concatenate(idx)
            kk = np.concatenate(kk)
            o = np.lexsort((kk, a.t_in[idx]))
            idx, kk = idx[o], kk[o]
            fd = object.__new__(Data)
            for att in ("R", "XT", "t_in", "t_sig", "sd", "w26", "wq4", "wh1", "wh2", "w25", "month", "kh", "hs"):
                setattr(fd, att, np.ascontiguousarray(getattr(a, att)[idx]))
            fd.k = kk.astype(np.int64)
            fdatas.append(fd)
            fmasks.append(np.ascontiguousarray(mall0[ai][:, idx]))
        t = build_table(fdatas, fmasks)
        picks = select(t)
        res = run_gates(t, picks, fdatas, fmasks, alls, mall0, hold, 0, None, None, seed=50000 + rep)
        s = summarize(res, with_g5=False)
        reps.append(dict(null="entry", D=rep, **{k: v for k, v in s.items() if k != "fail_counts"}, **{f"fail_{k}": v for k, v in s["fail_counts"].items()},
                         top12=";".join(f"{r['pair']}|{r['entry']}|{r['exec']}|{r['k']}|{r['filt']}|{r['exit']}|{r['y']*100:.1f}" for r in res)))
        if rep % 10 == 9:
            print(rep + 1, "entry reps", round(time.time() - t0), "s", flush=True)
            pd.DataFrame(reps).to_csv(OUT / "verify2_familynull_reps.csv", index=False, encoding="utf-8-sig")

    df = pd.DataFrame(reps)
    df.to_csv(OUT / "verify2_familynull_reps.csv", index=False, encoding="utf-8-sig")
    real = df[(df.null == "shift") & (df.D == 0)].iloc[0]
    sh = df[(df.null == "shift") & (df.D != 0)]
    en = df[df.null == "entry"]

    def q(x):
        x = pd.to_numeric(x, errors="coerce").dropna()
        return {"n": int(len(x)), "median": float(x.median()) if len(x) else None,
                "p90": float(x.quantile(0.9)) if len(x) else None, "max": float(x.max()) if len(x) else None}

    summ = {
        "note": "가족 단위 귀무. shift=신호 시각 세션 원형 이동(D 거래일)으로 만든 가짜 전제, 8관문 전부(⑤ 포함). "
                "entry=진짜 전제·사건을 월×한국 시각 층의 아무 40분봉으로 교체, ⑤ 제외(7관문). 청산 6개 전부, ③ 무작위 2,000회.",
        "hold_reproduction_max_abs_diff_pctpt": hold_chk,
        "real_D0": {k: (real[k] if not isinstance(real[k], (np.floating, np.integer)) else float(real[k]))
                    for k in ("top1", "n_pass7", "max_pass7", "n_pass8", "max_pass8")},
        "shift": {"reps": int(len(sh)),
                  "P(n_pass8>=1)": float((sh.n_pass8 >= 1).mean()),
                  "P(n_pass7>=1)": float((sh.n_pass7 >= 1).mean()),
                  "P(n_pass7>=real)": float((sh.n_pass7 >= real.n_pass7).mean()),
                  "P(max_pass8>=R1 2.417)": float((sh.max_pass8.fillna(-9) >= 2.417).mean()),
                  "P(top1>=real top1)": float((sh.top1 >= real.top1).mean()),
                  "max_pass8_dist": q(sh.max_pass8), "max_pass7_dist": q(sh.max_pass7), "top1_dist": q(sh.top1),
                  "n_pass8_mean": float(sh.n_pass8.mean()), "n_pass7_mean": float(sh.n_pass7.mean())},
        "entry": {"reps": int(len(en)),
                  "P(n_pass7>=1)": float((en.n_pass7 >= 1).mean()),
                  "P(n_pass7>=real)": float((en.n_pass7 >= real.n_pass7).mean()),
                  "P(max_pass7>=R1 2.417)": float((en.max_pass7.fillna(-9) >= 2.417).mean()),
                  "P(top1>=real top1)": float((en.top1 >= real.top1).mean()),
                  "max_pass7_dist": q(en.max_pass7), "top1_dist": q(en.top1), "n_pass7_mean": float(en.n_pass7.mean())},
        "elapsed_s": round(time.time() - t0),
    }
    json.dump(summ, open(OUT / "verify2_familynull.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 150, int(a[1]) if len(a) > 1 else 100)
