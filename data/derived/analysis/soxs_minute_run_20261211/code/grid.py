"""대량 탐색(BRIEF §3~5): 방아쇠 168 × 조합(다른 두 분봉 상태 0~1개 + 같은 분봉 다른 계열 1개) × 맥락 3 × 행동 쪽 2 × 청산 112.

설정마다 2026 순차 거래의 달별 (n, Σr, Σr², Σlog(1+r))를 numba로 재고, 곧바로 줄여서 남긴다:
  고정 분할 A(H1→H2)·B(Q3→Q4) 상위 300, 사후 2026 상위(설명용), 이동 전방 달별 1위, 신뢰도 곡선, 전체 분포, 표본.
설정 번호 = ((((a*3300)+조합)*3+맥락)*2+쪽)*112+청산. 조합 0 = 필터 없음, 맥락 0 = 없음·1 = SOXX<EMA20·2 = ≥EMA20.
사용: py grid.py [시작 a] [끝 a]   (a = 0~167, 결과 ../results/grid/part_<a>.npz → py grid.py merge)
"""
import os
import sys
import time

import numba as nb
import numpy as np

import engine as E

STRIDE = 3300
CHUNK = 600
MONTHS = 12
WIN = {"Y": range(0, 12), "H1": range(0, 6), "H2": range(6, 12), "Q3": range(6, 9), "Q4": range(9, 12)}
TOPN = 300
SENS_TOP = ("A2", "A100", "Acum", "B2", "B50", "Bcum")   # 사후 민감도(사전 등록 판정 뒤 추가): 고르는 점수 바꾸기
SENS_WF = ("trail2", "trail100")
BINS = np.array([-np.inf, -2, -1, 0, 1, 2, 3, 4, np.inf])
TAG = os.environ.get("GRID_TAG", "")
OUT = E.RESULTS / ("grid" + (f"_{TAG}" if TAG else ""))


def cid(a, comb, ctx, side, x):
    return ((((np.int64(a) * STRIDE) + comb) * 3 + ctx) * 2 + side) * E.NX + x


def decode(i):
    i = int(i)
    x = i % E.NX; i //= E.NX
    side = i % 2; i //= 2
    ctx = i % 3; i //= 3
    comb = i % STRIDE; a = i // STRIDE
    return a, comb, ctx, side, x


def combos(a_global):
    ta, a = divmod(a_global, E.NA)
    fam = E.ATOMS[a][0]
    tb, tc = [i for i in range(3) if i != ta]
    out = [(sb, sc) for sb in [-1] + [tb * E.NA + i for i in range(E.NA)]
           for sc in [-1] + [tc * E.NA + i for i in range(E.NA)]]
    out += [(ta * E.NA + i, -1) for i in range(E.NA) if E.ATOMS[i][0] != fam]
    return np.array(out, np.int64)


def spec_of(i):
    """설정 번호 → 사람이 읽는 정의."""
    a, comb, ctx, side, x = decode(i)
    sb, sc = combos(a)[comb]
    name = lambda g: E.atom_name(E.TFS[g // E.NA], g % E.NA)
    st = [name(g) for g in (sb, sc) if g >= 0]
    return dict(id=int(i), trig=name(a), states=st, ctx=("", "SOXX<EMA20", "SOXX≥EMA20")[ctx],
                side=E.SIDES[side], exit=E.EXIT_NAMES[x], a=a, comb=comb, ctx_i=ctx, side_i=side, x=x,
                sb=int(sb), sc=int(sc))


def prep(offs=(0, 0, 0), delay=0):
    B, S, EV = {}, {}, {}
    for k, tf in enumerate(E.TFS):
        b = E.tf_bars(tf, offs[k])
        s, ev = E.atom_states(b)
        B[tf], S[tf], EV[tf] = b, s, ev
    ms = {sd: E.load_1m(E.EXEC[sd]) for sd in E.SIDES}
    tabs = {}
    for sd in E.SIDES:
        m = ms[sd]
        elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= E.Y2026) & (m["ns"] < E.END_NS))
        r, x, k, bey = E.exit_table(E.EXEC[sd], elig)
        col = np.full(m["n"], -1, np.int64)
        col[elig] = np.arange(len(elig))
        tabs[sd] = (r, x, col, elig)
    return dict(B=B, S=S, EV=EV, ms=ms, tabs=tabs, reg=E.soxx_regime(), delay=delay)


def trigger_data(a_global, P, t_lo=None, t_hi=None):
    ta, a = divmod(a_global, E.NA)
    tf = E.TFS[ta]
    b = P["B"][tf]
    lo = E.Y2026 if t_lo is None else t_lo
    hi = E.END_NS if t_hi is None else t_hi
    ev = np.flatnonzero(P["EV"][tf][:, a] & (b["end"] >= lo) & (b["end"] < hi))
    t = b["end"][ev]
    St = np.concatenate([E.asof_states(P["B"][g], P["S"][g], t) for g in E.TFS], 1)
    cl, below = P["reg"]
    ci = np.searchsorted(cl, t, "right") - 1
    blw = np.where(ci >= 0, below[np.maximum(ci, 0)], False)
    sides = []
    for sd in E.SIDES:
        m = P["ms"][sd]
        j = E.entry_index(m, t, P["delay"])
        col = np.where(j >= 0, P["tabs"][sd][2][np.maximum(j, 0)], -1)
        mon = np.where(j >= 0, m["month"][np.maximum(j, 0)] - 12, -1)
        sides.append((j.astype(np.int64), col.astype(np.int64), mon.astype(np.int64)))
    return t, St, blw, sides


@nb.njit(cache=True, parallel=True)
def run_chunk(mask, eb0, ec0, em0, eb1, ec1, em1, R0, X0, R1, X1, out):
    C, Ne = mask.shape
    nx = R0.shape[0]
    for w in nb.prange(C * 2):
        ci = w // 2
        sd = w % 2
        if sd == 0:
            eb, ec, em, R, X = eb0, ec0, em0, R0, X0
        else:
            eb, ec, em, R, X = eb1, ec1, em1, R1, X1
        idx = np.empty(Ne, np.int64)
        n = 0
        for p in range(Ne):
            if mask[ci, p] and ec[p] >= 0:
                idx[n] = p
                n += 1
        for x in range(nx):
            free = -1
            for u in range(n):
                p = idx[u]
                j = eb[p]
                if j <= free:
                    continue
                q = ec[p]
                r = R[x, q]
                mo = em[p]
                out[ci, sd, x, mo, 0] += 1.0
                out[ci, sd, x, mo, 1] += r
                out[ci, sd, x, mo, 2] += r * r
                out[ci, sd, x, mo, 3] += np.log1p(r)
                free = X[x, q]


def window_stats(o, ms, floor=E.SD_FLOOR):
    ms = list(ms)
    N = o[..., ms, 0].sum(-1)
    S = o[..., ms, 1].sum(-1)
    Q = o[..., ms, 2].sum(-1)
    L = o[..., ms, 3].sum(-1)
    Nn = np.maximum(N, 1)
    mean = S / Nn
    var = np.maximum(Q - N * mean ** 2, 0) / np.maximum(N - 1, 1)
    t = mean / np.maximum(np.sqrt(var), floor) * np.sqrt(N)
    return N, mean, t, np.expm1(L)


class Tracker:
    def __init__(self):
        self.top = {k: (np.empty(0), np.empty(0, np.int64), np.empty((0, MONTHS, 4), np.float32))
                    for k in ("A", "B", "Y", "cumY", "cumQ4") + (SENS_TOP if TAG == "sens" else ())}
        self.wf = {k: np.full((MONTHS, 4), np.nan) for k in ("trail", "cumul") + (SENS_WF if TAG == "sens" else ())}   # 점수, 번호, 그 달 Σlog, n
        self.rel = {k: np.zeros((len(BINS) - 1, 3), np.int64) for k in ("A", "B")}
        self.tot = np.zeros(8, np.int64)
        self.sample = []
        self.land = []

    def _keep(self, key, score, ids, o):
        s0, i0, o0 = self.top[key]
        ok = np.isfinite(score)
        if len(s0) >= TOPN:
            ok &= score > s0.min()
        if not ok.any():
            return
        s = np.r_[s0, score[ok]]
        i = np.r_[i0, ids[ok]]
        oo = np.concatenate([o0, o[ok]], 0)
        keep = np.argsort(-s, kind="stable")[:TOPN]
        self.top[key] = (s[keep], i[keep], oo[keep])

    def add(self, out, ids):
        o = out.reshape(-1, MONTHS, 4)
        ids = ids.reshape(-1)
        w = {k: window_stats(o, v) for k, v in WIN.items()}
        NY, mY, tY, cY = w["Y"]
        live = NY > 0
        self.tot += [live.sum(), (NY >= 20).sum(), ((NY >= 20) & (cY > 0)).sum(),
                     ((w["H2"][0] >= 5) & (w["H2"][3] > 0)).sum(), (w["H2"][0] >= 5).sum(),
                     ((w["Q4"][0] >= 5) & (w["Q4"][3] > 0)).sum(), (w["Q4"][0] >= 5).sum(),
                     ((w["H1"][3] > 0) & (w["H2"][3] > 0) & (w["Q4"][3] > 0) & (w["H1"][0] >= 5)
                      & (w["H2"][0] >= 5) & (w["Q4"][0] >= 5)).sum()]
        NA_, mA, tA, _ = w["H1"]
        sA = np.where((NA_ >= 20) & (mA > 0), tA, np.nan)
        self._keep("A", sA, ids, o)
        NB, mB, tB, _ = w["Q3"]
        sB = np.where((NB >= 15) & (mB > 0), tB, np.nan)
        self._keep("B", sB, ids, o)
        self._keep("Y", np.where((NY >= 30) & (mY > 0), tY, np.nan), ids, o)
        self._keep("cumY", np.where(NY >= 30, cY, np.nan), ids, o)
        if TAG == "sens":
            for key, win, nmin, fl, kind in (("A2", "H1", 20, 0.02, "t"), ("A100", "H1", 100, E.SD_FLOOR, "t"),
                                              ("Acum", "H1", 50, 0, "cum"), ("B2", "Q3", 15, 0.02, "t"),
                                              ("B50", "Q3", 50, E.SD_FLOOR, "t"), ("Bcum", "Q3", 30, 0, "cum")):
                N, mean, t, cum = window_stats(o, WIN[win], fl if fl else E.SD_FLOOR)
                sc = t if kind == "t" else cum
                self._keep(key, np.where((N >= nmin) & (mean > 0), sc, np.nan), ids, o)
        NQ, mQ, tQ, cQ = w["Q4"]
        self._keep("cumQ4", np.where(NQ >= 15, cQ, np.nan), ids, o)
        for key, sc, nn, conf in (("A", tA, NA_, w["H2"]), ("B", tB, NB, w["Q4"])):
            ok = nn >= (20 if key == "A" else 15)
            bi = np.digitize(sc[ok], BINS[1:-1])
            self.rel[key][:, 0] += np.bincount(bi, minlength=len(BINS) - 1)
            self.rel[key][:, 1] += np.bincount(bi, weights=((conf[0][ok] > 0) & (conf[3][ok] > 0)), minlength=len(BINS) - 1).astype(np.int64)
            self.rel[key][:, 2] += np.bincount(bi, weights=(conf[0][ok] > 0), minlength=len(BINS) - 1).astype(np.int64)
        for mth in range(3, MONTHS):
            wfk = [("trail", range(mth - 3, mth), 15, E.SD_FLOOR), ("cumul", range(0, mth), 15, E.SD_FLOOR)]
            if TAG == "sens":
                wfk += [("trail2", range(mth - 3, mth), 15, 0.02), ("trail100", range(mth - 3, mth), 100, E.SD_FLOOR)]
            for key, ms, nmin, fl in wfk:
                N, mean, t, _ = window_stats(o, ms, fl)
                sc = np.where((N >= nmin) & (mean > 0), t, -np.inf)
                b = int(np.argmax(sc))
                if np.isfinite(sc[b]) and not (sc[b] <= np.nan_to_num(self.wf[key][mth, 0], nan=-np.inf)):
                    self.wf[key][mth] = [sc[b], ids[b], o[b, mth, 3], o[b, mth, 0]]
        h = (ids * np.int64(2654435761)) % (1 << 32) % 500 == 0
        if h.any():
            self.sample.append(np.column_stack([ids[h].astype(np.float64)] + [np.column_stack(w[k])[h] for k in WIN]))


def run_trigger(a, P, tr):
    t, St, blw, sides = trigger_data(a, P)
    cb = combos(a)
    A = np.concatenate([St.T, np.ones((1, len(t)), bool)], 0)          # 마지막 줄 = 필터 없음
    CTX = np.stack([np.ones(len(t), bool), blw, ~blw])
    sb = np.where(cb[:, 0] < 0, A.shape[0] - 1, cb[:, 0])
    sc = np.where(cb[:, 1] < 0, A.shape[0] - 1, cb[:, 1])
    pats = [(c, x) for x in range(3) for c in range(len(cb))]
    (eb0, ec0, em0), (eb1, ec1, em1) = sides
    R0, X0 = P["tabs"]["S"][0], P["tabs"]["S"][1]
    R1, X1 = P["tabs"]["L"][0], P["tabs"]["L"][1]
    for k in range(0, len(pats), CHUNK):
        part = np.array(pats[k:k + CHUNK])
        mask = A[sb[part[:, 0]]] & A[sc[part[:, 0]]] & CTX[part[:, 1]]
        out = np.zeros((len(part), 2, E.NX, MONTHS, 4), np.float32)
        run_chunk(np.ascontiguousarray(mask), eb0, ec0, em0, eb1, ec1, em1, R0, X0, R1, X1, out)
        ids = cid(a, part[:, 0][:, None, None], part[:, 1][:, None, None], np.arange(2)[None, :, None],
                  np.arange(E.NX)[None, None, :])
        tr.add(out, ids)
        if k == 0:   # 필터 없음(조합 0, 맥락 0) 전 청산 = 지형
            o = out[0].reshape(-1, MONTHS, 4)
            tr.land.append(np.column_stack([ids[0].reshape(-1).astype(np.float64)] +
                                           [np.column_stack(window_stats(o, v)) for v in WIN.values()]))
    return len(t), len(pats)


def save(tr, path):
    d = {f"top_{k}_s": v[0] for k, v in tr.top.items()}
    d.update({f"top_{k}_i": v[1] for k, v in tr.top.items()})
    d.update({f"top_{k}_o": v[2] for k, v in tr.top.items()})
    d.update({f"wf_{k}": v for k, v in tr.wf.items()})
    d.update({f"rel_{k}": v for k, v in tr.rel.items()})
    d["tot"] = tr.tot
    d["sample"] = np.concatenate(tr.sample) if tr.sample else np.empty((0, 21))
    d["land"] = np.concatenate(tr.land) if tr.land else np.empty((0, 21))
    np.savez_compressed(path, **d)


def merge():
    parts = sorted(OUT.glob("part_*.npz"))
    tr = Tracker()
    for p in parts:
        z = np.load(p)
        for k in tr.top:
            if f"top_{k}_s" not in z:
                continue
            s, i, o = z[f"top_{k}_s"], z[f"top_{k}_i"], z[f"top_{k}_o"]
            if len(s):
                tr._keep(k, s, i, o)
        for k in tr.wf:
            w = z[f"wf_{k}"]
            for mth in range(MONTHS):
                if np.isfinite(w[mth, 0]) and not (w[mth, 0] <= np.nan_to_num(tr.wf[k][mth, 0], nan=-np.inf)):
                    tr.wf[k][mth] = w[mth]
        for k in tr.rel:
            tr.rel[k] += z[f"rel_{k}"]
        tr.tot += z["tot"]
        tr.sample.append(z["sample"])
        tr.land.append(z["land"])
    save(tr, E.RESULTS / ("grid_merged.npz" if not TAG else f"grid_{TAG}_merged.npz"))
    print(f"합침 {len(parts)}개, 설정 {tr.tot[0]:,}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge()
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    a0, a1 = int(sys.argv[1]), int(sys.argv[2])
    P = prep()
    for a in range(a0, a1):
        path = OUT / f"part_{a:03d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        tr = Tracker()
        ne, npat = run_trigger(a, P, tr)
        save(tr, path)
        print(f"a={a} {E.atom_name(E.TFS[a // E.NA], a % E.NA)} 사건 {ne:,} 패턴 {npat:,} 설정 {tr.tot[0]:,} "
              f"{time.time() - t0:.0f}초", flush=True)
