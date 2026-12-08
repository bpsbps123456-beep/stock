"""40분봉 EMA 교차 단타 — 사전 선언 그리드 전부 실행(갈래 A3 'ema40', 2026-12-08).

실행(저장소 루트): py -X utf8 data/derived/analysis/core_swing_20261208/code/ema40/run_grid.py
결과: results/ema40/grid.parquet(설정 × 종목군 × 구간 거래 통계), cache/ema40/rolling_raw.npz(이동 전방 검증 재료),
      results/ema40/run_log.json(무엇을 돌렸는지). 종목군 시점 목록은 cache/ema40/universes.json.
그리드: sess{reg,ext} × L{40,60,80,100,120} × (F,S)8쌍 × cond{B,BB,N,A} × d{0,0.25,0.5,1,1.5%} × stop{없음,5%}
        × maxhold{없음,10정규장} × exe{X0,X1} = 25,600 설정 × 종목군 4개(U_T, U_B, U_AI, U_R12) 전부.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import engine as E  # noqa: E402

OUT = os.path.join(C.RESULTS, "ema40")
SESS = ("reg", "ext")
LS = (40, 60, 80, 100, 120)
FS = ((5, 15), (8, 21), (10, 20), (10, 25), (10, 30), (12, 26), (15, 35), (20, 40))
CONDS = ("B", "BB", "N", "A")
DS = (0.0, 0.0025, 0.005, 0.01, 0.015)
STOPS = (None, 0.05)
MHS = (None, 10)
EXES = ("X0", "X1")
UNIS = ("U_T", "U_B", "U_AI", "U_R12")
WIN_NAMES = ("SEL", "CONF", "Q", "Y26", "H1", "H2", "JUL", "OCTNOV", "REB")
MONTHS = [f"2026-{m:02d}-01" for m in range(1, 13)] + ["2026-12-08"]   # 12월은 12-07까지


def all_cfgs() -> list[E.Cfg]:
    return [E.Cfg(sess=s, L=L, F=f, S=sl, cond=c, d=d, stop=st, maxhold=mh, exe=x)
            for s, L, (f, sl), c, d, st, mh, x in itertools.product(SESS, LS, FS, CONDS, DS, STOPS, MHS, EXES)]


def day_ord(day: str) -> int:
    return int(pd.Timestamp(day).value // E.NS_DAY)


def build_universes() -> dict:
    path = os.path.join(E.CACHE, "universes.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    days = C.sessions()
    uni: dict[str, dict[str, list[int]]] = {u: {} for u in UNIS}
    r12 = E.load_r12()
    ai = C.ai_us()
    for day in days:
        o = day_ord(day)
        for s in C.time_members(day):
            uni["U_T"].setdefault(s, []).append(o)
        for s in C.both_members(day):
            uni["U_B"].setdefault(s, []).append(o)
        for s in ai:
            uni["U_AI"].setdefault(s, []).append(o)
        for s in r12.get(day, ()):
            uni["U_R12"].setdefault(s, []).append(o)
    avail = set(C.available())
    out = {"members": {u: {s: v for s, v in m.items() if s in avail} for u, m in uni.items()},
           "no_minute_data": {u: sorted(s for s in m if s not in avail) for u, m in uni.items()}}
    os.makedirs(E.CACHE, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def _prep_minutes(sym: str) -> tuple[str, int]:
    M = E.minute_arrays(sym)
    for sess in SESS:
        C.bars(sym, 40, sess)
    return sym, len(M["mts"])


# ───────────────────────── 통계 ─────────────────────────
WIN_ORD = {w: (day_ord(a), day_ord(b)) for w, (a, b) in C.WINDOWS.items()}
MONTH_ORD = [day_ord(m) for m in MONTHS]
MONTH_NS = [pd.Timestamp(m, tz=C.ET).value for m in MONTHS]


def window_stats(day, net, held, ext2, dly) -> list[dict]:
    rows = []
    for w in WIN_NAMES:
        a, b = WIN_ORD[w]
        m = (day >= a) & (day <= b)
        n = int(m.sum())
        if n == 0:
            rows.append({"window": w, "n": 0})
            continue
        x = net[m]
        sd = float(x.std(ddof=1)) if n > 1 else float("nan")
        mean = float(x.mean())
        rows.append({"window": w, "n": n, "mean": mean, "median": float(np.median(x)),
                     "win": float((x > 0).mean()), "bars": float(held[m].mean()),
                     "sumlog": float(np.log1p(x).sum()),
                     "t": mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else float("nan"),
                     "ext_share": float(ext2[m].sum() / (2 * n)), "delayed": float(dly[m].mean())})
    return rows


def rolling_arrays(day, xts, net):
    """이동 전방 검증 재료. sel[b, L] = 경계 b(2~12월 1일) 직전 L개월에 진입하고 경계 전에 청산한 거래의 (n, 합, 제곱합).
    oos[m] = m월 진입 거래의 (n, 합, 제곱합, log 합)."""
    nb = len(MONTHS) - 2   # 경계: 2월 1일 ~ 12월 1일 = 11개
    sel = np.zeros((nb, 2, 3))
    oos = np.zeros((len(MONTHS) - 1, 4))
    for mi in range(len(MONTHS) - 1):
        m = (day >= MONTH_ORD[mi]) & (day < MONTH_ORD[mi + 1])
        x = net[m]
        oos[mi] = (len(x), x.sum(), (x * x).sum(), np.log1p(x).sum())
    for bi in range(nb):
        bnd = bi + 1          # MONTHS[bnd] = 경계 달 1일
        for li, lb in enumerate((1, 3)):
            lo = MONTH_ORD[max(0, bnd - lb)]
            m = (day >= lo) & (day < MONTH_ORD[bnd]) & (xts < MONTH_NS[bnd])
            x = net[m]
            sel[bi, li] = (len(x), x.sum(), (x * x).sum())
    return sel, oos


# ───────────────────────── 작업자 ─────────────────────────
_UNI = None


def _init(uni):
    global _UNI
    _UNI = uni


def run_group(key):
    sess, F, S, L = key
    t0 = time.time()
    sub = [c for c in all_cfgs() if (c.sess, c.F, c.S, c.L) == key]
    syms = sorted({s for u in UNIS for s in _UNI[u]})
    acc = {(u, i): [] for u in UNIS for i in range(len(sub))}
    for sym in syms:
        M = E.minute_arrays(sym)
        B = E.bar_arrays(sym, sess)
        if len(M["mts"]) == 0 or len(B["be"]) < 3:
            continue
        sigs = {c: E.signal_masks(B, F, S, L, c) for c in CONDS}
        exs = {d: E.exit_mask(B, F, S, d) for d in DS}
        start = B["bday"] >= E.FIRST_DAY
        for u in UNIS:
            days = _UNI[u].get(sym)
            if not days:
                continue
            mem = np.isin(B["bday"], np.asarray(days, np.int64)) & start
            if not mem.any():
                continue
            for i, cfg in enumerate(sub):
                sig = sigs[cfg.cond]
                ent = sig & mem
                if not ent.any():
                    continue
                r = E.simulate_masks(M, B, ent, exs[cfg.d], sig, cfg)
                if len(r["net"]) == 0:
                    continue
                acc[(u, i)].append(np.stack([
                    M["mday"][r["e_m"]].astype(float), M["mts"][r["x_m"]].astype(float), r["net"],
                    r["bars_held"].astype(float),
                    (~M["mreg"][r["e_m"]]).astype(float) + (~M["mreg"][r["x_m"]]).astype(float),
                    r["delayed"].astype(float), (r["reason"] == 4).astype(float)]))
    rows, rsel, roos, ids = [], [], [], []
    for u in UNIS:
        for i, cfg in enumerate(sub):
            parts = acc[(u, i)]
            if parts:
                a = np.concatenate(parts, axis=1)
                day = a[0].astype(np.int64)
                xts = a[1].astype(np.int64)
                net, held, ext2, dly, mtm = a[2], a[3], a[4], a[5], a[6]
            else:
                day = xts = np.zeros(0, np.int64)
                net = held = ext2 = dly = mtm = np.zeros(0)
            base = {"universe": u, "config_id": cfg.cid, "sess": cfg.sess, "L": cfg.L, "F": cfg.F, "S": cfg.S,
                    "cond": cfg.cond, "d": cfg.d, "stop": cfg.stop or 0.0, "maxhold": cfg.maxhold or 0,
                    "exe": cfg.exe, "n_mtm": int(mtm.sum())}
            for w in window_stats(day, net, held, ext2, dly):
                rows.append({**base, **w})
            s, o = rolling_arrays(day, xts, net)
            rsel.append(s)
            roos.append(o)
            ids.append((u, cfg.cid))
    return key, rows, np.array(rsel), np.array(roos), ids, time.time() - t0


ROLL_RAW = os.path.join(E.CACHE, "rolling_raw.npz")   # 22MB라 결과 폴더가 아닌 캐시에 둔다(10MB 규칙)


def save_grid(grid: pd.DataFrame) -> None:
    """10MB 아래로: 실수 float32, 문자열 범주형, zstd 압축."""
    g = grid.copy()
    for c in g.columns:
        if g[c].dtype == float and c not in ("d", "stop"):   # 설정 값은 정확히 둔다
            g[c] = g[c].astype("float32")
        elif g[c].dtype == object or str(g[c].dtype).startswith("str"):
            g[c] = g[c].astype("category")
    g.to_parquet(os.path.join(OUT, "grid.parquet"), index=False, compression="zstd", compression_level=19)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    uni = build_universes()
    members = uni["members"]
    syms = sorted({s for u in UNIS for s in members[u]})
    print("종목군 크기", {u: len(members[u]) for u in UNIS}, "합집합", len(syms), flush=True)
    with ProcessPoolExecutor(6) as ex:
        sizes = dict(ex.map(_prep_minutes, syms))
    empty = sorted(s for s, n in sizes.items() if n == 0)
    print("1분봉 준비", round(time.time() - t0, 1), "s, 빈 종목", empty, flush=True)
    E.trades("NVDA", E.USER_RULE)   # numba 캐시를 미리 만든다(작업자 동시 컴파일 방지)
    keys = list(itertools.product(SESS, FS, LS))
    keys = [(s, f, sl, L) for s, (f, sl), L in keys]
    rows, rsel, roos, ids, timing = [], [], [], [], {}
    with ProcessPoolExecutor(6, initializer=_init, initargs=(members,)) as ex:
        for key, r, s, o, i, dt in ex.map(run_group, keys):
            rows += r
            rsel.append(s)
            roos.append(o)
            ids += i
            timing[str(key)] = round(dt, 1)
            print(key, len(r), round(dt, 1), "s", round(time.time() - t0, 1), flush=True)
    grid = pd.DataFrame(rows)
    save_grid(grid)
    np.savez_compressed(ROLL_RAW, sel=np.concatenate(rsel), oos=np.concatenate(roos),
                        universe=np.array([u for u, _ in ids]), config_id=np.array([c for _, c in ids]),
                        months=np.array(MONTHS))
    log = {
        "grid": {"sess": SESS, "L": LS, "FS": FS, "cond": CONDS, "d": DS, "stop": [s or 0 for s in STOPS],
                 "maxhold": [m or 0 for m in MHS], "exe": EXES},
        "configs_per_universe": len(all_cfgs()), "universes": UNIS,
        "configs_run_total": len(ids),
        "symbols": {u: len(members[u]) for u in UNIS}, "symbols_union": len(syms),
        "no_minute_data": uni["no_minute_data"], "empty_minutes": empty,
        "windows": C.WINDOWS, "costs": {"reg": C.COST_REG, "ext": C.COST_EXT},
        "runtime_s": round(time.time() - t0, 1), "group_runtime_s": timing,
        "notes": ["cond N은 L과 무관해 L 5개 값이 같은 결과(중복 설정 1,280개 × 4)",
                  "진입 신호는 2026-01-02 이후 봉만, 통계 구간은 진입 체결일 기준",
                  "자료 끝 미청산 거래는 마지막 정규장 1분봉 종가 평가(n_mtm)"],
    }
    with open(os.path.join(OUT, "run_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print("끝", round(time.time() - t0, 1), "s, 행", len(grid), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        u = build_universes()["members"]
        _init(u)
        for k in (("reg", 10, 25, 60), ("ext", 10, 25, 60)):
            key, r, s, o, i, dt = run_group(k)
            g = pd.DataFrame(r)
            print(k, "시간", round(dt, 1), "s, 행", len(g))
            print(g[(g.window == "Y26") & (g.universe == "U_T")].sort_values("t").tail(5)[["config_id", "n", "mean", "t"]])
    else:
        main()
