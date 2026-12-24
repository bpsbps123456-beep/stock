"""나스닥 가속 상위 3 매도 시점 — 주 계산(BRIEF.md). 입력 ../../cache/exit/*.parquet, results/members_h2.json.
출력: ../results/daily.csv(설정별 하루 수익), daily_ew.csv(같은 시각 100종목 평균), summary.json, segments.json
실행: py run.py   (약 1분)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
X = os.path.dirname(HERE)
F = os.path.dirname(X)
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from desk import config  # noqa: E402
from gbrc import overfit  # noqa: E402

CACHE = os.path.join(F, "cache", "exit")
RES = os.path.join(X, "results")
CAL = config.market_calendar()
WINS = {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"),
        "Q4": ("2026-10-01", "2026-12-22"), "live3": ("2026-12-18", "2026-12-22")}
BASE = "D2_OPEN"
D1 = {"D1_0935": 575, "D1_0945": 585, "D1_1000": 600, "D1_1030": 630, "D1_1100": 660, "D1_1200": 720, "D1_1400": 840,
      "D1_CLOSE": 960}
NIGHT = ["AH_K08", "PM_04", "PM_06", "PM_08", "PM_09"]
D2 = {"D2_0935": 575, "D2_0945": 585, "D2_1000": 600, "D2_1030": 630, "D2_1100": 660, "D2_CLOSE": 960}
HOLD = {"H_2": 2, "H_3": 3, "H_5": 5}
TP, SL, TR = (.03, .05, .08, .10), (.03, .05, .08), (.03, .05, .08)
PATHS = {**{f"TP{int(a*100)}": (a, None, None) for a in TP}, **{f"SL{int(b*100)}": (None, b, None) for b in SL},
         **{f"TP{int(a*100)}_SL{int(b*100)}": (a, b, None) for a in TP for b in SL},
         **{f"TR{int(c*100)}": (None, None, c) for c in TR}}
GAPS = {"GAP_up3": (.03, None), "GAP_up5": (.05, None), "GAP_dn3": (None, -.03), "GAP_dn5": (None, -.05)}
BLOCKS = {"A 산 날 초반": ["D1_0935", "D1_0945", "D1_1000"], "B 산 날 나머지": ["D1_1030", "D1_1100", "D1_1200", "D1_1400", "D1_CLOSE"],
          "C 밤·프리장": NIGHT, "D 다음 날 초반": ["D2_0935", "D2_0945", "D2_1000"], "E 다음 날 나머지": ["D2_1030", "D2_1100", "D2_CLOSE"],
          "F 더 들고 가기": list(HOLD), "익절": [k for k in PATHS if k.startswith("TP") and "_" not in k],
          "손절": [k for k in PATHS if k.startswith("SL")], "익절+손절": [k for k in PATHS if "_" in k],
          "추적 손절": [k for k in PATHS if k.startswith("TR")], "갭 거르기": list(GAPS)}
EXITS = list(D1) + NIGHT + [BASE] + list(D2) + list(HOLD) + list(PATHS)
MANUAL = ["D1_0935", "D1_0945", "D1_1000"] + NIGHT + [BASE] + ["D2_0935", "D2_0945", "D2_1000"] + list(HOLD)
SEED, NBOOT = 20261225, 5000


# ───────────── 가격 판 ─────────────
class Px:
    def __init__(self):
        self.days = [d.date().isoformat() for d in CAL.sessions_in_range("2026-06-30", "2026-12-24")]
        self.di = {d: i for i, d in enumerate(self.days)}
        self.close_min = np.array([(lambda c: c.hour * 60 + c.minute)(CAL.session_close(d).tz_convert("America/New_York")) for d in self.days])
        self.dst = np.array([pd.Timestamp(f"{d} 12:00", tz="America/New_York").utcoffset().total_seconds() == -4 * 3600 for d in self.days])
        a = self._load("bars5m_ext", 5, 240, 192)
        self.sym, self.o5, self.h5, self.l5, self.c5, self.v5, self.w5 = a
        self.si = {s: i for i, s in enumerate(self.sym)}
        b = self._load("bars1m_open", 1, 570, 35, self.sym)
        self.o1, self.h1, self.l1, self.c1, self.w1 = b[1], b[2], b[3], b[4], b[6]
        # 시가: 09:30 봉 시가, 없으면 10:00 전 첫 봉 시가
        ok = np.isfinite(self.o1[:, :, :30])
        first = ok.argmax(2)
        self.O = np.where(ok.any(2), np.take_along_axis(self.o1, first[:, :, None], 2)[:, :, 0], np.nan)
        cf = pd.DataFrame(self.c1.reshape(-1, 35)).ffill(axis=1).to_numpy().reshape(self.c1.shape)
        self.C1 = cf
        r = self.c5[:, :, 66:144].copy()                  # 09:30~16:00 5분 칸 78개
        for d, cm in enumerate(self.close_min):
            r[:, d, (cm - 570) // 5:] = np.nan            # 조기 폐장 뒤 봉은 뺀다
        self.R5 = pd.DataFrame(r.reshape(-1, 78)).ffill(axis=1).to_numpy().reshape(r.shape)

    def _load(self, name, step, start, n, sym=None):
        d = pd.read_parquet(os.path.join(CACHE, f"{name}.parquet"))
        t = d.t.dt.tz_convert("America/New_York")
        m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
        day = t.dt.strftime("%Y-%m-%d").map(self.di).to_numpy(float)
        sym = sorted(d.symbol.unique()) if sym is None else sym
        s = d.symbol.map({x: i for i, x in enumerate(sym)}).to_numpy(float)
        k = (m - start) // step
        ok = np.isfinite(day) & np.isfinite(s) & (k >= 0) & (k < n) & (d.v.to_numpy() > 0)
        ix = (s[ok].astype(int), day[ok].astype(int), k[ok].astype(int))
        out = [sym]
        for c in ("o", "h", "l", "c", "v", "vw"):
            z = np.full((len(sym), len(self.days), n), np.nan)
            z[ix] = d[c].to_numpy(float)[ok]
            out.append(z)
        return out

    def reg(self, minute):
        """정규장 minute(ET 분)에 판 가격: [종목, 세션]. 10:05 전은 1분봉, 뒤는 5분봉 마지막 종가."""
        if minute <= 605:
            return self.C1[:, :, minute - 570 - 1]
        out = np.full(self.O.shape, np.nan)
        for d, cm in enumerate(self.close_min):
            out[:, d] = self.R5[:, d, (min(minute, cm) - 570) // 5 - 1]
        return np.where(np.isfinite(out), out, self.C1[:, :, -1])

    def vwap(self, minute, n=6):
        k = (minute - 240) // 5
        w, v = self.w5[:, :, k:k + n], self.v5[:, :, k:k + n]
        w = np.where(np.isfinite(w), w, self.c5[:, :, k:k + n])
        vv = np.nansum(v, 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(vv > 0, np.nansum(w * v, 2) / vv, np.nan)


def shift(a):
    """다음 세션 값."""
    b = np.full_like(a, np.nan)
    b[:, :-1] = a[:, 1:]
    return b


def exit_table(p):
    """매수일 세션 d 기준 매도 가격 {설정: [종목, 세션]} (경로 주문·보유 제외)."""
    out = {k: p.reg(m) for k, m in D1.items()}
    nxt = shift(p.O)
    ah = np.where(p.dst[None, :], p.vwap(19 * 60), p.vwap(18 * 60))
    chain = {"PM_09": shift(p.vwap(540)), "PM_08": shift(p.vwap(480)), "PM_06": shift(p.vwap(360)), "PM_04": shift(p.vwap(240)), "AH_K08": ah}
    after, fb = nxt, {}
    for k in ["PM_09", "PM_08", "PM_06", "PM_04", "AH_K08"]:
        fb[k] = ~np.isfinite(chain[k])
        out[k] = np.where(fb[k], after, chain[k])
        after = out[k]
    out[BASE] = nxt
    for k, m in D2.items():
        out[k] = shift(p.reg(m))
    return out, fb


def path_exit(o, h, l, ent, nxt, tp, sl, tr):
    """봉 배열 [n] 따라가기. 안 걸리면 다음 시가. 반환 (매도가, 걸린 봉 번호 또는 −1)."""
    hw = ent
    for k in range(len(o)):
        if not np.isfinite(o[k]):
            continue
        stop = ent * (1 - sl) if sl else (hw * (1 - tr) if tr else None)
        if stop is not None and l[k] <= stop:
            return min(stop, o[k]) if k else stop, k
        if tp and h[k] >= ent * (1 + tp):
            return ent * (1 + tp), k
        hw = max(hw, h[k])
    return nxt, -1


def cum(r):
    return float(np.prod(1 + np.asarray(r, float)) - 1)


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    n = len(x)
    if n < lag + 3:
        return None
    e = x - x.mean()
    s = e @ e / n + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
    return round(float(x.mean() / np.sqrt(s / n)), 2) if s > 0 else None


def mdd(r):
    v = np.concatenate([[1], np.cumprod(1 + np.asarray(r, float))])
    return float((v / np.maximum.accumulate(v) - 1).min())


def boot(a, b, rng, block=5):
    n = len(a)
    st = rng.integers(0, n, (NBOOT, int(np.ceil(n / block))))
    ix = ((st[:, :, None] + np.arange(block)) % n).reshape(NBOOT, -1)[:, :n]
    return float((np.log1p(a)[ix].sum(1) > np.log1p(b)[ix].sum(1)).mean())


def compare(a, b, rng, ew=None, ewb=None):
    d = a - b
    order = np.argsort(-(np.log1p(a) - np.log1p(b)))
    k1, k3 = np.delete(np.arange(len(a)), order[:1]), np.delete(np.arange(len(a)), order[:3])
    o = {"n": len(a), "cum": cum(a), "delta_pp": (cum(a) - cum(b)) * 100, "delta_wo1_pp": (cum(a[k1]) - cum(b[k1])) * 100,
         "delta_wo3_pp": (cum(a[k3]) - cum(b[k3])) * 100, "nw_t": nw_t(d), "win_vs_base": float((d > 0).mean()),
         "boot_p": boot(a, b, rng) if len(a) >= 15 else None, "sd": float(a.std(ddof=1)), "mdd": mdd(a), "up_days": float((a > 0).mean())}
    if ew is not None:
        o.update({"ew_cum": cum(ew), "excess_pp": (cum(a) - cum(ew)) * 100, "excess_nw_t": nw_t(a - ew), "win_vs_ew": float((a > ew).mean())})
    return o


def main():
    p = Px()
    mem = json.load(open(os.path.join(RES, "members_h2.json"), encoding="utf-8"))
    ext, fb = exit_table(p)
    nxt = ext[BASE]
    prev_close = np.full_like(p.O, np.nan)
    prev_close[:, 1:] = p.reg(960)[:, :-1]
    one = pd.read_parquet(os.path.join(CACHE, "bars1m_pick.parquet"))
    t = one.t.dt.tz_convert("America/New_York")
    one["d"], one["m"] = t.dt.strftime("%Y-%m-%d"), t.dt.hour * 60 + t.dt.minute
    one = one[one.v > 0]
    paths1 = {k: g for k, g in one.groupby(["symbol", "d"])}
    rows, ews, detail = [], [], []
    entries = [(v["entry"], v) for v in mem.values() if v["entry"] in p.di and v["entry"] <= "2026-12-23"]
    entries.sort(key=lambda z: z[0])
    openret = nxt / p.O - 1
    pickix, memix = {}, {}
    for e, v in entries:
        pickix[e] = [p.si[s] for s in v["ranking"][:5]]
        memix[e] = np.array([p.si[s] for s in v["members"] if s in p.si])
    elist = [e for e, _ in entries]
    for j, (e, v) in enumerate(entries):
        d = p.di[e]
        ent = p.O[:, d]
        P3, M = pickix[e][:3], memix[e]
        r, w = {"entry": e}, {"entry": e}
        for k, tab in ext.items():
            x = tab[:, d] / ent - 1
            r[k] = np.nanmean(x[P3]) if np.isfinite(x[P3]).any() else np.nan
            w[k] = np.nanmean(x[M]) if np.isfinite(x[M]).any() else np.nan
            for K in (1, 5):
                r[f"{k}|K{K}"] = np.nanmean(x[pickix[e][:K]]) if np.isfinite(x[pickix[e][:K]]).any() else np.nan
        for k, h in HOLD.items():
            js = [q for q in range(max(0, j - h + 1), j + 1)]
            r[k] = np.mean([np.nanmean(openret[pickix[elist[q]][:3], d]) for q in js])
            w[k] = np.mean([np.nanmean(openret[memix[elist[q]], d]) for q in js])
        # 걸어 두는 주문: 고른 종목은 1분봉, 100종목 평균은 5분봉
        cm = p.close_min[d]
        acc = {k: [] for k in PATHS}
        for rk, si in enumerate(P3, 1):
            s = p.sym[si]
            g = paths1.get((s, e))
            g = g[(g.m >= 570) & (g.m < cm)] if g is not None else None
            rec = {"entry": e, "rank": rk, "ticker": s, "entry_px": ent[si], "gap": ent[si] / prev_close[si, d] - 1,
                   **{k: tab[si, d] / ent[si] - 1 for k, tab in ext.items()}}
            for k, (tp, sl, tr) in PATHS.items():
                if g is None or not len(g) or not np.isfinite(ent[si]):
                    rec[k] = np.nan
                    continue
                px, hit = path_exit(g.o.to_numpy(), g.h.to_numpy(), g.l.to_numpy(), ent[si], nxt[si, d], tp, sl, tr)
                rec[k] = px / ent[si] - 1
                rec[k + "|hit"] = hit
                acc[k].append(rec[k])
            detail.append(rec)
        n5 = (cm - 570) // 5
        for k, (tp, sl, tr) in PATHS.items():
            r[k] = np.nanmean(acc[k])
            z = []
            for si in M:
                if np.isfinite(ent[si]) and np.isfinite(nxt[si, d]):
                    px, _ = path_exit(p.o5[si, d, 66:66 + n5], p.h5[si, d, 66:66 + n5], p.l5[si, d, 66:66 + n5], ent[si], nxt[si, d], tp, sl, tr)
                    z.append(px / ent[si] - 1)
            w[k] = np.mean(z) if z else np.nan
        gap = np.array([ent[si] / prev_close[si, d] - 1 for si in P3])
        base3 = np.array([openret[si, d] for si in P3])
        for k, (up, dn) in GAPS.items():
            skip = (gap >= up) if up else (gap <= dn)
            r[k] = np.nanmean(np.where(skip, 0.0, base3))
            w[k] = w[BASE]
        # 첫 체결 가격 점검: 09:31 가격·09:30 봉 VWAP에 산 결과
        for nm, alt in (("ent0931", p.C1[:, d, 0]), ("entvwap", p.w1[:, d, 0])):
            for k in ("D1_0935", "D1_0945", "D1_1000", BASE, "D2_1000"):
                x = ext[k][:, d] / alt - 1
                r[f"{k}|{nm}"] = np.nanmean(x[P3])
                w[f"{k}|{nm}"] = np.nanmean(x[M])
        for b in ("QQQ", "SOXX"):
            r[f"{b}|{BASE}"] = openret[p.si[b], d]
            r[f"{b}|D1_1000"] = ext["D1_1000"][p.si[b], d] / ent[p.si[b]] - 1
        rows.append(r)
        ews.append(w)
    R, W = pd.DataFrame(rows).set_index("entry"), pd.DataFrame(ews).set_index("entry")
    D = pd.DataFrame(detail)
    for b, ks in BLOCKS.items():
        R[b], W[b] = R[ks].mean(axis=1), W[ks].mean(axis=1)
    R.to_csv(os.path.join(RES, "daily.csv"), float_format="%.8f")
    W.to_csv(os.path.join(RES, "daily_ew.csv"), float_format="%.8f")
    D.to_csv(os.path.join(RES, "trades.csv"), index=False, float_format="%.6f")

    rng = np.random.default_rng(SEED)
    S = {"windows": WINS, "settings": {}, "blocks": {}}
    names = EXITS + list(GAPS)
    for w, (a, b) in WINS.items():
        r, ew = R.loc[a:b], W.loc[a:b]
        for k in names + list(BLOCKS):
            tgt = S["blocks"] if k in BLOCKS else S["settings"]
            x = r[k].to_numpy()
            assert np.isfinite(x).all(), (w, k, r.index[~np.isfinite(x)][:3])
            tgt.setdefault(k, {})[w] = compare(x, r[BASE].to_numpy(), rng, ew[k].to_numpy())
    # 판정
    J = {}
    for bk, ks in BLOCKS.items():
        z = S["blocks"][bk]
        c = {"1": z["H2"]["delta_pp"] > 0 and z["N2"]["delta_pp"] > 0, "2": z["Q3"]["delta_pp"] > 0 and z["Q4"]["delta_pp"] > 0,
             "3": z["H2"]["delta_wo3_pp"] > 0, "4": z["N2"]["delta_wo1_pp"] > 0,
             "5": np.mean([S["settings"][k]["H2"]["delta_pp"] > 0 for k in ks]) >= 2 / 3,
             "6": z["H2"]["excess_pp"] > 0 and z["N2"]["excess_pp"] > 0}
        J[bk] = {**{k: bool(v) for k, v in c.items()}, "pass": bool(all(c.values())), "n_pass": int(sum(c.values()))}
    S["judge"] = J
    # 전방 확인
    fw = {}
    for nm, pool in (("all46", EXITS), ("manual", MANUAL)):
        q3 = {k: S["settings"][k]["Q3"]["cum"] for k in pool}
        best = max(q3, key=q3.get)
        fw[nm] = {"q3_best": best, "q3_cum": q3[best], "q4_cum": S["settings"][best]["Q4"]["cum"], "q4_base": S["settings"][BASE]["Q4"]["cum"],
                  "q4_rank": int(1 + sum(S["settings"][k]["Q4"]["cum"] > S["settings"][best]["Q4"]["cum"] for k in pool)), "pool": len(pool)}
        for L in (21, 42, 63):
            lg = np.log1p(R[pool])
            tr = lg.rolling(L).sum().shift(1)
            # 다음 날까지 가격이 필요한 설정은 결정 때 아직 모를 수 있어 하루 더 늦춘다
            tr = tr.shift(1)
            ok = tr.notna().all(axis=1)
            ch = tr[ok].idxmax(axis=1)
            rr = pd.Series([R.at[e, c] for e, c in ch.items()], index=ch.index)
            for w in ("H2", "N2", "Q4"):
                a, b = WINS[w]
                q = rr.loc[a:b]
                bb = R.loc[q.index, BASE]
                fw[nm][f"move{L}_{w}"] = {"n": len(q), "cum": cum(q), "base": cum(bb), "delta_pp": (cum(q) - cum(bb)) * 100,
                                          "top_choices": ch.loc[a:b].value_counts().head(3).to_dict()}
    S["forward"] = fw
    # 대량 탐색 지표(H2, 50개)
    H = R.loc[WINS["H2"][0]:WINS["H2"][1], names]
    bi = int(np.argmax([cum(H[k]) for k in names]))
    S["overfit"] = {"best": names[bi], "line": overfit.report_line(H.to_numpy(), bi, 7)}
    # 표본 문제
    smp = {}
    for w in ("H2", "N2"):
        a, b = WINS[w]
        x, y = R.loc[a:b, BASE].to_numpy(), W.loc[a:b, BASE].to_numpy()
        d = x - y
        o = {"n": len(d), "mean_pp": d.mean() * 100, "sd_pp": d.std(ddof=1) * 100, "t": d.mean() / d.std(ddof=1) * np.sqrt(len(d)),
             "lose_day_share": float((d < 0).mean())}
        o["n_for_t2"] = float((2 * d.std(ddof=1) / d.mean()) ** 2) if d.mean() > 0 else None
        for n in (2, 3, 5, 10, 20, 40):
            if len(d) > n:
                dd = [cum(x[i:i + n]) - cum(y[i:i + n]) for i in range(len(d) - n + 1)]
                o[f"behind_{n}"] = float(np.mean(np.array(dd) < 0))
                o[f"behind_{n}_worse_than_1pp"] = float(np.mean(np.array(dd) < -0.00995))
        smp[w] = o
    S["sample"] = smp
    S["recent_trades"] = [{"entry": e, "top3": R.at[e, BASE], "ew": W.at[e, BASE], "qqq": R.at[e, f"QQQ|{BASE}"], "d1_0935": R.at[e, "D1_0935"],
                           "d1_1000": R.at[e, "D1_1000"], "d2_0935": R.at[e, "D2_0935"], "tickers": mem_t} for e, mem_t in
                          [(e, v["ranking"][:3]) for e, v in entries if e >= "2026-12-17"]]
    # K·QQQ·첫 체결
    S["K"] = {w: {f"{k}|K{K}": cum(R.loc[a:b, f"{k}|K{K}"]) for k in ("D1_0935", "D1_1000", BASE, "D2_0935") for K in (1, 5)} for w, (a, b) in WINS.items()}
    S["entry_check"] = {w: {c: {"top3": cum(R.loc[a:b, c]), "ew": cum(W.loc[a:b, c])} for c in R.columns if "|ent" in c} for w, (a, b) in WINS.items()}
    S["bench"] = {w: {c: cum(R.loc[a:b, c]) for c in R.columns if c.startswith(("QQQ", "SOXX"))} for w, (a, b) in WINS.items()}
    # 스프레드 민감도: 매일 한 번 사고 한 번 판다(기준은 종목이 95%쯤 바뀌어 같은 회전으로 친다)
    S["spread"] = {w: {k: {str(s): cum(R.loc[a:b, k] - 2 * s) for s in (0, .001, .0025)} for k in (BASE, "D1_0935", "D1_0945", "D1_1000", "D2_0935")} for w, (a, b) in WINS.items()}
    pf = [p.si[s] for v in mem.values() for s in v["ranking"][:3] if s in p.si]
    S["fallback"] = {k: float(np.mean([fb[k][p.si[s], p.di[e]] for e, v in entries if e <= "2026-12-22" for s in v["ranking"][:3]])) for k in fb}
    # 구간 나누기
    seq = [("시가→09:35", None, "D1_0935"), ("09:35→09:45", "D1_0935", "D1_0945"), ("09:45→10:00", "D1_0945", "D1_1000"), ("10:00→11:00", "D1_1000", "D1_1100"),
           ("11:00→종가", "D1_1100", "D1_CLOSE"), ("종가→프리장 09:00", "D1_CLOSE", "PM_09"), ("프리장 09:00→다음 시가", "PM_09", BASE),
           ("다음 시가→09:35", BASE, "D2_0935"), ("09:35→10:00(다음 날)", "D2_0935", "D2_1000"), ("10:00→종가(다음 날)", "D2_1000", "D2_CLOSE")]
    seg = {}
    for w, (a, b) in WINS.items():
        out = {}
        for nm, u, v_ in seq:
            pk, ee = [], []
            for e, v in entries:
                if a <= e <= b:
                    d = p.di[e]
                    st = p.O[:, d] if u is None else ext[u][:, d]
                    lr = np.log(ext[v_][:, d] / st)
                    pk.append(np.nanmean(lr[pickix[e][:3]]))
                    ee.append(np.nanmean(lr[memix[e]]))
            pk, ee = np.array(pk), np.array(ee)
            out[nm] = {"pick_pp": pk.mean() * 100, "ew_pp": ee.mean() * 100, "excess_pp": (pk - ee).mean() * 100, "nw_t": nw_t(pk - ee), "pos": float((pk > ee).mean())}
        seg[w] = out
    S["segments"] = seg
    json.dump(S, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    return S


if __name__ == "__main__":
    main()
