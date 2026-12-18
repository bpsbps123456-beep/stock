"""선택·통계 분석(BRIEF §4~§7): 이동 선택(META)·고정 선택(FIXED)·무작위 K·순위 IC·선택 편향·판정.
입력: results/engine/*(엔진 결과). 출력: results/analysis/.
사용: py code/analysis/analysis.py   (작업 폴더 무관, 결정적)

해석(BRIEF에 없는 세부, 결과 전에 정함):
- 구간은 진입일 기준. 수익은 비용 0%가 본값, 편도 0.10%·0.25%는 회전율 × 비용을 그날 수익에서 뺀 민감도.
- META 점수 창 = 진입일 d의 행 i에 대해 행 i-M-1 … i-2(M개). 엔진 지수(05-05 시작) 기준이라 M=20 META는 06-04부터 산다
  (독립 재구현은 05-04 현금 행을 넣어 06-03부터; 05-04는 모든 설정이 0%라 점수에 영향 없음).
- 동점 = 후보 설정 이름을 파이썬 문자열 정렬한 뒤 첫째(np.argmax). 샤프 점수에서 표준편차 0인 후보는 고르지 않음(-inf).
- META 회전율 = 그날 고른 설정의 비중과 전날 META 비중(전날 고른 설정의 비중)의 Σ|차|. META 첫날은 직전 비중 0.
  비중은 신호에서 순위를 다시 매겨 만든다(BRIEF 동점 규칙). 엔진 수익·회전율·TOP 종목과 전부 일치하는지 먼저 검사한다.
- FIXED 계열별·봉별은 TOP 747개 안에서(K 무관). 봉별 FIXED는 S0(na)를 넣지 않는다(S0은 계열 S0 FIXED로 따로 있음).
  봉별 META 후보는 지시대로 그 봉의 K3 TOP + S0 K3 TOP.
- 무작위 K: default_rng(20261218)로 K=1,3,5 순서로 (1000, 158 진입일, 51종목) 균등 난수를 뽑고 진입·청산가가 있는
  종목 중 가장 작은 K개를 같은 비중으로 산다. 구간 누적은 같은 경로에서 자른다.
- 순위 IC: 결정일 t의 신호와 진입일 t+1의 종목 보유 수익(시가→시가)의 스피어먼(평균 순위). 두 값이 모두 있는 종목 10개
  미만이거나 한쪽이 상수면 그날 결측. 초과수익과 원수익은 단면 순위가 같다. 계열 IC = 그 계열 신호들의 일별 IC 평균의
  일별 열로 평균·t를 낸다.
- 판정 5: 고른 설정 = (a) 앞 구간 고정 1위의 계열, (b) META 본 시험이 그 구간에서 고른 계열의 선택 빈도 가중 계열 IC.
  둘 다 앞·뒤 구간 양수여야 통과.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(F, "code"))
from gbrc import overfit  # noqa: E402
from universe import universe  # noqa: E402

ENG = os.path.join(F, "results", "engine")
OUT = os.path.join(F, "results", "analysis")
INDEP = os.path.join(F, "results", "indep")

WINDOWS = {
    "front": ("2026-07-01", "2026-10-30"),
    "back": ("2026-11-02", "2026-12-17"),
    "q4": ("2026-10-01", "2026-12-17"),
    "dec": ("2026-12-01", "2026-12-17"),
    "full": ("2026-07-01", "2026-12-17"),
}
COSTS = (0.001, 0.0025)
FAMILIES = [f"S{i}" for i in range(10)]
BARS = ["15m", "40m", "60m", "240m", "1d"]
REBOUND = {"S3", "S4", "S5", "S6", "S7"}
SUBSET_SIGNALS = ["S0|na|W3", "S0|na|W5", "S3|15m|W3", "S3|60m|W5", "S6|15m|W2", "S6|60m|W5", "S7|40m|W3", "S2|60m|W5"]
SEED = 20261218
NRAND = 1000
MIN_IC_N = 10


def parse(cfg):
    p = cfg.split("|")
    return {"family": p[0], "bar": p[1], "W": int(p[2][1:]), "K": int(p[3][1:]), "side": p[4], "sid": "|".join(p[:3])}


def pct(x, nd=2):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, nd)


def r4(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ----------------------------------------------------------------------------- variant data
class Variant:
    """엔진 결과 한 변형. 순위를 신호에서 다시 매겨 설정별 보유 종목(held)을 만든다."""

    def __init__(self, name, sigfile, stockret):
        self.name = name
        ret = pd.read_parquet(os.path.join(ENG, f"config_returns_{name}.parquet"))
        self.ret = ret
        self.tov = pd.read_parquet(os.path.join(ENG, f"turnover_{name}.parquet"))
        self.nh = pd.read_parquet(os.path.join(ENG, f"n_held_{name}.parquet"))
        self.dates = pd.DatetimeIndex(ret.index)
        self.cfgs = [c for c in ret.columns if c not in ("EW", "SOXX")]
        self.top = [c for c in self.cfgs if c.endswith("TOP")]
        sig = pd.read_parquet(os.path.join(ENG, sigfile))
        self.sessions = pd.DatetimeIndex(sig.index.get_level_values(0).unique())
        self.tickers = list(sig.index.get_level_values(1).unique())
        assert self.tickers == sorted(self.tickers)
        nS, N = len(self.sessions), len(self.tickers)
        assert list(sig.index.get_level_values(1)[:N]) == self.tickers
        self.sids = list(sig.columns)
        self.S = sig.to_numpy().reshape(nS, N, len(self.sids))
        sr = pd.read_parquet(os.path.join(ENG, stockret))[self.tickers]
        assert pd.DatetimeIndex(sr.index).equals(self.sessions)
        self.R = sr.to_numpy()                      # (nS, N) 보유 수익, 진입일 세션 기준
        self.sess_of_entry = self.sessions.get_indexer(self.dates)
        assert (self.sess_of_entry >= 1).all()
        self._orders = {}
        self._held = {}

    def orders(self, sid):
        if sid not in self._orders:
            j = self.sids.index(sid)
            j0 = self.sids.index("S0|na|" + sid.split("|")[2])
            per = []
            for t in range(self.S.shape[0]):
                v = self.S[t, :, j]
                idx = np.where(np.isfinite(v))[0]
                if idx.size == 0:
                    per.append(idx)
                    continue
                s0 = self.S[t, idx, j0]
                s0 = np.where(np.isfinite(s0), s0, -np.inf)
                o = np.lexsort((idx, -s0, -v[idx]))   # 신호 내림 → S0 내림 → 티커 오름(티커는 정렬돼 있어 위치 = 알파벳 순위)
                per.append(idx[o])
            self._orders[sid] = per
        return self._orders[sid]

    def held(self, cfg):
        """설정의 진입일별 보유 종목 위치 배열 목록(길이 = 진입일 수)."""
        if cfg not in self._held:
            p = parse(cfg)
            per = self.orders(p["sid"])
            out = []
            for d in self.sess_of_entry:
                o = per[d - 1]
                sel = o[:p["K"]] if p["side"] == "TOP" else o[::-1][:p["K"]]
                out.append(sel[np.isfinite(self.R[d, sel])] if sel.size else sel)
            self._held[cfg] = out
        return self._held[cfg]

    def weights(self, cfg, i):
        w = np.zeros(len(self.tickers))
        h = self.held(cfg)[i]
        if h.size:
            w[h] = 1.0 / h.size
        return w

    def recon_check(self, cfgs=None, picks=None):
        """신호에서 다시 만든 비중의 수익·회전율·보유 수(·TOP 종목)가 엔진과 같은지."""
        cfgs = cfgs or self.cfgs
        maxr = maxt = 0.0
        bad_nh = bad_picks = 0
        tick = np.array(self.tickers)
        for c in cfgs:
            hl = self.held(c)
            prev = np.zeros(len(self.tickers))
            rr = np.zeros(len(hl))
            tv = np.zeros(len(hl))
            nh = np.zeros(len(hl), int)
            for i, (h, d) in enumerate(zip(hl, self.sess_of_entry)):
                w = np.zeros(len(self.tickers))
                if h.size:
                    w[h] = 1.0 / h.size
                    rr[i] = self.R[d, h].mean()
                tv[i] = np.abs(w - prev).sum()
                nh[i] = h.size
                prev = w
                if picks is not None and c in picks.columns and i < len(picks):
                    if ",".join(tick[h]) != picks[c].iloc[i]:
                        bad_picks += 1
            maxr = max(maxr, float(np.abs(rr - self.ret[c].to_numpy()).max()))
            maxt = max(maxt, float(np.abs(tv - self.tov[c].to_numpy()).max()))
            bad_nh += int((nh != self.nh[c].to_numpy()).sum())
        return {"configs": len(cfgs), "max_abs_ret_diff": maxr, "max_abs_turnover_diff": maxt,
                "n_held_mismatch": bad_nh, "picks_mismatch": bad_picks if picks is not None else None,
                "ok": maxr < 1e-12 and maxt < 1e-9 and bad_nh == 0 and (picks is None or bad_picks == 0)}


# ----------------------------------------------------------------------------- strategies
def wmask(dates, w):
    a, b = WINDOWS[w]
    return (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))


def run_meta(V, cands, M=20, score="cum", ret_src=None):
    """이동 선택. 반환 dict(ret, tov, chosen, score, ncash) — 지수 = 진입일, 살아나기 전은 NaN/None."""
    cands = sorted(cands)
    src = V if ret_src is None else ret_src
    Rm = src.ret[cands].to_numpy()
    n = len(Rm)
    chosen = [None] * n
    sc = np.full(n, np.nan)
    for i in range(M + 1, n):
        win = Rm[i - M - 1:i - 1]
        if score == "cum":
            s = np.prod(1.0 + win, axis=0) - 1.0
        else:
            mu, sd = win.mean(axis=0), win.std(axis=0, ddof=1)
            s = np.where(sd > 0, mu / np.where(sd > 0, sd, 1.0), -np.inf)
        j = int(np.argmax(s))
        chosen[i] = cands[j]
        sc[i] = s[j]
    return finish_meta(V, chosen, sc)


def finish_meta(V, chosen, sc=None):
    n = len(V.dates)
    r = np.full(n, np.nan)
    tv = np.full(n, np.nan)
    nh = np.full(n, np.nan)
    prev = np.zeros(len(V.tickers))
    for i in range(n):
        c = chosen[i]
        if c is None:
            continue
        r[i] = V.ret[c].iat[i]
        w = V.weights(c, i)
        tv[i] = np.abs(w - prev).sum()
        nh[i] = V.held(c)[i].size
        # 비중에서 다시 낸 수익이 엔진 수익과 같은지
        h = V.held(c)[i]
        rr = V.R[V.sess_of_entry[i], h].mean() if h.size else 0.0
        assert abs(rr - r[i]) < 1e-12, (c, i)
        prev = w
    return {"ret": pd.Series(r, V.dates), "tov": pd.Series(tv, V.dates), "nheld": pd.Series(nh, V.dates),
            "chosen": pd.Series(chosen, V.dates, dtype=object),
            "score": pd.Series(sc if sc is not None else np.full(n, np.nan), V.dates)}


def fixed_strategy(V, cfg):
    return {"ret": V.ret[cfg].astype(float), "tov": V.tov[cfg].astype(float), "nheld": V.nh[cfg].astype(float),
            "chosen": pd.Series([cfg] * len(V.dates), V.dates, dtype=object)}


def bench_strategy(V, col):
    return {"ret": V.ret[col].astype(float), "tov": pd.Series(0.0, V.dates), "nheld": pd.Series(np.nan, V.dates),
            "chosen": pd.Series([col] * len(V.dates), V.dates, dtype=object)}


def cum(x):
    return float(np.prod(1.0 + np.asarray(x, float)) - 1.0)


def mdd(x):
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(x, float))])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def metrics(strat, ew, w):
    m = wmask(strat["ret"].index, w)
    r = strat["ret"][m].to_numpy()
    e = ew[m].to_numpy()
    tv = strat["tov"][m].to_numpy()
    if np.isnan(r).any():
        return {"n_days": int(m.sum()), "live_days": int(np.isfinite(r).sum()), "note": "not live for whole window"}
    out = {"n_days": int(m.sum()), "cum": pct(cum(r)), "cum_EW": pct(cum(e)), "excess": pct(cum(r) - cum(e)),
           "mdd": pct(mdd(r)), "hit_vs_EW": pct(np.mean(r > e)), "mean_turnover": r4(np.mean(tv)),
           "mean_daily": r4(np.mean(r) * 100, 4)}
    for c in COSTS:
        out[f"cum_cost{c * 100:.2f}"] = pct(cum(r - c * tv))
    nh = strat["nheld"][m].to_numpy()
    out["cash_days"] = int(np.nansum(nh == 0)) if np.isfinite(nh).any() else None
    return out


def best_by_front(V, cands, w="front"):
    cands = sorted(cands)
    m = wmask(V.dates, w)
    s = np.prod(1.0 + V.ret.loc[m, cands].to_numpy(), axis=0) - 1.0
    j = int(np.argmax(s))
    return cands[j], float(s[j])


def build_strategies(V, carry=None):
    """한 변형 안에서 META·FIXED를 모두 다시 고른다. carry: 다른 변형의 고른 설정을 그대로 쓴 것(10:00 체결용)."""
    top = V.top
    k3 = [c for c in top if parse(c)["K"] == 3]
    k3bot = [c for c in V.cfgs if parse(c)["K"] == 3 and parse(c)["side"] == "BOT"]
    S = {}
    S["META_main"] = run_meta(V, k3, 20, "cum")
    S["META_M10"] = run_meta(V, k3, 10, "cum")
    S["META_sharpe"] = run_meta(V, k3, 20, "sharpe")
    S["META_all747"] = run_meta(V, top, 20, "cum")
    S["META_rebound"] = run_meta(V, [c for c in k3 if parse(c)["family"] in REBOUND], 20, "cum")
    S["META_bidir"] = run_meta(V, k3 + k3bot, 20, "cum")
    for b in BARS:
        S[f"META_bar_{b}"] = run_meta(V, [c for c in k3 if parse(c)["bar"] in (b, "na")], 20, "cum")
    S["META16"] = run_meta(V, [f"{s}|K{k}|TOP" for s in SUBSET_SIGNALS for k in (1, 3)], 20, "cum")
    fixed = {}
    cfg, sc = best_by_front(V, top)
    fixed["FIXED_overall"] = (cfg, sc)
    for f in FAMILIES:
        fixed[f"FIXED_fam_{f}"] = best_by_front(V, [c for c in top if parse(c)["family"] == f])
    for b in BARS:
        fixed[f"FIXED_bar_{b}"] = best_by_front(V, [c for c in top if parse(c)["bar"] == b])
    for k, (c, _) in fixed.items():
        S[k] = fixed_strategy(V, c)
    if carry is not None:
        S["META_main_carry"] = finish_meta(V, list(carry["META_main"]["chosen"]))
        S["FIXED_overall_carry"] = fixed_strategy(V, carry["FIXED_overall"]["chosen"].iat[0])
    S["EW"] = bench_strategy(V, "EW")
    S["SOXX"] = bench_strategy(V, "SOXX")
    return S, {k: {"config": c, "front_cum": pct(s)} for k, (c, s) in fixed.items()}


# ----------------------------------------------------------------------------- random K
def random_baseline(V):
    rng = np.random.default_rng(SEED)
    R = V.R[V.sess_of_entry]                 # (n, N)
    valid = np.isfinite(R)
    Rz = np.where(valid, R, 0.0)
    n, N = R.shape
    out, paths = {}, {}
    for K in (1, 3, 5):
        assert (valid.sum(axis=1) >= K).all()
        u = rng.random((NRAND, n, N))
        u[:, ~valid] = np.inf
        idx = np.argpartition(u, K - 1, axis=2)[..., :K]
        rr = np.take_along_axis(np.broadcast_to(Rz, (NRAND, n, N)), idx, axis=2).mean(axis=2)   # (NRAND, n)
        paths[K] = rr
        out[K] = {}
        for w in ("back", "q4", "front", "dec", "full"):
            m = wmask(V.dates, w)
            c = np.prod(1.0 + rr[:, m], axis=1) - 1.0
            out[K][w] = c
    return out, paths


def pct_rank(dist, x):
    return float(np.mean(dist < x) * 100.0)


# ----------------------------------------------------------------------------- IC
def spearman_day(s, y):
    m = np.isfinite(s) & np.isfinite(y)
    if m.sum() < MIN_IC_N:
        return np.nan
    a = stats.rankdata(s[m])
    b = stats.rankdata(y[m])
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def ic_matrix(V, Rh):
    """Rh: (nS, N) 진입일 세션 기준 보유 수익. 반환 DataFrame(진입일 × 신호) 일별 IC."""
    nS = V.S.shape[0]
    ic = np.full((nS - 1, len(V.sids)), np.nan)
    for t in range(nS - 1):
        y = Rh[t + 1]
        if np.isfinite(y).sum() < MIN_IC_N:
            continue
        for j in range(len(V.sids)):
            ic[t, j] = spearman_day(V.S[t, :, j], y)
    return pd.DataFrame(ic, index=V.sessions[1:], columns=V.sids)


def ic_stats(series):
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"mean": r4(np.mean(x)) if n else None, "t": None, "n": n}
    sd = x.std(ddof=1)
    return {"mean": r4(x.mean()), "t": r4(x.mean() / sd * np.sqrt(n), 2) if sd > 0 else None, "n": n}


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    summary = {"brief": "BRIEF.md §4~§7 (freeze.json sha256 6dc78e75…); 비용 본값 0%", "interpretation": __doc__.split("해석")[1].strip()}
    u51 = sorted(universe())
    c40 = sorted(universe(core=True))
    VO = Variant("u51_open", "signals_u51.parquet", "stock_ret_open.parquet")
    V10 = Variant("u51_10", "signals_u51.parquet", "stock_ret_10.parquet")
    V40 = Variant("core40_open", "signals_core40.parquet", "stock_ret_open.parquet")
    assert VO.tickers == u51 and V40.tickers == c40
    picks = pd.read_parquet(os.path.join(ENG, "picks_u51_open.parquet"))

    # 0. 비중 재구성 검사(전 설정)
    summary["reconstruction_check"] = {
        "u51_open": VO.recon_check(picks=picks), "u51_10": V10.recon_check(), "core40_open": V40.recon_check()}
    assert all(v["ok"] for v in summary["reconstruction_check"].values()), summary["reconstruction_check"]

    # 1. 전략·지표
    SO, fixO = build_strategies(VO)
    S10, fix10 = build_strategies(V10, carry=SO)
    S40, fix40 = build_strategies(V40)
    summary["fixed_choices"] = {"u51_open": fixO, "u51_10": fix10, "core40_open": fix40}
    rows = []
    allS = {"u51_open": (VO, SO), "u51_10": (V10, S10), "core40_open": (V40, S40)}
    metr = {}
    for vn, (V, S) in allS.items():
        ew = S["EW"]["ret"]
        metr[vn] = {}
        for sname, st in S.items():
            metr[vn][sname] = {}
            for w in WINDOWS:
                mm = metrics(st, ew, w)
                metr[vn][sname][w] = mm
                cfg = st["chosen"].iat[-1] if sname.startswith(("FIXED", "EW", "SOXX")) else "rolling"
                rows.append({"variant": vn, "strategy": sname, "config": cfg, "window": w, **mm})
    head = pd.DataFrame(rows)
    head.to_csv(os.path.join(OUT, "headline.csv"), index=False, encoding="utf-8-sig")
    summary["metrics"] = metr
    summary["last_day_note"] = "진입일 2026-12-17 보유분은 12-18 시가가 없어 12-17 16:00 종가에 판 값(시가→종가)."

    ewO = SO["EW"]["ret"]
    meta = SO["META_main"]
    fixed_cfg = fixO["FIXED_overall"]["config"]
    fx = SO["FIXED_overall"]

    # (1) 가장 좋은 초과 하루 뺀 뒤 구간 초과수익
    mb = wmask(VO.dates, "back")
    ex_day = (meta["ret"] - ewO)[mb]
    best_day = ex_day.idxmax()
    keep = mb & (VO.dates != best_day)
    ex_wo = cum(meta["ret"][keep]) - cum(ewO[keep])
    fx_day = (fx["ret"] - ewO)[mb]
    fx_best = fx_day.idxmax()
    keepf = mb & (VO.dates != fx_best)
    summary["best_day_removed"] = {
        "META_main": {"best_day": str(best_day.date()), "best_day_excess": pct(ex_day.max()),
                      "back_excess": metr["u51_open"]["META_main"]["back"]["excess"], "back_excess_wo_best": pct(ex_wo)},
        "FIXED_overall": {"best_day": str(fx_best.date()), "best_day_excess": pct(fx_day.max()),
                          "back_excess_wo_best": pct(cum(fx["ret"][keepf]) - cum(ewO[keepf]))}}

    # (2) 무작위 K
    rnd, rpaths = random_baseline(VO)
    rb = {"seed": SEED, "draws": NRAND, "rule": "K=1,3,5 순서, (1000×158×51) 균등 난수, 진입·청산가 있는 종목 중 최소 K개 같은 비중",
          "distribution": {}, "percentile_of": {}}
    for K in (1, 3, 5):
        rb["distribution"][f"K{K}"] = {w: {"p10": pct(np.percentile(d, 10)), "p50": pct(np.percentile(d, 50)),
                                           "p90": pct(np.percentile(d, 90)), "mean": pct(d.mean())}
                                       for w, d in rnd[K].items()}
    fK = parse(fixed_cfg)["K"]
    for name, st, K in (("META_main", meta, 3), ("FIXED_overall", fx, fK)):
        rb["percentile_of"][name] = {"K_compared": K}
        for w in ("back", "q4", "front", "dec", "full"):
            x = cum(st["ret"][wmask(VO.dates, w)])
            rb["percentile_of"][name][w] = {"cum": pct(x), "percentile": round(pct_rank(rnd[K][w], x), 1),
                                            "p90": pct(np.percentile(rnd[K][w], 90)),
                                            "above_p90": bool(x > np.percentile(rnd[K][w], 90))}
    with open(os.path.join(OUT, "random_baseline.json"), "w", encoding="utf-8") as fh:
        json.dump(rb, fh, ensure_ascii=False, indent=1)
    summary["random_baseline"] = rb

    # (3) 순위 IC
    t1 = time.time()
    Rh = {1: VO.R,
          3: pd.read_parquet(os.path.join(ENG, "stock_ret_open_h3.parquet"))[VO.tickers].to_numpy(),
          5: pd.read_parquet(os.path.join(ENG, "stock_ret_open_h5.parquet"))[VO.tickers].to_numpy()}
    IC = {h: ic_matrix(VO, Rh[h]) for h in (1, 3, 5)}
    icw = ("front", "back", "q4")
    ic_rows = []
    for sid in VO.sids:
        p = sid.split("|")
        row = {"signal": sid, "family": p[0], "bar": p[1], "W": int(p[2][1:])}
        for w in icw:
            m = wmask(IC[1].index, w)
            st = ic_stats(IC[1].loc[m, sid])
            row.update({f"ic1_{w}_mean": st["mean"], f"ic1_{w}_t": st["t"], f"ic1_{w}_n": st["n"]})
            for h in (3, 5):
                x = IC[h].loc[wmask(IC[h].index, w), sid].to_numpy()
                row[f"ic{h}_{w}_mean"] = r4(np.nanmean(x)) if np.isfinite(x).any() else None
        ic_rows.append(row)
    icdf = pd.DataFrame(ic_rows)
    icdf.to_csv(os.path.join(OUT, "ic_signals.csv"), index=False, encoding="utf-8-sig")

    def agg(cols, label):
        out = {}
        for w in icw:
            m1 = wmask(IC[1].index, w)
            daily = IC[1].loc[m1, cols].mean(axis=1, skipna=True)
            st = ic_stats(daily)
            d = {"mean": st["mean"], "t": st["t"], "n": st["n"], "n_signals": len(cols),
                 "mean_of_signal_means": r4(IC[1].loc[m1, cols].mean(axis=0, skipna=True).mean())}
            for h in (3, 5):
                mh = wmask(IC[h].index, w)
                d[f"h{h}_mean"] = r4(IC[h].loc[mh, cols].mean(axis=1, skipna=True).mean())
            out[w] = d
        return out

    fam_ic = {f: agg([s for s in VO.sids if s.split("|")[0] == f], f) for f in FAMILIES}
    fb_ic = {}
    for f in FAMILIES:
        for b in (["na"] if f == "S0" else BARS):
            cols = [s for s in VO.sids if s.split("|")[0] == f and s.split("|")[1] == b]
            if cols:
                fb_ic[f"{f}|{b}"] = agg(cols, f"{f}|{b}")
    summary["ic"] = {"rule": f"결정일 t 신호 vs 진입일 t+1 보유 수익 스피어먼, 종목 {MIN_IC_N}개 미만 결측. h3·h5는 겹치는 보유라 평균만.",
                     "by_family": fam_ic, "by_family_bar": fb_ic,
                     "top_signals_back": icdf.sort_values("ic1_back_mean", ascending=False).head(10)[
                         ["signal", "ic1_front_mean", "ic1_front_t", "ic1_back_mean", "ic1_back_t", "ic1_q4_mean"]].to_dict("records"),
                     "runtime_sec": round(time.time() - t1, 1)}

    # (4) 앞·뒤 순위 상관
    top = VO.top
    fc = np.prod(1 + VO.ret.loc[wmask(VO.dates, "front"), top].to_numpy(), axis=0) - 1
    bc = np.prod(1 + VO.ret.loc[wmask(VO.dates, "back"), top].to_numpy(), axis=0) - 1
    qc = np.prod(1 + VO.ret.loc[wmask(VO.dates, "q4"), top].to_numpy(), axis=0) - 1
    ewb = cum(ewO[wmask(VO.dates, "back")])
    rho, pv = stats.spearmanr(fc, bc)
    summary["front_back_rank_corr"] = {
        "spearman_747TOP": r4(rho), "p": r4(pv, 6),
        "share_beating_EW_back": pct(np.mean(bc > ewb)),
        "back_cum_quantiles": {q: pct(np.quantile(bc, q / 100)) for q in (10, 50, 90)},
        "front_top10_back_mean": pct(bc[np.argsort(-fc)[:10]].mean()),
        "back_rank_of_FIXED_overall": int((bc > bc[top.index(fixed_cfg)]).sum()) + 1,
        "best_back_config": top[int(np.argmax(bc))], "best_back_cum": pct(bc.max()),
        "best_q4_config": top[int(np.argmax(qc))], "best_q4_cum": pct(qc.max())}

    # (5) 선택 편향
    ov = {"generation_note": "지시대로 generation=1(반도체 상대강도 계열 1세대). BRIEF 머리줄: 같은 11~12월 창 종목 선택 탐색으로는 데스크 31세대 뒤 32번째."}
    mf = wmask(VO.dates, "full")
    Mfull = VO.ret.loc[mf, top].to_numpy()
    ch = top.index(fixed_cfg)
    try:
        ov["full_report_line"] = overfit.report_line(Mfull, ch, generation=1)
        pb = overfit.cscv_pbo(Mfull, 8)
        eff = overfit.effective_trials(Mfull)
        ds = overfit.deflated_sharpe(Mfull[:, ch], overfit._metric(Mfull, "sharpe"), eff)
        ov["full"] = {"rows": int(Mfull.shape[0]), "cols": int(Mfull.shape[1]), "chosen": fixed_cfg, "pbo": pb,
                      "effective_trials": eff, "dsr": ds}
    except Exception as e:  # noqa: BLE001
        ov["full_error"] = f"{type(e).__name__}: {e}"
    Mb = VO.ret.loc[mb, top].to_numpy()
    ov["back"] = {"rows": int(Mb.shape[0]), "cols": int(Mb.shape[1]), "chosen": fixed_cfg}
    for key, fn in (("pbo", lambda: overfit.cscv_pbo(Mb, 8)), ("effective_trials", lambda: overfit.effective_trials(Mb))):
        try:
            ov["back"][key] = fn()
        except Exception as e:  # noqa: BLE001
            ov["back"][key + "_error"] = f"{type(e).__name__}: {e}"
    try:
        ov["back"]["dsr"] = overfit.deflated_sharpe(Mb[:, ch], overfit._metric(Mb, "sharpe"),
                                                    ov["back"].get("effective_trials"))
    except Exception as e:  # noqa: BLE001
        ov["back"]["dsr_error"] = f"{type(e).__name__}: {e}"
    # META 본 시험의 뒤 구간 DSR(시행 = K3 후보 249개의 유효 시행)
    try:
        k3 = [c for c in top if parse(c)["K"] == 3]
        Mk3 = VO.ret.loc[mb, k3].to_numpy()
        eff3 = overfit.effective_trials(Mk3)
        ov["back"]["META_main_dsr_vs_K3"] = overfit.deflated_sharpe(meta["ret"][mb].to_numpy(), overfit._metric(Mk3, "sharpe"), eff3)
        ov["back"]["K3_effective_trials"] = eff3
    except Exception as e:  # noqa: BLE001
        ov["back"]["META_dsr_error"] = f"{type(e).__name__}: {e}"
    summary["overfit"] = ov

    # (6) META 선택 기록
    live = meta["chosen"].notna()
    mc = pd.DataFrame({"entry_date": VO.dates.date, "chosen_id": meta["chosen"].to_numpy(), "score": meta["score"].to_numpy(),
                       "ret": meta["ret"].to_numpy(), "turnover": meta["tov"].to_numpy(), "n_held": meta["nheld"].to_numpy(),
                       "EW": ewO.to_numpy()})
    mc = mc[live.to_numpy()]
    picks_txt = []
    tick = np.array(VO.tickers)
    for i in np.where(live.to_numpy())[0]:
        picks_txt.append(",".join(tick[VO.held(meta["chosen"].iat[i])[i]]))
    mc["picks"] = picks_txt
    mc.to_csv(os.path.join(OUT, "meta_choice.csv"), index=False, encoding="utf-8-sig")

    def freq(mask):
        ch_ = meta["chosen"][mask & live]
        p = pd.DataFrame([parse(c) for c in ch_])
        sw = int((ch_.to_numpy()[1:] != ch_.to_numpy()[:-1]).sum())
        return {"days": int(len(ch_)), "switches": sw, "distinct_configs": int(ch_.nunique()),
                "family": p["family"].value_counts().to_dict(), "bar": p["bar"].value_counts().to_dict(),
                "K": {str(k): int(v) for k, v in p["K"].value_counts().items()},
                "W": {str(k): int(v) for k, v in p["W"].value_counts().items()},
                "top_configs": ch_.value_counts().head(8).to_dict()}

    allmask = pd.Series(True, VO.dates).to_numpy()
    summary["meta_choice"] = {"first_live": str(VO.dates[live.to_numpy()][0].date()),
                              "all_live": freq(allmask), "front": freq(wmask(VO.dates, "front")),
                              "back": freq(mb), "q4": freq(wmask(VO.dates, "q4"))}

    # 상승일·하락일 분리(BRIEF §6, 다음 날 EW 부호)
    updown = {}
    for name in ("META_main", "FIXED_overall"):
        st = SO[name]["ret"]
        updown[name] = {}
        for w in ("front", "back"):
            m = wmask(VO.dates, w)
            up, dn = m & (ewO > 0).to_numpy(), m & (ewO < 0).to_numpy()
            updown[name][w] = {"up_days": int(up.sum()), "up_mean_excess": r4((st[up] - ewO[up]).mean() * 100, 3),
                               "down_days": int(dn.sum()), "down_mean_excess": r4((st[dn] - ewO[dn]).mean() * 100, 3)}
    summary["updown_split_pct_per_day"] = updown

    # (8) META16 + 대조
    m16 = SO["META16"]
    m16df = pd.DataFrame({"chosen_id": m16["chosen"], "score": m16["score"], "ret": m16["ret"], "turnover": m16["tov"]})
    m16df.index.name = "entry_date"
    m16df.to_parquet(os.path.join(OUT, "meta16.parquet"))
    rec = {}
    try:
        ind = pd.read_csv(os.path.join(INDEP, "meta16_choice.csv"), parse_dates=["entry_date"]).set_index("entry_date")
        j = m16df.join(ind[["chosen_id"]].rename(columns={"chosen_id": "indep"}), how="outer")
        both = j["chosen_id"].notna() & j["indep"].notna()
        rec["choice_dates_both"] = int(both.sum())
        rec["choice_mismatch"] = int((j.loc[both, "chosen_id"] != j.loc[both, "indep"]).sum())
        rec["only_indep_dates"] = [str(d.date()) for d in j.index[j["indep"].notna() & j["chosen_id"].isna()]]
        rec["only_ours_dates"] = [str(d.date()) for d in j.index[j["chosen_id"].notna() & j["indep"].isna()]]
        isr = pd.read_parquet(os.path.join(INDEP, "subset_returns.parquet"))
        common = isr.index.intersection(VO.dates)
        cols = [c for c in isr.columns if c not in ("META16",)]
        rec["subset_returns_max_abs_diff"] = float(np.abs(isr.loc[common, cols].to_numpy() - VO.ret.loc[common, cols].to_numpy()).max())
        mm = isr.loc[common, "META16"].to_numpy()
        ours = m16df.loc[common, "ret"].to_numpy()
        both2 = np.isfinite(ours) & np.isfinite(mm)
        rec["meta16_ret_max_abs_diff_live"] = float(np.abs(ours[both2] - mm[both2]).max())
        with open(os.path.join(INDEP, "notes.json"), encoding="utf-8") as fh:
            inotes = json.load(fh)
        wmap = {"back": "back_2026-11-02_12-17", "front": "front_2026-07-01_10-30", "q4": "recent_q_2026-10-01_12-17",
                "dec": "dec_2026-12-01_12-17"}
        rec["meta16_cum_ours_vs_indep"] = {w: {"ours": metr["u51_open"]["META16"][w]["cum"],
                                               "indep": pct(inotes["cumulative_returns"][k]["META16"])} for w, k in wmap.items()}
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-800:]
    summary["meta16_reconciliation"] = rec

    # (7) 판정
    mo = metr["u51_open"]
    c1 = {"META_back_excess": mo["META_main"]["back"]["excess"], "META_q4_excess": mo["META_main"]["q4"]["excess"]}
    c1["pass"] = bool(c1["META_back_excess"] > 0 and c1["META_q4_excess"] > 0)
    c2 = {"FIXED_overall": fixed_cfg, "back_cum": mo["FIXED_overall"]["back"]["cum"], "back_cum_EW": mo["EW"]["back"]["cum"],
          "back_excess": mo["FIXED_overall"]["back"]["excess"]}
    c2["pass"] = bool(c2["back_excess"] > 0)
    c3 = {"best_day": summary["best_day_removed"]["META_main"]["best_day"],
          "back_excess_wo_best": summary["best_day_removed"]["META_main"]["back_excess_wo_best"]}
    c3["pass"] = bool(c3["back_excess_wo_best"] > 0)
    pm, pf = rb["percentile_of"]["META_main"]["back"], rb["percentile_of"]["FIXED_overall"]["back"]
    c4 = {"META_back_cum": pm["cum"], "META_pctile_vs_K3": pm["percentile"], "K3_p90": pm["p90"],
          "FIXED_back_cum": pf["cum"], "FIXED_pctile": pf["percentile"], f"K{fK}_p90": pf["p90"]}
    c4["pass"] = bool(pm["above_p90"] or pf["above_p90"])
    ffam = parse(fixed_cfg)["family"]
    fam_front, fam_back = fam_ic[ffam]["front"]["mean"], fam_ic[ffam]["back"]["mean"]

    def weighted_ic(w):
        ch_ = meta["chosen"][wmask(VO.dates, w) & live]
        fr = pd.Series([parse(c)["family"] for c in ch_]).value_counts(normalize=True)
        return float(sum(fr[f] * fam_ic[f][w]["mean"] for f in fr.index)), fr.round(3).to_dict()

    mw_front, fr_front = weighted_ic("front")
    mw_back, fr_back = weighted_ic("back")
    c5 = {"FIXED_family": ffam, "FIXED_family_ic_front": fam_front, "FIXED_family_ic_back": fam_back,
          "FIXED_signal_ic_front": icdf.set_index("signal").loc[parse(fixed_cfg)["sid"], "ic1_front_mean"],
          "FIXED_signal_ic_back": icdf.set_index("signal").loc[parse(fixed_cfg)["sid"], "ic1_back_mean"],
          "META_weighted_family_ic_front": r4(mw_front), "META_weighted_family_ic_back": r4(mw_back),
          "META_family_mix_front": fr_front, "META_family_mix_back": fr_back}
    c5["pass_FIXED"] = bool(fam_front > 0 and fam_back > 0)
    c5["pass_META"] = bool(mw_front > 0 and mw_back > 0)
    c5["pass"] = c5["pass_FIXED"] and c5["pass_META"]
    crit = {"1_META_beats_EW_back_and_q4": c1, "2_FIXED_beats_EW_back": c2, "3_META_back_excess_wo_best_day": c3,
            "4_back_cum_above_random_p90": c4, "5_family_IC_positive_front_and_back": c5}
    allpass = all(v["pass"] for v in crit.values())
    summary["judgment"] = {"criteria": crit, "all_pass": allpass, "verdict": "관찰 후보" if allpass else "연구 기록",
                           "variant": "u51_open, 비용 0%"}
    summary["runtime_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 콘솔 요약
    show = ["META_main", "META_M10", "META_sharpe", "META_all747", "META_rebound", "META_bidir", "META16", "FIXED_overall"] + \
           [f"FIXED_fam_{f}" for f in FAMILIES] + ["EW", "SOXX"]
    h = head[(head.variant == "u51_open") & head.strategy.isin(show) & head.window.isin(["back", "q4", "dec", "front"])]
    print(h.pivot_table(index="strategy", columns="window", values="excess", sort=False).to_string())
    print(h.pivot_table(index="strategy", columns="window", values="cum", sort=False).to_string())
    print(json.dumps({k: v["pass"] for k, v in crit.items()}, ensure_ascii=False), summary["judgment"]["verdict"])
    print("runtime", summary["runtime_sec"])


if __name__ == "__main__":
    main()
