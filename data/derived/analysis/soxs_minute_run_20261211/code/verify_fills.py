"""체결 현실성 반박 검증(2026-12-11) — 실제 호가(NBBO)·체결 기록으로 POSTHOC1·B2·U1 거래를 다시 잰다.

엔진(engine.py)은 1분봉 시가에 사고 목표가 닿은 1분봉 고가(×1.0002)면 목표가에 판다고 본다. 여기서는 Alpaca
과거 호가(/v2/stocks/quotes)와 체결(/v2/stocks/trades)로
  - 진입: 진입 봉 시작 시각 이후 첫 호가의 매도호가(ask)에 시장가 매수(주 시나리오), 방아쇠 시각 직전 호가의 ask(보조)
  - 목표: 실제 매수가(ask) × (1+목표)를 센트 올림한 지정가. 그 분 안에 지정가보다 높은 체결이 찍히거나 매수호가(bid)가
          지정가 이상이면 체결(strict). 지정가와 같은 체결만 있으면 순번 문제라 lenient에서만 체결.
          지정가 이상 체결 금액 합 >= $5,000 이거나 bid >= 지정가면 solid.
  - 기한: 60분·한국 24:00은 기한 시각 직전 호가의 bid에 시장가 매도, C0·C1은 종가 경매 가격(스프레드 없음)
로 거래별 수익을 다시 계산한다. 원래 목표 체결 분은 '한 번 튄 체결' 여부도 센다.
분할: 호가·체결은 원가격이라 일봉(raw/split) 비율로 배수를 구해 캐시의 분할 수정 가격과 맞춘다.
피드: 04:00~20:00 ET = sip, 20:00~04:00 ET = boats(2026-12-06 20:00 ET 뒤는 sip).
요청: 초당 3회 이하, 전체 2,000회 상한. 응답은 %TEMP% 아래 캐시에 저장해 다시 돌릴 때 재요청하지 않는다.
결과: ../verify/fills_summary.json, ../verify/fills_sample.csv
사용: py verify_fills.py
"""
import json
import math
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERIFY = ROOT / "verify"
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"C:/Users/geunt/OneDrive/Desktop/주식/data/derived/analysis/alpaca_sip")
from fetch_alpaca import Pace, keys  # noqa: E402
import engine as E  # noqa: E402  (load_1m·session_closes·auction_price 재사용, 계산 정본은 엔진)

BASE = "https://data.alpaca.markets/v2/stocks/"
MIN = pd.Timedelta(minutes=1)
SEED = 20261211
MAX_REQ = 2000
SOLID_USD = 5000.0
CACHE_FILE = Path(tempfile.gettempdir()) / "soxs_fills_reqcache.jsonl"
SIP_NIGHT_FROM = pd.Timestamp("2026-12-06 20:00", tz=E.ET).tz_convert("UTC")

RULES = {   # 이름: (목표, 기한, 방아쇠 분봉, 세션별 표본 수(None = 전부))
    "POSTHOC1": (0.025, "H60", 1, 70),
    "B2": (0.05, "C1", 3, None),
    "U1": (0.03, "KEND", 1, 15),
}
SESS = ("ovn", "pre", "reg", "aft")


# ---------------------------------------------------------------- 요청·캐시
class Api:
    def __init__(self):
        self.head, self.pace = keys(), Pace(3.0)
        self.lock = threading.Lock()
        self.n_net = 0
        self.cache = {}
        if CACHE_FILE.exists():
            for line in open(CACHE_FILE, encoding="utf-8"):
                try:
                    k, v = json.loads(line)
                    self.cache[k] = v
                except ValueError:
                    pass
        self.fh = open(CACHE_FILE, "a", encoding="utf-8")

    def get(self, ep, params):
        key = ep + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            if self.n_net >= MAX_REQ:
                raise RuntimeError("요청 상한")
            self.n_net += 1
        for attempt in range(8):
            self.pace.wait()
            try:
                r = requests.get(BASE + ep, headers=self.head, params=params, timeout=60)
            except requests.exceptions.RequestException:
                time.sleep(3 + 3 * attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 + 3 * attempt)
                continue
            r.raise_for_status()
            j = r.json()
            break
        else:
            raise RuntimeError(f"재시도 초과 {ep} {params}")
        sym = params["symbols"]
        if ep == "quotes":
            rows = [[q["t"], q.get("bp", 0), q.get("ap", 0), q.get("bs", 0), q.get("as", 0)]
                    for q in (j.get("quotes") or {}).get(sym, [])]
        elif ep == "trades":
            rows = [[q["t"], q["p"], q["s"], "".join(q.get("c") or [])] for q in (j.get("trades") or {}).get(sym, [])]
        else:
            rows = [[b["t"], b["c"]] for b in (j.get("bars") or {}).get(sym, [])]
        val = {"rows": rows, "more": bool(j.get("next_page_token"))}
        with self.lock:
            self.cache[key] = val
            self.fh.write(json.dumps([key, val]) + "\n")
            self.fh.flush()
        return val


def iso(ts):
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def feed_at(ts):
    ts = pd.Timestamp(ts).tz_convert("UTC")
    if ts >= SIP_NIGHT_FROM:
        return "sip"
    loc = ts.tz_convert(E.ET)
    mm = loc.hour * 60 + loc.minute
    return "sip" if 240 <= mm < 1200 else "boats"


def valid(q):
    return q[1] > 0 and q[2] > 0 and q[2] >= q[1]


def quote_prev(api, t):
    """t 시각에 유효했던 호가(t 이전 마지막 유효 호가, 30분 안)."""
    t = pd.Timestamp(t)
    v = api.get("quotes", {"symbols": "SOXS", "start": iso(t - 30 * MIN), "end": iso(t), "sort": "desc",
                           "limit": 50, "feed": feed_at(t - pd.Timedelta(seconds=1))})
    for q in v["rows"]:
        if valid(q):
            return q
    return None


def quote_first(api, t):
    """t 이후 첫 유효 호가(10분 안)."""
    t = pd.Timestamp(t)
    v = api.get("quotes", {"symbols": "SOXS", "start": iso(t), "end": iso(t + 10 * MIN), "sort": "asc",
                           "limit": 50, "feed": feed_at(t)})
    for q in v["rows"]:
        if valid(q):
            return q
    return None


def minute(api, ep, t):
    t = pd.Timestamp(t)
    return api.get(ep, {"symbols": "SOXS", "start": iso(t), "end": iso(t + MIN), "sort": "asc",
                        "limit": 10000, "feed": feed_at(t)})


# ---------------------------------------------------------------- 분할 배수
def split_factors(api):
    out = {}
    for adj in ("raw", "split"):
        v = api.get("bars", {"symbols": "SOXS", "timeframe": "1Day", "start": "2025-12-01T00:00:00Z",
                             "end": "2026-12-10T00:00:00Z", "limit": 10000, "adjustment": adj, "feed": "sip"})
        out[adj] = {r[0]: r[1] for r in v["rows"]}
    ratios = sorted({round(out["split"][k] / out["raw"][k], 2) for k in out["raw"] if k in out["split"]})
    fs = []
    for r in ratios:
        if not fs or abs(math.log(r / fs[-1])) > 0.05:
            fs.append(r)
    return fs


def to_adj(raw, ref_adj, fs):
    f = min(fs, key=lambda f: abs(math.log(raw * f / ref_adj)))
    return raw * f, f


def ceil_cent(x):
    return math.ceil(round(x * 100, 6)) / 100


# ---------------------------------------------------------------- 표본
def session_of(ts_et):
    mm = ts_et.hour * 60 + ts_et.minute
    if 240 <= mm < 570:
        return "pre"
    if 570 <= mm < 960:
        return "reg"
    if 960 <= mm < 1200:
        return "aft"
    return "ovn"


def load_trades(name):
    d = pd.read_csv(VERIFY / f"trades_{name}.csv")
    d["entry_utc"] = pd.to_datetime(d["entry_utc"]).dt.tz_localize("UTC")
    d["exit_utc"] = pd.to_datetime(d["exit_utc"]).dt.tz_localize("UTC")
    loc = d["entry_utc"].dt.tz_convert(E.ET)
    d["sess"] = [session_of(x) for x in loc]
    d["month"] = loc.dt.month
    d["tid"] = np.arange(len(d))
    return d


def stratified(d, per_sess, rng):
    """세션마다 per_sess개, 세션 안에서는 달 비례(달마다 최소 1개, 칸 크기 넘지 않게)."""
    if per_sess is None:
        return d.copy()
    picks = []
    for s in SESS:
        ds = d[d.sess == s]
        if len(ds) <= per_sess:
            picks.append(ds)
            continue
        cnt = ds.groupby("month").size()
        target = cnt / cnt.sum() * per_sess
        alloc = np.maximum(1, np.floor(target)).astype(int).clip(upper=cnt)
        while alloc.sum() < per_sess:                        # 남은 자리는 몫이 가장 모자란 달부터
            frac = (target - alloc)[(cnt - alloc) > 0]
            alloc[frac.idxmax()] += 1
        while alloc.sum() > per_sess:
            alloc[alloc.idxmax()] -= 1
        for mth, k in alloc.items():
            dm = ds[ds.month == mth]
            picks.append(dm.iloc[np.sort(rng.choice(len(dm), int(k), replace=False))])
    return pd.concat(picks).sort_values("entry_utc")


# ---------------------------------------------------------------- 거래 하나
def minute_check(api, t_min, limit_adj, ref_adj, fs, after_ts=None):
    """그 분의 체결·호가로 지정가(분할 수정 가격 limit_adj) 매도 체결 여부. 분할일을 넘는 거래가 있어
    그 분 원가격의 배수는 그 분 봉 종가(ref_adj)로 따로 고른다. 금액은 원가격 달러."""
    tr = minute(api, "trades", t_min)
    qu = minute(api, "quotes", t_min)
    tp = [(r[0], r[1], r[2], r[3]) for r in tr["rows"]]
    qs = [r for r in qu["rows"] if valid(r)]
    base = float(np.median([r[1] for r in tp])) if tp else (qs[0][1] + qs[0][2]) / 2 if qs else None
    f = to_adj(base, ref_adj, fs)[1] if base else 1.0
    if after_ts is not None:
        tp = [r for r in tp if pd.Timestamp(r[0]) > after_ts]
        qs = [r for r in qs if pd.Timestamp(r[0]) > after_ts]
    lim = limit_adj / f
    eps = 1e-7
    gt = [r for r in tp if r[1] > lim + eps]
    ge = [r for r in tp if r[1] >= lim - eps]
    bid_ge = any(r[1] >= lim - eps for r in qs)
    notional_ge = sum(r[1] * r[2] for r in ge)
    return {
        "strict": bool(gt) or bid_ge, "lenient": bool(ge) or bid_ge,
        "solid": bid_ge or notional_ge >= SOLID_USD,
        "n_ge": len(ge), "n_gt": len(gt), "vol_ge": int(sum(r[2] for r in ge)), "notional_ge": notional_ge,
        "bid_ge": bid_ge, "max_print_adj": max((r[1] for r in tp), default=float("nan")) * f,
        "max_bid_adj": max((r[1] for r in qs), default=float("nan")) * f, "factor": f,
        "conds_ge": "|".join(sorted({r[3] or "-" for r in ge})),
        "n_prints": len(tp), "trunc": tr["more"] or qu["more"],
    }


def one_trade(api, m, name, row, fs, cl):
    tp_pct, dl, tf, _ = RULES[name]
    ns = m["ns"]
    t_e = row.entry_utc
    j = int(np.searchsorted(ns, t_e.value, "left"))
    rec = {"rule": name, "tid": int(row.tid), "entry_utc": t_e.strftime("%Y-%m-%d %H:%M"), "sess": row.sess,
           "month": int(row.month), "kind": int(row.kind), "entry_px": row.entry_px, "exit_px": row.exit_px,
           "ret_print": row.ret}
    if j >= m["n"] or ns[j] != t_e.value or abs(m["o"][j] - row.entry_px) > 1e-6 * row.entry_px:
        rec["status"] = "entry_bar_mismatch"
        return rec
    # 방아쇠 시각 = 직전 봉 시작 뒤 첫 tf분 격자(엔진: 봉은 끝 시각에 알려진다)
    step = tf * E.NS_MIN
    t_trig = pd.Timestamp((ns[j - 1] // step + 1) * step, tz="UTC")
    rec["trig_gap_min"] = (t_e - t_trig) / MIN
    # 기한 봉·가격(엔진과 같은 계산)
    if dl == "C1":
        i0 = np.searchsorted(cl, ns[j], "right")
        dts = cl[min(i0 + 1, len(cl) - 1)]
        L = max(int(np.searchsorted(ns, dts, "left")) - 1, j)
        px, _bar = E.auction_price(m, np.array([dts]))
        dl_px, dl_end, auction = float(px[0]), None, True
    else:
        lim = m["kend"][j] if dl == "KEND" else min(ns[j] + 60 * E.NS_MIN, m["kend"][j])
        L = max(int(np.searchsorted(ns, lim, "left")) - 1, j)
        dl_px, dl_end, auction = float(m["c"][L]), pd.Timestamp(ns[L], tz="UTC") + MIN, False
    rec["dl_px_print"] = dl_px
    if row.kind == 0:
        rec["dl_check"] = bool(abs(dl_px - row.exit_px) <= 1e-6 * row.exit_px)
    try:
        qf = quote_first(api, t_e)
        qt = quote_prev(api, t_trig)
        if qf is None:
            rec["status"] = "no_entry_quote"
            return rec
        ask_adj, f = to_adj(qf[2], row.entry_px, fs)
        rec.update(factor=f, ask_raw=qf[2], bid_raw=qf[1], q_entry_ts=qf[0],
                   q_entry_age_s=(pd.Timestamp(qf[0]) - t_e).total_seconds(),
                   half_spread=(qf[2] - qf[1]) / (qf[2] + qf[1]), ask_adj=ask_adj,
                   entry_slip=ask_adj / row.entry_px - 1)
        open_raw = row.entry_px / f
        rec["open_raw"] = open_raw
        rec["open_vs_quote"] = ("at_or_below_bid" if open_raw <= qf[1] + 1e-9 else
                                "at_or_above_ask" if open_raw >= qf[2] - 1e-9 else "inside")
        if qt is not None:
            rec.update(ask_trig_adj=qt[2] * f, half_spread_trig=(qt[2] - qt[1]) / (qt[2] + qt[1]),
                       q_trig_age_s=(t_trig - pd.Timestamp(qt[0])).total_seconds())
        # 기한 청산가(bid 또는 경매)
        if auction:
            dl_q = dl_px
            rec["dl_quote_kind"] = "auction"
        else:
            qx = quote_prev(api, dl_end)
            if qx is None:
                rec["status"] = "no_exit_quote"
                return rec
            dl_q, _fx = to_adj(qx[1], dl_px, fs)
            rec.update(dl_bid_adj=dl_q, dl_quote_kind="bid", dl_half_spread=(qx[2] - qx[1]) / (qx[2] + qx[1]),
                       dl_close_vs_bid=dl_px / dl_q - 1)
        # 원래 목표 체결 분: 한 번 튄 체결인가
        if row.kind == 1:
            tp_adj = row.entry_px * (1 + tp_pct)
            k = int(np.searchsorted(ns, row.exit_utc.value, "left"))
            chk = minute_check(api, row.exit_utc, tp_adj, m["c"][k], fs)
            close_vs_tp = m["c"][k] / tp_adj - 1
            rec.update(orig_tp_adj=tp_adj, orig_n_ge=chk["n_ge"], orig_n_gt=chk["n_gt"],
                       orig_vol_ge=chk["vol_ge"], orig_notional_ge=chk["notional_ge"], orig_bid_ge=chk["bid_ge"],
                       orig_max_print_adj=chk["max_print_adj"], orig_bar_close_adj=float(m["c"][k]),
                       orig_bar_high_adj=float(m["h"][k]), orig_close_vs_tp=float(close_vs_tp),
                       orig_n_prints=chk["n_prints"], orig_conds_ge=chk["conds_ge"], orig_trunc=chk["trunc"])
            far = close_vs_tp < -0.005
            rec["orig_thin"] = bool((not chk["bid_ge"]) and chk["n_ge"] <= 2 and far)
            rec["orig_spike"] = bool((not chk["bid_ge"]) and chk["notional_ge"] < 2000 and far)
        # 호가 기준 재시뮬: 목표 지정가 = ceil_cent(ask × (1+목표))
        limit_raw = ceil_cent(qf[2] * (1 + tp_pct))
        limit_adj = limit_raw * f
        rec["limit_raw"] = limit_raw
        cand = [k for k in range(j, L + 1) if m["h"][k] >= limit_adj * (1 - 1e-9)]
        rec["n_cand"] = len(cand)
        fill = {"strict": None, "lenient": None, "solid": None}
        q_ts = pd.Timestamp(qf[0])
        for k in cand[:4]:
            tk = pd.Timestamp(ns[k], tz="UTC")
            chk = minute_check(api, tk, limit_adj, m["c"][k], fs, after_ts=q_ts if k == j else None)
            for v in fill:
                if fill[v] is None and chk[v]:
                    fill[v] = (k, chk)
            if fill["strict"] and fill["solid"]:
                break
        rec["cand_unresolved"] = bool(len(cand) > 4 and (fill["strict"] is None or fill["solid"] is None))
        for v in fill:
            if fill[v] is not None:
                k, chk = fill[v]
                rec[f"ret_q_{v}"] = limit_adj / ask_adj - 1
                rec[f"kind_q_{v}"] = 1
                rec[f"fill_min_{v}"] = pd.Timestamp(ns[k], tz="UTC").strftime("%Y-%m-%d %H:%M")
                if v == "strict":
                    rec.update(q_n_ge=chk["n_ge"], q_vol_ge=chk["vol_ge"], q_notional_ge=chk["notional_ge"],
                               q_bid_ge=chk["bid_ge"])
            else:
                rec[f"ret_q_{v}"] = dl_q / ask_adj - 1
                rec[f"kind_q_{v}"] = 0
        if "ask_trig_adj" in rec:
            ex = ask_adj * (1 + rec["ret_q_strict"])
            rec["ret_q_trig"] = ex / rec["ask_trig_adj"] - 1
        rec["status"] = "ok"
    except RuntimeError as e:
        rec["status"] = f"error: {e}"
    return rec


# ---------------------------------------------------------------- 요약
def wmean(df, col, pop_sizes):
    """세션 층화 가중 평균과 표준오차(가중 = 모집단 세션 비중)."""
    tot = sum(pop_sizes.values())
    mu, var = 0.0, 0.0
    for s, n_pop in pop_sizes.items():
        x = df.loc[df.sess == s, col].dropna()
        if len(x) == 0:
            continue
        w = n_pop / tot
        mu += w * x.mean()
        var += w * w * (x.var(ddof=1) if len(x) > 1 else 0.0) / len(x)
    return mu, math.sqrt(var)


def pops_n(p):
    return sum(p.values())


def summarize(res, pops, full_print, full_print_sess):
    out = {}
    cols = ["ret_print", "ret_q_strict", "ret_q_lenient", "ret_q_solid", "ret_q_trig"]
    for name, df in res.groupby("rule"):
        ok = df[df.status == "ok"]
        s = {"n_sample": int(len(df)), "n_ok": int(len(ok)),
             "status_counts": df.status.value_counts().to_dict(),
             "n_population": int(sum(pops[name].values())),
             "population_by_session": pops[name]}
        s["mean_unweighted"] = {c: float(ok[c].mean()) for c in cols if c in ok}
        if name != "B2":
            s["mean_session_weighted"] = {}
            for c in cols:
                if c in ok:
                    mu, se = wmean(ok, c, pops[name])
                    s["mean_session_weighted"][c] = {"mean": mu, "se": se, "t": mu / se if se > 0 else None}
        else:
            for c in cols:
                if c in ok:
                    x = ok[c].dropna()
                    s.setdefault("mean_all", {})[c] = {"mean": float(x.mean()),
                                                       "se": float(x.std(ddof=1) / math.sqrt(len(x))),
                                                       "cum_compound": float(np.prod(1 + x) - 1)}
        by = {}
        for ss, g in ok.groupby("sess"):
            by[ss] = {"n": int(len(g)), "median_half_spread": float(g.half_spread.median()),
                      "mean_half_spread": float(g.half_spread.mean()),
                      "median_entry_slip": float(g.entry_slip.median()),
                      "mean_entry_slip": float(g.entry_slip.mean()),
                      "open_vs_quote": g.open_vs_quote.value_counts().to_dict(),
                      **{f"mean_{c}": float(g[c].mean()) for c in cols if c in g},
                      "median_trig_gap_min": float(g.trig_gap_min.median()),
                      "share_entry_later_than_trigger": float((g.trig_gap_min > 0).mean())}
            if "dl_close_vs_bid" in g:
                x = g.dl_close_vs_bid.dropna()
                if len(x):
                    by[ss]["mean_deadline_close_vs_bid"] = float(x.mean())
                    by[ss]["median_deadline_half_spread"] = float(g.dl_half_spread.dropna().median())
        s["by_session"] = by
        tp = ok[ok.kind == 1]
        if len(tp):
            s["orig_tp_fills"] = {
                "n": int(len(tp)),
                "bid_reached_tp": int(tp.orig_bid_ge.astype(bool).sum()),
                "print_strictly_above_tp": int((tp.orig_n_gt > 0).sum()),
                "single_print_ge_tp": int((tp.orig_n_ge == 1).sum()),
                "no_print_ge_tp": int((tp.orig_n_ge == 0).sum()),
                "notional_ge_tp_lt_2000usd": int((tp.orig_notional_ge < 2000).sum()),
                "spike_flag_tiny_notional": int(tp.orig_spike.astype(bool).sum()),
                "thin_flag_le2_prints": int(tp.orig_thin.astype(bool).sum()),
                "close_more_than_0.5pct_below_tp": int((tp.orig_close_vs_tp < -0.005).sum()),
                "median_close_vs_tp": float(tp.orig_close_vs_tp.median()),
                "spike_by_session": {k: {"spike": int(g.orig_spike.astype(bool).sum()),
                                         "thin": int(g.orig_thin.astype(bool).sum()),
                                         "bid_reached": int(g.orig_bid_ge.astype(bool).sum()), "n": int(len(g))}
                                     for k, g in tp.groupby("sess")},
            }
        for v in ("strict", "lenient", "solid"):
            s[f"q_tp_fill_rate_{v}"] = float((ok[f"kind_q_{v}"] == 1).mean())
        s["print_tp_rate"] = float((ok.kind == 1).mean())
        s["cand_unresolved"] = int(ok.cand_unresolved.astype(bool).sum())
        if "dl_check" in ok:
            dc = ok.dl_check.dropna()
            s["deadline_recompute_matches_csv"] = f"{int((dc == True).sum())}/{len(dc)}"  # noqa: E712
        # 짝 차이(호가 기준 − 인쇄 기준): 표본 평균 수준이 모집단과 달라도 차이는 그대로 옮겨 쓸 수 있다
        pd_ = {}
        okd = ok.copy()
        for c in cols[1:]:
            if c not in okd:
                continue
            okd["_d"] = okd[c] - okd["ret_print"]
            if name != "B2":
                mu, se = wmean(okd, "_d", pops[name])
            else:
                mu, se = float(okd._d.mean()), float(okd._d.std(ddof=1) / math.sqrt(len(okd)))
            pd_[c] = {"mean_diff": mu, "se": se, "population_print_mean": float(full_print[name]),
                      "population_mean_adjusted": float(full_print[name] + mu),
                      "population_cum_adjusted": float((1 + full_print[name] + mu) ** pops_n(pops[name]) - 1)}
            if name != "B2":
                pd_[c]["population_session_adjusted"] = {
                    ss: float(full_print_sess[name].get(ss, float("nan")) + okd.loc[okd.sess == ss, "_d"].mean())
                    for ss in SESS}
        s["paired_diff_vs_print"] = pd_
        if name != "B2":
            s["entry_slip_weighted"] = wmean(ok, "entry_slip", pops[name])[0]
            s["deadline_close_vs_bid_weighted_on_deadline_exits"] = wmean(ok, "dl_close_vs_bid", pops[name])[0]
        out[name] = s
    return out


def main():
    api = Api()
    fs = split_factors(api)
    m = E.load_1m("SOXS")
    cl = E.session_closes()
    rng = np.random.default_rng(SEED)
    jobs, pops, full_print, full_print_sess = [], {}, {}, {}
    for name, (_, _, _, per) in RULES.items():
        d = load_trades(name)
        pops[name] = {s: int((d.sess == s).sum()) for s in SESS}
        full_print[name] = float(d.ret.mean())
        full_print_sess[name] = {k: float(v) for k, v in d.groupby("sess").ret.mean().items()}
        smp = stratified(d, per, rng)
        jobs += [(name, r) for r in smp.itertuples(index=False)]
    print(f"분할 배수 {fs}, 표본 {len(jobs)}거래", flush=True)
    recs = []
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(one_trade, api, m, n, r, fs, cl) for n, r in jobs]
        for i, fu in enumerate(futs):
            recs.append(fu.result())
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)} 요청 {api.n_net}", flush=True)
    res = pd.DataFrame(recs)
    res.to_csv(VERIFY / "fills_sample.csv", index=False)
    summ = {"generated": pd.Timestamp.now(tz=E.KST).isoformat(), "split_factors": fs,
            "network_requests_this_run": api.n_net, "cached_responses": len(api.cache),
            "sampling": {"seed": SEED, "per_session": {k: v[3] for k, v in RULES.items()},
                         "method": "세션마다 고정 수, 세션 안 달 비례(B2는 전부)"},
            "definitions": {
                "ret_print": "엔진 거래 목록의 수익(1분봉 시가 진입, 목표가 체결 또는 기한 종가)",
                "ret_q_strict": "진입 봉 시작 뒤 첫 호가 ask 매수, 목표 지정가 ceil_cent(ask×(1+목표)) — 그 분에 지정가보다 높은 체결 또는 bid≥지정가면 체결, 아니면 기한 bid(C0/C1은 경매가)",
                "ret_q_lenient": "strict와 같되 지정가와 같은 체결도 체결로 본다",
                "ret_q_solid": "strict와 같되 체결 조건 = bid≥지정가 또는 지정가 이상 체결 금액 ≥ $5,000",
                "ret_q_trig": "방아쇠 시각 직전 유효 호가 ask로 매수, 청산은 strict와 같은 가격(근사)",
                "orig_spike": "원래 목표 체결 분에 bid가 목표에 못 닿고, 목표 이상 체결 금액 합이 $2,000 미만이며, 그 봉 종가가 목표보다 0.5% 넘게 아래",
                "orig_thin": "orig_spike와 같되 금액 대신 목표 이상 체결 2건 이하",
                "half_spread": "(ask-bid)/(ask+bid), 진입 시각 첫 호가",
                "limits": "표본 거래는 서로 독립으로 다시 잰다(호가 기준으로 청산 시각이 바뀌어도 다음 거래 순차는 다시 맞추지 않음). 후보 분은 최대 4개까지 확인",
            },
            "rules": summarize(res, pops, full_print, full_print_sess)}
    p1 = summ["rules"].get("POSTHOC1", {}).get("mean_session_weighted", {})
    if p1:
        summ["posthoc1_extrapolated_2808_trades"] = {
            c: float((1 + v["mean"]) ** 2808 - 1) for c, v in p1.items()}
    with open(VERIFY / "fills_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summ["rules"], ensure_ascii=False, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
