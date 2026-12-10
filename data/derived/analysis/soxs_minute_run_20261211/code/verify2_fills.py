"""사후 민감도 통과 설정의 체결 현실성 반박 검증(2026-12-11, 2차) — 실제 호가(NBBO)·체결로 다시 잰다.

대상: B50#3, Bcum#8, A100#8 (results/sens_allpass.csv). 엔진(finalists.sim)은 1분봉 시가에 사고 1분봉 고가가
목표가 × 1.0002 이상이면 목표가에 판다고 본다. 여기서는 Alpaca 과거 호가·체결로
  - 진입: 진입 봉 시작 시각 이후 첫 유효 호가의 ask에 시장가 매수
  - 목표: 지정가 = ceil_cent(ask × (1+목표)). 보유 구간 1분봉 고가가 지정가 이상인 분만 후보로 골라, 그 분에
          지정가보다 '높은' 체결이 찍히거나 bid가 지정가 이상이면 체결(같은 값 체결만은 순번 문제라 미체결)
  - 기한: KEND(한국 24:00)는 24:00 직전 유효 호가의 bid, C0·C1은 엔진과 같은 종가 경매 가격
Q4(2026-10-01~12-09)는 순차를 호가 기준으로 다시 걷는다(목표가 늦게 차면 다음 거래가 바뀐다).
Q3(2026-07-01~09-30)는 엔진 순차 거래 중 설정마다 20건 무작위 표본을 서로 독립으로 다시 잰다(짝 차이).
캐시: verify_fills.py 캐시(%TEMP%/soxs_fills_reqcache.jsonl)를 읽고, 새 응답은 %TEMP%/soxs_fills2_reqcache.jsonl에 쓴다.
요청: 초당 3회 이하, 새 요청 1,500회 상한. 비용 0%(호가 폭만 반영).
결과: ../verify/verify2_fills.json, ../verify/verify2_fills_trades.csv
사용: py verify2_fills.py [--dry]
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
sys.path.insert(0, str(HERE))
import verify_fills as VF  # noqa: E402  (호가 요청·분할 배수·센트 올림 재사용)
import engine as E  # noqa: E402
import finalists as F  # noqa: E402

VERIFY = HERE.parent / "verify"
MIN = pd.Timedelta(minutes=1)
MAX_NEW = 1500
CACHE2 = Path(tempfile.gettempdir()) / "soxs_fills2_reqcache.jsonl"
CAND_CAP = 8            # 거래당 확인할 후보 분 상한
PAGE_CAP = 3            # 한 분 체결·호가 쪽수 상한
Q3_SAMPLE = 20
SEED = 20261211
IRREG = set("BCGHMNPQRUVWZ479")   # 늦은 보고·평균가·파생가·공식 시가/종가 재보고 등
CONFIGS = {"B50#3": 1271459, "Bcum#8": 1091393, "A100#8": 124249891}


class Api2(VF.Api):
    """verify_fills.Api와 같은 열쇠 형식. 두 캐시를 읽고 새 응답은 CACHE2에, 다음 쪽 토큰도 남긴다."""

    def __init__(self):
        self.head, self.pace = VF.keys(), VF.Pace(3.0)
        self.lock = threading.Lock()
        self.n_net = 0
        self.cache = {}
        for f in (VF.CACHE_FILE, CACHE2):
            if f.exists():
                for line in open(f, encoding="utf-8"):
                    try:
                        k, v = json.loads(line)
                        self.cache[k] = v
                    except ValueError:
                        pass
        self.fh = open(CACHE2, "a", encoding="utf-8")

    def get(self, ep, params, need_token=False):
        key = ep + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        with self.lock:
            v = self.cache.get(key)
            if v is not None and not (need_token and v.get("more") and "token" not in v):
                return v
            if self.n_net >= MAX_NEW:
                raise RuntimeError("요청 상한")
            self.n_net += 1
        for attempt in range(8):
            self.pace.wait()
            try:
                r = requests.get(VF.BASE + ep, headers=self.head, params=params, timeout=60)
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
        tok = j.get("next_page_token")
        val = {"rows": rows, "more": bool(tok), "token": tok}
        with self.lock:
            self.cache[key] = val
            self.fh.write(json.dumps([key, val]) + "\n")
            self.fh.flush()
        return val


def minute_pages(api, ep, t, cap=PAGE_CAP, stop=None):
    """그 분의 체결·호가를 쪽 단위로 내준다(stop(rows)가 참이면 멈춘다)."""
    t = pd.Timestamp(t)
    p = {"symbols": "SOXS", "start": VF.iso(t), "end": VF.iso(t + MIN), "sort": "asc", "limit": 10000,
         "feed": VF.feed_at(t)}
    rows, trunc = [], False
    for pg in range(cap):
        v = api.get(ep, p, need_token=(pg < cap - 1))
        rows += v["rows"]
        trunc = v["more"]
        if not v["more"] or (stop and stop(v["rows"])):
            break
        p = {**p, "page_token": v["token"]}
    return rows, trunc


def minute_fill(api, t_min, limit_adj, ref_adj, fs, after_ts=None):
    """그 분에 지정가 매도(분할 수정 가격 limit_adj)가 strict 조건으로 체결되는가."""
    eps = 1e-7
    state = {}

    def factor(rows_t, rows_q):
        if rows_t:
            base = float(np.median([r[1] for r in rows_t]))
        elif rows_q:
            base = (rows_q[0][1] + rows_q[0][2]) / 2
        else:
            return 1.0
        return VF.to_adj(base, ref_adj, fs)[1]

    tr, tr_trunc = minute_pages(api, "trades", t_min, cap=1)
    f = factor(tr, [])
    lim = limit_adj / f
    aft = (lambda r: pd.Timestamp(r[0]) > after_ts) if after_ts is not None else (lambda r: True)
    gt = [r for r in tr if aft(r) and r[1] > lim + eps]
    if not gt and tr_trunc:      # 쪽이 잘렸으면 다음 쪽까지
        tr2, tr_trunc = minute_pages(api, "trades", t_min, stop=lambda rows: any(r[1] > lim + eps for r in rows))
        tr = tr2
        gt = [r for r in tr if aft(r) and r[1] > lim + eps]
    out = {"factor": f, "n_gt": len(gt), "notional_gt": float(sum(r[1] * r[2] for r in gt)),
           "gt_clean": any(not (set(r[3]) & IRREG) for r in gt), "trunc_trades": bool(tr_trunc and not gt)}
    if gt:
        out.update(filled=True, via="print", bid_ge=None)
        return out
    qs, q_trunc = minute_pages(api, "quotes", t_min,
                               stop=lambda rows: any(VF.valid(r) and r[1] >= lim - eps for r in rows))
    if not tr:
        f2 = factor([], [r for r in qs if VF.valid(r)])
        if f2 != f:
            f, lim = f2, limit_adj / f2
            out["factor"] = f
    bid_ge = any(VF.valid(r) and aft(r) and r[1] >= lim - eps for r in qs)
    out.update(filled=bid_ge, via="bid" if bid_ge else None, bid_ge=bid_ge, trunc_quotes=bool(q_trunc and not bid_ge))
    return out


def quote_trade(api, m, fs, cl, sp, j):
    """진입 봉 j 하나를 호가 기준으로 다시 잰다. 반환 dict(ret_q, exit_bar_q, kind_q ...)."""
    tp = float(E.TP[E.EXITS[sp["x"]][0]])
    dl = E.DLS[E.EXITS[sp["x"]][2]]
    assert E.SL[E.EXITS[sp["x"]][1]] == 0.0
    ns = m["ns"]
    t_e = pd.Timestamp(ns[j], tz="UTC")
    rec = {"entry_utc": t_e.strftime("%Y-%m-%d %H:%M"), "sess": VF.session_of(t_e.tz_convert(E.ET)),
           "open_adj": float(m["o"][j])}
    t0 = ns[j]
    i0 = np.searchsorted(cl, t0, "right")
    if dl in ("C0", "C1"):
        dts = cl[min(i0 + (1 if dl == "C1" else 0), len(cl) - 1)]
        L = max(int(np.searchsorted(ns, dts, "left")) - 1, j)
        px, bar = E.auction_price(m, np.array([dts]))
        dl_px, dl_bar, auction = float(px[0]), max(int(bar[0]), j), True
    else:
        dts = m["kend"][j] if dl == "KEND" else min(t0 + 60 * E.NS_MIN, m["kend"][j])
        L = max(int(np.searchsorted(ns, dts, "left")) - 1, j)
        dl_px, dl_bar, auction = float(m["c"][L]), L, False
    rec["beyond"] = bool(dts > E.END_NS)
    qf = VF.quote_first(api, t_e)
    if qf is None:
        rec["status"] = "no_entry_quote"
        return rec
    ask_adj, f = VF.to_adj(qf[2], m["o"][j], fs)
    rec.update(ask_adj=ask_adj, half_spread=(qf[2] - qf[1]) / (qf[2] + qf[1]), entry_slip=ask_adj / m["o"][j] - 1,
               q_entry_age_s=(pd.Timestamp(qf[0]) - t_e).total_seconds())
    limit_raw = VF.ceil_cent(qf[2] * (1 + tp))
    limit_adj = limit_raw * f
    rec["limit_adj"] = limit_adj
    cand = [k for k in range(j, L + 1) if m["h"][k] >= limit_adj * (1 - 1e-9)]
    rec["n_cand"] = len(cand)
    q_ts = pd.Timestamp(qf[0])
    fill = None
    for k in cand[:CAND_CAP]:
        chk = minute_fill(api, pd.Timestamp(ns[k], tz="UTC"), limit_adj, m["c"][k], fs,
                          after_ts=q_ts if k == j else None)
        if chk["filled"]:
            fill = (k, chk)
            break
    rec["cand_unresolved"] = bool(fill is None and len(cand) > CAND_CAP)
    if fill is not None:
        k, chk = fill
        rec.update(kind_q=1, ret_q=limit_adj / ask_adj - 1, exit_bar_q=k, fill_via=chk["via"],
                   fill_gt_clean=chk["gt_clean"], fill_notional_gt=chk["notional_gt"], fill_n_gt=chk["n_gt"],
                   fill_min=pd.Timestamp(ns[k], tz="UTC").strftime("%Y-%m-%d %H:%M"))
    else:
        if auction:
            dl_q = dl_px
            rec["dl_kind"] = "auction"
        else:
            # 기한 직전 마지막 봉이 끝나는 시각(주말 한국 24:00이면 금요일 애프터 끝)의 bid
            qx = VF.quote_prev(api, pd.Timestamp(min(int(dts), int(ns[L]) + E.NS_MIN), tz="UTC"))
            if qx is None:
                rec["status"] = "no_exit_quote"
                return rec
            dl_q = VF.to_adj(qx[1], dl_px, fs)[0]
            rec.update(dl_kind="bid", dl_half_spread=(qx[2] - qx[1]) / (qx[2] + qx[1]), dl_close_vs_bid=dl_px / dl_q - 1)
        rec.update(kind_q=0, ret_q=dl_q / ask_adj - 1, exit_bar_q=dl_bar)
    rec["status"] = "ok"
    return rec


def eng_table(sp, js):
    r, x, k, bey = E.exit_table("SOXS", np.asarray(js, np.int64))
    return {int(j): (float(r[sp["x"], q]), int(x[sp["x"], q]), int(k[sp["x"], q]), bool(bey[q])) for q, j in enumerate(js)}


def walk_q4(api, m, fs, cl, name, sp, ev_j, eng):
    """Q4 사건을 시간순으로 걸으며 호가 기준 청산 봉으로 다음 진입을 고른다."""
    recs, free = [], -1
    for j in ev_j:
        j = int(j)
        if j <= free:
            continue
        try:
            rec = quote_trade(api, m, fs, cl, sp, j)
        except RuntimeError as e:
            recs.append({"cfg": name, "part": "Q4walk", "j": j, "status": f"error: {e}"})
            break
        er = eng[j]
        rec.update(cfg=name, part="Q4walk", j=j, ret_print=er[0], exit_bar_print=er[1], kind_print=er[2])
        recs.append(rec)
        if rec.get("status") != "ok":
            free = er[1]          # 호가가 없으면 엔진 청산 봉으로 넘어간다(표시)
            continue
        free = int(rec["exit_bar_q"])
    print(f"{name} Q4 걷기 끝 {len(recs)}건, 새 요청 {api.n_net}", flush=True)
    return recs


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "cum": float(np.prod(1 + x) - 1),
            "se": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None, "win": float((x > 0).mean())}


def summarize(df, eng_seq, q3_pop):
    out = {}
    for name in CONFIGS:
        s = {}
        w = df[(df.cfg == name) & (df.part == "Q4walk")]
        ok = w[w.status == "ok"]
        ep = eng_seq[name]["Q4"]
        s["Q4_engine_print_seq"] = {**stats(ep.ret), "tp_rate": float((ep.kind == 1).mean()) if len(ep) else None,
                                    "beyond_data_end": int(ep.beyond.sum())}
        s["Q4_quote_seq"] = {**stats(ok.ret_q), "tp_rate": float((ok.kind_q == 1).mean()) if len(ok) else None,
                             "status_counts": w.status.value_counts().to_dict(),
                             "cand_unresolved": int(ok.cand_unresolved.sum()), "beyond_data_end": int(ok.beyond.sum()),
                             "tp_fill_via": ok.fill_via.value_counts().to_dict() if "fill_via" in ok else {},
                             "tp_fills_only_irregular_prints": int(((ok.fill_via == "print") & (~ok.fill_gt_clean.fillna(True).astype(bool))).sum())}
        # 같은 진입 짝 비교(호가 걷기가 탄 거래 그대로, 엔진이 그 진입에서 낸 수익)
        s["Q4_same_entries"] = {"n": int(len(ok)), "mean_print": float(ok.ret_print.mean()), "mean_quote": float(ok.ret_q.mean()),
                                "mean_diff": float((ok.ret_q - ok.ret_print).mean()),
                                "se_diff": float((ok.ret_q - ok.ret_print).std(ddof=1) / math.sqrt(len(ok))) if len(ok) > 1 else None,
                                "tp_rate_print": float((ok.kind_print == 1).mean()), "tp_rate_quote": float((ok.kind_q == 1).mean()),
                                "tp_lost": int(((ok.kind_print == 1) & (ok.kind_q == 0)).sum()),
                                "tp_gained": int(((ok.kind_print == 0) & (ok.kind_q == 1)).sum()),
                                "entries_shared_with_engine_seq": int(ok.j.isin(eng_seq[name]["Q4_j"]).sum())}
        by = {}
        for ss in VF.SESS:
            g = ok[ok.sess == ss]
            ge = ep[ep.sess == ss]
            if len(g) == 0 and len(ge) == 0:
                continue
            by[ss] = {"engine_seq_n": int(len(ge)), "engine_seq_mean": float(ge.ret.mean()) if len(ge) else None,
                      "engine_seq_cum": float(np.prod(1 + ge.ret) - 1) if len(ge) else None,
                      "engine_seq_tp_rate": float((ge.kind == 1).mean()) if len(ge) else None,
                      "quote_seq_n": int(len(g)), "quote_mean": float(g.ret_q.mean()) if len(g) else None,
                      "quote_cum": float(np.prod(1 + g.ret_q) - 1) if len(g) else None,
                      "quote_tp_rate": float((g.kind_q == 1).mean()) if len(g) else None,
                      "same_entry_print_mean": float(g.ret_print.mean()) if len(g) else None,
                      "same_entry_print_tp_rate": float((g.kind_print == 1).mean()) if len(g) else None,
                      "median_half_spread_bp": float(g.half_spread.median() * 1e4) if len(g) else None,
                      "mean_entry_slip_bp": float(g.entry_slip.mean() * 1e4) if len(g) else None}
        s["Q4_by_session"] = by
        # Q3 표본
        q = df[(df.cfg == name) & (df.part == "Q3sample") & (df.status == "ok")]
        if len(q):
            d = q.ret_q - q.ret_print
            pop = q3_pop[name]
            s["Q3_sample"] = {"n_sample": int(len(q)), "n_population": int(len(pop)),
                              "pop_print_mean": float(pop.ret.mean()), "pop_print_cum": float(np.prod(1 + pop.ret) - 1),
                              "sample_print_mean": float(q.ret_print.mean()), "sample_quote_mean": float(q.ret_q.mean()),
                              "mean_diff": float(d.mean()), "se_diff": float(d.std(ddof=1) / math.sqrt(len(d))),
                              "tp_rate_print": float((q.kind_print == 1).mean()), "tp_rate_quote": float((q.kind_q == 1).mean()),
                              "pop_mean_adjusted": float(pop.ret.mean() + d.mean()),
                              "pop_cum_adjusted_compound": float((1 + pop.ret.mean() + d.mean()) ** len(pop) - 1),
                              "by_session": {ss: {"n": int((q.sess == ss).sum()),
                                                  "mean_print": float(q.ret_print[q.sess == ss].mean()),
                                                  "mean_quote": float(q.ret_q[q.sess == ss].mean()),
                                                  "tp_print": float((q.kind_print[q.sess == ss] == 1).mean()),
                                                  "tp_quote": float((q.kind_q[q.sess == ss] == 1).mean()),
                                                  "median_half_spread_bp": float(q.half_spread[q.sess == ss].median() * 1e4)}
                                             for ss in VF.SESS if (q.sess == ss).any()}}
        out[name] = s
    return out


def main():
    dry = "--dry" in sys.argv
    m = E.load_1m("SOXS")
    cl = E.session_closes()
    rng = np.random.default_rng(SEED)
    specs = {n: F.spec_from_id(i) for n, i in CONFIGS.items()}
    eng_seq, q4_events, q3_jobs, q3_pop, engs = {}, {}, [], {}, {}
    for name, sp in specs.items():
        _, ev4 = F.events(sp, lo=F.W["Q4"][0], hi=F.W["Q4"][1])
        tr4 = F.sim(sp, lo=F.W["Q4"][0], hi=F.W["Q4"][1])
        tr3 = F.sim(sp, lo=F.W["Q3"][0], hi=F.W["Q3"][1])
        for tr in (tr4, tr3):
            tr["sess"] = [VF.session_of(pd.Timestamp(x, tz="UTC").tz_convert(E.ET)) for x in tr.entry_ns]
        j4 = np.searchsorted(m["ns"], tr4.entry_ns.to_numpy())
        j3 = np.searchsorted(m["ns"], tr3.entry_ns.to_numpy())
        eng_seq[name] = {"Q4": tr4, "Q4_j": set(int(x) for x in j4)}
        q3_pop[name] = tr3
        smp = np.sort(rng.choice(len(j3), min(Q3_SAMPLE, len(j3)), replace=False))
        engs[name] = eng_table(sp, np.unique(np.r_[ev4, j3]))
        q4_events[name] = np.unique(ev4)
        q3_jobs += [(name, int(j3[i])) for i in smp]
        print(name, F.describe(sp), "Q4", F.wstats(tr4), "Q3", F.wstats(tr3), "Q4 사건", len(q4_events[name]), flush=True)
    if dry:
        return
    api = Api2()
    fs = VF.split_factors(api)
    print("분할 배수", fs, "캐시", len(api.cache), flush=True)

    def q3_one(name, j):
        sp = specs[name]
        try:
            rec = quote_trade(api, m, fs, cl, sp, j)
        except RuntimeError as e:
            rec = {"status": f"error: {e}"}
        er = engs[name][j]
        rec.update(cfg=name, part="Q3sample", j=j, ret_print=er[0], exit_bar_print=er[1], kind_print=er[2])
        return [rec]

    recs = []
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(walk_q4, api, m, fs, cl, n, specs[n], q4_events[n], engs[n]) for n in CONFIGS]
        futs += [ex.submit(q3_one, n, j) for n, j in q3_jobs]
        for fu in futs:
            recs += fu.result()
    df = pd.DataFrame(recs)
    for c in ("cand_unresolved", "beyond"):
        df[c] = df.get(c, pd.Series(False, index=df.index)).fillna(False).astype(bool)
    df.to_csv(VERIFY / "verify2_fills_trades.csv", index=False, encoding="utf-8-sig")
    summ = {"generated": pd.Timestamp.now(tz=E.KST).isoformat(), "configs": {n: F.describe(s) for n, s in specs.items()},
            "split_factors": fs, "new_network_requests": api.n_net, "cache_entries": len(api.cache),
            "definitions": {
                "ret_print": "엔진 수익(1분봉 시가 진입, 고가 ≥ 목표×1.0002면 목표가, 아니면 기한가). 비용 0%",
                "ret_q": "진입 봉 시작 뒤 첫 유효 호가 ask 매수, 지정가 ceil_cent(ask×(1+목표)) — 보유 구간 1분봉 고가 ≥ 지정가인 분마다 "
                         "그 분 체결 중 지정가보다 높은 것이 있거나 bid ≥ 지정가면 체결(진입 분은 진입 호가 뒤만), "
                         f"후보 분 {CAND_CAP}개까지. 아니면 KEND = 한국 24:00 직전 bid, C1 = 정규장 종가 경매가",
                "Q4walk": "Q4 사건을 시간순으로 호가 기준 청산 봉으로 순차 재구성(엔진 순차와 거래 목록이 달라질 수 있음)",
                "Q3sample": f"Q3 엔진 순차 거래 중 설정마다 {Q3_SAMPLE}건 무작위(시드 {SEED}), 거래끼리 독립으로 다시 잼",
                "session": "진입 시각 미국 동부 기준 ovn 20:00~04:00, pre 04:00~09:30, reg 09:30~16:00, aft 16:00~20:00",
                "irregular_conditions": "".join(sorted(IRREG)),
                "limits": "지정가 체결은 가격 우선만 본다(같은 값 대기열·거래소별 라우팅 무시). 고가 < 지정가인데 bid ≥ 지정가인 분은 보지 않는다(보수적)"},
            "results": summarize(df, eng_seq, q3_pop)}
    with open(VERIFY / "verify2_fills.json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summ["results"], ensure_ascii=False, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
