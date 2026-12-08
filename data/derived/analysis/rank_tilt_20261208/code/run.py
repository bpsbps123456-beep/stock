"""7종목 순위 기울이기 연구 (2026-12-08, 설계서 BRIEF.md — 결과 보기 전 고정).

같은 7종목(현행 rule_walk 선택)에 비중만 순위·점수 쪽으로 기울여 project_caps를 거친 뒤 엔진 simulate로 잰다.

py -X utf8 data/derived/analysis/rank_tilt_20261208/code/run.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
OUT = os.path.join(STUDY, "results")
TOPN = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "code", "core_topn"))
REF = os.path.abspath(os.path.join(STUDY, "..", "core_swing_20261208", "results", "core_topn"))
sys.path.insert(0, TOPN)
import engine as E  # noqa: E402

# core_topn/run.py is imported under the name "run" so switch_path's `import run as R` finds it, not this file.
_spec = importlib.util.spec_from_file_location("run", os.path.join(TOPN, "run.py"))
R = importlib.util.module_from_spec(_spec)
sys.modules["run"] = R
_spec.loader.exec_module(R)
import switch_path as SP  # noqa: E402

from desk import config  # noqa: E402
from desk import strategies as S  # noqa: E402

COSTS = {"0bp": 0.0, "10bp": 0.001, "25bp": 0.0025}
CAPS = {"cap25": 0.25, "cap35": 0.35}
N_SEEDS = 200
WIN = list(E.C.WINDOWS)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ───────────────────────── book (frozen snapshot) ─────────────────────────
def load_book():
    """engine.load_book, but TIME PDFs dated after THROUGH are dropped: a 2026-12-08 PDF added NET, which the
    frozen price snapshot lacks. Decisions through 12/07 only read PDFs dated before the session, so this
    changes nothing the replay uses (checked by the BASE reproduction below)."""
    orig = S.load_fund_snapshots

    def upto(fid, through):
        return {d: s for d, s in orig(fid, through).items() if d <= E.THROUGH}

    S.load_fund_snapshots = upto
    try:
        return E.load_book()
    finally:
        S.load_fund_snapshots = orig


@contextlib.contextmanager
def stock_cap(x):
    saved = config.RULE["stock_cap"]
    config.RULE["stock_cap"] = x
    try:
        yield
    finally:
        config.RULE["stock_cap"] = saved
    assert config.RULE["stock_cap"] == 0.25


# ───────────────────────── variants ─────────────────────────
def _lin(a):
    return lambda r, s: 1 + a * (7 - r) / 6


def _rev(a):
    return lambda r, s: 1 + a * (r - 1) / 6


def _geo(g):
    return lambda r, s: g ** (r - 1)


def _top(k):
    return lambda r, s: np.where(r <= k, 2.0, 1.0)


def _scr(c):
    def f(r, s):
        lo, hi = s.min(), s.max()
        if not hi > lo:
            return np.ones_like(s)
        return (s - lo) / (hi - lo) + c
    return f


def _soft(tau):
    def f(r, s):
        sd = s.std()
        if not sd > 0:
            return np.ones_like(s)
        return np.exp((s - s.mean()) / sd / tau)
    return f


def _one(r, s):
    return np.ones_like(s)


# name -> (multiplier(r, s) by rank position, hybrid (x TIME weight), shuffle-control family)
VARIANTS = {"BASE": (_one, True, False), "EQ": (_one, False, False)}
for a in (0.5, 1, 2, 3, 6):
    VARIANTS[f"LIN_a{a}"] = (_lin(a), False, True)
for g in (0.9, 0.8, 0.7, 0.6, 0.5):
    VARIANTS[f"GEO_g{g}"] = (_geo(g), False, True)
for k in (1, 2, 3):
    VARIANTS[f"TOP_k{k}"] = (_top(k), False, True)
for c in (0.25, 1):
    VARIANTS[f"SCR_c{c}"] = (_scr(c), False, True)
for t in (0.5, 1, 2):
    VARIANTS[f"SOFT_t{t}"] = (_soft(t), False, True)
for a in (1, 2, 3):
    VARIANTS[f"HLIN_a{a}"] = (_lin(a), True, True)
for g in (0.8, 0.6):
    VARIANTS[f"HGEO_g{g}"] = (_geo(g), True, True)
VARIANTS["HSOFT_t1"] = (_soft(1), True, True)
for a in (1, 3):
    VARIANTS[f"REV_a{a}"] = (_rev(a), False, False)
assert len(VARIANTS) == 28  # the brief's table sums to 28 (its '29' is an arithmetic slip; see deviations)
CAND = [n for n in VARIANTS if not n.startswith("REV")]  # 26 (BASE, EQ included)
TILTS = [n for n, v in VARIANTS.items() if v[2]]        # 24 shuffle-controlled


def week_info(dec):
    names = sorted(dec["selected"], key=lambda key: dec["rank"][key])
    score = {r["key"]: r["score"] for r in dec["ranked"]}
    r = np.arange(1, len(names) + 1, dtype=float)
    s = np.array([score[k] for k in names], float)
    tw = np.array([dec["raw"][k] for k in names], float)
    return names, r, s, tw


def raw_weights(name, r, s, tw, perm=None):
    f, hybrid, _ = VARIANTS[name]
    m = np.asarray(f(r, s), float) * np.ones_like(s)
    if perm is not None:
        m = m[perm]
    x = m * tw if hybrid else m
    return x / x.sum()


def variant_targets(book, decs, name, cap, perms=None):
    """{k: capped target}. perms: {k: permutation} for the shuffle control."""
    out, raws = {}, {}
    with stock_cap(cap):
        for k, d in decs.items():
            names, r, s, tw = week_info(d)
            x = raw_weights(name, r, s, tw, None if perms is None else perms[k])
            raw = dict(zip(names, x))
            out[k] = S.project_caps(raw, book.sector)
            raws[k] = raw
    return out, raws


# ───────────────────────── simulation helpers ─────────────────────────
def sim(book, panel, targets, k0, cost):
    s = E.simulate(book, panel, targets, k0, cost=cost)
    mask = np.zeros(len(s["value"]), bool)
    for k in targets:
        mask[k - k0] = True
    s["rebalance_mask"] = mask
    return s


def sim_batch(panel, k0, n_days, reb_t, T, cost):
    """Vectorised engine.simulate over a batch: T (B, n_reb, nk) targets at day offsets reb_t. Returns closes (B, n_days)."""
    B, _, nk = T.shape
    w = np.zeros((B, nk))
    v = np.ones(B)
    close = np.empty((B, n_days))
    pos = {t: j for j, t in enumerate(reb_t)}
    for t in range(n_days):
        k = k0 + t
        if t > 0:
            r = panel.r_on[k]
            gross = w @ r
            total = w @ (1 + r) + (1.0 - w.sum(1))
            w = w * (1 + r) / total[:, None]
            v = v * (1 + gross)
        if t in pos:
            new = T[:, pos[t]]
            tr = np.abs(new - w).sum(1)
            v = v * (1 - cost * tr)
            w = new.copy()
        close[:, t] = v * (1 + w @ panel.r_id[k])
    return close


def win_idx(days, w):
    a, b = E.C.WINDOWS[w]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    return idx[0], idx[-1]


def win_ret(days, close, w):
    i0, i1 = win_idx(days, w)
    start = 1.0 if i0 == 0 else close[..., i0 - 1]
    return close[..., i1] / start - 1


def pct(real, arr):
    arr = np.asarray(arr)
    return float(100 * ((arr < real).sum() + 0.5 * (arr == real).sum()) / len(arr))


def r1(x):
    return None if x is None else round(100 * x, 1)


# ───────────────────────── diagnostics ─────────────────────────
def periods(days, dec_t, w):
    """Boundaries (close indices) of the weekly periods inside window w; a partial first week counts."""
    i0, i1 = win_idx(days, w)
    b = sorted({i0 - 1} | {t - 1 for t in dec_t if i0 < t <= i1} | {i1})
    return list(zip(b[:-1], b[1:]))


def close_at(c, i):
    return 1.0 if i < 0 else c[i]


def concentration(book, panel, k0, days, dec_t, sims, name, base, w, targets, base_targets, cost):
    cv, cb = sims[name]["close"], sims[base]["close"]
    per = periods(days, dec_t, w)
    rv = np.array([close_at(cv, j) / close_at(cv, i) - 1 for i, j in per])
    rb = np.array([close_at(cb, j) / close_at(cb, i) - 1 for i, j in per])
    d = rv - rb
    excess = float(np.prod(1 + rv) - np.prod(1 + rb))
    top3 = np.argsort(-d)[:3]
    rv3 = rv.copy()
    rv3[top3] = rb[top3]
    ex3 = float(np.prod(1 + rv3) - np.prod(1 + rb))
    # contribution of each stock to the difference: open-to-open dollar P&L (start of window = 1) + last intraday mark
    i0, i1 = win_idx(days, w)
    Wv, Wb = sims[name]["W"], sims[base]["W"]
    Vv, Vb = sims[name]["value"], sims[base]["value"]
    sv, sb = close_at(cv, i0 - 1), close_at(cb, i0 - 1)
    contrib = np.zeros(len(panel.keys))
    for t in range(max(i0, 1), i1 + 1):
        contrib += (Vv[t - 1] / sv * Wv[t - 1] - Vb[t - 1] / sb * Wb[t - 1]) * panel.r_on[k0 + t]
    contrib += (Vv[i1] / sv * Wv[i1] - Vb[i1] / sb * Wb[i1]) * panel.r_id[k0 + i1]
    order = np.argsort(-contrib)
    drops = []
    for ix in order[:3]:
        key = panel.keys[ix]
        tg = {}
        for k, t in targets.items():
            t2 = dict(t)
            wb = base_targets[k].get(key, 0.0)
            if key in t2 or wb > 0:
                t2[key] = wb
                if t2[key] <= 0:
                    del t2[key]
            tg[k] = t2
        s2 = E.simulate(book, panel, tg, k0, cost=cost)
        drops.append({"symbol": book.ticker[key], "contribution": float(contrib[ix]),
                      "excess_after_drop": float(win_ret(days, s2["close"], w) - win_ret(days, cb, w))})
    return {"window": w, "n_weeks": len(d), "excess": excess, "weekly_diff_mean": float(d.mean()),
            "weekly_diff_t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 and d.std() > 0 else None,
            "win_week_share": float((d > 0).mean()),
            "top3_weeks": [days[per[i][0] + 1] for i in top3], "top3_diffs": [float(d[i]) for i in top3],
            "excess_without_top3_weeks": ex3,
            "top_contributor": drops[0]["symbol"], "excess_without_top_contributor": drops[0]["excess_after_drop"],
            "top3_contributors": drops}


def rank_returns(book, panel, k0, decs):
    ks = sorted(decs)
    rows = []
    last = len(book.days) - 1
    for j, k in enumerate(ks):
        d = decs[k]
        names, r, s, tw = week_info(d)
        nxt = ks[j + 1] if j + 1 < len(ks) else None
        for key, rr, ss in zip(names, r, s):
            i = panel.idx[key]
            if nxt is not None:
                ret = float(np.prod(1 + panel.r_on[k + 1:nxt + 1, i]) - 1)
                end, partial = book.days[nxt], False
            else:  # last decision: open -> last close (partial, excluded from stats)
                ret = float(np.prod(1 + panel.r_on[k + 1:last + 1, i]) * (1 + panel.r_id[last, i]) - 1)
                end, partial = book.days[last] + " close", True
            rows.append({"decision_session": d["day"], "next_rebalance_open": end, "rank_in7": int(rr),
                         "rule_rank": d["rank"][key], "symbol": book.ticker[key], "score": float(ss),
                         "time_weight_raw": float(dict(zip(names, tw))[key]), "next_ret": ret, "partial": partial})
    return pd.DataFrame(rows)


def rank_stats(rr):
    out = {}
    full = rr[~rr["partial"]]
    for w in ("Y26", "SEL", "CONF", "Q", "H2"):
        a, b = E.C.WINDOWS[w]
        x = full[(full["decision_session"] >= a) & (full["decision_session"] <= b)]
        by = x.groupby("rank_in7")["next_ret"].mean()
        ics = []
        for _, g in x.groupby("decision_session"):
            if len(g) >= 3 and g["next_ret"].nunique() > 1:
                ics.append(stats.spearmanr(g["score"], g["next_ret"]).statistic)
        ics = np.array(ics)
        top_minus_bottom = x[x.rank_in7 <= 2].groupby("decision_session")["next_ret"].mean() - \
            x[x.rank_in7 >= 6].groupby("decision_session")["next_ret"].mean()
        out[w] = {"n_weeks": int(x["decision_session"].nunique()),
                  "mean_next_ret_by_rank": {int(k): float(v) for k, v in by.items()},
                  "ic_mean": float(ics.mean()), "ic_t": float(ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))),
                  "ic_pos_share": float((ics > 0).mean()),
                  "top2_minus_bottom2_mean": float(top_minus_bottom.mean())}
    return out


# ───────────────────────── interpretation (critic fixes, 2026-12-08) ─────────────────────────
NONHYB = ("LIN", "GEO", "TOP", "SCR", "SOFT")
HYB = ("HLIN", "HGEO", "HSOFT")


def _fam(n):
    return n.split("_")[0]


def _p(x):
    return f"{100 * x:.1f}%"


def _pp(x):
    return f"{100 * x:+.1f}%p"


def _rng(xs, f=_p):
    lo, hi = min(xs), max(xs)
    return f(lo) if abs(hi - lo) < 5e-4 else f"{f(lo)}~{f(hi)}"


def interpretation(final, sel_lead, shuffle, rstats, roll, m):
    W4 = ("SEL", "CONF", "Q", "H2", "OCTNOV")
    base = {w: m("BASE", w)["ret"] for w in W4}
    out = {}

    # 1) finalist's SEL lead: which competitors' gaps survive dropping one stock / the 3 biggest weeks
    surv = [c for c, v in sel_lead.items() if v["excess"] > 0 and v["excess_without_top_contributor"] > 0
            and v["excess_without_top3_weeks"] > 0]
    fall = [c for c, v in sel_lead.items() if c not in surv]
    by_sym = {}
    for c in fall:
        by_sym.setdefault(sel_lead[c]["top_contributor"], []).append(c)
    lines = []
    for sym, cs in sorted(by_sym.items(), key=lambda kv: -len(kv[1])):
        ex = "EQ" if "EQ" in cs else cs[0]
        v = sel_lead[ex]
        lines.append(f"{final}의 SEL 우위 중 {', '.join(cs)} 대비는 {sym} 쏠림이다({ex} 대비 {_pp(v['excess'])} 중 "
                     f"{sym} 기여 {_pp(v['top3_contributors'][0]['contribution'])}, {sym}만 {ex} 비중으로 두면 "
                     f"{_pp(v['excess_without_top_contributor'])}).")
    if surv:
        lines.append("종목 하나 빼기와 가장 큰 3주 빼기 뒤에도 남는 우위는 " + ", ".join(
            f"{c} 대비 {_pp(sel_lead[c]['excess'])}(주별 t {sel_lead[c]['weekly_diff_t']:.2f}, 이긴 주 "
            f"{100 * sel_lead[c]['win_week_share']:.0f}%, {sel_lead[c]['top_contributor']} 빼면 "
            f"{_pp(sel_lead[c]['excess_without_top_contributor'])}, 3주 빼면 "
            f"{_pp(sel_lead[c]['excess_without_top3_weeks'])})" for c in surv) + "뿐이다.")
    else:
        lines.append("종목 하나나 가장 큰 3주를 빼고도 남는 우위는 없다.")
    lines.append("판정은 그대로다: 어느 기울이기가 최종 후보가 되든 CONF 섞기 백분위 최고가 "
                 f"{max(v['10bp']['CONF']['percentile'] for v in shuffle.values()):.1f}(10bp), "
                 f"{max(v['0bp']['CONF']['percentile'] for v in shuffle.values()):.1f}(0bp)로 ②를 못 넘는다.")
    out["finalist_lead_text"] = " ".join(lines)
    out["finalist_lead_survivors"] = surv

    # 2) family split of the shuffle control
    fam = {}
    for g, keep in (("non_hybrid", NONHYB), ("hybrid", HYB)):
        ns = [n for n in shuffle if _fam(n) in keep]
        d = {"variants": ns}
        for w in ("SEL", "CONF", "Q"):
            med = [shuffle[n]["10bp"][w]["shuffle_p50"] for n in ns]
            real = [shuffle[n]["10bp"][w]["real"] for n in ns]
            pc = [shuffle[n]["10bp"][w]["percentile"] for n in ns]
            d[w] = {"shuffle_median": [min(med), max(med)], "n_shuffle_median_above_BASE": int(sum(x > base[w] for x in med)),
                    "real": [min(real), max(real)], "n_real_above_BASE": int(sum(x > base[w] for x in real)),
                    "percentile": [min(pc), max(pc)], "BASE": base[w]}
        fam[g] = d
    out["family_stats"] = fam
    nh, hy = fam["non_hybrid"], fam["hybrid"]
    flat_all = nh["CONF"]["n_shuffle_median_above_BASE"] == len(nh["variants"]) and \
        nh["Q"]["n_shuffle_median_above_BASE"] == len(nh["variants"])
    ic = {w: rstats[w] for w in ("SEL", "CONF", "Q", "H2")}
    t_nh = (f"비혼합(LIN·GEO·TOP·SCR·SOFT, {len(nh['variants'])}개): 섞기 중앙값이 CONF {_rng(nh['CONF']['shuffle_median'])}"
            f"({nh['CONF']['n_shuffle_median_above_BASE']}/{len(nh['variants'])}개가 BASE {_p(base['CONF'])}보다 낫다), "
            f"Q {_rng(nh['Q']['shuffle_median'])}({nh['Q']['n_shuffle_median_above_BASE']}/{len(nh['variants'])}개가 BASE "
            f"{_p(base['Q'])}보다 낫다). " + ("순위를 섞어도 이기므로 이 묶음의 CONF·Q 이득은 순위 정보가 아니라 TIME 비중 쏠림이 "
                                         "줄어든(평평해진) 효과다." if flat_all else
                                         "대부분 순위를 섞어도 이기므로 이 묶음의 CONF·Q 이득은 주로 TIME 비중 쏠림이 줄어든 효과다."))
    t_hy = (f"혼합(HLIN·HGEO·HSOFT, {len(hy['variants'])}개): 섞어도 TIME 비중이 종목에 붙어 있어 섞기 중앙값이 BASE보다 "
            f"낫지 않다(CONF {_rng(hy['CONF']['shuffle_median'])}, Q {_rng(hy['Q']['shuffle_median'])}; BASE "
            f"{_p(base['CONF'])}, {_p(base['Q'])}). 실제 판은 CONF {_rng(hy['CONF']['real'])}(백분위 "
            f"{_rng(hy['CONF']['percentile'], lambda x: f'{x:.1f}')}), Q {_rng(hy['Q']['real'])}(백분위 "
            f"{_rng(hy['Q']['percentile'], lambda x: f'{x:.1f}')})다. 7종목 안 IC는 CONF {ic['CONF']['ic_mean']:+.3f}"
            f"(t {ic['CONF']['ic_t']:.2f}, 양수 주 {100 * ic['CONF']['ic_pos_share']:.0f}%), Q {ic['Q']['ic_mean']:+.3f}"
            f"(t {ic['Q']['ic_t']:.2f}, 양수 주 {100 * ic['Q']['ic_pos_share']:.0f}%), H2 {ic['H2']['ic_mean']:+.3f}"
            f"(t {ic['H2']['ic_t']:.2f}). 최근 구간의 약한 양(+)의 순위 신호이지만 유의하지 않고 90백분위에 못 미친다. "
            f"SEL에서는 IC {ic['SEL']['ic_mean']:+.3f}(t {ic['SEL']['ic_t']:.2f})이고 혼합형 SEL 백분위가 "
            f"{_rng(hy['SEL']['percentile'], lambda x: f'{x:.1f}')}라 기울이기가 오히려 손해였다.")
    out["by_family_text"] = {"non_hybrid": t_nh, "hybrid": t_hy}

    # 3) most-recent-quarter context
    rank = {w: 1 + sum(m(n, w)["ret"] > base[w] for n in VARIANTS) for w in ("CONF", "Q", "H2", "OCTNOV")}
    beat_q = [n for n in ("EQ", "REV_a1", "REV_a3") if m(n, "Q")["ret"] > base["Q"]]
    r1m, r3m = roll["10bp_trail1m"], roll["10bp_trail3m"]
    out["recent_quarter"] = {"BASE_rank_of_28": rank, "BASE_ret": {w: base[w] for w in rank},
                             "beat_BASE_in_Q": {n: m(n, "Q")["ret"] for n in beat_q},
                             "rolling_10bp": {lb: {w: (roll[f"10bp_trail{lb}m"][w]["ret"],
                                                       roll[f"10bp_trail{lb}m"]["BASE_" + w]["ret"])
                                                   for w in ("Q", "CONF", "H2")} for lb in ("1", "3")}}
    out["recent_quarter_note"] = (
        f"가장 최근 분기(Q 09-08~12-07, 10bp): 현행은 {len(VARIANTS)}개 중 {rank['Q']}위({_p(base['Q'])}). "
        f"CONF {rank['CONF']}위, H2 {rank['H2']}위, OCTNOV {rank['OCTNOV']}위. "
        + (f"{'·'.join(beat_q)}도 현행을 이기므로 " if beat_q else "")
        + "이득은 TIME 비중 쏠림이 줄어든 데서 온다. "
        f"이동 전방도 Q(1개월 {_p(r1m['Q']['ret'])}, 3개월 {_p(r3m['Q']['ret'])} 대 {_p(r1m['BASE_Q']['ret'])})와 "
        f"CONF({_p(r1m['CONF']['ret'])}, {_p(r3m['CONF']['ret'])} 대 {_p(r1m['BASE_CONF']['ret'])})에서 현행을 이기고, "
        f"7월이 든 H2에서만 3개월 판이 진다({_p(r3m['H2']['ret'])} 대 {_p(r3m['BASE_H2']['ret'])}). "
        "이는 순위 기울이기와 다른 질문이다(앞선 종목 상한 축소 연구 concentration_review_20261105 참조).")
    out["conclusion"] = "순위 기울이기는 기각, 그 질문에 대해서는 현행 비중 유지(현행이 지금 최선이라는 뜻이 아니다)."
    return out


def _max_num_diff(a, b):
    """max |a-b| over matching numeric leaves; non-numeric or shape mismatches are reported as inf."""
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else float("inf")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf")
        return max([_max_num_diff(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max([_max_num_diff(x, y) for x, y in zip(a, b)] or [0.0])
    return 0.0 if a == b else float("inf")


# ───────────────────────── main ─────────────────────────
def main():
    book = load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    n_days = len(days)
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, ranks)
    ks = sorted(decs)
    dec_t = [k - k0 for k in ks]
    assert all(len(d["selected"]) == 7 for d in decs.values())
    log("book", days[0], days[-1], n_days, "rebalances", len(decs))

    # ── variants × caps × costs
    tg, raws, sims = {}, {}, {}
    for cn, cap in CAPS.items():
        for name in VARIANTS:
            tg[(name, cn)], raws[(name, cn)] = variant_targets(book, decs, name, cap)
            for tag, c in COSTS.items():
                sims[(name, cn, tag)] = sim(book, panel, tg[(name, cn)], k0, c)
    log("sims", len(sims))

    # ── BASE reproduction (core_topn equity_BASE.csv: 0bp and 10bp; weekly_BASE.parquet)
    ref = pd.read_csv(os.path.join(REF, "equity_BASE.csv"))
    assert list(ref["session"]) == days
    rep = {}
    for col, tag, fld in (("open", "0bp", "value"), ("close", "0bp", "close"),
                          ("open_10bp", "10bp", "value"), ("close_10bp", "10bp", "close")):
        rep[col] = float(np.max(np.abs(ref[col].to_numpy() - sims[("BASE", "cap25", tag)][fld])))
    rep["invested"] = float(np.max(np.abs(ref["invested"].to_numpy() - sims[("BASE", "cap25", "0bp")]["invested"])))
    wk = pd.read_parquet(os.path.join(REF, "weekly_BASE.parquet"))
    mine = pd.DataFrame([{"decision_session": decs[k]["day"], "symbol": book.ticker[key],
                          "weight": tg[("BASE", "cap25")][k].get(key, 0.0)}
                         for k in ks for key in week_info(decs[k])[0]])
    mg = wk.merge(mine, on=["decision_session", "symbol"], how="outer", indicator=True)
    rep["weekly_rows_ref"], rep["weekly_rows_mine"] = len(wk), len(mine)
    rep["weekly_unmatched"] = int((mg["_merge"] != "both").sum())
    rep["weekly_weight_max_abs_err"] = float((mg["weight_x"] - mg["weight_y"]).abs().max())
    # BASE through variant_targets == rule_walk target
    rep["base_targets_max_abs_diff_vs_rule_walk"] = max(abs(tg[("BASE", "cap25")][k].get(key, 0.0) - decs[k]["target"].get(key, 0.0))
                                                        for k in ks for key in decs[k]["selected"])
    log("BASE reproduction", rep)
    assert max(rep[c] for c in ("open", "close", "open_10bp", "close_10bp", "invested")) < 1e-9, rep
    assert rep["weekly_unmatched"] == 0 and rep["weekly_weight_max_abs_err"] < 1e-12, rep

    # ── metrics
    summ = {}
    for (name, cn, tag), s in sims.items():
        summ.setdefault(name, {}).setdefault(cn, {})[tag] = E.all_windows(days, s)

    def m(name, w, cn="cap25", tag="10bp"):
        return summ[name][cn][tag][w]

    # cap binding: names at the stock cap per week, by rank in 7; weeks with cash left over
    cap_bind = {}
    for cn, cap in CAPS.items():
        for name in VARIANTS:
            hits = np.zeros(7)
            per_week, cash_weeks = [], 0
            for k in ks:
                names = week_info(decs[k])[0]
                t = tg[(name, cn)][k]
                h = [t.get(key, 0.0) >= cap - 1e-9 for key in names]
                hits += h
                per_week.append(sum(h))
                cash_weeks += sum(t.values()) < 1 - 1e-9
            raw_over = np.mean([sum(max(0.0, x - cap) for x in raws[(name, cn)][k].values()) for k in ks])
            cap_bind.setdefault(name, {})[cn] = {
                "mean_names_at_cap_per_week": float(np.mean(per_week)),
                "share_weeks_any_at_cap": float(np.mean([p > 0 for p in per_week])),
                "hit_share_by_rank": [float(x / len(ks)) for x in hits],
                "weeks_with_cash": int(cash_weeks),
                "mean_raw_weight_above_cap": float(raw_over)}

    # ── selection on SEL (27 candidates, cap25, 10bp)
    sel_ret = sorted(CAND, key=lambda n: -m(n, "SEL")["ret"])
    calmar = {n: m(n, "SEL")["ret"] / abs(m(n, "SEL")["mdd"]) for n in CAND}
    sel_cal = sorted(CAND, key=lambda n: -calmar[n])
    final, cal1 = sel_ret[0], sel_cal[0]
    alt = next(n for n in sel_ret if n in TILTS)  # supplementary: best tilt on SEL (not the verdict)
    log("finalist", final, "SEL calmar #1", cal1)

    # ── shuffle control (cap25, 10bp + 0bp), common random permutations across variants
    reb_t = dec_t
    perms_by_seed = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        perms_by_seed.append({k: rng.permutation(7) for k in ks})
    shuffle = {}
    nk = len(panel.keys)
    for name in TILTS:
        T = np.zeros((N_SEEDS, len(ks), nk))
        with stock_cap(0.25):
            for si, perms in enumerate(perms_by_seed):
                for j, k in enumerate(ks):
                    names, r, s, tw = week_info(decs[k])
                    x = raw_weights(name, r, s, tw, perms[k])
                    for key, val in S.project_caps(dict(zip(names, x)), book.sector).items():
                        T[si, j, panel.idx[key]] = val
        rec = {}
        for tag in ("10bp", "0bp"):
            cl = sim_batch(panel, k0, n_days, reb_t, T, COSTS[tag])
            rec[tag] = {}
            for w in ("Y26", "SEL", "CONF", "Q", "H2"):
                arr = win_ret(days, cl, w)
                real = m(name, w, tag=tag)["ret"]
                rec[tag][w] = {"real": real, "percentile": pct(real, arr), "shuffle_mean": float(arr.mean()),
                               "shuffle_p50": float(np.median(arr)), "shuffle_p10": float(np.percentile(arr, 10)),
                               "shuffle_p90": float(np.percentile(arr, 90))}
        shuffle[name] = rec
        log("shuffle", name, {w: round(rec["10bp"][w]["percentile"], 1) for w in ("Y26", "SEL", "CONF", "Q")})
    # vectorised simulator check: identity permutation == engine.simulate
    T = np.zeros((1, len(ks), nk))
    for j, k in enumerate(ks):
        for key, val in tg[(final if final in TILTS else "LIN_a2", "cap25")][k].items():
            T[0, j, panel.idx[key]] = val
    vchk = float(np.max(np.abs(sim_batch(panel, k0, n_days, reb_t, T, 0.001)[0] -
                               sims[(final if final in TILTS else "LIN_a2", "cap25", "10bp")]["close"])))
    assert vchk < 1e-9, vchk

    # ── diagnostic 2: rank returns and IC
    rr = rank_returns(book, panel, k0, decs)
    rstats = rank_stats(rr)
    log("rank IC", {w: (round(v["ic_mean"], 3), round(v["ic_t"], 2)) for w, v in rstats.items()})

    # ── diagnostic 3: concentration (cap25, 10bp) vs BASE
    s10 = {n: sims[(n, "cap25", "10bp")] for n in VARIANTS}
    conc = {}
    for name in CAND:
        if name == "BASE":
            continue
        conc[name] = {w: concentration(book, panel, k0, days, dec_t, s10, name, "BASE", w,
                                       tg[(name, "cap25")], tg[("BASE", "cap25")], 0.001)
                      for w in (("CONF", "Q", "SEL", "Y26") if name in (final, cal1, alt) else ("CONF", "Q"))}
    log("concentration done")

    # ── finalist's SEL lead over the runners-up and one member per family: is the lead one stock / a few weeks?
    #    (finalist as 'variant', competitor as 'base': the top contributor is held at the competitor's weight)
    lead_comps = list(dict.fromkeys(sel_ret[1:6] + ["EQ", "LIN_a2", "GEO_g0.7", "TOP_k2", "SCR_c0.25", "SOFT_t1",
                                                    "HLIN_a1", "HGEO_g0.8", "HSOFT_t1"]))
    sel_lead = {}
    for comp in lead_comps:
        if comp == final:
            continue
        c = concentration(book, panel, k0, days, dec_t, s10, final, comp, "SEL",
                          tg[(final, "cap25")], tg[(comp, "cap25")], 0.001)
        sel_lead[comp] = {k: c[k] for k in ("excess", "weekly_diff_mean", "weekly_diff_t", "win_week_share",
                                            "top3_weeks", "top3_diffs", "excess_without_top3_weeks",
                                            "top_contributor", "excess_without_top_contributor", "top3_contributors")}
    log("SEL lead", {c: (round(v["excess"], 3), v["top_contributor"], round(v["excess_without_top_contributor"], 3),
                         round(v["excess_without_top3_weeks"], 3)) for c, v in sel_lead.items()})

    # ── diagnostic 4: rolling forward (27, from April, 1 and 3 months)
    rsims = {(n, tag): sims[(n, "cap25", tag)] for n in CAND for tag in ("0bp", "10bp")}
    roll, roll_curves = {}, {}
    for tag in ("10bp", "0bp"):
        for lb in (1, 3):
            curve, picks, fi = R.rolling(days, rsims, CAND, tag, lb)
            bc = rsims[("BASE", tag)]["close"]
            res = {"picks": picks}
            for w in ("Y26", "H2", "CONF", "Q", "JUL", "OCTNOV"):
                res[w] = R.curve_window(days, curve, w, fi)
                res["BASE_" + w] = R.curve_window(days, bc, w, fi)
            roll[f"{tag}_trail{lb}m"] = res
            roll_curves[(tag, lb)] = curve
    log("rolling", {k: (v["H2"]["ret"], v["BASE_H2"]["ret"]) for k, v in roll.items()})

    # ── diagnostic 5: switch path (§3.1, hold_november_scenario)
    b = pd.read_csv(SP.BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {x for e in b.executable.dropna() for x in e.split("|")}
    sdays, syms, o, c = SP.panel(book, k0, basket_syms)
    loc = {x: i for i, x in enumerate(syms)}
    gate = SP.soxx_gate(book, k0)
    alt_plans = SP.basket_plans(sdays, loc)

    def vec_plan(targets):
        out = {}
        for k, t in targets.items():
            wv = np.zeros(len(syms))
            for key, x in t.items():
                wv[loc[book.ticker[key]]] += x
            out[k - k0] = wv
        return out

    sw, sw_eq = {}, {}
    for name in VARIANTS:
        sched = SP.switched_targets(sdays, o, vec_plan(tg[(name, "cap25")]), alt_plans, gate)
        for tag in ("0bp", "10bp"):
            sm = SP.price(sdays, o, c, sched, COSTS[tag])
            sw.setdefault(name, {})[tag] = E.all_windows(sdays, sm)
            sw_eq[(name, tag)] = sm
    sref = pd.read_csv(os.path.join(REF, "equity_switch_BASE.csv"))
    sw_rep = {"close": float(np.max(np.abs(sref["close"].to_numpy() - sw_eq[("BASE", "0bp")]["close"]))),
              "close_10bp": float(np.max(np.abs(sref["close_10bp"].to_numpy() - sw_eq[("BASE", "10bp")]["close"])))}
    log("switch BASE reproduction", sw_rep)
    assert max(sw_rep.values()) < 1e-9, sw_rep

    # ── look-ahead check: perturb prices from 9/1, decisions before must be identical
    pb = E.perturbed_book(book, after="2026-09-01")
    pranks = E.rankings(pb, k0)
    pdecs = E.rule_walk(pb, k0, pranks)
    cut_day = "2026-09-01"
    la = {"cut_day": cut_day, "checked": []}
    ppanel = E.Panel(pb)
    for name in dict.fromkeys([final, cal1, alt, "SOFT_t1", "BASE", "EQ", "LIN_a2", "HSOFT_t1", "SCR_c0.25"]):
        ptg, _ = variant_targets(pb, pdecs, name, 0.25)
        before = [k for k in ks if book.days[k] < cut_day]
        after = [k for k in ks if book.days[k] >= cut_day]
        same = all(k in ptg and ptg[k] == tg[(name, "cap25")][k] for k in before)
        changed_after = sum(ptg.get(k) != tg[(name, "cap25")][k] for k in after)
        ps = E.simulate(pb, ppanel, ptg, k0, cost=0.001)
        cut = days.index(cut_day)
        same_eq = bool(np.array_equal(ps["close"][:cut], s10[name]["close"][:cut]))
        la["checked"].append({"variant": name, "decisions_before_identical": bool(same),
                              "n_decisions_before": len(before), "equity_before_identical": same_eq,
                              "n_decisions_after_changed": int(changed_after), "n_decisions_after": len(after)})
    la["all_identical"] = all(x["decisions_before_identical"] and x["equity_before_identical"] for x in la["checked"])
    log("look-ahead", la["all_identical"])

    # ── verdict
    c1 = m(final, "CONF")["ret"] > m("BASE", "CONF")["ret"] and m(final, "Q")["ret"] > m("BASE", "Q")["ret"]
    c2_pct = shuffle[final]["10bp"]["CONF"]["percentile"] if final in shuffle else None
    c2 = c2_pct is not None and c2_pct >= 90
    cf = conc.get(final, {}).get("CONF")
    c3 = cf is not None and cf["excess_without_top3_weeks"] > 0 and cf["excess_without_top_contributor"] > 0
    c4 = all(roll[f"10bp_trail{lb}m"]["H2"]["ret"] > roll[f"10bp_trail{lb}m"]["BASE_H2"]["ret"] for lb in (1, 3))
    label = "채택 후보" if (c1 and c2 and c3 and c4) else ("관찰 후보" if (c1 and c2) else "기각")
    verdict = {"c1": bool(c1), "c2": bool(c2), "c3": bool(c3), "c4": bool(c4), "label": label, "evidence": {
        "c1": {"final_CONF": m(final, "CONF")["ret"], "BASE_CONF": m("BASE", "CONF")["ret"],
               "final_Q": m(final, "Q")["ret"], "BASE_Q": m("BASE", "Q")["ret"]},
        "c2": {"CONF_shuffle_percentile": c2_pct},
        "c3": None if cf is None else {k: cf[k] for k in ("excess", "excess_without_top3_weeks", "top_contributor",
                                                           "excess_without_top_contributor")},
        "c4": {f"trail{lb}m": {"H2": roll[f"10bp_trail{lb}m"]["H2"]["ret"],
                               "BASE_H2": roll[f"10bp_trail{lb}m"]["BASE_H2"]["ret"]} for lb in (1, 3)}}}
    log("verdict", verdict)
    ca = conc[alt]["CONF"]
    supp = {"name": alt, "note": "best tilt (shuffle-controlled family) by SEL return, cap25, 10bp; NOT the verdict "
                                 "(the brief's finalist rule picked " + final + "); same four tests applied for reference",
            "c1": bool(m(alt, "CONF")["ret"] > m("BASE", "CONF")["ret"] and m(alt, "Q")["ret"] > m("BASE", "Q")["ret"]),
            "c2": bool(shuffle[alt]["10bp"]["CONF"]["percentile"] >= 90),
            "c3": bool(ca["excess_without_top3_weeks"] > 0 and ca["excess_without_top_contributor"] > 0),
            "c4_same_rolling_as_verdict": verdict["c4"],
            "CONF": m(alt, "CONF"), "Q": m(alt, "Q"), "SEL": m(alt, "SEL"), "Y26": m(alt, "Y26"),
            "shuffle_percentile": {w: shuffle[alt]["10bp"][w]["percentile"] for w in ("Y26", "SEL", "CONF", "Q")},
            "concentration_CONF": {k: ca[k] for k in ("excess", "weekly_diff_mean", "weekly_diff_t", "win_week_share",
                                                      "excess_without_top3_weeks", "top_contributor",
                                                      "excess_without_top_contributor")},
            "switch_path_10bp": {w: sw[alt]["10bp"][w] for w in ("Y26", "H2", "CONF", "Q")}}
    log("supplementary", alt, {k: supp[k] for k in ("c1", "c2", "c3")})

    # ── interpretation (critic fixes): finalist lead, family split of the shuffle result, most-recent-quarter context
    interp = interpretation(final, sel_lead, shuffle, rstats, roll, m)
    verdict["conclusion"] = interp["conclusion"]
    verdict["recent_quarter_note"] = interp["recent_quarter_note"]
    verdict["evidence"]["interpretation_by_family"] = interp["by_family_text"]
    log("interpretation", interp["conclusion"], "|", interp["recent_quarter_note"])

    # ── files
    os.makedirs(OUT, exist_ok=True)
    rr.to_csv(os.path.join(OUT, "rank_returns.csv"), index=False, float_format="%.8f")
    rows = []
    for name in dict.fromkeys(["BASE", "EQ", final, cal1, alt]):
        role = {"BASE": "BASE", "EQ": "EQ", alt: "best_tilt_on_SEL_supplementary", cal1: "sel_calmar_1",
                final: "final_candidate"}
        for k in ks:
            names, r, s, tw = week_info(decs[k])
            for key, rk, sc, t in zip(names, r, s, tw):
                rows.append({"variant": name, "role": role.get(name, ""), "decision_session": decs[k]["day"],
                             "symbol": book.ticker[key], "rank_in7": int(rk), "rule_rank": decs[k]["rank"][key],
                             "score": sc, "time_weight_raw": t, "raw_variant": raws[(name, "cap25")][k][key],
                             "weight": tg[(name, "cap25")][k].get(key, 0.0)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "weekly_weights.csv"), index=False, float_format="%.8f")
    eq = {"session": days}
    for name in dict.fromkeys(["BASE", "EQ", final, cal1, alt]):
        eq[f"{name}_close_10bp"] = s10[name]["close"]
        eq[f"{name}_close_0bp"] = sims[(name, "cap25", "0bp")]["close"]
    for lb in (1, 3):
        eq[f"rolling_trail{lb}m_close_10bp"] = roll_curves[("10bp", lb)]
    for name in dict.fromkeys(["BASE", "EQ", final, cal1, alt]):
        eq[f"switch_{name}_close_10bp"] = sw_eq[(name, "10bp")]["close"]
    pd.DataFrame(eq).to_csv(os.path.join(OUT, "equity.csv"), index=False, float_format="%.10f")

    key_names = list(dict.fromkeys(["BASE", "EQ", final, cal1, alt, "LIN_a2", "GEO_g0.7", "HLIN_a2", "REV_a3"]))
    key_table = {n: {w: {"ret": r1(m(n, w)["ret"]), "mdd": r1(m(n, w)["mdd"])}
                     for w in ("Y26", "SEL", "CONF", "Q", "H2", "JUL", "OCTNOV")} for n in key_names}
    scope = {"variants": len(VARIANTS), "caps": list(CAPS), "costs": list(COSTS),
             "configs_variant_x_cap": len(VARIANTS) * len(CAPS), "sims_variant_x_cap_x_cost": len(sims),
             "shuffle_variants": len(TILTS), "shuffle_seeds": N_SEEDS, "shuffle_books_per_cost": len(TILTS) * N_SEEDS,
             "shuffle_costs": ["10bp", "0bp"], "candidates_for_selection": len(CAND), "weeks": len(ks),
             "sessions": n_days, "names_in_book": len(panel.keys), "rolling_candidates": len(CAND),
             "rolling_lookbacks_months": [1, 3], "switch_variants": len(VARIANTS)}
    summary = {
        "meta": {"brief": "BRIEF.md", "days": [days[0], days[-1], n_days], "rebalances": len(ks),
                 "base_reproduction": rep, "switch_base_reproduction": sw_rep, "vectorised_sim_check_max_abs_err": vchk,
                 "windows": E.C.WINDOWS, "cost_model": "one-way cost x sum|target - drifted weight| at each weekly open"},
        "scope": scope,
        "finalist": {"name": final, "rule": "SEL return #1 among 26 (REV excluded), cap25, 10bp",
                     "sel_ret_top5": [(n, m(n, "SEL")["ret"]) for n in sel_ret[:5]],
                     "sel_calmar_1": cal1, "sel_calmar_top5": [(n, calmar[n]) for n in sel_cal[:5]],
                     "BASE_sel_ret_rank": sel_ret.index("BASE") + 1, "BASE_sel_calmar_rank": sel_cal.index("BASE") + 1,
                     "sel_lead_note": interp["finalist_lead_text"],
                     "sel_lead_survivors": interp["finalist_lead_survivors"],
                     "sel_lead": sel_lead,
                     "sel_lead_definition": "finalist minus competitor on SEL (cap25, 10bp), concentration() with the "
                                            "finalist as 'variant' and the competitor as 'base': the top contributor is "
                                            "held at the competitor's target weight inside the finalist's book"},
        "interpretation": {"by_family": interp["by_family_text"], "family_stats": interp["family_stats"],
                           "recent_quarter_note": interp["recent_quarter_note"],
                           "recent_quarter": interp["recent_quarter"], "conclusion": interp["conclusion"]},
        "key_table_pct": key_table,
        "variants": summ,
        "cap_binding": cap_bind,
        "shuffle_control": shuffle,
        "shuffle_percentile_definition": "100 x (#shuffled < real + 0.5 x #ties) / 200; each seed draws one permutation "
                                         "of the 7 rank slots per week (np.random.default_rng(seed), seeds 0-199, same "
                                         "permutations for every variant); the variant's multiplier (rank or score "
                                         "based) is permuted, TIME weight stays with its stock for H* variants",
        "rank_diagnostic": rstats,
        "concentration": conc,
        "concentration_definition": {
            "weekly_diff": "variant minus BASE close-to-close return per rebalance week (close before decision open "
                           "to close before next decision open), window-clipped (a partial first week counts)",
            "excess": "prod(1+variant weekly) - prod(1+BASE weekly) over the window (= window return difference)",
            "without_top3_weeks": "the 3 weeks with the largest weekly difference get BASE's return",
            "without_top_contributor": "the stock with the largest contribution to the difference (sum over window "
                                       "of (variant dollar weight - BASE dollar weight) x open-to-open return, plus "
                                       "last intraday mark) is held at BASE's target weight in every decision of the "
                                       "variant (the difference goes to or comes from cash); re-simulated at 10bp; "
                                       "excess = that book's window return - BASE's"},
        "rolling_forward": roll,
        "switch_path": {"note": "§3.1 SOXX 100-day switch; December FINVIZ basket missing -> November basket held to "
                                "12/07 (hold_november_scenario)", "gate_off_sessions": int((~gate).sum()),
                        "variants": sw},
        "lookahead": la,
        "verdict": verdict,
        "supplementary_best_tilt": supp,
        "deviations": [
            "The brief says 29 variants / 27 without REV, but its table lists 1+1+5+5+3+2+3+3+2+1+2 = 28 variants; "
            "every listed variant is run (28 x 2 caps), so selection and rolling use 26 candidates (REV excluded).",
            "TIME PDFs dated after 2026-12-07 are dropped before load_book: the 12/08 PDF (committed after the frozen "
            "price snapshot) adds NET, which the snapshot lacks. Decisions through 12/07 use PDFs dated before each "
            "session, so nothing used changes; BASE reproduces equity_BASE.csv to < 1e-9.",
            "LIN/REV use the brief's fixed (7-r)/6, (r-1)/6: every week has exactly 7 names (asserted).",
            "SOFT/HSOFT z uses the population std (ddof=0) of the 7 scores.",
            "rank_returns: the last decision (2026-12-07) has no next rebalance; its open->12/07 close return is "
            "written with partial=True and excluded from the rank statistics.",
            "Concentration (diag 3) uses window-clipped weekly periods (CONF starts Tue 9/1 inside the 8/31 week).",
            "The finalist rule (SEL return #1 among 26 incl. BASE/EQ) picked BASE itself (also SEL Calmar #1), so c1 "
            "is false by construction (BASE cannot beat BASE), c2 has no shuffle (BASE has no tilt) and c3 has no "
            "excess; verdict = rejected: rank tilt is rejected and current sizing is kept for THAT question only (not a "
            "claim that current sizing is best now; see verdict.recent_quarter_note). For reference only, the best tilt "
            "on SEL (supplementary_best_tilt) gets the same tests.",
            "Shuffle control also run at 0bp; verdict uses 10bp. Percentiles use ties as half.",
            "Finalist caveat (added after review, not a design change): " + interp["finalist_lead_text"],
            "Shuffle reading is split by family (added after review): non-hybrid gains = flattening of TIME weight; "
            "hybrid gains = a weak, non-significant recent rank signal that was negative in SEL "
            "(interpretation.by_family).",
            "Most recent quarter (added after review, AGENTS.md research reporting rule): " + interp["recent_quarter_note"],
        ],
    }
    # fixes: text-only additions; check that every number from the previous run is unchanged
    prev_path = os.path.join(OUT, "summary.json")
    prev = None
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            prev = json.load(f)
    new_cmp = json.loads(json.dumps(summary, ensure_ascii=False, default=float))
    unchanged = {}
    if prev is not None:
        for sec in ("scope", "key_table_pct", "variants", "cap_binding", "shuffle_control", "rank_diagnostic",
                    "concentration", "rolling_forward", "switch_path", "lookahead", "supplementary_best_tilt"):
            unchanged[sec] = _max_num_diff(prev.get(sec), new_cmp[sec]) if sec in prev else None
        pv, nv = prev.get("verdict", {}), new_cmp["verdict"]
        unchanged["verdict_c1_c4_label"] = all(pv.get(k) == nv[k] for k in ("c1", "c2", "c3", "c4", "label"))
        unchanged["finalist"] = prev.get("finalist", {}).get("name") == final and \
            _max_num_diff(prev["finalist"]["sel_ret_top5"], new_cmp["finalist"]["sel_ret_top5"]) < 1e-9
    prev_fixes = (prev or {}).get("fixes", {})
    summary["fixes"] = {
        "date": "2026-12-08",
        "source": "adversarial review (code/critic/check.py -> critic.json) of the first run",
        "numbers_unchanged_vs_previous_run": prev_fixes.get("numbers_unchanged_vs_previous_run") or
        {"max_abs_diff_by_section": unchanged,
         "note": "design, simulation and verdict untouched; only text/diagnostic fields were added"},
        "items": [
            {"issue": "Finalist BASE's SEL #1 rests on one stock vs the non-hybrid families",
             "before": "finalist block listed only sel_ret_top5 / calmar; nothing showed what the SEL lead is made of",
             "after": interp["finalist_lead_text"],
             "added_fields": ["finalist.sel_lead", "finalist.sel_lead_note", "finalist.sel_lead_survivors",
                              "deviations[8]"]},
            {"issue": "'CONF·Q gain = less TIME concentration, not rank information' was over-generalized to all families",
             "before": "single sentence for every tilt family (그 이득은 순위 정보가 아니라 TIME 비중 쏠림이 줄어든 효과)",
             "after": interp["by_family_text"],
             "added_fields": ["interpretation.by_family", "interpretation.family_stats",
                              "verdict.evidence.interpretation_by_family", "deviations[9]"]},
            {"issue": "'현행 유지' lacked the most-recent-quarter context required by the research reporting rule",
             "before": "label 기각 / deviations: 'verdict = rejected (keep current)'",
             "after": {"conclusion": interp["conclusion"], "recent_quarter_note": interp["recent_quarter_note"]},
             "added_fields": ["verdict.conclusion", "verdict.recent_quarter_note", "interpretation.recent_quarter",
                              "deviations[6] reworded", "deviations[10]"]},
        ]}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
