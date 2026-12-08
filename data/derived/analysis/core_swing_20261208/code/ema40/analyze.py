"""40분봉 EMA 그리드 분석 — 사전 선언 shortlist, 조건 가족 비교, 이동 전방 검증, 비용 민감도, 무작위 진입 대조.

실행(저장소 루트, run_grid.py 뒤): py -X utf8 data/derived/analysis/core_swing_20261208/code/ema40/analyze.py
결과(results/ema40/): shortlist.json, trades_shortlist.parquet, summary.json, rolling_forward.json
shortlist 규칙(설계서 고정, SEL만 사용): U_T에서 n_SEL>=60인 설정을 SEL t로 줄 세워 상위 20개 + cond 가족별 1위
  + 사용자 규칙(L60·F10·S25·B·d0.005·손절 없음·보유 한도 없음) reg/ext × X0/X1.
  같은 거래 묶음을 내는 설정(cond N은 L과 무관, B와 BB가 같은 신호를 내는 경우)은 지문(전 구간 n·평균)으로 하나만 남긴다.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import engine as E  # noqa: E402
import run_grid as G  # noqa: E402

OUT = G.OUT
KEYW = ("SEL", "CONF", "Q", "Y26", "H1", "H2", "JUL", "OCTNOV", "REB")
STATS = ("n", "mean", "median", "win", "bars", "t", "sumlog", "ext_share", "delayed")
USER = [E.Cfg(sess=s, exe=x) for s in ("reg", "ext") for x in ("X0", "X1")]
COND_ORDER = {"B": 0, "BB": 1, "N": 2, "A": 3}


def wide(g: pd.DataFrame) -> pd.DataFrame:
    w = g.pivot_table(index="config_id", columns="window", values=list(STATS), aggfunc="first")
    w.columns = [f"{s}_{win}" for s, win in w.columns]
    meta = g.drop_duplicates("config_id").set_index("config_id")[
        ["sess", "L", "F", "S", "cond", "d", "stop", "maxhold", "exe"]]
    return meta.join(w)


def fingerprint(w: pd.DataFrame) -> pd.Series:
    cols = [f"n_{x}" for x in KEYW] + [f"mean_{x}" for x in KEYW]
    return w[cols].fillna(-999).round(10).astype(str).agg("|".join, axis=1) + "|" + w["sess"] + w["exe"]


def cfg_of(cid: str, w: pd.DataFrame) -> E.Cfg:
    r = w.loc[cid]
    return E.Cfg(sess=r.sess, L=int(r.L), F=int(r.F), S=int(r.S), cond=r.cond, d=float(r.d),
                 stop=float(r.stop) or None, maxhold=int(r.maxhold) or None, exe=r.exe)


def pick(w: pd.DataFrame, cid: str, wins=("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB")) -> dict:
    r = w.loc[cid]
    out = {"config_id": cid}
    for x in wins:
        out[x] = {s: (None if pd.isna(r.get(f"{s}_{x}")) else round(float(r[f"{s}_{x}"]), 5))
                  for s in ("n", "mean", "median", "win", "bars", "t", "ext_share", "delayed")}
    return out


def window_table(df: pd.DataFrame, wins=KEYW) -> dict:
    out = {}
    day = pd.DatetimeIndex(df["entry_fill"]).tz_convert(C.ET).tz_localize(None).normalize()
    for x in wins:
        a, b = C.WINDOWS[x]
        m = (day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b))
        v = df.loc[m, "net"].to_numpy()
        n = len(v)
        out[x] = {"n": n} if n == 0 else {
            "n": n, "mean": round(float(v.mean()), 5), "median": round(float(np.median(v)), 5),
            "win": round(float((v > 0).mean()), 4), "sum": round(float(v.sum()), 4),
            "t": round(float(v.mean() / (v.std(ddof=1) / np.sqrt(n))), 3) if n > 1 and v.std() > 0 else None}
    return out


def run_trades(cfg: E.Cfg, syms, member) -> pd.DataFrame:
    parts = [E.trades(s, cfg, member) for s in syms]
    parts = [p for p in parts if len(p)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=E.COLUMNS)
    df.insert(0, "config_id", cfg.cid)
    return df


# ───────────────────────── 무작위 진입 대조 ─────────────────────────
def random_control(tr: pd.DataFrame, cfg: E.Cfg, members: dict, reps: int = 1000, seed: int = 7) -> dict:
    """같은 종목·같은 달(진입 체결)·같은 보유 봉 수로 진입 봉만 무작위로 바꾼다(종목군 안 봉에서).
    체결은 cfg.exe 규칙과 같은 '봉 end 뒤 첫 허용 분 시가', 비용도 같다. 손절·취소 규칙은 넣지 않는다(단순 대조)."""
    rng = np.random.default_rng(seed)
    month = pd.DatetimeIndex(tr["entry_fill"]).tz_convert(C.ET).month.to_numpy()
    wins = {x: window_masks(tr, x) for x in ("SEL", "CONF", "Q", "Y26")}
    sims = np.full((reps, len(tr)), np.nan)
    for sym, idx in tr.groupby("symbol").groups.items():
        M = E.minute_arrays(sym)
        B = E.bar_arrays(sym, cfg.sess)
        nxt = M["nxt_x1"] if cfg.exe == "X1" else (M["nxt_reg"] if cfg.sess == "reg" else M["nxt_ext"])
        m0 = np.searchsorted(M["mts"], B["be"])
        mf = nxt[np.minimum(m0, len(M["mts"]))]
        ok = mf < len(M["mts"])
        px = np.where(ok, M["mop"][np.minimum(mf, len(M["mts"]) - 1)], np.nan)
        cost = np.where(M["mreg"][np.minimum(mf, len(M["mts"]) - 1)], C.COST_REG, C.COST_EXT)
        bmonth = pd.DatetimeIndex(pd.to_datetime(B["bday"] * E.NS_DAY)).month.to_numpy()
        mem = np.isin(B["bday"], np.asarray(members.get(sym, []), np.int64)) & (B["bday"] >= E.FIRST_DAY)
        nb = len(B["be"])
        for i in idx:
            pos = tr.index.get_loc(i)
            h = max(int(tr.at[i, "bars_held"]), 1)
            cand = np.flatnonzero(mem & (bmonth == month[pos]) & ok)
            cand = cand[cand + h < nb]
            if len(cand) == 0:
                continue
            t = rng.choice(cand, reps)
            e, x = px[t], px[t + h]
            sims[:, pos] = x * (1 - cost[t + h]) / (e * (1 + cost[t])) - 1
    out = {}
    for w, m in wins.items():
        if m.sum() == 0:
            continue
        actual = float(tr.loc[m, "net"].mean())
        dist = np.nanmean(sims[:, m], axis=1)
        out[w] = {"n": int(m.sum()), "actual_mean": round(actual, 5),
                  "random_mean": round(float(dist.mean()), 5),
                  "random_p05": round(float(np.percentile(dist, 5)), 5),
                  "random_p95": round(float(np.percentile(dist, 95)), 5),
                  "pct_random_below_actual": round(float((dist < actual).mean()), 4)}
    return out


def window_masks(df: pd.DataFrame, x: str) -> np.ndarray:
    day = pd.DatetimeIndex(df["entry_fill"]).tz_convert(C.ET).tz_localize(None).normalize()
    a, b = C.WINDOWS[x]
    return np.asarray((day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b)))


# ───────────────────────── 이동 전방 검증 ─────────────────────────
def rolling_forward(uni: str, members_fn, syms, w_meta: pd.DataFrame) -> dict:
    z = np.load(G.ROLL_RAW)
    m = z["universe"] == uni
    sel, ids = z["sel"][m], z["config_id"][m]
    # cond N 중복(L 무관) 제거: L60만 남긴다
    keep = np.array([not (("_N_" in c) and not c.split("_")[1] == "L60") for c in ids])
    sel, ids = sel[keep], ids[keep]
    months = list(z["months"])
    out = {}
    for li, (lb, nmin) in enumerate(((1, 10), (3, 20))):
        chosen = []
        for bi in range(sel.shape[1]):
            if lb == 3 and bi < 2:      # 3개월 예열: 4월부터
                continue
            n, s, ss = sel[:, bi, li, 0], sel[:, bi, li, 1], sel[:, bi, li, 2]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = s / n
                var = (ss - n * mean ** 2) / (n - 1)
                t = mean / np.sqrt(var / n)
            t[(n < nmin) | ~np.isfinite(t)] = -np.inf
            j = int(np.argmax(t))
            month = months[bi + 1]
            chosen.append({"month": month[:7], "config_id": str(ids[j]), "sel_n": int(n[j]),
                           "sel_mean": round(float(mean[j]), 5), "sel_t": round(float(t[j]), 3)})
        parts = []
        cache = {}
        for ch in chosen:
            cid = ch["config_id"]
            if cid not in cache:
                cache[cid] = run_trades(cfg_of(cid, w_meta), syms, members_fn)
            df = cache[cid]
            mo = pd.DatetimeIndex(df["entry_fill"]).tz_convert(C.ET).strftime("%Y-%m")
            part = df[mo == ch["month"]]
            v = part["net"].to_numpy()
            ch.update({"oos_n": len(v), "oos_mean": round(float(v.mean()), 5) if len(v) else None,
                       "oos_sum": round(float(v.sum()), 4)})
            parts.append(part)
        oos = pd.concat(parts, ignore_index=True)
        out[f"lookback_{lb}m"] = {"min_trades": nmin, "months": chosen,
                                  "oos_by_window": window_table(oos, ("Y26", "SEL", "CONF", "Q", "H2", "OCTNOV", "REB"))}
    return out


def main():
    g = pd.read_parquet(os.path.join(OUT, "grid.parquet"))
    for c in g.columns:      # grid는 범주형·float32로 저장돼 있다
        if isinstance(g[c].dtype, pd.CategoricalDtype):
            g[c] = g[c].astype(str)
        elif g[c].dtype == "float32":
            g[c] = g[c].astype(float)
    g["d"] = g["d"].astype(float).round(6)
    g["stop"] = g["stop"].astype(float).round(6)
    uni = G.build_universes()["members"]
    summary: dict = {"universes_symbols": {u: len(uni[u]) for u in G.UNIS}}
    W = {u: wide(g[g.universe == u]) for u in G.UNIS}
    w = W["U_T"]
    w["fp"] = fingerprint(w)
    w["_ord"] = w["cond"].map(COND_ORDER)
    # ── shortlist (SEL만) ──
    elig = w[w["n_SEL"] >= 60].sort_values(["t_SEL", "_ord"], ascending=[False, True])
    dedup = elig.drop_duplicates("fp")
    top20 = list(dedup.index[:20])
    fam = {c: str(dedup[dedup.cond == c].index[0]) for c in G.CONDS if (dedup.cond == c).any()}
    user = [c.cid for c in USER]
    short = list(dict.fromkeys(top20 + list(fam.values()) + user))
    dup_of = {cid: list(elig.index[(elig.fp == w.at[cid, "fp"]) & (elig.index != cid)]) for cid in short
              if cid in elig.index}
    shortlist = {"rule": "U_T, n_SEL>=60, SEL t 내림차순, 같은 거래 묶음(지문) 하나만; 상위 20 + cond별 1위 + 사용자 규칙 4",
                 "eligible_configs": int(len(elig)), "eligible_distinct": int(len(dedup)),
                 "top20": top20, "best_per_cond": fam, "user_rule": user, "all": short, "identical_to": dup_of}
    with open(os.path.join(OUT, "shortlist.json"), "w", encoding="utf-8") as f:
        json.dump(shortlist, f, ensure_ascii=False, indent=1)
    # ── shortlist 거래 목록 ──
    syms = sorted(uni["U_T"])
    memT = E.universe_member("U_T")
    tr = pd.concat([run_trades(cfg_of(cid, w), syms, memT) for cid in short], ignore_index=True)
    tr.to_parquet(os.path.join(OUT, "trades_shortlist.parquet"), index=False)
    # 엔진 API와 그리드 통계가 같은지(재현 확인)
    rep = []
    for cid in short:
        s = tr[tr.config_id == cid]
        for x in ("SEL", "CONF", "Q"):
            v = s.loc[window_masks(s, x), "net"].to_numpy()
            rep.append(len(v) == w.at[cid, f"n_{x}"] and (len(v) == 0 or abs(v.mean() - w.at[cid, f"mean_{x}"]) < 1e-6))
    summary["api_matches_grid"] = bool(all(rep))
    summary["shortlist"] = {"top20": [pick(w, c) for c in top20], "best_per_cond": {k: pick(w, v) for k, v in fam.items()}}
    summary["top20_conf_positive"] = int(sum(w.at[c, "mean_CONF"] > 0 for c in top20))
    summary["top20_q_positive"] = int(sum(w.at[c, "mean_Q"] > 0 for c in top20))
    summary["top20_conf_mean_of_means"] = round(float(w.loc[top20, "mean_CONF"].mean()), 5)
    summary["top20_q_mean_of_means"] = round(float(w.loc[top20, "mean_Q"].mean()), 5)
    summary["top20_sel_mean_of_means"] = round(float(w.loc[top20, "mean_SEL"].mean()), 5)
    d = dedup
    summary["sel_t_vs_conf_mean_spearman"] = round(float(d["t_SEL"].rank().corr(d["mean_CONF"].rank())), 4)
    summary["sel_t_vs_q_mean_spearman"] = round(float(d["t_SEL"].rank().corr(d["mean_Q"].rank())), 4)
    summary["distinct_configs_conf_positive_share"] = round(float((d["mean_CONF"] > 0).mean()), 4)
    summary["distinct_configs_sel_positive_share"] = round(float((d["mean_SEL"] > 0).mean()), 4)
    # ── 사용자 규칙: 모든 종목군 ──
    summary["user_rule"] = {u: {c.cid: pick(W[u], c.cid, KEYW) for c in USER} for u in G.UNIS}
    # ── cond 가족 비교(U_T, 중복 제거 없이 같은 나머지 조건끼리 짝) ──
    fams = {}
    for x in ("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB"):
        row = {}
        for c in G.CONDS:
            s = w[w.cond == c]
            if c == "N":
                s = s[s.L == 60]
            pooled_n = s[f"n_{x}"].sum()
            row[c] = {"configs": int(len(s)), "median_cfg_mean": round(float(s[f"mean_{x}"].median()), 5),
                      "share_cfg_positive": round(float((s[f"mean_{x}"] > 0).mean()), 4),
                      "trade_weighted_mean": round(float((s[f"mean_{x}"] * s[f"n_{x}"]).sum() / pooled_n), 5)}
        keyc = ["sess", "F", "S", "d", "stop", "maxhold", "exe"]
        base = w[(w.cond == "N") & (w.L == 60)].set_index(keyc)[f"mean_{x}"]
        for c in ("B", "BB", "A"):
            s = w[w.cond == c].set_index(keyc)[f"mean_{x}"]
            diff = s - base.reindex(s.index).to_numpy()
            row[f"{c}_minus_N"] = {"pairs": int(diff.notna().sum()), "mean_diff": round(float(diff.mean()), 5),
                                   "share_better": round(float((diff > 0).mean()), 4)}
        fams[x] = row
    summary["cond_family_U_T"] = fams
    # ── reg vs ext, X0 vs X1 짝 비교(U_T) ──
    pairs = {}
    for x in ("SEL", "CONF", "Q", "Y26"):
        k1 = ["L", "F", "S", "cond", "d", "stop", "maxhold", "exe"]
        a = w[w.sess == "reg"].set_index(k1)[f"mean_{x}"]
        b = w[w.sess == "ext"].set_index(k1)[f"mean_{x}"].reindex(a.index)
        k2 = ["sess", "L", "F", "S", "cond", "d", "stop", "maxhold"]
        c0 = w[w.exe == "X0"].set_index(k2)[f"mean_{x}"]
        c1 = w[w.exe == "X1"].set_index(k2)[f"mean_{x}"].reindex(c0.index)
        pairs[x] = {"reg_minus_ext": round(float((a - b.to_numpy()).mean()), 5),
                    "reg_better_share": round(float((a > b.to_numpy()).mean()), 4),
                    "reg_median_cfg_mean": round(float(a.median()), 5), "ext_median_cfg_mean": round(float(b.median()), 5),
                    "X0_minus_X1": round(float((c0 - c1.to_numpy()).mean()), 5),
                    "X0_better_share": round(float((c0 > c1.to_numpy()).mean()), 4)}
    summary["pairs_U_T"] = pairs
    # ── 다른 종목군에서 SEL 1위(U_T 규칙과 같은 방식) ──
    other = {}
    for u in ("U_B", "U_AI", "U_R12"):
        wu = W[u].copy()
        wu["fp"] = fingerprint(wu)
        wu["_ord"] = wu["cond"].map(COND_ORDER)
        e = wu[wu["n_SEL"] >= 60].sort_values(["t_SEL", "_ord"], ascending=[False, True]).drop_duplicates("fp")
        t20 = list(e.index[:20])
        other[u] = {"eligible_distinct": int(len(e)), "top3": [pick(wu, c) for c in t20[:3]],
                    "top20_conf_positive": int(sum(wu.at[c, "mean_CONF"] > 0 for c in t20)),
                    "top20_q_positive": int(sum(wu.at[c, "mean_Q"] > 0 for c in t20)),
                    "top20_conf_mean_of_means": round(float(wu.loc[t20, "mean_CONF"].mean()), 5),
                    "distinct_conf_positive_share": round(float((e["mean_CONF"] > 0).mean()), 4)}
    summary["other_universes"] = other
    # ── 비용 민감도(shortlist, 모든 체결 같은 편도 비용) ──
    sens = {}
    for cid in [top20[0]] + user:
        s = tr[tr.config_id == cid]
        sens[cid] = {}
        for c in (0.0, 0.0005, 0.0010, 0.0020, 0.0030):
            net = (1 + s["gross"]) * (1 - c) / (1 + c) - 1
            row = {}
            for x in ("SEL", "CONF", "Q"):
                m = window_masks(s, x)
                row[x] = round(float(net[m].mean()), 5) if m.any() else None
            sens[cid][f"{c * 100:.2f}%"] = row
    summary["cost_sensitivity"] = sens
    # ── 무작위 진입 대조 ──
    rc = {}
    for cid in [user[0], user[2], top20[0]]:
        s = tr[tr.config_id == cid].reset_index(drop=True)
        rc[cid] = random_control(s, cfg_of(cid, w), uni["U_T"])
    summary["random_entry_control"] = rc
    # ── 이동 전방 검증(U_T) ──
    rf = rolling_forward("U_T", memT, syms, w)
    with open(os.path.join(OUT, "rolling_forward.json"), "w", encoding="utf-8") as f:
        json.dump(rf, f, ensure_ascii=False, indent=1)
    summary["rolling_forward_U_T"] = {k: v["oos_by_window"] for k, v in rf.items()}
    summary["reasons_user_reg_X0"] = tr[tr.config_id == user[0]]["reason"].value_counts().to_dict()
    # 사용자 규칙 거래가 얼마나 몇 거래에 기대는지(상위 5거래 빼면)
    s = tr[tr.config_id == user[0]]
    for x in ("SEL", "Y26"):
        v = np.sort(s.loc[window_masks(s, x), "net"].to_numpy())
        summary.setdefault("user_reg_X0_without_top5", {})[x] = round(float(v[:-5].mean()), 5)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("api_matches_grid", "top20_conf_positive", "top20_q_positive",
                                               "top20_sel_mean_of_means", "top20_conf_mean_of_means",
                                               "top20_q_mean_of_means", "sel_t_vs_conf_mean_spearman")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
