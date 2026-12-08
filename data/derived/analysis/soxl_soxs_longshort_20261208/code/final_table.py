"""SOXL·SOXS 롱숏 — 최종 표(검증 C: 완결성·일관성 비평).

입력(읽기만): results/cost0_check.json(cost0_check.py, 비용 0% 재판정), results/candidates.json(G1·G2·G3·G5·G8, 창 성과), verify_null.json(G4, 탐색 폭),
verify_robust.json(G6·G7·G8), baselines.json, rolling.json, grid_summary.parquet, trades_K*.csv,
short_events_main.parquet, red_run_short_20261207/cache 의 5분봉 parquet(보유 기준선 재계산).

재계산(이 파일 자체 코드, longshort/engine 을 import 하지 않음):
  1) 거래 CSV 로 y2026·aux2025 복리·건수·최대낙폭·월별(진입 월 자르기)
  2) 거래 CSV 를 진입 세션으로 자른 확인 창·최근 분기 값(창 경계를 걸친 포지션이 있으면 표시)
  3) short_events_main 으로 R1 단독 창 안 순차(빈손 시작) 재현
  4) 캐시 5분봉으로 SOXL·SOXS 보유 수익
  5) XNYS 달력으로 최근 분기 세션 수
출력: results/final_table.json
"""
import json
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RES = STUDY / "results"
RRC = STUDY.parent / "red_run_short_20261207" / "cache"
ET = "America/New_York"

WIN = {"y2026": ("2026-01-02", "2026-12-07"), "A_sel": ("2026-01-02", "2026-06-30"),
       "A_conf": ("2026-07-01", "2026-12-07"), "B_sel": ("2026-07-01", "2026-09-30"),
       "B_conf": ("2026-10-01", "2026-12-07"), "recent_q": ("2026-09-08", "2026-12-07"),
       "aux2025": ("2025-01-02", "2025-12-31")}
SPLITS = {"A": ("A_sel", "A_conf"), "B": ("B_sel", "B_conf")}
GATES = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]


def jl(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def r6(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 6)


# ------------------------------------------------------------------ 재계산 도구
def seq_stats(r):
    r = np.asarray(r, float)
    if not len(r):
        return {"n": 0, "ret": 0.0, "mdd": 0.0}
    eq = np.cumprod(1 + r)
    e1 = np.r_[1.0, eq]
    return {"n": int(len(r)), "ret": float(eq[-1] - 1), "mdd": float(np.min(e1 / np.maximum.accumulate(e1) - 1))}


def trades(cid):
    t = pd.read_csv(RES / f"trades_{cid}.csv")
    t["session_date"] = pd.to_datetime(t["session_date"])
    return t


def cut(t, w):
    a, b = WIN[w]
    src = "aux2025" if w == "aux2025" else "y2026"
    s = t[(t.window == src) & (t.session_date >= a) & (t.session_date <= b)]
    return s


def carry_over(t, w):
    """y2026 순차에서 창 시작 전에 진입해 창 첫 세션 이후까지 열린 포지션(있으면 창 안 재순차와 다를 수 있다)."""
    a, _ = WIN[w]
    y = t[t.window == "y2026"]
    before = y[y.session_date < a]
    if not len(before):
        return None
    last = before.iloc[-1]
    start_ns = pd.Timestamp(a).tz_localize(ET).value - 4 * 3600 * 10**9   # 세션 a 시작 = 전날 20:00 ET
    return bool(last.t_exit > start_ns)


def r1_alone_seq(ev, w):
    a, b = WIN[w]
    e = ev[(ev.rule == "R1") & ev.ret.notna()].copy()
    e["sdate"] = pd.to_datetime(e.session_date)
    e = e[(e.sdate >= a) & (e.sdate <= b)].sort_values(["t_entry", "t_sig"], kind="stable")
    free, out = -1, []
    for te, tx, r in zip(e.t_entry.to_numpy(), e.t_exit.to_numpy(), e.ret.to_numpy()):
        if te < free:
            continue
        out.append(r)
        free = tx
    return seq_stats(out)


def raw5(sym):
    names = ["sip_5Min", "boats_5Min", "sip_5Min_live", "boats_5Min_live"]
    d = pd.concat([pd.read_parquet(RRC / f"{n}.parquet") for n in names], ignore_index=True)
    d = d[d.symbol == sym].drop_duplicates(["symbol", "start"], keep="last").sort_values("start")
    d["start"] = pd.to_datetime(d["start"], utc=True)
    return d


def hold(d, sessions, a, b, cutoff):
    """세션 a 첫 봉 시가(전날 20:00 ET 이후 첫 봉) → 세션 b 끝(20:00 ET, 자료 끝 이내) 직전 마지막 봉 종가."""
    sa = sessions[sessions >= pd.Timestamp(a)][0]
    sb = sessions[sessions <= pd.Timestamp(b)][-1]
    prev = sessions[sessions < sa][-1]
    t0 = pd.Timestamp(f"{prev.date()} 20:00", tz=ET)
    t1 = min(pd.Timestamp(f"{sb.date()} 20:00", tz=ET), cutoff)
    s = d[(d.start >= t0) & (d.start < t1)]
    first = s.iloc[0]
    o = first.open
    note = None
    if first.start.tz_convert(ET).strftime("%H:%M") == "04:00":
        # 엔진은 04:00 ET 첫 봉 시가를 직전 봉 종가로 바꾼다(늦은 보고). 같은 처리.
        p = d[d.start < first.start]
        o = float(p.iloc[-1].close)
        note = "첫 봉이 04:00 ET → 시가 = 직전 봉 종가(엔진 base5 처리)"
    return {"ret": float(s.iloc[-1].close / o - 1), "from_et": str(first.start.tz_convert(ET)),
            "to_bar_et": str(s.iloc[-1].start.tz_convert(ET)), "note": note}


# ------------------------------------------------------------------ 본문
def main():
    cand = jl("candidates.json")
    vnull = jl("verify_null.json")
    vrob = jl("verify_robust.json")
    vind = jl("verify_indep.json")
    base = jl("baselines.json")
    roll = jl("rolling.json")
    G = pd.read_parquet(RES / "grid_summary.parquet")
    Gi = G.set_index("id")
    C = {c["id"]: c for c in cand["candidates"]}
    g4 = {r["id"]: r for r in vnull["G4"]["results"]}
    rob = {r["id"]: r for r in vrob["candidates"]}
    sw = vnull["search_width"]
    fixed_fw = sw.get("fixed_combos_in_fake_worlds", {}).get("fixed", {})
    fixed_by_id = {v["id"]: (k, v) for k, v in fixed_fw.items()}
    issues, checks = [], {}

    # ---------------- 1. 일관성: 파일 사이 숫자
    cons = {"G8_candidates_vs_verify_robust": [], "base_y2026_candidates_vs_robust": [],
            "G4csv_prior_gates_vs_candidates": [], "grid_vs_candidates_windows": []}
    g4csv = pd.read_csv(RES / "verify_null_g4.csv").set_index("id")
    for cid, c in C.items():
        a = c["gates"]["A"]["G8_aux2025_ge_-30%"]
        b = rob[cid]["gates"]["G8_aux2025_ge_-30pct"]
        if a != b:
            cons["G8_candidates_vs_verify_robust"].append(cid)
        if abs(rob[cid]["y2026_by_scenario"]["base"] - c["windows"]["y2026"]["ret"]) > 1e-5:
            cons["base_y2026_candidates_vs_robust"].append(cid)
        for s in "AB":
            if bool(g4csv.loc[cid, f"{s}_gates_E1_passed"]) != c["gates"][s]["passed_so_far"]:
                cons["G4csv_prior_gates_vs_candidates"].append(f"{cid}|{s}")
            if abs(g4[cid]["splits"][s]["actual"] - c["windows"][SPLITS[s][1]]["ret"]) > 1e-5:
                cons["grid_vs_candidates_windows"].append(f"{cid}|{s}|G4_actual")
        row = Gi.loc[cid]
        for w in ("y2026", "A_sel", "A_conf", "B_sel", "B_conf", "recent_q"):
            if int(row[f"n_{w}"]) != c["windows"][w]["n"] or abs(float(row[f"ret_{w}"]) - c["windows"][w]["ret"]) > 1e-6:
                cons["grid_vs_candidates_windows"].append(f"{cid}|{w}")
    cons["all_ok"] = not any(v for k, v in cons.items() if isinstance(v, list))
    checks["cross_file_consistency"] = cons

    # ---------------- 2. 재계산: 거래 CSV
    recompute = {}
    for cid in ("K03865", "K28939", "K25760", "K15504", "K16513", "K29393"):
        t = trades(cid)
        c = C[cid]
        rec = {}
        y = seq_stats(cut(t, "y2026").ret)
        rec["y2026"] = {"mine": [y["n"], r6(y["ret"])], "file": [c["windows"]["y2026"]["n"], r6(c["windows"]["y2026"]["ret"])],
                        "match": y["n"] == c["windows"]["y2026"]["n"] and abs(y["ret"] - c["windows"]["y2026"]["ret"]) < 1e-4}
        rec["mdd_y2026"] = {"mine": r6(y["mdd"]), "file": r6(c["windows"]["mdd_y2026"]),
                            "match": abs(y["mdd"] - c["windows"]["mdd_y2026"]) < 1e-4}
        ax = seq_stats(cut(t, "aux2025").ret)
        rec["aux2025"] = {"mine": [ax["n"], r6(ax["ret"])], "file": [c["windows"]["aux2025"]["n"], r6(c["windows"]["aux2025"]["ret"])],
                          "match": ax["n"] == c["windows"]["aux2025"]["n"] and abs(ax["ret"] - c["windows"]["aux2025"]["ret"]) < 1e-4}
        for w in ("A_conf", "B_conf", "recent_q"):
            s = seq_stats(cut(t, w).ret)
            co = carry_over(t, w)
            ok = s["n"] == c["windows"][w]["n"] and abs(s["ret"] - c["windows"][w]["ret"]) < 1e-4
            rec[w + "_cut_from_y2026"] = {"mine": [s["n"], r6(s["ret"])], "file_window_local": [c["windows"][w]["n"], r6(c["windows"][w]["ret"])],
                                          "match": ok, "position_open_across_window_start": co}
        yy = cut(t, "y2026")
        mon_bad = []
        for m in range(1, 13):
            s = seq_stats(yy[yy.session_date.dt.month == m].ret)
            f = c["months_cut_from_y2026"][f"{m:02d}"]
            if s["n"] != f["n"] or abs(s["ret"] - f["ret"]) > 1e-4:
                mon_bad.append(m)
        rec["months_cut_mismatch"] = mon_bad
        recompute[cid] = rec
    ev = pd.read_parquet(RES / "short_events_main.parquet")
    r1 = {}
    so = next(x for x in base["short_alone"] if x["short_rule"] == "R1")
    for w in ("y2026", "A_sel", "A_conf", "B_sel", "B_conf", "recent_q"):
        s = r1_alone_seq(ev, w)
        r1[w] = {"mine": [s["n"], r6(s["ret"])], "file": [so[f"n_{w}"], r6(so[f"ret_{w}"])],
                 "match": s["n"] == so[f"n_{w}"] and abs(s["ret"] - so[f"ret_{w}"]) < 1e-4}
    recompute["R1_alone_from_short_events_main"] = r1
    # 보유 기준선
    cal = xcals.get_calendar("XNYS", start="2024-06-01", end="2027-03-31")
    sessions = pd.DatetimeIndex(cal.sessions_in_range("2024-11-01", "2026-12-31")).tz_localize(None)
    cutoff = pd.Timestamp("2026-12-07 20:00", tz=ET)
    bh = {}
    for sym in ("SOXL", "SOXS"):
        d = raw5(sym)
        for w in ("y2026", "A_conf", "B_conf", "recent_q"):
            h = hold(d, sessions, *WIN[w], cutoff)
            f = base["buy_hold_main"][sym][w]["ret"]
            bh[f"{sym}|{w}"] = {"mine": r6(h["ret"]), "file": r6(f), "match": abs(h["ret"] - f) < 1e-9,
                                "from_et": h["from_et"], "note": h["note"]}
    recompute["buy_hold_from_cache"] = bh
    nq = int(((sessions >= "2026-09-08") & (sessions <= "2026-12-07")).sum())
    recompute["recent_q_sessions"] = {"count": nq, "protocol": 63, "match": nq == 63}
    flat, expected_diff = [], []
    for k, rec in recompute.items():
        if not isinstance(rec, dict):
            continue
        for kk, v in rec.items():
            if not (isinstance(v, dict) and "match" in v) or kk == "count":
                continue
            if not v["match"] and v.get("position_open_across_window_start"):
                expected_diff.append(f"{k}|{kk}")      # 창 시작 전 포지션이 창 안까지 열림 → 창 안 재순차(빈손)와 다른 것이 정상
                continue
            flat.append(v["match"])
    checks["recompute_all_match"] = bool(all(flat))
    checks["recompute_n_compared"] = len(flat)
    checks["recompute_expected_diffs_carry_over"] = expected_diff
    checks["recent_q_session_count"] = recompute["recent_q_sessions"]

    # ---------------- 3. 관문 행렬
    split_top1 = {s: cand["selection"][s]["picked"][0] for s in "AB"}
    sw_split = {s: sw["splits"][s] for s in "AB"}
    matrix = {}
    for s in "AB":
        ws, wc = SPLITS[s]
        rows = []
        for cid, c in C.items():
            g = c["gates"][s]
            rg = rob[cid]["gates"]
            p = g4[cid]["splits"][s]["p"]
            gate = {"G1": g["G1_select_pos"], "G2": g["G2_confirm_pos"], "G3": g["G3_beats_legs"],
                    "G4": bool(p <= 0.10), "G5": g["G5_recent_q_pos"], "G6": rg["G6_bar_shift_y2026_pos"],
                    "G7": rg["G7_delay10_hs3x_y2026_pos"], "G8": g["G8_aux2025_ge_-30%"]}
            # 탐색 폭 백분위
            swp, swr = None, None
            if cid == split_top1[s]:
                swp = sw_split[s]["real_conf_percentile_strict"]
                swr = f"분할 {s} 실제 선택 1위: 가짜 세계 200벌 1위의 확인 창 성적 대비 백분위"
            elif cid in fixed_by_id:
                swp = fixed_by_id[cid][1][wc]["real_percentile_strict"]
                swr = f"고정 조합을 가짜 세계 50벌에서 같은 조합으로 잰 {wc} 백분위(선택 절차 보정 아님)"
            else:
                swr = "프로토콜 §6 탐색 폭 보정은 '실제 선택(1위)'만 대상 — 이 조합은 가짜 세계에서 따로 재지 않았다"
            sel_contam = None
            if s == "A" and any(x.startswith("B_top") for x in c["why"]):
                sel_contam = "분할 B 선택 창(7~9월)으로 뽑힌 조합 — 분할 A 확인 창(7/1~12/7)이 그 선택 창을 포함하므로 A 의 G2·G3·G4 는 표본 밖 검증이 아니다"
            rs = rob[cid]
            rows.append({
                "id": cid, "label": c["label"], "why": c["why"],
                "gates": gate, "n_pass": int(sum(gate.values())),
                "all_G1_G8": bool(all(gate.values())),
                "failed": [k for k in GATES if not gate[k]],
                "values": {"select": r6(c["windows"][ws]["ret"]), "confirm": r6(c["windows"][wc]["ret"]),
                           "confirm_n": c["windows"][wc]["n"],
                           "G3_long_only_confirm": r6(c["long_only_windows"][wc]["ret"]) if c["long_only_windows"] else None,
                           "G3_short_only_confirm": r6(c["short_only_windows"][wc]["compound"]) if c["short_only_windows"] else None,
                           "G4_p": r6(p), "G4_random_median": r6(g4[cid]["splits"][s]["random_median"]),
                           "recent_q": r6(c["windows"]["recent_q"]["ret"]),
                           "G6_y2026_off10_20_30": [r6(rs["y2026_by_scenario"][k]) for k in ("G6_off10", "G6_off20", "G6_off30")],
                           "G7_y2026_delay10_hs3x": r6(rs["y2026_by_scenario"]["G7_delay10_hs3x"]),
                           "G8_aux2025": r6(c["windows"]["aux2025"]["ret"]), "aux2025_n": c["windows"]["aux2025"]["n"]},
                "notes": [x for x in (
                    "G3: 한쪽 다리만인 조합이라 결합 값 없음(문자 그대로 false)" if not (c["spec"]["long"] and c["spec"]["short"]) else None,
                    "G6: 숏 다리 없음 → 경계 이동이 바꾸는 것이 없어 base 값으로 판정" if rs["gates"].get("G6_note") else None,
                    "G6: J1 은 30분봉이라 +30분 이동 = 이동 없음 → 실질 +10·+20 두 경우" if c["spec"]["short"] == "J1" else None,
                    "G8: 2025 거래 0건이면 통과 관례" if c["windows"]["aux2025"]["n"] == 0 else None,
                    sel_contam) if x],
                "search_width_percentile": swp, "search_width_note": swr,
            })
        rows.sort(key=lambda r: (-r["n_pass"], -(r["values"]["confirm"] or -9)))
        surv = [r for r in rows if r["all_G1_G8"]]
        fail_counts = {k: int(sum(not r["gates"][k] for r in rows)) for k in GATES}
        # G8 을 빼면? (§0 은 2025 를 '판정에 쓰지 않는다'고 적어 §6 G8 과 부딪힌다)
        surv_wo_g8 = [r["id"] for r in rows if all(r["gates"][k] for k in GATES if k != "G8")]
        clean = [r for r in rows if not any("표본 밖 검증이 아니다" in n for n in r["notes"])]
        # 가장 가까운 탈락: 표본 밖 조합 중 통과 수 최대, 그 안에서 G3(결합이 값을 더함)를 통과한 것 먼저, 다음 확인 창 성적
        clean.sort(key=lambda r: (-r["n_pass"], not r["gates"]["G3"], -(r["values"]["confirm"] or -9)))
        closest = clean[0] if clean else None
        near = [{"id": r["id"], "label": r["label"], "why": r["why"], "failed": r["failed"],
                 "confirm": r["values"]["confirm"], "G3_long_only": r["values"]["G3_long_only_confirm"],
                 "G3_short_only": r["values"]["G3_short_only_confirm"],
                 "G3_margin_vs_short_only": (r6(r["values"]["confirm"] - r["values"]["G3_short_only_confirm"])
                                             if r["values"]["G3_short_only_confirm"] is not None else None),
                 "G4_p": r["values"]["G4_p"], "G8_aux2025": r["values"]["G8_aux2025"]}
                for r in clean if clean and r["n_pass"] == clean[0]["n_pass"]]
        matrix[s] = {
            "select_window": WIN[ws], "confirm_window": WIN[wc],
            "rows": rows, "fail_counts_of_42": fail_counts,
            "survivors_all_G1_G8": [r["id"] for r in surv],
            "survivors_if_G8_dropped": surv_wo_g8,
            "best_surviving_combo": (surv[0]["id"] if surv else None),
            "best_surviving_reason": (None if surv else "G1~G8 를 모두 통과한 조합이 없다"),
            "closest_non_survivor": ({"id": closest["id"], "label": closest["label"], "n_pass": closest["n_pass"],
                                      "failed": closest["failed"]} if closest else None),
            "near_misses_max_pass_out_of_sample": near,
            "search_width": {"real_top1": sw_split[s]["real_winner"],
                             "real_conf_percentile_vs_200_fake_winners": sw_split[s]["real_conf_percentile_strict"],
                             "fake_winner_conf_median": r6(sw_split[s]["fake_winner_conf_ret"]["median"]),
                             "real_sel_percentile_vs_fake_winners": sw_split[s]["fake_winner_sel_ret"]["real_sel_percentile"],
                             "share_fake_winner_passes_G1_G2": sw_split[s]["share_fake_winner_passes_G1_G2"]},
        }

    # ---------------- 4. 대조표
    def g(cid, w):
        r = Gi.loc[cid]
        return {"n": int(r[f"n_{w}"]), "ret": r6(r[f"ret_{w}"])}

    def months(cid):
        r = Gi.loc[cid]
        return {f"2026-{m:02d}": {"cut_n": int(r[f"m{m:02d}_n"]), "cut_ret": r6(r[f"m{m:02d}_ret"]),
                                  "local_n": int(r[f"n_M{m:02d}"]), "local_ret": r6(r[f"ret_M{m:02d}"])} for m in range(1, 13)}

    def profile(cid, label=None):
        r = Gi.loc[cid]
        out = {"id": cid, "label": label or C.get(cid, {}).get("label")}
        for w in ("y2026", "A_sel", "A_conf", "B_sel", "B_conf", "recent_q"):
            out[w] = g(cid, w)
        out["aux2025"] = {"n": int(r.n_aux2025), "ret": r6(r.ret_aux2025)}
        out["mdd_y2026"] = r6(r.mdd_y2026)
        out["months"] = months(cid)
        mr = np.array([float(r[f"ret_M{m:02d}"]) for m in range(1, 13)])
        sl = np.log1p(mr)
        out["best_month_share_of_month_local_sumlog"] = r6(sl.max() / sl.sum()) if sl.sum() > 0 else None
        out["chained_month_local_apr_dec7"] = r6(np.prod(1 + mr[3:]) - 1)
        if cid in rob:
            out["concentration_y2026"] = {k: rob[cid]["concentration"]["y2026"][k] for k in ("compound", "compound_without_top3", "top3_share_of_sumlog")}
        return out

    def bh_profile(sym):
        b = base["buy_hold_main"][sym]
        out = {"id": f"{sym}_hold", "label": f"{sym} 보유(비용 없음)"}
        for w in ("y2026", "A_sel", "A_conf", "B_sel", "B_conf", "recent_q"):
            out[w] = {"n": None, "ret": r6(b[w]["ret"])}
        out["aux2025"] = {"n": None, "ret": r6(base["buy_hold_aux2025"][sym]["ret"])}
        out["months"] = {f"2026-{m:02d}": {"ret": r6(v)} for m, v in ((int(k), v) for k, v in b["months"].items())}
        out["chained_month_local_apr_dec7"] = r6(b["apr_dec7"]["ret"])
        out["mdd_y2026"] = None
        out["mdd_reason"] = "보유 기준선의 최대낙폭은 저장되지 않았다(baselines.json 에 없음)"
        return out

    longs = G[(G.short_rule == "none") & (G.long_kind != "none")]
    best_long = {}
    for s in "AB":
        ws, wc = SPLITS[s]
        L = longs[longs[f"n_{ws}"] >= 10]
        i = L[f"slog_{ws}"].idxmax()
        best_long[s] = G.loc[i, "id"]
    best_long_y = longs.loc[longs.ret_y2026.idxmax(), "id"]
    lab = lambda cid: (lambda r: f"L[{r.long_kind}|{r.rs}|{r.sig_sym}|{r.sig_mode}|{r.long_exit}] S[{r.short_rule}|{r.filt}] P[{r.policy}]")(Gi.loc[cid])

    headline = {}
    for s in "AB":
        ws, wc = SPLITS[s]
        focus = []
        for cid in ([split_top1[s], "K03865", "K03869"] +
                    ([matrix[s]["closest_non_survivor"]["id"]] if matrix[s]["closest_non_survivor"] else [])):
            if cid not in focus:
                focus.append(cid)
        headline[s] = {
            "note": f"분할 {s}: 선택 {WIN[ws]} → 확인 {WIN[wc]}. 'best_long_leg_alone' = 선택 창 로그합 1위 롱만(거래 ≥ 10, 같은 선택 규칙).",
            "combos": {cid: profile(cid) for cid in focus},
            "baselines": {"SOXL_hold": bh_profile("SOXL"), "SOXS_hold": bh_profile("SOXS"),
                          "R1_alone": profile("K00000", "L[none] S[R1|S0] (숏 다리 단독)"),
                          "best_long_leg_alone": profile(best_long[s], lab(best_long[s])),
                          "cash": 0.0},
        }
    headline["hindsight_best_long_alone_y2026"] = profile(best_long_y, lab(best_long_y)) | {
        "warning": "y2026 전체로 고른 사후 1위 — 선택 편향, 판정에 쓰지 않음"}
    headline["short_alone_all"] = {x["short_rule"]: {w: r6(x[f"ret_{w}"]) for w in ("y2026", "A_conf", "B_conf", "recent_q", "aux2025")}
                                   for x in base["short_alone"]}
    headline["long_alone_distribution_y2026"] = base["long_alone_summary"]["y2026_ret_quantiles"] | {
        "share_pos": base["long_alone_summary"]["share_y2026_pos"], "variants": base["long_alone_summary"]["variants"]}

    # ---------------- 5. 이동 전방
    r1m = np.array([float(Gi.loc["K00000", f"ret_M{m:02d}"]) for m in range(4, 13)])
    rolling = {k: {"chained_apr_dec7": r6(v["chained_apr_dec7"]),
                   "picks": [(m["month"], m.get("pick"), r6(m.get("month_ret", m.get("ret")))) for m in v["months"]]}
               for k, v in roll["methods"].items()}
    rolling["R1_alone_chained_month_local_apr_dec7"] = r6(np.prod(1 + r1m) - 1)
    rolling["SOXL_hold_apr_dec7"] = r6(roll["buy_hold_apr_dec7"]["SOXL"]["ret"])
    rolling["SOXS_hold_apr_dec7"] = r6(roll["buy_hold_apr_dec7"]["SOXS"]["ret"])
    rolling["recent_quarter_months_trailing3"] = {m: r for m, _, r in rolling["trailing3"]["picks"] if m >= "2026-10"}
    rolling["recent_quarter_months_R1_alone"] = {f"2026-{m:02d}": r6(Gi.loc["K00000", f"ret_M{m:02d}"]) for m in (10, 11, 12)}
    rolling["note"] = "월 국소 창(그 달 안 순차, 빈손 시작)끼리 복리, 조합 전환 비용 없음. 9월은 9/1 부터라 최근 분기(9/8~)와 정확히 같지 않다."

    # ---------------- 6. 비평 목록
    crit = []
    for s in "AB":
        crit.append(f"분할 {s}: G1~G8 전부 통과 0/42. 실패 수 {matrix[s]['fail_counts_of_42']}.")
    for s in "AB":
        tw = [r for r in matrix[s]["rows"] if r["gates"]["G1"] and r["gates"]["G2"] and not r["gates"]["G3"]
              and r["values"]["G3_short_only_confirm"] is not None and r["values"]["confirm"] is not None
              and r["values"]["confirm"] < r["values"]["G3_short_only_confirm"]]
        crit.append(f"분할 {s}: G1·G2 를 통과했지만 확인 창에서 같은 숏 다리 단독에 진 조합 {len(tw)}개 — 롱 다리가 값을 더하지 못함")
    for s in "AB":
        g3n = [x for x in matrix[s]["near_misses_max_pass_out_of_sample"] if "G3" not in x["failed"]]
        if g3n:
            crit.append("분할 {} 가장 가까운 탈락 중 G3 통과(결합 > 롱만·숏만): ".format(s) + "; ".join(
                "{} 확인 {:+.1%} vs 숏만 {:+.1%}(차 {:+.1f}%p), G4 p={:.3f}, 2025 {:+.1%}, 실패 {}".format(
                    x["id"], x["confirm"], x["G3_short_only"], 100 * x["G3_margin_vs_short_only"], x["G4_p"], x["G8_aux2025"], x["failed"])
                for x in g3n) + " — G3 차이가 거래 한두 건 크기이고 p 가 0.10 문턱 바로 위(500벌 표준오차 ≈ 0.013)라 문턱 선택에 민감하다.")
    c65 = C["K03865"]
    crit.append("사용자 본안 K03865(RS1 롱 + R1 숏, X): 롱 다리 2026 사건 {}건, 분할 B 확인 창 롱 0건 → B_conf 값이 R1 단독과 같다({:.4f} vs {:.4f}).".format(
        c65["long_only_windows"]["y2026"]["n"], c65["windows"]["B_conf"]["ret"], c65["short_only_windows"]["B_conf"]["compound"]))
    g4a = [r for r in matrix["A"]["rows"] if r["gates"]["G4"]]
    g4a_b = [r["id"] for r in g4a if any(x.startswith("B_top") for x in r["why"])]
    g4a_a = [r["id"] for r in g4a if any(x.startswith("A_top") or x.startswith("user") for x in r["why"])]
    crit.append(f"분할 A 에서 G4 를 통과한 {len(g4a)}개 중 {len(g4a_b)}개가 분할 B 로 뽑힌 조합(7~9월 선택)이라 A 확인 창(7~12월)과 겹친다 — 표본 밖 근거가 아니다. "
                f"A 로 뽑힌 조합·사용자 본안의 A 확인 G4 통과: {g4a_a}.")
    crit.append("탐색 폭: 실제 1위의 확인 창 백분위 A {:.2f}·B {:.2f}(가짜 이름표 세계 200벌 1위 대비) — 이름표 정보가 없어도 같은 수준이 나온다. 실제 1위의 선택 창 점수 백분위도 A {:.3f}·B {:.3f}로 가짜 세계 1위보다 낮다.".format(
        sw_split["A"]["real_conf_percentile_strict"], sw_split["B"]["real_conf_percentile_strict"],
        sw_split["A"]["fake_winner_sel_ret"]["real_sel_percentile"], sw_split["B"]["fake_winner_sel_ret"]["real_sel_percentile"]))
    crit.append("프로토콜 §0 은 2025 보조를 '판정에 쓰지 않는다'고 하고 §6 G8 은 관문으로 쓴다(문자 그대로 G8 적용). G8 을 빼도 생존 A {} · B {}.".format(
        matrix["A"]["survivors_if_G8_dropped"], matrix["B"]["survivors_if_G8_dropped"]))
    costs = json.loads((STUDY.parent / "red_run_short_20261207" / "results" / "costs.json").read_text(encoding="utf-8"))
    soxs_m = costs["monthly"]["SOXS"]
    jf = [soxs_m[p][m] for p in soxs_m for m in ("2026-01", "2026-02")]
    rest = [v for p in soxs_m for m, v in soxs_m[p].items() if m >= "2026-03"]
    crit.append("SOXL 반 호가는 SOXS 실측 대리값(costs.json 에 SOXL 없음). SOXS 월 중앙값 1~2월 {:.1f}~{:.1f}bp, 3월 이후 {:.1f}~{:.1f}bp — 1~2월 롱 비용 과대 가능.".format(
        1e4 * min(jf), 1e4 * max(jf), 1e4 * min(rest), 1e4 * max(rest)))
    led = pd.read_parquet(RES / "resilience_days.parquet")
    led["date"] = pd.to_datetime(led["date"])
    last = led[led.date == led.date.max()]
    open_runs = []
    for _, r in last.iterrows():
        if r.rs1 == "strong":
            open_runs.append(f"RS1|{r.symbol}|{r['mode']}")
        if bool(r.rs2):
            open_runs.append(f"RS2|{r.symbol}|{r['mode']}")
    lh_cands = [cid for cid, c in C.items() if c["spec"]["long"] and c["spec"]["long"]["kind"] == "LH"
                and f"{c['spec']['long']['rs']}|{c['spec']['long']['sym']}|{c['spec']['long']['mode']}" in open_runs]
    crit.append(f"LH: {str(led.date.max().date())} 세션에 RS 가 켜진 설정 {open_runs} 은 마지막 보유가 자료 끝까지 이어져 미청산으로 빠진다(엔진 관례). 해당 후보 {lh_cands} — 그 후보의 최근 분기·B 확인 값에 마지막 보유가 없다.")
    sens = vind.get("sensitivity", {})
    try:
        ke, kr = sens["user_long_engine_kend"]["y2026"]["ret"], sens["user_long_research_2355"]["y2026"]["ret"]
        k65 = sens["K03865_kend_variant"]["y2026"]
        crit.append("롱 K_END 는 엔진 한국 24:00 기한(회복 연구 23:55 와 5분 차). 사용자 롱 단독 y2026 {:+.1%}(엔진) vs {:+.1%}(23:55); K03865 y2026 {:+.1%} vs {:+.1%}, R1 단독 {:+.1%} — 어느 쪽이든 G3 결론 같음(verify_indep.sensitivity).".format(
            ke, kr, k65["engine_kend"]["ret"], k65["research_2355"]["ret"], k65["short_only"]["ret"]))
    except KeyError:
        crit.append("K_END 23:55 민감도: verify_indep.sensitivity 없음")
    crit.append("최근 분기 세션 수: protocol.md §0 은 '63세션'이라 적었지만 XNYS 2026-09-08~12-07 은 {}세션이다. 날짜 범위를 문자 그대로 썼다(모든 파일 같음).".format(recompute["recent_q_sessions"]["count"]))
    c0p = RES / "cost0_check.json"
    if c0p.exists():
        c0 = json.loads(c0p.read_text(encoding="utf-8"))
        crit.append("비용 본값: AGENTS.md 연구 보고 규칙·docs/desk_system.md §1 은 본표·판정·후보 선택을 비용 0% 로 쓰라고 한다. protocol §1 은 실측 반 호가를 본값으로 썼다(규칙 충돌). "
                    "비용 0% 재판정(cost0_check.json): 분할 A 생존 {} · B {} (G4·G7·탐색 폭 제외한 알려진 관문 기준), G3 실패 A {}/{} · B {}/{}; R1 단독 y2026 {:+.1%}, B 확인 {:+.1%}.".format(
                        c0["summary"]["A"]["known_gates_pass_all"], c0["summary"]["B"]["known_gates_pass_all"],
                        c0["summary"]["A"]["fail_counts"]["G3"], c0["summary"]["A"]["pool"],
                        c0["summary"]["B"]["fail_counts"]["G3"], c0["summary"]["B"]["pool"],
                        c0["baselines"]["R1_alone"]["y2026"], c0["baselines"]["R1_alone"]["B_conf"]))
    crit.append("2025 보조는 1~5월 야간 봉이 드물어 full 모드 신호·야간 진입이 실제보다 적다(verify_robust.sparse_months). SOXX full 원장 야간 봉 중앙값이 2026-02·03 에도 48 미만.")
    crit.append("창 성과는 진입 세션 기준 — 창 끝에 진입해 창 밖에서 청산되는 거래도 그 창에 넣는다(엔진 관례). 선택 창 마지막 거래가 확인 창 가격을 일부 쓴다.")
    crit.append("SOXL 보유 recent_q 시작 봉이 9/8 04:00 ET(9/7 노동절 밤 야간 봉 없음; 엔진이 04:00 시가를 직전 종가로 바꿈), SOXS 는 9/7 20:00 ET 야간 봉 — 두 보유 기준선 시작 시각이 다르다.")
    crit.append("이동 전방(직전 3개월) 4~12월 +{:.1f}% vs R1 단독 같은 월 국소 복리 {:+.1f}% · 누적 창 {:+.1f}% — 매달 1위 교체가 R1 고정보다 못하다.".format(
        100 * rolling["trailing3"]["chained_apr_dec7"], 100 * rolling["R1_alone_chained_month_local_apr_dec7"],
        100 * rolling["expanding"]["chained_apr_dec7"]))

    cost0 = None
    if c0p.exists():
        c0 = json.loads(c0p.read_text(encoding="utf-8"))
        cost0 = {"summary": c0["summary"], "baselines": c0["baselines"], "not_recomputed": c0["not_recomputed"],
                 "checks": c0["checks"],
                 "rows": [{"id": r["id"], "label": r["label"], "why": r["why"],
                           "windows": {k: r6(r["windows"][k]["ret"]) for k in ("y2026", "A_sel", "A_conf", "B_sel", "B_conf", "recent_q")},
                           "aux2025": r6(r["aux2025"]["ret"]), "gates": r["gates"]} for r in c0["rows"]]}
    out = {
        "protocol": "protocol.md §6·§7 — 검증 C(완결성·일관성 비평) 최종 표",
        "cost_basis": "gate_matrix·headline = protocol §1 비용(실측 반 호가, SOXL 은 SOXS 대리값). AGENTS.md 본값(비용 0%) 재판정은 cost0 블록.",
        "cost0": cost0,
        "world": "main: era live, cutoff 2026-12-07 20:00 ET; aux2025: era 2025a",
        "gate_sources": {"G1,G2,G3,G5": "candidates.json gates[split]", "G4": "verify_null.json G4 (500벌, p ≤ 0.10)",
                         "G6,G7": "verify_robust.json (y2026, 분할 무관)", "G8": "candidates.json = verify_robust.json (교차 확인)",
                         "search_width": "verify_null.json search_width (200벌, 실제 1위만)"},
        "verdict": {s: {"survivors": matrix[s]["survivors_all_G1_G8"], "best_surviving_combo": matrix[s]["best_surviving_combo"],
                        "reason": matrix[s]["best_surviving_reason"], "closest_non_survivor": matrix[s]["closest_non_survivor"]}
                    for s in "AB"},
        "gate_matrix": matrix,
        "headline": headline,
        "rolling_forward": rolling,
        "checks": checks,
        "recompute": recompute,
        "critique": crit,
        "independent_repro_summary": vind.get("summary"),
    }
    (RES / "final_table.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"checks": checks, "verdict": out["verdict"], "critique": crit}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
