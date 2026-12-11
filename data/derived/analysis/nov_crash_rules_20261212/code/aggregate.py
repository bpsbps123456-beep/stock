"""11월 폭락장·최근 구간 규칙 점검 — 조정자 집계(PROTOCOL.md §4·§9).

입력: results/<id>.json(작업자 w1~w4), results/ledgers/<id>.csv
출력: results/all_rules.csv, results/aggregate.json
검증:
  1) 원장 CSV로 C·R·C+R 거래 수·누적을 다시 계산해 JSON과 대조한다.
  2) 원장 CSV의 11월 진입 거래를 재시험(raw_rescan) result.json 'monthly'의 2026-11과 대조한다(서로 다른 코드 경로).
  3) 같은 원장(중복 규칙)을 묶어 순위에는 하나만 남긴다.
사용: py -B code/aggregate.py (저장소 어디서 돌려도 된다)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
RESCAN = HERE.parent / "raw_rescan_20261211" / "cands"
C_START = pd.Timestamp("2026-10-29 16:00", tz="America/New_York")
R_START = pd.Timestamp("2026-11-20 16:00", tz="America/New_York")
NOV = (pd.Timestamp("2026-11-01", tz="America/New_York"), pd.Timestamp("2026-12-01", tz="America/New_York"))
MIN_TRADES = 3
INDICATORS = {
    "soxs-prev-sma5-open": "SOXS 오늘도 간다",
    "soxl-pre-gap3-soxs-0945": "프리장에 속지마 SOXS 가자",
    "soxs-minute-pullback-b50": "SOXS 쉬었다 간다",
    "soxs-r1-red-run": "R1 SOXS(40분봉)",
    "soxs-low-rebound-default": "SOXS 안죽었다",
}


def cum(r):
    return float(np.prod(1.0 + np.asarray(r, float)) - 1.0) if len(r) else 0.0


def load():
    rows = {}
    for path in sorted(RES.glob("*.json")):
        if path.stem.endswith("_summary") or path.stem == "aggregate":
            continue
        rows[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def ledger(rule_id):
    path = RES / "ledgers" / f"{rule_id}.csv"
    t = pd.read_csv(path)
    if len(t):
        t["entry"] = pd.to_datetime(t.entry_et, utc=True).dt.tz_convert("America/New_York")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return t, digest


def check_windows(rule_id, d, t):
    """원장 CSV로 다시 잰 구간 숫자와 JSON 숫자의 차이."""
    out = {}
    if not len(t):
        for w in ("crash", "recent", "crash_recent"):
            out[w] = d["windows"][w]["n"] == 0
        return out
    parts = {"crash": t[(t.entry >= C_START) & (t.entry < R_START)],
             "recent": t[t.entry >= R_START], "crash_recent": t[t.entry >= C_START]}
    for w, p in parts.items():
        j = d["windows"][w]
        out[w] = len(p) == j["n"] and abs(cum(p.ret) - j["cum"]) < 1e-9
    return out


def check_november(rule_id, t):
    """재시험 result.json 'monthly' 2026-11(거래 수·누적)과 이번 원장의 11월 진입 거래 비교."""
    src = RESCAN / rule_id / "results" / "result.json"
    if not src.exists():
        return {"status": "원 결과 없음"}
    monthly = json.loads(src.read_text(encoding="utf-8")).get("monthly") or {}
    m = monthly.get("2026-11")
    if not isinstance(m, dict):
        return {"status": "11월 칸 없음"}
    n_key = "n" if "n" in m else "trades" if "trades" in m else None
    if n_key is None or "cum" not in m:
        return {"status": "11월 칸 형식 다름"}
    p = t[(t.entry >= NOV[0]) & (t.entry < NOV[1])] if len(t) else t
    got_n, got_cum = len(p), cum(p.ret) if len(p) else 0.0
    ok = got_n == m[n_key] and abs(got_cum - m["cum"]) < 1e-6
    return {"status": "일치" if ok else "다름", "expected_n": m[n_key], "expected_cum": m["cum"],
            "got_n": got_n, "got_cum": got_cum}


def main():
    rules = load()
    table, checks, digests = [], {}, {}
    for rule_id, d in rules.items():
        t, digest = ledger(rule_id)
        digests.setdefault(digest, []).append(rule_id)
        w = d["windows"]
        ref = d.get("reference") or {}
        h1 = (ref.get("h1") or {}).get("cum") if isinstance(ref.get("h1"), dict) else None
        if h1 is None and isinstance(ref.get("main"), dict):
            h1 = (ref["main"].get("h1") or {}).get("cum")
        q4 = ref.get("q4", {}).get("cum") if isinstance(ref.get("q4"), dict) else None
        if q4 is None and isinstance(ref.get("main"), dict):
            q4 = (ref["main"].get("q4") or {}).get("cum")
        main_cum = ref["main"].get("cum") if isinstance(ref.get("main"), dict) else None
        cr = w["crash_recent"]
        qualified = (d["baseline_check"].get("match") is True and w["crash"]["n"] >= MIN_TRADES
                     and w["recent"]["n"] >= MIN_TRADES and w["crash"]["cum"] > 0 and w["recent"]["cum"] > 0)
        table.append({
            "id": rule_id, "name_kr": d.get("name_kr"), "indicator": INDICATORS.get(rule_id, ""),
            "family": d.get("family"), "worker": d.get("worker"), "data_end": d.get("data_end"),
            "baseline_match": d["baseline_check"].get("match"),
            "c_n": w["crash"]["n"], "c_cum": w["crash"]["cum"],
            "r_n": w["recent"]["n"], "r_cum": w["recent"]["cum"], "r_cum_ex_best": w["recent"].get("cum_ex_best"),
            "cr_n": cr["n"], "cr_cum": cr["cum"], "cr_cum_ex_best": cr.get("cum_ex_best"),
            "cr_win": cr.get("win"), "cr_worst": cr.get("worst"), "cr_mdd": cr.get("mdd"),
            "cr_kst_entries": cr.get("kst_entries"), "cr_cost_0025": (cr.get("costs") or {}).get("0.0025"),
            "open_at_end": len(d.get("open_at_end") or []),
            "main_cum": main_cum, "q4_cum": q4, "h1_cum": h1, "qualified": qualified,
            "ledger_sha12": digest[:12],
        })
        checks[rule_id] = {"windows_from_ledger": check_windows(rule_id, d, t), "november_vs_rescan": check_november(rule_id, t)}

    df = pd.DataFrame(table)
    # 중복 원장: 같은 CSV 해시 → 순위에는 id 순 첫 번째만.
    dup_groups = [sorted(v) for v in digests.values() if len(v) > 1 and any(len(ledger(i)[0]) for i in v)]
    duplicate_of = {i: g[0] for g in dup_groups for i in g[1:]}
    df["duplicate_of"] = df.id.map(duplicate_of).fillna("")
    uniq = df[df.duplicate_of == ""].copy()

    ranked = uniq[uniq.qualified].sort_values("cr_cum", ascending=False).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    df = df.merge(ranked[["id", "rank"]], on="id", how="left")

    # 앞→뒤: C 누적 1~5위(C 거래 3번 이상)의 R 성적, 순위 상관(두 구간 모두 3번 이상).
    c_top = uniq[uniq.c_n >= MIN_TRADES].sort_values("c_cum", ascending=False).head(5)
    both = uniq[(uniq.c_n >= MIN_TRADES) & (uniq.r_n >= MIN_TRADES)]
    rc, rr = both.c_cum.rank(), both.r_cum.rank()
    spearman = float(np.corrcoef(rc, rr)[0, 1]) if len(both) >= 3 else None

    df.sort_values(["qualified", "cr_cum"], ascending=[False, False]).to_csv(RES / "all_rules.csv", index=False, encoding="utf-8-sig")
    out = {
        "protocol": "PROTOCOL.md (커밋 3fe088bf)",
        "windows_et": {"crash": [str(C_START), str(R_START)], "recent": [str(R_START), "자료 끝"]},
        "rules": len(df), "unique_rules": len(uniq), "duplicate_groups": dup_groups,
        "baseline_all_match": bool(df.baseline_match.all()),
        "qualified_ranked": ranked[["rank", "id", "indicator", "c_n", "c_cum", "r_n", "r_cum", "cr_n", "cr_cum",
                                    "cr_cum_ex_best", "cr_cost_0025", "cr_kst_entries", "h1_cum", "data_end"]].to_dict("records"),
        "forward_c_top5": c_top[["id", "c_n", "c_cum", "r_n", "r_cum", "qualified"]].to_dict("records"),
        "spearman_c_vs_r": spearman, "spearman_n": int(len(both)),
        "indicators": df[df.indicator != ""][["indicator", "id", "c_n", "c_cum", "r_n", "r_cum", "cr_cum", "cr_cum_ex_best",
                                              "qualified", "rank", "cr_kst_entries", "cr_n", "h1_cum"]].to_dict("records"),
        "checks": checks,
        "checks_all_windows_ok": all(all(v["windows_from_ledger"].values()) for v in checks.values()),
        "november_mismatch": {k: v["november_vs_rescan"] for k, v in checks.items()
                              if v["november_vs_rescan"].get("status") not in ("일치",)},
    }
    (RES / "aggregate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("rules", "unique_rules", "duplicate_groups", "baseline_all_match",
                                          "checks_all_windows_ok", "spearman_c_vs_r", "spearman_n")}, ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(ranked[["rank", "id", "indicator", "c_n", "c_cum", "r_n", "r_cum", "cr_cum", "cr_cum_ex_best", "cr_cost_0025",
                  "cr_kst_entries", "cr_n", "h1_cum"]].round(4).to_string(index=False))
    print("\nC 1~5위 → R:")
    print(c_top[["id", "c_n", "c_cum", "r_n", "r_cum", "qualified"]].round(4).to_string(index=False))
    print("\n11월 대조(재시험 monthly와 다르거나 없는 것):")
    for k, v in out["november_mismatch"].items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
