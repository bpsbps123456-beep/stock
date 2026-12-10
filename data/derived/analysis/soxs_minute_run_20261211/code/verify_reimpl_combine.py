"""Merge variant runs of verify_reimpl.py into verify/reimpl_summary.json (main run = --clean-skip-next)."""
import json, os
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verify")
p = os.path.join(V, "reimpl_summary.json")
s = json.load(open(p, encoding="utf-8"))
s["main_run"] = "verify_reimpl.py --clean-skip-next (all other switches default)"
s["result"] = "all 9 targets reproduced trade by trade: same count, same entry/exit minutes, same kind, max |ret diff| <= 1.3e-8 (float32 TP price in reference)"
var = {}
for f in sorted(os.listdir(V)):
    if f.startswith("reimpl_variant_") and f.endswith(".json"):
        t = json.load(open(os.path.join(V, f), encoding="utf-8"))
        var[f[15:-5]] = {k: {"n_mine": x["n_mine"], "n_ref": x["n_ref"], "entry_matched": x["entry_minutes_matched"],
                             "exit_matched": x["exit_minutes_matched"], "cum_mine": x["cum_mine"], "cum_ref": x["cum_ref"],
                             "first_diff": x["first_diff"]} for k, x in t["targets"].items()}
s["variants"] = var
s["diagnosis"] = {
    "cleaned_0400_entry": ("With the stricter reading (first bar after t is the cleaned 04:00 ET bar -> no trade) POSTHOC1 differs in 1 trade "
        "(2026-02-10 09:01 UTC; cum 22.361 vs ref 22.230) and U2 loses 3 trades (first 2026-11-04 09:01 UTC, a same-bar +3% TP; cum -0.536 vs ref -0.493). "
        "BRIEF 1: '시가 = 직전 야간 봉 종가, 고저 = 시가·종가 범위로 고치고, 그 봉 시가에 진입하지 않는다' only forbids that bar's open; "
        "BRIEF 4: '방아쇠 봉 마감 시각 t 이후 첫 1분봉 시가. 5분 안에 체결 봉이 없으면 미체결'. The reference skips to the next bar (04:01) inside the 5-minute window. "
        "Both readings are consistent with BRIEF; the reference's is the more literal one for '그 봉 시가에 진입하지 않는다'. Impact is small."),
    "regime_timing": ("Reference (and my default) uses the latest XNYS session whose close time <= trigger time. Using instead the last session with ET date < trigger ET date "
        "changes B1 (2 trades swapped, cum 0.982 vs 0.749) and B2 (64 vs 62 trades, 5/3 unmatched, cum 4.851 vs 2.579). "
        "BRIEF 3: 'SOXX 전일 정규장 종가 < EMA20 ... 전일 종가로 알 수 있는 값'. For KST 08:00-24:00 entries the reference choice = the US session that closed before the user's KST day, "
        "no look-ahead; not a bug, but B1/B2 results are fragile to a one-session shift of the regime filter."),
    "no_effect": "30-min gap measured start-start vs end-start, CNT before N bars, 5-min window < vs <=, stale state < vs <= 30 min: zero trade differences on all 9 targets.",
    "not_checked": "bar-boundary offsets (G9), delay/cost sensitivities, random-entry nulls, gates.csv values other than n/cum; 2025 data.",
}
json.dump(s, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("ok")
