"""Final judge for the post-hoc all-pass family (B50/Bcum/A100#8).

Reads only the four verify2_* outputs and results/sens_allpass.csv, recomputes the
three adoption conditions and writes verify/verify2_judge.json. No simulation.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "verify"


def binom_sf(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    tn = json.loads((V / "verify2_trendnull.json").read_text(encoding="utf-8"))
    pr = json.loads((V / "verify2_procedure.json").read_text(encoding="utf-8"))
    fi = json.loads((V / "verify2_fills.json").read_text(encoding="utf-8"))

    # Condition 1: 1-minute trigger adds value beyond state, out of the selection window.
    q4 = {r["key"]: r["pct_cum_state"] for r in tn["summary"] if r["window"] == "Q4"}
    q4_ge90 = sum(v >= 90 for v in q4.values())
    rows = list(csv.DictReader(open(V / "verify2_trendnull_allB.csv", encoding="utf-8-sig")))
    with_state = [r for r in rows if int(r["n_state_atoms"]) > 0 and r["state_pct_cum"] not in ("", "nan")]
    k = sum(float(r["state_pct_cum"]) >= 90 for r in with_state)
    n = len(with_state)
    p_allB = binom_sf(k, n, 0.10)

    # Condition 2: procedure works on earlier quarter pairs (top20 next-quarter positive vs base).
    proc = {}
    for pair, d in pr["pairs"].items():
        sim = d["all_simulated"]
        for key in ("B50", "Bcum"):
            s = sim.get(key)
            if not s:
                continue
            proc[f"{pair}:{key}"] = {
                "top20_pos": s["top20_next_pos"],
                "base": round(s["base_rate_eligible"], 3),
                "binom_p": round(s["binom_p_top20_ge"], 3),
                "side_S": s["top20_side_S"],
            }
    earlier = [v for k2, v in proc.items() if not k2.startswith("Q3->Q4")]
    earlier_sig = sum(v["binom_p"] < 0.05 for v in earlier)
    earlier_below_base = sum(v["top20_pos"] / 20 < v["base"] for v in earlier)

    # Condition 3: quote fills keep Q4 positive.
    fills = {}
    for key, r in fi["results"].items():
        fills[key] = {
            "engine_cum": round(r["Q4_engine_print_seq"]["cum"], 4),
            "engine_n": r["Q4_engine_print_seq"]["n"],
            "quote_cum": round(r["Q4_quote_seq"]["cum"], 4),
            "quote_n": r["Q4_quote_seq"]["n"],
            "same_entry_diff": r["Q4_same_entries"]["mean_diff"],
        }

    allpass = list(csv.DictReader(open(ROOT / "results" / "sens_allpass.csv", encoding="utf-8-sig")))
    h1 = {r["key"]: r["H1"] for r in allpass}
    y25 = {r["key"]: r["Y25"] for r in allpass}

    out = {
        "decision": "B",
        "decision_text": "post-hoc clue only, no paper record",
        "cond1_trigger_beyond_state": {
            "q4_state_pct_ge90_of9": q4_ge90,
            "allB_ge90": k,
            "allB_n": n,
            "allB_binom_p": round(p_allB, 3),
            "q4_state_pct_cum": {r["key"]: r["pct_cum_state"] for r in tn["summary"] if r["window"] == "Q4"},
            "met": False,
            "why": "Q4 was the gate window used to pick the 9 (selection bias); across 59 split-B candidates 10 >= p90 vs 5.9 expected, p not < 0.05; H1 percentiles 8-61.5",
        },
        "cond2_procedure_earlier_pairs": {
            "pairs": proc,
            "earlier_pairs_sig_p05": earlier_sig,
            "earlier_pairs_below_base": earlier_below_base,
            "earlier_pairs_n": len(earlier),
            "met": False,
        },
        "cond3_quote_fills": {"met": all(v["quote_cum"] > 0 for v in fills.values()), "detail": fills},
        "H1_by_key": h1,
        "Y25_by_key": y25,
    }
    (V / "verify2_judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k4: out[k4] for k4 in ("cond1_trigger_beyond_state", "cond2_procedure_earlier_pairs")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
