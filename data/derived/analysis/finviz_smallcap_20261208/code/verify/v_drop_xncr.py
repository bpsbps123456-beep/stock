"""Stream V: S1 / S3o H2 margin vs S0L when only XNCR (top contributor not held by S0L) becomes a cash slot."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v_sim as S
import v_critique as C

d, signals, to, lists, M, gate = S.setup()
desk = S.desk_plan(M)
out = {}
p0, h0 = S.basket_plan(M, lists["S0L"], to)
r0 = C.window_ret(M.days, S.simulate(M, gate, desk, p0, 0.001)["close"], *S.WIN["H2"])
out["S0L_holds_XNCR_any_month"] = any("XNCR" in h0[s] for s in signals)
for v in ("S1", "S3o"):
    for drop in (("XNCR",), ("XNCR", "QRVO")):
        pv, _ = S.basket_plan(M, lists[v], to, drop=set(drop))
        rv = C.window_ret(M.days, S.simulate(M, gate, desk, pv, 0.001)["close"], *S.WIN["H2"])
        out[f"{v}_drop_{'+'.join(drop)}_margin_pp"] = 100 * (rv - r0)
out["S0L_holds_QRVO_any_month"] = any("QRVO" in h0[s] for s in signals)
p = S.STUDY / "results/verify/drop_xncr.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(out)
