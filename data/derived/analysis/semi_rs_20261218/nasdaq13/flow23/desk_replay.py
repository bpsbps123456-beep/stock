"""표시에 필요한 나머지 SIP 입력까지 데스크와 같은 코드로 다시 받아 검증한다."""
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[5]))
from desk import accel_flow as flow
from gbrc import manifest


def capture(raw, iex):
    """사전 선정된 연구 순위를 그대로 쓴다. 실제 개장 전 잠금이나 첫 수신 기록을 만들지 않는다."""
    folder = D / "feed"
    stamp = folder / "inputs_manifest.json"
    dest = folder / "prepared.csv"
    if not stamp.exists():
        if dest.exists():
            raise RuntimeError("검증 목록 없는 입력이 이미 있습니다")
        pending = []
        sample = raw.loc[raw.e.isin(iex.e)].sort_values(["e", "rank"])
        for day, g in sample.groupby("e"):
            key = dict(e=day, t=g.t.iloc[0], exit=g.exit.iloc[0],
                       names=g.ticker.tolist(), points=g.s2.tolist())
            start = flow.sa._session_open(day)
            for attempt in range(3):
                try:
                    early = flow._inputs(key)
                    late = flow._fetch(key, start + 14*flow.MIN, start + 22*flow.MIN, feed="iex")
                    break
                except flow.sa.SemiAccelError:
                    if attempt == 2:
                        raise
            for r in early:
                minutes = flow._minutes(late.get(r["ticker"], []), start)
                for m in (14, 22):
                    if m in minutes:
                        r.update({f"{k}{m}": minutes[m][k] for k in ("t", "o", "c", "v")})
                pending.append(r)
        assert len(pending) == len(iex)
        folder.mkdir(exist_ok=True)
        pd.DataFrame(pending).to_csv(dest, index=False, lineterminator="\n")
        manifest.write(stamp, [dest, D / "iex.csv", D.parent / "input.csv", D.parent / "model_trades.csv"],
                       provider="Alpaca SIP split, 23 prior daily bars and 04:00-09:34 1m + fixed IEX",
                       fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    print(manifest.sha12(manifest.verify(stamp)))
    stored = pd.read_csv(dest)
    aligned = stored.merge(iex, on=["e", "ticker"], validate="one_to_one")
    assert len(aligned) == len(iex) == len(stored)
    np.testing.assert_allclose(aligned[["c14", "c22"]], aligned[["iex15", "iex23"]], rtol=0, atol=1e-9)
    return stored.replace({np.nan: None})


def main():
    manifest.verify(D / "inputs_manifest.json")
    iex = pd.read_csv(D / "iex.csv")
    raw = flow.history()
    base = capture(raw, iex)
    ref = pd.read_csv(D.parent / "model_trades.csv")
    picks = []
    for day, g in base.groupby("e"):
        model = flow.train(raw, g.t.iloc[0])
        bars = {r["ticker"]: [{k: r[f"{k}{m}"] for k in ("t", "o", "c", "v")}
                              for m in (14, 22) if r[f"t{m}"]]
                for r in g.to_dict("records")}
        for p in flow.evaluate(model, g.to_dict("records"), bars, "iex"):
            picks.append(dict(e=day, ticker=p["ticker"], rank=p["rank"], issue=p.get("issue"),
                              score_pp=p.get("edge_pp")))
    result = ref.merge(pd.DataFrame(picks), on=["e", "ticker", "rank"], validate="one_to_one")
    assert len(result) == len(iex) == len(ref)
    ok = result.score_pp.notna()
    result["match"] = ((result.score_pp > 0) == result.early).where(ok)
    assert result[["sell", "keep"]].notna().all().all()
    result["better"] = ((result.score_pp > 0) == (result.sell > result.keep)).where(ok & (result.sell != result.keep))
    result["chosen_pnl"] = result.sell.where(result.score_pp > 0, result.keep).where(ok)
    result.to_csv(D / "feed/checked.csv", index=False, float_format="%.10f", lineterminator="\n")
    totals = []
    for name, a in (("all", result), ("Q4", result[result.e >= "2026-10"]), ("Nov+", result[result.e >= "2026-11"]),
                    ("Nov", result[result.e.str.startswith("2026-11")]), ("Dec", result[result.e >= "2026-12"]),
                    ("last5", result.tail(15))):
        for mode, group in (("K3", a), ("K1", a[a["rank"] == 1])):
            totals.append(dict(window=name, ranks=mode, days=group.e.nunique(), picks=len(group),
                               available=group.score_pp.count(), missing=group.score_pp.isna().sum(),
                               full_days=group.groupby("e").score_pp.apply(lambda x: x.notna().all()).sum(),
                               agree=group.match.sum(), better=group.better.sum(), ties=(group.score_pp.notna() &
                               (group.sell == group.keep)).sum(), gain=(group.chosen_pnl > 0).sum(),
                               early=(group.score_pp > 0).sum()))
    table = pd.DataFrame(totals)
    print(table.to_string(index=False))
    table.to_csv(D / "feed/coverage.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
