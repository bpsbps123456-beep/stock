"""사후 검증 보조: 전 관문 통과 9설정은 Q4 결과로 걸러진 것이라 Q4 백분위가 선택 편향을 안는다.
분모를 보려고 분할 B 민감도 후보 전부(B2·B50·Bcum 상위 20, 중복 id 제거)의 Q4 상태 맞춤 무작위 백분위를 잰다.
출력: ../verify/verify2_trendnull_allB.csv
"""
import numpy as np
import pandas as pd

import engine as E
import finalists as F
import verify2_trendnull as V


def main():
    g = pd.read_csv(E.RESULTS / "gates_sens.csv")
    g = g[g.split == "B"].drop_duplicates("id")
    rows = []
    lo, hi = F.W["Q4"]
    for _, row in g.iterrows():
        sp = F.spec_from_id(int(row["id"]))
        elig, r, x, cell = F.pool(sp["side"], lo, hi)
        m = E.load_1m(E.EXEC[sp["side"]])
        _, j = F.events(sp, (0, 0, 0), lo, hi)
        act = V.st(F.trades_from_entries(sp["side"], sp["x"], j)["ret"].to_numpy())
        rec = dict(score_key=row["score_key"], rank=int(row["rank"]), id=int(row["id"]), spec=F.describe(sp),
                   all_pass=bool(row["all_pass"]), n_state_atoms=int((sp["sb"] >= 0) + (sp["sc"] >= 0)), ctx=int(sp["ctx"]),
                   q4_n=act["n"], q4_mean=act["mean"], q4_cum=act["cum"], raw_events=int(len(j)))
        if len(j):
            smask = V.state_mask(sp, m["ns"][elig])
            for tag, cand in (("loose", np.ones(len(elig), bool)), ("state", smask)):
                nc, nm, dr = V.null_draws(sp, lo, hi, j, cand, tag)
                rec[f"{tag}_pct_cum"], rec[f"{tag}_pct_mean"] = V.pct(nc, act["cum"]), V.pct(nm, act["mean"])
                rec[f"{tag}_med_cum"] = float(np.median(nc))
            rec["state_minutes"] = int(smask.sum())
            rec["state_any_seq_cum"] = V.seq_all(sp, lo, hi, smask)["cum"]
        rows.append(rec)
        print(rec["score_key"], rec["rank"], rec["spec"], rec.get("state_pct_cum"), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(E.ROOT / "verify" / "verify2_trendnull_allB.csv", index=False, encoding="utf-8-sig")
    has = d[d.n_state_atoms + (d.ctx > 0) > 0]
    print("configs", len(d), "with state", len(has), "state_pct_cum>=90", int((has.state_pct_cum >= 90).sum()),
          "loose>=90", int((d.loose_pct_cum >= 90).sum()), "all_pass", int(d.all_pass.sum()))


if __name__ == "__main__":
    main()
