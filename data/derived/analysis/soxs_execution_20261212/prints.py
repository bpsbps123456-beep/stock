"""매도호가 진입 후 목표가 도달로 기록된 1분의 가격과 거래대금 확인."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import pandas as pd
import numpy as np

from sources import MIN, END, WINDOWS, RULES, RESULTS, Tape, inputs, protect, scratch
from replay import thresholds, features, candidates, book
from quotes import History, iso, collect, scale_at
from outputs import write


def minute(api, job):
    t, feed, factor, tp, ref = job
    p = api.folder / f"prints_{t}_{feed}.json"
    if not p.exists():
        token, rows = {}, []
        for _ in range(60):
            page = api.fetch("trades", start=iso(t), end=iso(t + MIN), limit=10000, feed=feed, **token)
            for z in (page.get("trades") or {}).get("SOXS", []):
                if t <= pd.Timestamp(z["t"]).value < t + MIN:
                    rows.append([z["p"], z["s"]])
            if not page.get("next_page_token"):
                break
            token = {"page_token": page["next_page_token"]}
        else:
            raise ValueError("체결 분 페이지 상한 초과")
        p.write_text(json.dumps(rows), encoding="utf-8")
    prints = np.asarray(json.loads(p.read_text(encoding="utf-8")), dtype=float).reshape(-1, 2)
    raw = prints[:, 0]
    assert raw.size and abs(np.median(raw) * factor / ref - 1) < 0.20
    ge, gt = raw * factor >= tp - 1e-7, raw * factor > tp + 1e-7
    amount = float(np.sum(raw[ge] * prints[ge, 1]))
    return dict(
        t=t,
        feed=feed,
        n=len(raw),
        at_or_above=int(ge.sum()),
        above=int(gt.sum()),
        dollars=round(amount, 3),
        factor=factor,
        target=tp,
    )


def check(temp, d, m, info, q, dest):
    api = History(temp)
    pool = candidates(d, m, quotes=q)[0]
    traded = [x for r in RULES for x in book(pool, info, r)[0] if x.why == "target"]
    split, _ = api.factors()
    units = scale_at(split, [x.exit - MIN for x in traded])
    jobs = []
    for x, units_at_exit in zip(traded, units, strict=True):
        t = x.exit - MIN
        j = m.t.searchsorted(t)
        assert m.t[j] == t and x.exit <= END and x.rule in ("b50", "r1", "low")
        # 지정가 호가 단위는 진입할 때, 원시 체결 가격의 수정배수는 체결할 때를 쓴다.
        tp = thresholds(x.rule, x.paid, 0.01 * float(q.at[x.entry, "factor"]))[0]
        assert m.h[j] >= tp - 1e-7 and x.sold >= tp - 1e-7
        jobs.append((t, m.feed[j], units_at_exit, tp, m.o[j]))
    from threading import Lock

    locks = {j[0]: Lock() for j in jobs}

    def load_job(job):
        with locks[job[0]]:
            return minute(api, job)

    with ThreadPoolExecutor(max_workers=4) as workers:
        data = []
        for k, z in enumerate(workers.map(load_job, jobs)):
            data.append(dict(id=traded[k].id, rule=traded[k].rule, entry=traded[k].entry, **z))
            if len(data) % 50 == 0:
                print("목표가 분", len(data), "요청", api.n, flush=True)
    p = api.folder / "printed.csv"
    df = pd.DataFrame(data)
    df.to_csv(p, index=False, lineterminator="\n", float_format="%.12g")
    items = []
    for row in df.drop_duplicates(["t", "feed"]).sort_values("t").itertuples():
        file = api.folder / f"prints_{row.t}_{row.feed}.json"
        items.append(
            dict(
                path=file.relative_to(temp).as_posix(),
                rows=row.n,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )
    inputs = api.folder / "print_inputs.csv"
    pd.DataFrame(items).to_csv(inputs, index=False, lineterminator="\n")
    protect(
        temp,
        [p, split, inputs],
        "prints_manifest.json",
        "Alpaca SOXS 체결 분별 원자료 지문·행 수, 체결 시점의 수정배수와 목표가 분 합계",
    )
    check_rows = []
    for r in ("b50", "r1", "low", "total"):
        for win in ("h2", "q4", "recent"):
            a, b = WINDOWS[win]
            u = df[(df.entry >= a) & (df.entry < b) & ((df.rule == r) | (r == "total"))]
            check_rows.append(
                dict(
                    rule=r,
                    window=win,
                    n=len(u),
                    found=int((u.n > 0).sum()),
                    reached=int((u.at_or_above > 0).sum()),
                    strict=int((u.above > 0).sum()),
                    volume5000=int((u.dollars >= 5000).sum()),
                    strict_and_volume=int(((u.above > 0) & (u.dollars >= 5000)).sum()),
                )
            )
    write(dest, "prints", check_rows)
    flags = df[["id", "rule", "entry"]].copy()
    flags["reached"] = df.at_or_above > 0
    flags["strict"] = df.above > 0
    flags["volume5000"] = df.dollars >= 5000
    flags["crossed_split"] = units != q.loc[df.entry, "factor"].to_numpy()
    write(dest, "print_flags", flags)
    print(pd.DataFrame(check_rows).to_string(index=False))


if __name__ == "__main__":
    folder = scratch()
    ledger, _, sched = inputs(folder)
    tape = Tape("SOXS", folder, sched)
    inf = features(ledger, tape, Tape("SOXX", folder, sched))
    RESULTS.mkdir(parents=True, exist_ok=True)
    check(folder, ledger, tape, inf, collect(folder, ledger, tape), RESULTS)
