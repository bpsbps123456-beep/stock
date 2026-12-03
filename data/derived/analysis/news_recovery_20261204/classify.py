"""Build the frozen news event set without reading any prices."""

import json

import pandas as pd

from fetch import CACHE, HERE, base


def classify():
    articles = pd.DataFrame(json.loads((CACHE / "news.json").read_text(encoding="utf-8")))
    assert articles.id.is_unique
    articles = articles.set_index("id")
    reviewed = pd.read_csv(HERE / "wire_review.tsv", sep="\t")
    assert reviewed.wire_id.is_unique
    events = []
    for note in reviewed.itertuples():
        article = articles.loc[note.wire_id]
        available = max(pd.Timestamp(article.created_at), pd.Timestamp(article.updated_at))
        basis, url = "wire_version", article.url
        evidence = article.url if note.evidence == "wire" else note.evidence
        if note.wire_id == 135724349:
            # Independently dated public syndication, cross-checked with the later wire and rating history.
            available = pd.Timestamp("2026-12-03T11:17:54Z")
            basis, url = "timed_report", evidence
        if available > base.CUTOFF:
            continue
        events.append(dict(id=f"wire-{note.wire_id}", symbol=note.symbol, origin=note.origin,
                           kind=note.kind, direction=note.direction, fact=note.fact, available_at=available,
                           basis=basis, source_url=url, evidence_url=evidence, broker_date="",
                           wire_at=max(pd.Timestamp(article.created_at), pd.Timestamp(article.updated_at))))

    ratings = pd.read_parquet(CACHE / "ratings.parquet")
    for row in ratings[ratings.Action.isin(["up", "down"])].itertuples():
        direction = 1 if row.Action == "up" else -1
        local_day = row.GradeDate.tz_convert(base.ET).normalize()
        # The Fox note was syndicated two dates after the structured action.
        hits = [ev for ev in events if ev["kind"] == "rating" and ev["symbol"] == row.symbol
                and ev["origin"] == row.Firm and ev["direction"] == direction
                and abs((ev["available_at"].tz_convert(base.ET).date() - local_day.date()).days) <= 2]
        assert len(hits) <= 1
        if hits:
            assert not hits[0]["broker_date"]
            hits[0]["broker_date"] = local_day.date().isoformat()
            continue
        available = (local_day + pd.DateOffset(days=1) - pd.Timedelta(seconds=1)).tz_convert("UTC")
        if available > base.CUTOFF:
            continue
        url = f"https://finance.yahoo.com/quote/{row.symbol}/analysis/"
        events.append(dict(id=f"rating-{row.symbol}-{row.Firm}-{local_day.date()}", symbol=row.symbol,
                           origin=row.Firm, kind="rating", direction=direction, fact=f"{row.FromGrade} → {row.ToGrade}",
                           available_at=available, basis="broker_day_end", source_url=url, evidence_url=url,
                           broker_date=local_day.date().isoformat(), wire_at=pd.NaT))
    ledger = pd.DataFrame(events).sort_values(["available_at", "id"])
    assert ledger.id.is_unique and ledger.direction.isin([-1, 1]).all()
    assert ledger.available_at.between(base.FIRST, base.CUTOFF).all()
    ledger.to_csv(HERE / "events.csv", index=False, lineterminator="\n")
    subset = ratings[ratings.Action.isin(["main", "reit"])]
    counts = dict(articles=len(articles), source=articles.source.value_counts().to_dict(),
                  news_by_month=articles.created_at.str[:7].value_counts().sort_index().to_dict(),
                  analyst_records=len(ratings), rating_changes=int(ratings.Action.isin(["up", "down"]).sum()),
                  maintained_target_raise=int(subset.priceTargetAction.eq("Raises").sum()),
                  maintained_target_cut=int(subset.priceTargetAction.eq("Lowers").sum()),
                  events=len(ledger), event_kinds=ledger.kind.value_counts().to_dict(),
                  time_basis=ledger.basis.value_counts().to_dict(),
                  retrieved_at=(CACHE / "retrieved_at.txt").read_text(encoding="utf-8").strip())
    (HERE / "coverage.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    classify()
