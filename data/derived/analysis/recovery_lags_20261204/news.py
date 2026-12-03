"""Compare the same SOXX price signal with and without independently timed news."""

import pandas as pd

from market import CAL, DAYS, EPS, HERE, LAST, NEWS, PERIODS, STEP, base, load_signals

FILTERS = ("rating", "aligned", "direct")
CLOCKS = ("immediate", "delayed", "next")
TWO_HOURS = pd.Timedelta(hours=2)
WIRE_ALIGNED = {"wire-122282474", "wire-122365499", "wire-122375988", "wire-105645113"}
ISSUERS = {"AMD", "Broadcom", "Micron", "NVIDIA", "SanDisk", "TSMC"}


def events():
    notes = pd.read_csv(NEWS / "events.csv").fillna("")
    review = pd.read_csv(HERE / "timing_review.tsv", sep="\t").fillna("").set_index("id")
    assert review.index.is_unique and set(review.index) <= set(notes.id)
    close_dates = pd.DatetimeIndex([CAL.session_close(d) for d in DAYS])
    rows = []
    for note in notes.itertuples():
        public = pd.Timestamp(note.available_at)
        exact = note.basis != "broker_day_end"
        url = note.source_url
        checked = review.loc[note.id] if note.id in review.index else None
        if checked is not None and checked.rating_et:
            public = pd.Timestamp(checked.rating_et, tz=base.ET).tz_convert("UTC")
            url, exact = checked.rating_url, True
        def add(group, at, precise, source, broker_day=""):
            day = DAYS[close_dates.searchsorted(at, side="right")] if precise else broker_day
            rows.append(dict(id=note.id, symbol=note.symbol, origin=note.origin, direction=note.direction,
                             news_filter=group, public_at=at, first_session=day, precise=precise, source=source))
        if note.kind != "rating":
            if note.kind in ("guidance", "export") or (note.kind == "contract" and note.origin in ISSUERS):
                add("direct", public, exact, note.evidence_url)
            continue
        add("rating", public, exact, url, note.broker_date)
        if note.id in WIRE_ALIGNED:
            add("aligned", public, exact, url)
        elif checked is not None and checked.target_et:
            target_at = pd.Timestamp(checked.target_et, tz=base.ET).tz_convert("UTC")
            add("aligned", max(public, target_at), True, checked.target_url)
    result = pd.DataFrame(rows).sort_values(["news_filter", "public_at", "id"])
    assert not result.duplicated(["news_filter", "id"]).any()
    return result


def replay(notes):
    daily = load_signals().query("symbol == 'SOXX' and mode == 'pre'").sort_values("date").copy()
    prior = daily.regular_close.shift()
    trend = (prior > prior.shift(5) + EPS).where(prior.rolling(6).count().eq(6))
    trend.index = daily.date
    prices = base.read_feed("sip")["SOXX"].close
    output = []
    for d in daily[daily.complete & daily.dip_at.notna()].itertuples():
        late = CAL.session_open(d.date) + pd.Timedelta(minutes=30)
        for leg, signal, line, direction in (("half", d.confirmed_at, d.peak, 1), ("weak", d.warn_at, d.line, -1)):
            if pd.isna(signal) or signal > late:
                continue
            for clock in CLOCKS:
                is_next = clock == "next"
                decision = CAL.session_open(d.next_date) + pd.Timedelta(minutes=30) if is_next else (
                    late if clock == "delayed" else signal)
                terminal = d.next_date if is_next or leg == "weak" else d.date
                if terminal > LAST or (is_next and leg == "weak" and d.regular_close >= line - EPS):
                    continue
                up = trend[d.next_date if is_next else d.date]
                if pd.isna(up):
                    continue
                close = d.close1 if terminal == d.next_date else d.regular_close
                current = prices.get(decision - STEP)
                if pd.isna(close) or pd.isna(current):
                    continue
                hit = close >= line - EPS if leg == "half" else (d.regular_close < line - EPS and close < line - EPS)
                known = notes[notes.public_at <= decision]
                if clock == "immediate":
                    known = known[known.precise & (known.public_at >= decision - TWO_HOURS)]
                else:
                    known = known[known.first_session == d.date]
                    if clock == "delayed":
                        known = known[known.precise & (known.public_at <= decision - TWO_HOURS)]
                for sample in (("all", "timed_only") if is_next else ("all",)):
                    known_sample = known if sample == "all" else known[known.precise]
                    for news_filter in FILTERS:
                        articles = known_sample[known_sample.news_filter == news_filter]
                        yes = articles[articles.direction == direction]
                        no = articles[articles.direction != direction]
                        output.append(dict(date=d.date, terminal=terminal, leg=leg, clock=clock,
                            news_filter=news_filter, sample=sample, decision=decision, signal=signal,
                            price=current, line=line, above=current >= line - EPS, up=bool(up), hit=bool(hit),
                            directional_pct=direction * 100 * (close / current - 1),
                            yes=yes.origin.nunique(), no=no.origin.nunique(),
                            treated=yes.origin.nunique() > no.origin.nunique(), ids="|".join(yes.id),
                            other_ids="|".join(no.id)))
    return pd.DataFrame(output)


def signed_mean(values):
    return sum(values) / len(values) if values else None


def match(frame, which):
    used_days, used_ids, pairs = set(), set(), []
    dates = {day: i for i, day in enumerate(DAYS)}
    rows = list(frame.sort_values("date").itertuples())
    def span(r):
        return set(range(dates[r.date], dates[r.terminal] + 1))
    def articles(r):
        return set((r.ids + "|" + r.other_ids).split("|")) - {""}
    for i, t in enumerate(rows):
        ids = articles(t)
        if not t.treated or ids & used_ids or span(t) & used_days:
            continue
        for c in reversed(rows[:i]):
            if (c.treated or c.terminal >= t.date or dates[t.date] - dates[c.date] > 63 or
                    c.up != t.up or c.above != t.above or span(c) & used_days or articles(c) & (used_ids | ids)):
                continue
            used_days.update(span(c) | span(t))
            used_ids.update(ids | articles(c))
            pairs.append(dict(**which, treated_day=t.date, control_day=c.date, treated_end=t.terminal,
                              control_end=c.terminal, ids=t.ids, treated_hit=t.hit, control_hit=c.hit,
                              treated_pct=t.directional_pct, control_pct=c.directional_pct))
            break
    th, ch = [p["treated_hit"] for p in pairs], [p["control_hit"] for p in pairs]
    rd = [p["treated_pct"] - p["control_pct"] for p in pairs]
    return pairs, dict(**which, signals=len(frame), treated=int(frame.treated.sum()),
                       raw_hits=int((frame.treated & frame.hit).sum()), controls=int((~frame.treated).sum()),
                       pairs=len(pairs), treated_hits=sum(th), control_hits=sum(ch),
                       hit_delta_pp=100 * (sum(th) - sum(ch)) / len(pairs) if pairs else None,
                       return_delta_pp=signed_mean(rd))


def analyze():
    notes = events()
    notes.to_csv(HERE / "events.csv", index=False)
    signals = replay(notes)
    signals.to_csv(HERE / "news_signals.csv", index=False, float_format="%.8f")
    summary, pairs = [], []
    for name, (first, last) in PERIODS.items():
        part = signals[(signals.date >= first) & (signals.terminal <= last)]
        for (group, clock, leg, sample), frame in part.groupby(["news_filter", "clock", "leg", "sample"]):
            details, totals = match(frame, dict(period=name, news_filter=group, clock=clock, leg=leg, sample=sample))
            pairs.extend(details)
            summary.append(totals)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(HERE / "news_scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(pairs).to_csv(HERE / "news_pairs.csv", index=False, float_format="%.8f")
    def qualified(period, group, clock, minimum):
        hit = metrics.query("period == @period and news_filter == @group and clock == @clock and sample == 'all'")
        return len(hit) == 2 and (hit.pairs >= minimum).all() and (hit.hit_delta_pp > 0).all() and (hit.return_delta_pp > 0).all()
    design = [(f, c) for f in FILTERS for c in CLOCKS if qualified("design", f, c, 3)]
    def lower_delta(pair):
        f, c = pair
        return metrics.query("period == 'design' and news_filter == @f and clock == @c and sample == 'all'").hit_delta_pp.min()
    selected = max(design, key=lower_delta) if design else None
    passed = bool(selected and qualified("forward", *selected, 10) and qualified("recent63", *selected, 1))
    return dict(selected=selected, design_pass=len(design), passed=passed)


if __name__ == "__main__":
    print(analyze())
