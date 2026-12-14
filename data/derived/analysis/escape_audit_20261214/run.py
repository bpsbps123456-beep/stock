"""Run the frozen audit. All CSV returns are fractions. Input bars stay in local storage."""
import pandas as pd

from accounts import score_windows, summarize, forward
from evidence import add_events, episodes, cash_summary, matched_dates, warning_summary, whipsaws, next_week
from signals import build
from sources import RAW, RESULT, verify
from verify import pine_contract, reconcile
from viewer import render
from pause_check import compare_breaks


def quality(z):
    q = z.assign(
        missing_start=z.start_ok.ne(True), missing_end=z.end_ok.ne(True),
        first_diff=(z.first5 / z.o - 1).abs(), close_diff=(z.end5 / z.c - 1).abs(),
        missed_touch=z.enabled & (z.hit_daily != z.warn),
        switch=z.pos.ne(z.first_prev),
        switch_first=z.pos.ne(z.first_prev) & z.first5.sub(z.o).abs().gt(1e-7),
        no_0935=z.p575.isna(), no_0955=z.p595.isna())
    return q.groupby("sym").agg(
        days=("date","size"), bars=("bars5","sum"), late_first=("missing_start","sum"),
        missing_end=("missing_end","sum"), max_open_gap=("first_diff","max"),
        max_close_gap=("close_diff","max"), touched_diff=("missed_touch","sum"),
        switches=("switch","sum"), mismatch_open=("switch_first","sum"),
        missing_0935=("no_0935","sum"), missing_0955=("no_0955","sum")).reset_index()


def compute(z):
    per, controls = score_windows(z)
    history, cash = episodes(z)
    choices, tests = forward(z)
    warns, outcomes = warning_summary(z)
    match = matched_dates(z)
    issues = reconcile(z, per, cash, history)
    dates = z.groupby("sym").date.shift(-1)
    events = z.assign(next_session=dates).loc[z.warn | z.out | z.back,
        ["sym","date","pos","red","green","orange","enabled","warn","hit_orange","hit_red",
         "before_red","in_hours","fresh","earlier5","out","back","next_session","next_gap"]]
    aggregate = summarize(per)
    print("종목·일수", z.sym.nunique(), z.date.nunique(), "종목일",len(z),
          "첫 봉 차이",len(issues),"주의 불일치",issues.different.sum(), flush=True)
    print(aggregate.query('group=="all"').head(9)[
        ["window","sessions","base_ret","hold_ret","base_dd","hold_dd","better_hold_dd"]].round(5).to_string(index=False))
    return dict(per_symbol=per, overview=aggregate, rotations=controls, choices=choices,
                forward=tests, forward_overview=summarize(tests), episodes=history,
                cash=cash, cash_overview=cash_summary(cash), cycles=whipsaws(history),
                warning=warns, outcomes=outcomes, matched=match, events=events, quality=quality(z),
                next_week=next_week(z), pause_check=compare_breaks(z),
                boundary=issues)


def main():
    digest = verify()
    print("Pine 기본값·구문 점검", pine_contract(), flush=True)
    z = add_events(build())
    # Local scratch space for inspecting the run. All published calculations start at the raw inputs.
    z.to_parquet(RAW.parent / "all.parquet", index=False)
    tables = compute(z)
    assert verify() == digest
    RESULT.mkdir(exist_ok=True)
    for name, frame in tables.items():
        path = RESULT / (name + ".csv")
        frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
        assert path.stat().st_size < 10_000_000, path.name
    render(z, tables["per_symbol"], tables["episodes"], digest)
    print(len(tables), "표와 종목별 비교 검산 완료")


if __name__ == "__main__":
    main()
