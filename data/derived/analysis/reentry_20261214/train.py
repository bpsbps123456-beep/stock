"""Run only the initial selection. No October or later prices reach rule construction."""
import json
import pandas as pd
from inputs import OUT, load, write
from rules import Market, TRAIN
from trials import run, pick

INITIAL = OUT/"selection.json"


def select():
    days = load()
    m = Market.make(days[days.date.le(TRAIN[10][1])])
    w = m.window(*TRAIN[10])
    _, _, tab = run(w,"q3")
    ids = pick(tab)
    result = dict(end=str(w.dates[-1].date()), symbols=len(w.names), sessions=len(w.dates),
                  opportunities=int(w.fresh.sum()), chosen=ids)
    if INITIAL.exists():
        assert json.loads(INITIAL.read_text()) == result, "Initial training selection changed"
        pd.testing.assert_frame_equal(pd.read_csv(OUT/"selection.csv"),tab,check_dtype=False,
                                      check_exact=False,atol=1e-10,rtol=1e-10)
    write(tab,"selection")
    INITIAL.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(result)
    print(tab[["id","rule","accepted","day_share","winners_kept","dr","dm","rate5","eligible"]].round(4).to_string(index=False))


if __name__ == "__main__":
    select()
