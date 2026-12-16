"""Replay the actual Pine stop/trade block on the study's 15-minute candles, without saving market data."""

import json
import subprocess

import pandas as pd

from model import AST, HERE, Lab, lock, tape


def main():
    lock()
    lab = Lab(tape())
    z = lab.z
    triggers = {s.t for s in lab.alerts[1]}
    assert len(triggers) == 320 and triggers.issubset(z.index)
    assert not (z.buy & z.sell).any()
    rows = []
    for x, rank in zip(z.itertuples(), lab.p.slot):
        rows.append([
            x.Index // 1_000_000, x.o, x.h, x.l, x.close, int(x.buy) - int(x.sell),
            None if pd.isna(x.atr) else x.atr, None if pd.isna(rank) else int(round(rank * 20)),
            x.Index in triggers,
        ])
    subprocess.run(
        ["node", HERE / "replay_slot.cjs", AST / "gpt-6.3-astra-indicator-soxs.pine"],
        input=json.dumps(rows, allow_nan=False).encode(),
        check=True,
    )


if __name__ == "__main__":
    main()
