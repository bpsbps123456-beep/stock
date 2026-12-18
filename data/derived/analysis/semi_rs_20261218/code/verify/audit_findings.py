"""Code-audit findings for code/engine/ (read by reconcile.py and written into results/verify/reconcile.json).
Numbers quoted here were measured from results/engine/*.parquet on 2026-12-18 (see reconcile.py and the notes in each item)."""

AUDIT = {
    "findings": [
        {
            "severity": "important (analysis-level, not an engine bug)",
            "file": "code/engine/engine.py",
            "line": 332,
            "issue": ("Spec-literal cash rule (BRIEF appendix: no signal -> cash 0%) plus structurally sparse signals "
                      "(S3/S4 need >=3 strict up/down B bars: S3|1d|W3 all-NaN on 107 of 120 decision days from 06-30, "
                      "S4|1d|W3/W5 and S4|240m|W2 on 120/120) create near-permanent cash configs returning 0.0. "
                      "In a falling tape (EW front -26.7%) these beat trading configs in selection."),
            "effect": ("Front-window K3-TOP best = S4|1d|W5|K3|TOP etc. at 0.0% with 86/86 cash days (per-family fixed #1 for S4 "
                       "is a never-trading config). Moving selection over 249 K3-TOP configs (M=20) chooses a config whose "
                       "score window contains cash days on 57 of 119 entry days from 07-01. Spec-literal META249-K3: front "
                       "-60.9%, back -35.1%, recent Q -49.9%; excluding configs with any cash day in the score window: "
                       "front -61.3%, back -13.6%, recent Q -40.9% (EW back -5.2%, recent Q -23.0%). Overall TOP front #1 "
                       "(S9|15m|W20|K1|TOP, +3.71%, 0 cash days) is unaffected. Analysis must report n_held/cash days and "
                       "this sensitivity; criterion-1 verdict (META loses to EW) is the same either way."),
        },
        {
            "severity": "nit (interpretation)",
            "file": "code/engine/engine.py",
            "line": 229,
            "issue": ("S8 numerator = sum of x on the same bar size as the denominator, not the bar-size-free S0 (1d). "
                      "sum(log(1+B)) is not bar-size invariant, so S0 levels differ by a ticker-common constant across bar "
                      "sizes and the choice changes S8 ranks. BRIEF text ('S0 / (sd(x) x sqrt(n))') is ambiguous; engine "
                      "choice is the self-consistent one and is recorded in INTERPRETATION."),
            "effect": "Affects only the 27 S8 signals (162 configs). Outside the indep subset; hand check used the same reading.",
        },
        {
            "severity": "nit (interpretation)",
            "file": "code/engine/engine.py",
            "line": 331,
            "issue": ("BOT K = reverse of the TOP order, so exact ties are broken by S0 ascending then ticker descending. "
                      "BRIEF only says 'same signal bottom K'."),
            "effect": "Only exact ties (mostly S7 clipped at 1.5, S9 = 0). BOT is a comparison arm, not a selection input in the main test.",
        },
        {
            "severity": "nit (spec-consistent)",
            "file": "code/engine/engine.py",
            "line": 155,
            "issue": ("'16:00 close' = close of the 15:55-start 5m bar (last regular trade); the closing-auction print sits "
                      "in the 16:00 bar and is not used (13:00 bar on 11/27). Matches the appendix slot grid 09:30-15:55 "
                      "and the indep code."),
            "effect": "Only the 12/17 last-day exit price and close levels inside signals; a few bp on one day. No change to rankings logic.",
        },
        {
            "severity": "info",
            "file": "code/engine/run_engine.py",
            "line": 85,
            "issue": ("config_returns start at entry 2026-05-05 (first tradable); indep matrix starts 05-04 (all-cash row). "
                      "A META computed on the engine matrix therefore starts 06-04 instead of 06-03."),
            "effect": "None for windows from 07-01; META16 choices identical on all 137 common dates.",
        },
        {
            "severity": "info",
            "file": "code/engine/engine.py",
            "line": 126,
            "issue": ("ffill runs over the whole flat array before masking missing sessions, so a session following a missing "
                      "session could take a pre-gap close into its empty first slots (past data only, no look-ahead)."),
            "effect": "None: the only missing stock-sessions are 9 pre-IPO CBRS sessions with no earlier data.",
        },
    ],
    "checked_ok": [
        "Look-ahead: engine.compute_signals rerun with every 5m slot after t's last regular slot set to NaN gives identical "
        "values for all 249 signals at t = 07-01, 09-15, 11-25, 11-27, 12-16 (max abs diff 0, NaN pattern identical).",
        "Execution alignment: run_configs uses ranks of decision session d-1 (per[d-1]), entry price at session d, exit at "
        "session d+1 open; last entry date exits at its own close (holding_returns). Hand checks reproduce this from raw bars.",
        "Calendar: 160 SPY sessions; 2026-11-26, 05-25, 06-19, 07-03, 09-07 absent; 11-27 has 42 slots and 14/6/4/1/1 bars "
        "(15m/40m/60m/240m/1d). SPY volume after 13:05 is 16% on 11-27 vs >=35% on every other day, so 11-27 is the only "
        "early close (07-02 is a normal day). All raw bars are on exact 5-minute marks.",
        "Benchmark B: built only from the universe columns passed in (j51 or j40); SOXX excluded; nanmean over tickers with a "
        "finite bar return.",
        "K handling: fewer eligible names -> holds what exists at equal weight; names without an entry price are dropped, not refilled.",
        "Tie-break: lexsort(ticker asc, S0 same-W desc, signal desc); full daily orderings identical to indep on all 1,244 "
        "decision-day x signal cases.",
        "S2 = S1(t) - S1(t-W) over own windows; S5 tau = first argmin of the index over the first n of n+1 points; S6/S7 "
        "include the pre-window close; S7 Lo = first argmin, H = running max up to Lo; S9 max includes 0; S3/S4 strict signs.",
        "EW = mean over universe names with finite entry and exit (0 exit-missing cases).",
    ],
    "verdict": ("Engine numbers are trustworthy. Subset: 16 configs x 158 entry dates, EW, 8 signals (8,160 cells), 2,528 "
                "pick lists and META16 (137 choices) match the independent code exactly (max return diff 0; max signal diff "
                "4e-17). 10/10 raw-parquet hand checks (5 random + 5 edge: half-day decision/entry, last-day exit, 10:00 "
                "variant, core40) match to 0 difference. No engine bug found. One important downstream caveat: spec-literal "
                "cash configs distort fixed per-family and moving selection; report cash days and an exclusion sensitivity."),
}
