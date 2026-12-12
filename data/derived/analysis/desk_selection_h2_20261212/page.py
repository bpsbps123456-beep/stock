"""Build a single offline HTML comparison. Embed only summary returns, no orders."""

from __future__ import annotations
import json
import numpy as np

from selection import HERE, Features, Spec, setup, table, SIZES, load
from experiment import designs
from blend import Blended, strategies
from cap import verify, attach, plan, LEAD, BROAD, merged
from cap_check import switched
from combine import account
from evaluate import realize, average

LABELS = {
    "desk": ("기존 데스크", "TIME 주간 7개와 월초 방어 명단", "#8c4948"),
    "switch_07": ("방어만 일일 7개", "기존 TIME 공격주 유지", "#6472a5"),
    "switch_pairRisk6": ("방어만 결합 6개", "기존 TIME 공격주 유지", "#936009"),
    "switch_cap5": ("방어만 상한 5개", "기존 TIME 공격주 유지", "#a6601a"),
    "both": (
        "TIME 5개 + 결합 6개",
        "SOXX 100일선 위에서는 하락일 강도, 아래에서는 거래량 결합",
        "#0a5572",
    ),
    "all_07": ("일일 7개", "대형주 하루 거래량 · 35위 유지", "#2457cf"),
    "all_14": ("일일 14개", "대형주 하루 거래량 · 35위 유지", "#7456ad"),
    "all_pairRisk6": ("결합 6개", "하루와 3일 거래량 · 변동성 역수 · 하루 교체 2개", "#007657"),
    "all_pairRisk5": ("결합 5개", "하루와 3일 거래량 · 변동성 역수 · 하루 교체 2개", "#285643"),
    "cap5": ("상한 적용 5개", "하루 거래량 · 25위 유지 · 변동성 역수 · 종목당 25%", "#c27012"),
    "eq5": ("균등 5개 · 25위", "하루 거래량 · 25위 유지 · 균등", "#794899"),
    "fixed5": ("균등 5개 · 35위", "하루 거래량 · 35위 유지 · 균등", "#614339"),
    "eq6": ("균등 6개 · 30위", "하루 거래량 · 30위 유지 · 16세대 3분기 선정", "#036979"),
    "strong4": ("장중 강세 4개", "대형·중형 거래량과 장중 상승 · 매일 새 선발", "#aa4587"),
    "USMV": ("미국 저변동 ETF", "USMV 단순 보유", "#687b89"),
    "cash": ("달러 현금", "이자 제외 · 원화 환산", "#6c6941"),
    "late": (
        "기존 명단 확보 후 교체",
        "11월 20일부터 11월 명단, 12월 8일부터 12월 명단",
        "#8c4948",
    ),
    "monthly": ("기존 방어 명단 소급", "월초에 알 수 없었던 명단을 복원한 대조군", "#8c4948"),
}
PER = ("H2", "Q3", "Q4", "Nov+", "Nov20", "Dec", "Dec8+")
SPECS = {
    "cap5": LEAD,
    "strong4": BROAD,
    **{f"eq{n}": Spec("all", "large", "rv", "buffer", n) for n in (5, 6)},
}


def pct(num):
    return round(float(num) * 100, 5)


def charts(p, x, b):
    primary = designs()
    secondary = strategies()
    cases = table("evaluation")
    cap = table("cap_evaluation")
    controls = table("cap_controls")
    fresh = table("starts")
    bounded = table("cap_starts")
    combo = table("combinations")
    result = {}
    dates = {}
    names = {label: a.name for label, a in SPECS.items()}
    for k in PER:
        lo, hi = p.windows[k]
        dates[k] = list(p.days[lo:hi])
    for start in [0, p.nov, p.windows["Nov20"][0], p.dec, p.late]:
        label = "carry" if not start else p.days[start]
        items = {}
        for name in LABELS:
            if start and (name.startswith("switch_") or name in ("desk", "both", "fixed5")):
                continue
            if not start and name in ("late", "monthly"):
                continue
            if name == "late" and start < p.windows["Nov20"][0]:
                continue
            if name == "monthly" and start >= p.windows["Nov20"][0]:
                continue
            if name == "late":
                src = p.fresh("late" if start < p.late else "old", start)
            elif name == "both":
                src = account(
                    p, x.plan(primary["TIME_down"]), b.plan(secondary["switch_pairRisk6"])
                )
            elif name == "desk":
                src = p.old
            elif name == "switch_cap5":
                src = switched(x)
            elif name == "fixed5":
                src = x.plan(primary["all_05"])
            elif name == "monthly":
                src = p.fresh("old", start)
            elif name in ("USMV", "cash"):
                src = p.control(name, start=start or None)
            elif name in names:
                src = plan(x, SPECS[name], start or None)
            elif name in primary:
                src = x.plan(primary[name], start=start or None)
            else:
                src = b.plan(secondary[name], start=start or None)
            items[name] = src
        for mode in ("open", "quote"):
            for name, src in items.items():
                paths = realize(p, src, mode)
                for per in PER:
                    lo, hi = p.windows[per]
                    if start and (lo != start or hi != p.t):
                        continue
                    record = average(paths, lo, hi)
                    key = ("fresh" if start else "carry") + "|" + per + "|" + mode
                    if name == "both":
                        actual = combo[
                            (combo.method == mode)
                            & (combo.attack == "TIME_down")
                            & (combo.defense == "switch_pairRisk6")
                            & (combo.window == per)
                        ]
                    else:
                        if name in ("fixed5", "switch_cap5"):
                            ref = controls
                        elif name in names:
                            ref = bounded if start else cap
                        else:
                            ref = fresh if start else cases
                        name_in = names.get(name, "available" if name == "late" else name)
                        actual = ref[
                            (ref.method == mode)
                            & (ref.name == name_in)
                            & (ref.start == label)
                            & (ref.window == ("end" if start else per))
                        ]
                    if not actual.empty:
                        assert (
                            len(actual) == 1 and abs(record["ret"] - actual.ret.iloc[0]) < 1e-9
                        ), (name, key)
                    else:
                        assert name == "both" and per in ("Nov20", "Dec8+")
                    nav = np.cumprod(1 + np.array([a.krw[lo:hi] for a in paths]), axis=1)
                    assert abs(nav[:, -1].mean() - 1 - record["ret"]) < 1e-11
                    result.setdefault(key, {})[name] = dict(
                        curve=[0, *[pct(v - 1) for v in nav.mean(axis=0)]],
                        clocks=[pct(v - 1) for v in nav[:, -1]],
                        turn=round(record["turn"], 3),
                        active=round(record["active"], 2),
                        **{
                            s: pct(record[s])
                            for s in ("ret", "dd", "low", "worst", "usd", "fee10", "fee25")
                        },
                    )
    return dict(labels=LABELS, dates=dates, rows=result)


def grid():
    frames = [table("grid"), table("blend"), table("cap")]
    full = merged(table("cap_daily").set_index("day"))
    rows = []
    ids = set()
    q3 = {v["Q3"]["chosen"]: 14 for v in load("picks").values()}
    q3.update({v["Q3"]["chosen"]: 15 for v in load("blend_picks").values()})
    q3[load("cap_picks")["Q3"]["chosen"]] = 16
    for gen, data in enumerate(frames, 14):
        for r in data.to_dict("records"):
            name = r["name"]
            if name in ids:
                continue
            ids.add(name)
            config = [
                gen,
                r.get("role", "all"),
                r.get("pool", "large"),
                r.get("score", r.get("method")),
                r.get("rule", "limit" + str(r.get("limit"))),
                r["n"],
                r["style"],
            ]
            metrics = [
                pct(r[k])
                for k in ("H2", "Q3", "Q4", "Q4_dd", "Nov+", "Nov+_dd", "Dec", "Dec_dd", "Q4_min")
            ]
            rows.append([*config, *metrics, round(r["Q4_turn"], 3), q3.get(name, 0)])
    assert len(rows) == 4386 and ids == set(full.columns)
    return rows


def size_data(p):
    rows = table("evaluation")
    fresh = table("size_starts")
    fixed = table("size_windows")
    result = {}
    for role in ("all", "switch"):
        for per in PER:
            for method in ("open", "quote"):
                frame = rows[(rows.window == per) & (rows.method == method)].set_index("name")
                result["|".join([role, per, method])] = [
                    [n, *[pct(frame.loc[f"{role}_{n:02d}", k]) for k in ("ret", "dd", "low")]]
                    for n in SIZES
                ]
    horizons = {}
    for per in PER:
        lo, hi = p.windows[per]
        start = p.days[lo]
        for method in ("open", "quote"):
            if lo >= p.nov:
                g = fresh[(fresh.start == start) & (fresh.method == method)].set_index("n")
                assert len(g) == 20
                result["|".join(["fresh", per, method])] = [
                    [n, *[pct(g.loc[n, k]) for k in ("ret", "dd", "low")]] for n in SIZES
                ]
            data = fixed[
                (fixed.method == method) & (fixed.start >= start) & (fixed.end <= p.days[hi - 1])
            ]
            for h, g in data.groupby("h"):
                mat = g.pivot(index="start", columns="n", values="ret")
                assert mat.shape == (hi - lo - h + 1, 20) and mat.notna().all().all()
                grouped = mat.groupby(np.arange(len(mat)) % h).mean()
                horizons["|".join([per, method, str(h)])] = [
                    [
                        n,
                        pct(mat[n].mean()),
                        pct(mat[n].median()),
                        pct(mat[n].min()),
                        int((mat[n] > 0).sum()),
                        len(mat),
                        pct(grouped[n].min()),
                    ]
                    for n in SIZES
                ]
    return {"size": result, "sizeholds": horizons}


def details(d):
    """Match every take-profit comparison to the identical start, clock and universe."""
    exits = {}
    horizons = {}
    original = table("exit")
    small = table("cap_exit")
    for key, group in d["rows"].items():
        when, per, mode = key.split("|")
        start = "carry" if when == "carry" else d["dates"][per][0]
        window = per if when == "carry" else "end"
        out = {}
        for name, r in group.items():
            if name in ("eq6", "fixed5", "switch_cap5", "both", "strong4", "cash", "USMV"):
                continue
            frame = small if name in SPECS else original
            ref = SPECS[name].name if name in SPECS else ("available" if name == "late" else name)
            rows = frame[
                (frame.start == start)
                & (frame.window == window)
                & (frame.method == mode)
                & (frame.name == ref)
                & (frame.exit != "hold")
            ]
            assert len(rows) == 4 and not rows.missing_high.max(), (key, name)
            out[name] = {
                "hold": [r["ret"], r["dd"], r["low"], 0],
                **{
                    z.exit: [pct(z.ret), pct(z.dd), pct(z.low), round(z.fills, 1)]
                    for z in rows.itertuples()
                },
            }
        exits[key] = out
    for fname in ("horizon", "cap_horizon"):
        labels = (
            {a.name: k for k, a in SPECS.items()}
            if fname.startswith("cap")
            else {k: k for k in ("all_07", "all_14", "all_pairRisk6", "all_pairRisk5")}
        )
        for z in table(fname).itertuples():
            if z.name not in labels:
                continue
            k = "|".join([z.window, z.method, str(z.h)])
            horizons.setdefault(k, {})[labels[z.name]] = [
                pct(z.mean),
                pct(z.median),
                pct(z.worst),
                int(z.n_pos),
                int(z.count),
                pct(z.offset_min),
            ]
    assert all(len(v) == 8 for v in horizons.values())
    return {"sales": exits, "horizons": horizons}


def build():
    verify()
    p = setup()
    attach(p)
    x = Features(p)
    b = Blended(x)
    output = {**charts(p, x, b), "grid": grid(), **size_data(p)}
    output.update(details(output))
    template = (HERE / "view.html.in").read_text(encoding="utf8")
    assert template.count("__INPUT__") == 1
    content = json.dumps(
        output, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("</", "<\\/")
    result = template.replace("__INPUT__", content)
    assert len(result.encode()) < 9_500_000
    (HERE / "compare.html").write_bytes(result.encode())
    print(
        len(output["grid"]),
        "configurations",
        len(output["rows"]),
        "views",
        len(result.encode()),
        "bytes",
    )


if __name__ == "__main__":
    build()
