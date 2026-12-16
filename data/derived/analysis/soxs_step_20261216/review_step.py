"""Build a standalone Korean result viewer from the replay files, with NAV and trade checks."""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GRID = (1.0, 1.5, 2.0, 2.5)
LABELS = ("기존", "1.5배", "2배", "2.5배")
INK = ("#647483", "#a1532d", "#007768", "#7657a6")
WINDOWS = {"Q4": "10/1~12/15", "Dec": "12/1~15", "Q3": "7/1~9/30", "H2": "7/1~12/15"}


def pct(v, unit="%"):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v) * 100:.2f}" + unit


def chart(daily, stats, mode):
    series = np.vstack([np.r_[0.0, np.cumprod(1 + daily[f"{mode}_{k:g}"].values) - 1] for k in GRID])
    np.testing.assert_allclose(series[:, -1], stats["cum"], rtol=0, atol=1e-10)
    lo, hi = series.min(), series.max()
    step = next(t for t in (0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2) if (hi - lo) / t <= 6)
    floor, top = math.floor(lo / step) * step, math.ceil(hi / step) * step

    def x(i):
        return 62 + 805 * i / len(daily)

    def y(v):
        return 206 - 186 * (v - floor) / (top - floor)

    nodes = [
        '<svg role="img" aria-label="누적 수익률. 이어지는 표에서 각 수치를 확인할 수 있습니다" viewBox="0 0 897 240">'
    ]
    for v in np.arange(floor, top + step * 0.1, step):
        line = "#a1b1b7" if abs(v) < 1e-8 else "#e3e8ec"
        nodes.append(
            f'<path d="M62 {y(v):.1f}h805" stroke="{line}"/><text x="51" y="{y(v) + 5:.1f}" text-anchor="end">{v * 100:g}%</text>'
        )
    dates = ["시작", *daily.date.str[5:].str.replace("-", "/")]
    for i in np.linspace(0, len(daily), 7).round().astype(int):
        nodes.append(f'<text x="{x(i):.1f}" y="232" text-anchor="middle">{dates[i]}</text>')
    for j in (0, 1, 3, 2):
        pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(series[j]))
        dash = 'stroke-dasharray="6 4"' if j == 0 else ""
        nodes.append(
            f'<polyline fill="none" stroke="{INK[j]}" {dash} stroke-width="{3.5 if j == 2 else 2.3}" points="{pts}" stroke-linejoin="round"/>'
        )
    return "".join(nodes) + "</svg>"


def table(head, body):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in head)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def page(results, ledger, daily, mode, win):
    stats = results[(results.window == win) & (results.case == mode)].set_index("k").loc[list(GRID)]
    days = daily[daily.window == win]
    picked = ledger[(ledger.window == ("Q4" if win == "Dec" else win)) & (ledger.case == mode)]
    if win == "Dec":
        picked = picked[picked.entry_kst >= "2026-12-01 14:00"]
        # Calendar window is US Eastern midnight. No entry within the KST date rollover.
    trades = picked.pivot(index="entry_kst", columns="k", values="ret")
    assert np.array_equal(trades.count().values, stats.n.values)
    np.testing.assert_allclose((1 + trades).prod().values - 1, stats["cum"].values, atol=1e-10, rtol=0)
    top = stats["cum"].max()
    winners = " · ".join(LABELS[i] for i, k in enumerate(GRID) if abs(stats.loc[k, "cum"] - top) < 1e-9)
    caption = f'<div class="title"><h2>{winners}　{pct(top)}</h2><span>누적 수익률 상위 · {len(days)}거래일</span></div>'
    rows = []
    for label, k, color in zip(LABELS, GRID, INK):
        v = stats.loc[k]
        tag = ' class="best"' if abs(v["cum"] - top) < 1e-9 else ""
        vals = (
            pct(v["cum"]),
            pct(v.delta, "%p") if k > 1 else "기준",
            pct(v.mdd),
            pct(v.worst),
            f"{v.win * 100:.1f}%",
            f"{int(v.stops)} / {int(v.n)}",
        )
        rows.append(
            f'<tr{tag}><td><b style="color:{color}">● {label}</b></td>'
            + "".join(f"<td>{x}</td>" for x in vals)
            + "</tr>"
        )
    total = table(
        ("손절폭", "수익률", "기존 대비", "최대낙폭", "최악 거래", "승률", "손절 / 진입"), rows
    )
    diffs = trades[(trades.fillna(99).max(axis=1) - trades.fillna(99).min(axis=1)) > 1e-9]
    changed = []
    for stamp, values in diffs.iterrows():
        line = f"<tr><td>{stamp[5:]}</td>"
        for k, r in values.items():
            if pd.isna(r):
                line += "<td>보유 중</td>"
                continue
            t = picked[(picked.entry_kst == stamp) & (picked.k == k)].iloc[0]
            c = "plus" if r > 0 else "minus"
            line += f'<td class="{c}">{pct(r)}<small>{t.exit_kst[5:] if pd.notna(t.exit_kst) else "평가"}</small></td>'
        changed.append(line + "</tr>")
    diff = table(("진입 시각", *LABELS), changed)
    return (
        caption
        + chart(days, stats, mode)
        + total
        + "<p>실선은 거래일별 평가, 최대낙폭은 보유 중 매분 종가와 청산가 기준입니다. 겹친 선은 뒤에 그린 선만 보입니다.</p>"
        + f'<div class="title"><h3>손익이 달라진 진입 {len(changed)}건</h3><span>한국 시각 · 아래 작은 글씨는 청산 시각</span></div>'
        + diff
        + "<p>보유 중은 앞 거래가 끝나지 않아 진입을 건너뛴 경우입니다. 각 열은 독립 복리로 계산했습니다.</p>"
    )


def render():
    results, ledger, daily = [
        pd.read_csv(HERE / (name + ".csv")) for name in ("results", "ledger", "daily")
    ]
    digest = json.loads((HERE / "checks.json").read_text(encoding="utf8"))["hash"]
    parts = []
    for m in ("lag1", "chart"):
        for w in WINDOWS:
            visible = "" if (m, w) == ("lag1", "Q4") else " hidden"
            parts.append(
                f'<section id="{m}-{w}"{visible}>' + page(results, ledger, daily, m, w) + "</section>"
            )
    text = (HERE / "review.html.in").read_text(encoding="utf8")
    out = text.replace("%%PANELS%%", "".join(parts)).replace("%%DIGEST%%", digest).encode()
    assert len(out) < 1_000_000
    (HERE / "compare.html").write_bytes(out)
    print("Verified 8 views and 32 return paths")


if __name__ == "__main__":
    render()
